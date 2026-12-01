import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from molscribe.tokenizer import CharTokenizer, UNK_ID
from molsight_runtime.molsight.structure import StructureError, parse_structure
from rdkit import Chem


def checked_json(path: Path, expected: str) -> dict | list:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch for {path}')
    return json.loads(data)


def predictions(path: Path, references: dict) -> tuple[dict, str]:
    data = path.read_bytes()
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        key = row['record_key']
        if key in rows or key not in references or row['component'] != references[key]['component']:
            raise ValueError(f'Unexpected prediction key or component {key} in {path}')
        rows[key] = row
    if rows.keys() != references.keys():
        raise ValueError(f'Incomplete predictions in {path}')
    return rows, sha256(data).hexdigest()


def outcomes(row: dict, expected: int) -> tuple[int, dict]:
    info = row['decode_info']
    error = info['decoded_atoms'] - expected
    ended = bool(info['terminated'])
    metrics = {
        'terminated': ended,
        'terminated_with_atom_deficit': ended and error < 0,
        'terminated_at_reference_atom_count': ended and error == 0,
        'terminated_with_atom_excess': ended and error > 0,
        'graph_reconstructed': bool(info['graph_reconstructed']),
        'parse_success': row['parse_success'],
        'terminated_and_parseable': ended and row['parse_success'],
        'resolved_exact': row['resolved_exact'],
        'literal_exact': row['literal_exact'],
    }
    if 'numeric_r_labels' in row:
        labels = row['numeric_r_labels']
        metrics.update(
            numbered_r_detected=bool(labels['numbered_reference'] and labels['numbered_prediction']),
            numbered_r_position_exact=bool(labels['numbered_position_exact']),
            numbered_r_molfile_exact=bool(labels['full_literal_exact_from_molfile']),
        )
    return error, metrics


def count_errors(errors: list | tuple) -> dict:
    return {
        'images': len(errors),
        'mean_absolute_error': [mean(map(abs, values)) for values in zip(*errors, strict=True)],
        'median_signed_error': [median(values) for values in zip(*errors, strict=True)],
        'improved': sum(abs(right) < abs(left) for left, right in errors),
        'worsened': sum(abs(right) > abs(left) for left, right in errors),
    }


def paired_flags(pairs: list) -> dict:
    return {
        'control': sum(left for left, _ in pairs),
        'coordinate_count': sum(right for _, right in pairs),
        'gained': sum(right and not left for left, right in pairs),
        'lost': sum(left and not right for left, right in pairs),
    }


def parse_graph(text: str | None) -> Chem.Mol | None:
    if not text:
        return None
    try:
        return parse_structure(text).molecule
    except StructureError:
        return None


def stereo_free_smiles(molecule: Chem.Mol) -> str:
    Chem.RemoveStereochemistry(molecule)
    return Chem.MolToSmiles(molecule)


def summarize(pairs: list) -> dict:
    errors, metrics = zip(*pairs, strict=True)
    keys = metrics[0][0].keys()
    if any(side.keys() != keys for pair in metrics for side in pair):
        raise ValueError('Prediction pairs do not share the same metric fields')
    return {
        'images': len(pairs),
        'atom_count': count_errors(errors),
        'metrics': {key: paired_flags([(left[key], right[key]) for left, right in metrics]) for key in keys},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('trial', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('vocabulary', type=Path)
    parser.add_argument('--selection', type=Path, help='JSON list of record keys to score')
    parser.add_argument('--prediction-files', type=Path, nargs=2, metavar=('CONTROL', 'CANDIDATE'))
    args = parser.parse_args()
    inputs = json.loads((args.trial / 'capability-inputs.json').read_bytes())
    manifest = checked_json(args.panel / 'report.json', inputs['panel_sha256'])
    registry = checked_json(args.trial / 'evaluation-exposures-final.json', inputs['exposure_sha256'])
    excluded = {row['component'] for row in registry['components']}
    refs = {}
    for item in manifest['files'].values():
        for row in checked_json(args.panel / Path(item['path']).name, item['sha256']):
            key = row['record_key']
            if key in refs:
                raise ValueError(f'Duplicate reference key {key}')
            refs[key] = row
    if args.selection is not None:
        selected = json.loads(args.selection.read_bytes())
        if not isinstance(selected, list) or not selected or not all(isinstance(key, str) for key in selected):
            raise ValueError('Selection must be a nonempty JSON list of record keys')
        if len(set(selected)) != len(selected) or not set(selected) <= refs.keys():
            raise ValueError('Selection contains duplicate or unknown record keys')
        refs = {key: refs[key] for key in selected}
    before, after = args.prediction_files or [
        args.trial / 'capability-baseline.jsonl', args.trial / 'capability-candidate.jsonl'
    ]
    baseline, before_hash = predictions(before, refs)
    candidate, after_hash = predictions(after, refs)
    tokenizer = CharTokenizer(64, str(args.vocabulary), sep_xy=True)
    by_group = defaultdict(list)
    bond_errors = defaultdict(list)
    topology = defaultdict(list)
    changed = []
    atom_matched_bond_errors = defaultdict(list)
    for key, row in refs.items():
        if row['component'] in excluded:
            continue
        tokens, atoms = tokenizer.smiles_to_sequence(row['SMILES'])
        length = 'unknown' if UNK_ID in tokens else 'under_768' if len(tokens) + 2 * len(atoms) < 768 else '768_plus'
        group = row['panel_group'], length
        pair = baseline[key], candidate[key]
        mol = parse_graph(row['SMILES'])
        reference_atoms = mol.GetNumAtoms() if mol is not None else len(atoms)
        scores = [outcomes(pred, reference_atoms) for pred in pair]
        by_group[group].append(tuple(zip(*scores, strict=True)))
        differences = {
            metric: [scores[0][1][metric], scores[1][1][metric]]
            for metric in ('parse_success', 'resolved_exact', 'literal_exact')
            if scores[0][1][metric] != scores[1][1][metric]
        }
        if mol is not None:
            expected = stereo_free_smiles(mol)
            graphs = [parse_graph(pred['prediction']) for pred in pair]
            matched = tuple(graph is not None and stereo_free_smiles(graph) == expected for graph in graphs)
            topology[group].append(matched)
            if matched[0] != matched[1]:
                differences['stereo_free_topology'] = list(matched)
        if differences:
            changed.append({
                'record_key': key,
                'image_sha256': row['image_sha256'],
                'group': group[0],
                'reference_length_band': group[1],
                'control_then_candidate': differences,
            })
        if mol is not None:
            errors = tuple(pred['decode_info']['decoded_bonds'] - mol.GetNumBonds() for pred in pair)
            bond_errors[group].append(errors)
            if all(pred['decode_info']['decoded_atoms'] == reference_atoms for pred in pair):
                atom_matched_bond_errors[group].append(errors)

    domains = {}
    for (domain, length), pairs in sorted(by_group.items()):
        group = domain, length
        result = summarize(pairs)
        result['stereo_free_topology'] = {'images': len(topology[group]), **paired_flags(topology[group])}
        result['bond_count'] = count_errors(bond_errors[group])
        result['bond_count_with_both_atom_counts_exact'] = count_errors(atom_matched_bond_errors[group])
        domains.setdefault(domain, {})[length] = result
    report = {'inputs': inputs, 'prediction_sha256': [before_hash, after_hash],
              'domains': domains, 'changed_images': changed}
    if args.selection is not None:
        report['selected_record_keys'] = selected
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
