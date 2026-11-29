import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from molscribe.tokenizer import CharTokenizer, UNK_ID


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
    return error, {
        'terminated': ended,
        'terminated_with_atom_deficit': ended and error < 0,
        'terminated_at_reference_atom_count': ended and error == 0,
        'terminated_with_atom_excess': ended and error > 0,
        'graph_reconstructed': bool(info['graph_reconstructed']),
        'parse_success': row['parse_success'],
        'terminated_and_parseable': ended and row['parse_success'],
        'resolved_exact': row['resolved_exact'],
    }


def summarize(pairs: list) -> dict:
    errors, metrics = zip(*pairs, strict=True)
    return {
        'images': len(pairs),
        'atom_count': {
            'mean_absolute_error': [mean(map(abs, values)) for values in zip(*errors, strict=True)],
            'median_signed_error': [median(values) for values in zip(*errors, strict=True)],
            'improved': sum(abs(right) < abs(left) for left, right in errors),
            'worsened': sum(abs(right) > abs(left) for left, right in errors),
        },
        'metrics': {
            key: {
                'control': sum(left[key] for left, _ in metrics),
                'coordinate_count': sum(right[key] for _, right in metrics),
                'gained': sum(right[key] and not left[key] for left, right in metrics),
                'lost': sum(left[key] and not right[key] for left, right in metrics),
            }
            for key in metrics[0][0]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('trial', type=Path)
    parser.add_argument('panel', type=Path)
    parser.add_argument('vocabulary', type=Path)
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
    baseline, before_hash = predictions(args.trial / 'capability-baseline.jsonl', refs)
    candidate, after_hash = predictions(args.trial / 'capability-candidate.jsonl', refs)
    tokenizer = CharTokenizer(64, str(args.vocabulary), sep_xy=True)
    by_group = defaultdict(list)
    for key, row in refs.items():
        if row['component'] in excluded:
            continue
        tokens, atoms = tokenizer.smiles_to_sequence(row['SMILES'])
        length = 'unknown' if UNK_ID in tokens else 'under_768' if len(tokens) + 2 * len(atoms) < 768 else '768_plus'
        pair = [outcomes(arm[key], len(atoms)) for arm in (baseline, candidate)]
        by_group[row['panel_group'], length].append(tuple(zip(*pair, strict=True)))

    domains = {}
    for (domain, length), pairs in sorted(by_group.items()):
        domains.setdefault(domain, {})[length] = summarize(pairs)
    print(json.dumps({'inputs': inputs, 'prediction_sha256': [before_hash, after_hash], 'domains': domains}, indent=2))


if __name__ == '__main__':
    main()
