import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, rdBase

from compare_capability_panel import digest


@lru_cache(maxsize=100_000)
def backbone(smiles: str) -> str | None:
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    Chem.RemoveStereochemistry(molecule)
    for atom in molecule.GetAtoms():
        atom.SetAtomMapNum(0)
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0)
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def audit(panel: Path, inputs: list[Path], prior: Path | None = None) -> dict:
    report = panel / 'report.json'
    metadata = json.loads(report.read_text())
    graphs, paths = defaultdict(set), defaultdict(set)
    targets = {}
    for file in metadata['files'].values():
        path = panel / Path(file['path']).name
        if digest(path) != file['sha256']:
            raise ValueError(f'Panel file changed: {path}')
        for row in json.loads(path.read_text()):
            component = row['component']
            if component in targets:
                raise ValueError(f'Repeated panel component: {component}')
            targets[component] = row['panel_group']
            image_path = Path(row['file_path'])
            paths[str(image_path.absolute())].add(component)
            paths[str(image_path.resolve())].add(component)
            graph = backbone(row['SMILES'])
            if graph is not None:
                graphs[graph].add(component)

    matched = defaultdict(set)
    inputs_report = []
    if prior is not None:
        registry = json.loads(prior.read_text())
        if registry['panel_report_sha256'] != digest(report):
            raise ValueError('Exposure registry belongs to a different panel')
        for row in registry['components']:
            component = row['component']
            if component not in targets:
                raise ValueError(f'Unknown exposure component: {component}')
            matched[component].add('prior_registry')
    for source in inputs:
        counts = Counter()
        graph_components, image_components = set(), set()
        with source.open(newline='') as stream:
            for row in csv.DictReader(stream):
                graph = backbone(row['SMILES'])
                counts['rows'] += 1
                counts['parsed'] += graph is not None
                graph_components.update(graphs.get(graph, ()))
                filename = str((source.parent / row['file_path']).absolute())
                if filename in paths:
                    image_components.update(paths[filename])
        for key, components in (('backbone', graph_components), ('image_path', image_components)):
            for component in components:
                matched[component].add(f'{source.name}:{key}')
        with source.open('rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
        inputs_report.append({
            'path': str(source.resolve()), 'sha256': checksum, **counts,
            'backbone_matches': len(graph_components), 'image_path_matches': len(image_components),
        })
    return {
        'panel_report_sha256': digest(report), 'source_manifests': inputs_report,
        'prior_exposures_sha256': digest(prior) if prior is not None else None,
        'scope': 'Exact normalized backbone or listed path in provided CSVs; aliases, copied images, near duplicates and upstream pretraining are outside this audit.',
        'matched_groups': dict(Counter(targets[component] for component in matched)),
        'components': [
            {'component': component, 'matches': sorted(reason)}
            for component, reason in sorted(matched.items())
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--training-csv', nargs='+', type=Path, required=True)
    parser.add_argument('--prior-exposures', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.panel, args.training_csv, args.prior_exposures)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
