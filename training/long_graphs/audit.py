import argparse
import csv
import hashlib
import json
from pathlib import Path

from rdkit import Chem, rdBase


def identity(smiles):
    with rdBase.BlockLogs():
        molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, isomericSmiles=False)


def audit(groups):
    structures = {}
    compositions = {}
    images = {}
    summary = {}
    for split, paths in groups.items():
        count = 0
        invalid = []
        families = set()
        for path in paths:
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    image = Path(row['file_path'])
                    digest = hashlib.sha256(image.read_bytes()).hexdigest()
                    if row.get('sha256') and row['sha256'] != digest:
                        raise ValueError(f'Image changed: {image}')
                    if digest in images:
                        raise ValueError(f'Duplicate image: {image} and {images[digest]}')
                    images[digest] = image
                    count += 1
                    if not row['SMILES']:
                        if split == 'train':
                            raise ValueError(f'Unlabelled training image: {image}')
                        continue
                    key = identity(row['SMILES'])
                    if key is None:
                        invalid.append(str(image))
                        continue
                    if structures.setdefault(key, split) != split:
                        raise ValueError(f'Structure shared by {structures[key]} and {split}: {image}')
                    group = row.get('composition_group')
                    if group and compositions.setdefault(group, split) != split:
                        raise ValueError(f'Composition shared by {compositions[group]} and {split}: {group}')
                    families.add(key)
        summary[split] = dict(images=count, structures=len(families), invalid=invalid)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('train', 'dev', 'test'):
        parser.add_argument(f'--{name}', type=Path, required=True, nargs='+')
    print(json.dumps(audit(vars(parser.parse_args())), indent=2))
