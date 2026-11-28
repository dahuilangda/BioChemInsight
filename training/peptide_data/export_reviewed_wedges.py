import argparse
import csv
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem

from .artifacts import digest
from .export_dense import BOND_TYPES


def training_row(row: dict, data: dict, review: dict, molblock: str, image: Path) -> dict:
    if digest(image) != review['image_sha256']:
        raise ValueError(f'Image changed: {image}')
    molecule = Chem.MolFromMolBlock(molblock, removeHs=False)
    expected = Chem.MolFromSmiles(row['SMILES'])
    if molecule is None or expected is None:
        raise ValueError(f'Invalid molecule: {image}')
    if Chem.MolToSmiles(Chem.RemoveHs(molecule)) != Chem.MolToSmiles(expected):
        raise ValueError(f'Molecule identity changed: {image}')
    atoms = data['atom_coordinates']
    if [atom['atom_index'] for atom in atoms] != list(range(molecule.GetNumAtoms())):
        raise ValueError(f'Invalid atom coordinates: {image}')
    smiles = Chem.MolToSmiles(molecule)
    order = json.loads(molecule.GetProp('_smilesAtomOutputOrder'))
    if sorted(order) != list(range(len(atoms))):
        raise ValueError(f'Invalid SMILES atom order: {image}')
    coordinates = [[atoms[index]['x'], atoms[index]['y']] for index in order]
    if not all(math.isfinite(value) and 0 <= value <= 1 for point in coordinates for value in point):
        raise ValueError(f'Coordinate out of bounds: {image}')
    output_index = {index: offset for offset, index in enumerate(order)}
    wedges = {(edge['start'], edge['end']): edge['expected'] for edge in review['edges']}
    edges = []
    for bond in molecule.GetBonds():
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        kind = wedges.pop((first, second), None)
        if kind is None and (second, first) in wedges:
            first, second = second, first
            kind = wedges.pop((first, second))
        if kind is not None and bond.GetBondType() != Chem.BondType.SINGLE:
            raise ValueError(f'Wedge is not a single bond: {image}')
        edges.append((output_index[first], output_index[second], kind or BOND_TYPES[bond.GetBondType()]))
    if wedges:
        raise ValueError(f'Reviewed wedges are absent from the molecule: {image}')
    return {
        'file_path': str(image.resolve()), 'SMILES': smiles,
        'node_coords': json.dumps(coordinates), 'edges': json.dumps(edges),
        'pseudo_coords': False, 'bond_direction_known': False,
        'source_id': row['source_id'],
    }


def export(source: Path, review_path: Path, output: Path) -> int:
    review = json.loads(review_path.read_text())
    if digest(source) != review['source_sha256']:
        raise ValueError('Candidate CSV differs from the reviewed input')
    reviewed = {
        row['source_id']: row for row in review['records']
        if row['edges'] and all(edge['outcome'] == 'agreement' and edge['expected'] == edge['observed'] in (5, 6)
                               for edge in row['edges'])
    }
    with source.open(newline='') as stream:
        candidates = [
            (row, json.loads(row['render_quality'])) for row in csv.DictReader(stream)
            if row['source_id'] in reviewed
        ]
    needed = {
        (data['render_provenance']['source_parquet'], str(data['source_record_id']))
        for _, data in candidates
    }
    molblocks = {}
    for parquet in sorted({path for path, _ in needed}):
        for batch in pq.ParquetFile(parquet).iter_batches(columns=['id', 'mol']):
            molblocks.update({(parquet, str(row['id'])): row['mol'] for row in batch.to_pylist()
                              if (parquet, str(row['id'])) in needed})
            if all(key in molblocks for key in needed if key[0] == parquet):
                break
    rows = [
        training_row(
            row, data, reviewed[row['source_id']],
            molblocks[data['render_provenance']['source_parquet'], str(data['source_record_id'])],
            source.parent / row['file_path'],
        ) for row, data in candidates
    ]
    if not rows:
        raise ValueError('No candidates passed wedge review')
    with output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ('csv', 'review', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(export(args.csv, args.review, args.out))


if __name__ == '__main__':
    main()
