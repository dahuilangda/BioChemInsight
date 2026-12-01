import argparse
import csv
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from rdkit import Chem

from .artifacts import digest


FIELDS = ('file_path', 'node_coords', 'group')
SOURCE_COLUMNS = ('file_path', 'SMILES', 'node_coords', 'atom_count', 'coordinate_pose_verified',
                  'coordinate_pose_method', 'coordinate_pose_bond_ink_hit_rate',
                  'coordinate_pose_bond_ink_distance_p90')


def select(source: Path, count: int, seed: int) -> list[dict]:
    pool = []
    for batch in pq.ParquetFile(source).iter_batches(columns=list(SOURCE_COLUMNS)):
        for row in batch.to_pylist():
            if (row['coordinate_pose_verified'] and row['coordinate_pose_method'] == 'ocr_anchor_ransac_similarity'
                    and row['coordinate_pose_bond_ink_hit_rate'] >= 0.85
                    and row['coordinate_pose_bond_ink_distance_p90'] <= 0.012
                    and 5 <= row['atom_count'] <= 65):
                pool.append(row)
    random.Random(seed).shuffle(pool)
    rows, seen, paths = [], set(), set()
    for row in pool:
        path = Path(row['file_path'])
        molecule = Chem.MolFromSmiles(row['SMILES'])
        if molecule is None or not path.is_file() or path in paths:
            continue
        for atom in molecule.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetIsotope(0)
        graph = Chem.MolToSmiles(molecule, isomericSmiles=False)
        points = json.loads(row['node_coords'])
        if graph in seen or len(points) != row['atom_count']:
            continue
        if not all(len(point) == 2 and all(0 <= value <= 1 for value in point) for point in points):
            continue
        paths.add(path)
        seen.add(graph)
        rows.append(dict(row, group='markush'))
        if len(rows) == count:
            return rows
    raise ValueError(f'Only {len(rows)} distinct real structures met the pose criteria')


def main():
    parser = argparse.ArgumentParser()
    for key in ('source', 'base', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--counts', nargs=3, type=int, default=(192, 32, 64))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.counts) < 1:
        parser.error('Split counts must be positive')
    rows = select(args.source, sum(args.counts), args.seed)
    args.out.mkdir(parents=True, exist_ok=False)
    offset = 0
    base_hashes = {}
    for split, count in zip(('train', 'calibration', 'holdout'), args.counts, strict=True):
        source = args.base / f'{split}.csv'
        base_hashes[split] = digest(source)
        with source.open(newline='') as stream:
            original = list(csv.DictReader(stream))
        with (args.out / f'{split}.csv').open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(original + rows[offset:offset + count])
        offset += count
    with (args.out / 'selection.json').open('x') as stream:
        json.dump({'source_sha256': digest(args.source), 'base_sha256': base_hashes,
                   'counts': args.counts, 'seed': args.seed, 'scope': 'pose localization only'}, stream, indent=2)


if __name__ == '__main__':
    main()
