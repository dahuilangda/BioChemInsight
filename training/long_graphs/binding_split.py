import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from training.long_graphs.audit import identity
from training.long_graphs.train import digest


def read_groups(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    groups = []
    for row in rows:
        key = identity(row['SMILES'])
        if not key or row.get('split', 'train') != 'train':
            raise ValueError(f'Expected training structures in {path}')
        groups.append((key, row.get('composition_group')))
    return digest(path), groups


def split(sources, folds):
    families = {}
    for rows in sources.values():
        for key, family in rows:
            if family and families.setdefault(key, family) != family:
                raise ValueError('Conflicting composition groups')
    result = {}
    for name, rows in sources.items():
        held = []
        for i, (key, _) in enumerate(rows):
            group = families.get(key, key)
            if int.from_bytes(hashlib.sha256(group.encode()).digest(), 'big') % folds == 0:
                held.append(i)
        result[name] = {'count': len(rows), 'held': held}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('sources', type=Path, nargs='+')
    parser.add_argument('--folds', type=int, default=20)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        sources = dict(pool.map(read_groups, args.sources))
    if len(sources) != len(args.sources) or args.folds < 2:
        raise ValueError('Expected unique training sets and multiple folds')
    partition = split(sources, args.folds)
    with args.output.open('x') as stream:
        json.dump(partition, stream)
    print(sum(r['count'] for r in partition.values()), sum(len(r['held']) for r in partition.values()))
