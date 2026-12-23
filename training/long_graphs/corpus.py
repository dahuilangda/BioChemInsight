import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path

from rdkit import Chem, rdBase

from training.long_graphs.audit import identity
from training.long_graphs.render import draw


def select(source, exclusions, count, stats):
    seen = set()
    for path in exclusions:
        with path.open() as stream:
            seen.update(identity(row['SMILES']) for row in csv.DictReader(stream) if row['SMILES'])
    with source.open() as stream:
        for row in csv.DictReader(stream):
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(row['SMILES'])
            if mol is None:
                stats['invalid'] += 1
                continue
            atoms = mol.GetNumAtoms()
            if not 135 <= atoms <= 220:
                stats['size'] += 1
                continue
            smiles = Chem.MolToSmiles(mol)
            if len(smiles) + 2 * atoms + 2 > 960:
                stats['length'] += 1
                continue
            key = Chem.MolToSmiles(mol, isomericSmiles=False)
            if key in seen:
                stats['duplicate'] += 1
                continue
            seen.add(key)
            stats['selected'] += 1
            yield smiles
            if stats['selected'] == count:
                break


def partition(smiles):
    return group_partition(identity(smiles))


def group_partition(key):
    digest = hashlib.sha256(key.encode()).digest()
    bucket = int.from_bytes(digest[:4], 'big') % 20
    return {0: 'test', 1: 'dev'}.get(bucket, 'train')


def build(args):
    if args.count < 1 or args.workers < 1:
        raise ValueError('Count and workers must be positive')
    args.output.mkdir(parents=True)
    sources = [args.source, *args.exclude]
    hashes = {}
    for path in sources:
        with path.open('rb') as stream:
            hashes[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    config = dict(count=args.count, inputs=hashes, workers=args.workers)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2))
    stats = Counter()
    images = set()
    inputs = select(args.source, args.exclude, args.count, stats)
    fields = ['split', 'file_path', 'SMILES', 'node_coords', 'edges', 'sha256']
    with ProcessPoolExecutor(args.workers) as pool:
        for index, batch in enumerate(batched(inputs, 256)):
            path = args.output / f'{index:05d}.csv'
            with path.with_suffix('.tmp').open('x') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in pool.map(partial(draw, output=args.output.resolve()), batch):
                    if isinstance(row, str):
                        stats['reject_' + row] += 1
                        continue
                    if row['sha256'] in images:
                        stats['duplicate_image'] += 1
                        continue
                    images.add(row['sha256'])
                    row['split'] = partition(row['SMILES'])
                    stats[row['split']] += 1
                    writer.writerow(row)
            path.with_suffix('.tmp').rename(path)
            print(json.dumps(stats), flush=True)
    if stats['selected'] != args.count or not all(stats[key] for key in ('train', 'dev', 'test')):
        raise ValueError('Incomplete corpus')
    (args.output / 'summary.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--workers', type=int, default=4)
    build(parser.parse_args())
