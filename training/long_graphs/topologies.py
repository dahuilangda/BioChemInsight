import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path

from cyclopeptide2d import depict_record
from peptidecore import from_helm
from rdkit import Chem

from training.long_graphs.audit import identity
from training.long_graphs.corpus import group_partition
from training.long_graphs.render import DEFAULT_MAX_TOKENS, render_layout


def select(records, excluded, groups):
    seen = set(excluded)
    for record in records:
        group = record['composition_group']
        smiles = record['chemical_record']['smiles']
        key = identity(smiles)
        if not key or not group:
            raise ValueError(record['id'])
        if key in seen or group in groups:
            continue
        seen.add(key)
        yield record


def draw_record(record, output, *, max_tokens=DEFAULT_MAX_TOKENS):
    peptide = from_helm(record['helm'])
    if peptide.smiles != record['chemical_record']['smiles']:
        raise ValueError(record['id'])
    if len(peptide.smiles) + 2 * peptide.molecule.GetNumAtoms() + 2 > max_tokens:
        return 'length'
    seed = int(record['id'][:8], 16) & 0x7fffffff
    layout = depict_record(peptide, seed=seed, time_budget=20)
    if not layout.accepted:
        return 'layout'
    restored = Chem.MolFromMolBlock(Chem.MolToMolBlock(layout.molecule))
    if not restored or Chem.MolToSmiles(restored) != peptide.smiles:
        return 'roundtrip'
    row = render_layout(layout, output)
    if isinstance(row, str):
        return row
    group = record['composition_group']
    return dict(row, split=group_partition(group), kind=record['stratum'],
                composition_group=group, id=record['id'])


def build(args):
    if args.workers < 1 or args.max_tokens < 1:
        raise ValueError('Expected a positive worker count and token limit')
    excluded = set()
    groups = set()
    sources = {}
    for path in args.exclude:
        with path.open('rb') as stream:
            sources[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row['SMILES']:
                    excluded.add(identity(row['SMILES']))
                if row.get('composition_group'):
                    groups.add(row['composition_group'])
    design = args.design.read_bytes()
    records = json.loads(design)['records']
    jobs = list(select(records, excluded, groups))
    output = args.output.resolve()
    output.mkdir(parents=True)
    counts = Counter(total=len(records), excluded=len(records) - len(jobs))
    hashes = set()
    fields = ['split', 'kind', 'id', 'composition_group', 'file_path', 'SMILES', 'node_coords', 'edges', 'sha256']
    draw = partial(draw_record, output=output, max_tokens=args.max_tokens)
    with ProcessPoolExecutor(args.workers) as pool, (output / 'candidates.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for batch in batched(jobs, 128):
            for row in pool.map(draw, batch):
                if isinstance(row, str):
                    counts[row] += 1
                    continue
                if row['sha256'] in hashes:
                    raise ValueError('Duplicate image')
                hashes.add(row['sha256'])
                writer.writerow(row)
                counts[row['split']] += 1
            stream.flush()
            print(dict(counts), flush=True)
    summary = dict(design=hashlib.sha256(design).hexdigest(), exclusions=sources,
                   max_tokens=args.max_tokens, counts=counts)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('design', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--exclude', type=Path, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--max-tokens', type=int, default=DEFAULT_MAX_TOKENS)
    build(parser.parse_args())
