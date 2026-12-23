import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch
from rdkit import Chem

from training.long_graphs.audit import identity
from training.long_graphs.notation import sequence_text, source_labels
from training.long_graphs.train import digest, prepare
from utils.MolNexTR.model import MolnextrModel


def aligned(row, mol):
    points = json.loads(row['node_coords'])
    if len(points) != mol.GetNumAtoms() or not all(0.01 < x < 0.99 and 0.01 < y < 0.99 for x, y in points):
        return False
    bonds = json.loads(row['edges'])
    expected = {frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())): b for b in mol.GetBonds()}
    if len(bonds) != len(expected):
        return False
    centers = {a.GetIdx() for a in mol.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED}
    marked = set()
    for i, j, kind in bonds:
        bond = expected.pop(frozenset((i, j)), None)
        if bond is None or kind not in range(1, 7):
            return False
        if kind in (5, 6):
            if i not in centers or i in marked or bond.GetBondType() != Chem.BondType.SINGLE:
                return False
            marked.add(i)
        elif bond.GetIsAromatic():
            if kind not in (1, 2, 4):
                return False
        elif kind != bond.GetBondTypeAsDouble():
            return False
    return marked == centers


def aromatic_bonds(row, mol):
    edges = json.loads(row['edges'])
    for edge in edges:
        i, j, kind = edge
        if kind in (1, 2) and mol.GetBondBetweenAtoms(i, j).GetIsAromatic():
            edge[2] = 4
    return dict(row, edges=json.dumps(edges))


def rejection_reason(row, model, mol):
    if any(row[key].lower() != 'true' for key in ('coordinate_pose_verified', 'attachment_points_complete')):
        return 'unverified'
    smiles = row['SMILES']
    if '*' not in smiles or '[H]' in smiles or '.' in smiles:
        return 'unsupported'
    if mol is None or not aligned(row, mol):
        return 'alignment'
    if 2 * mol.GetNumAtoms() + len(smiles) + 2 > 320:
        return 'length'
    try:
        _, (tokens, indices, _) = prepare(model, row)
    except ValueError:
        return 'encoding'
    result = model.tokenizer['chartok_coords'].sequence_to_smiles(tokens[1:].tolist())
    if result['smiles'] != sequence_text(row) or len(result['coords']) != len(indices):
        return 'roundtrip'
    return None


def export(args):
    model = MolnextrModel(args.model, torch.device('cpu'))
    fields = ['SMILES', 'file_path', 'node_coords', 'edges', 'atom_labels']
    with args.source.open() as stream:
        reader = csv.DictReader(stream)
        if 'source_cxsmiles' not in (reader.fieldnames or ()):
            raise ValueError('Source CXSMILES required for attachment labels')
        rows = list(reader)
    random.Random(args.seed).shuffle(rows)
    seen, images = set(), set()
    for path in args.exclude:
        with path.open() as stream:
            for item in csv.DictReader(stream):
                seen.add(identity(item['SMILES']))
                images.add(digest(Path(item['file_path'])))
    stats = Counter()
    with args.output.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*fields, 'sha256'], extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            key = identity(row['SMILES'])
            if not key or key in seen:
                stats['excluded_structure'] += 1
                continue
            path = Path(row['file_path'])
            if not path.is_file():
                raise FileNotFoundError(path)
            row['sha256'] = digest(path)
            if row['sha256'] in images:
                stats['duplicate_image'] += 1
                continue
            mol = Chem.MolFromSmiles(row['SMILES'])
            try:
                row['atom_labels'] = json.dumps(source_labels(row['SMILES'], row['source_cxsmiles']))
            except ValueError:
                stats['source_labels'] += 1
                continue
            issue = rejection_reason(row, model, mol)
            if issue:
                stats[issue] += 1
                continue
            writer.writerow(aromatic_bonds(row, mol))
            seen.add(key)
            images.add(row['sha256'])
            stats['accepted'] += 1
            if stats['accepted'] == args.count:
                break
    print(json.dumps(stats))
    if stats['accepted'] != args.count:
        raise ValueError('Insufficient verified structures')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('source', 'model', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--exclude', type=Path, required=True, nargs='+')
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--seed', type=int, default=9102)
    export(parser.parse_args())
