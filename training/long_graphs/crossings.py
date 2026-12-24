import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from rdkit import Chem
from scipy.spatial.distance import cdist

from cyclopeptide2d.geometry import crossing_bonds
from training.long_graphs.markush import aligned
from training.long_graphs.render import render_layout
from training.long_graphs.spans import bridges, source_layout
from training.long_graphs.train import digest


def place_branch(points, bridge, direction, length):
    first, second, group = bridge
    original = points[second] - points[first]
    original /= np.linalg.norm(original)
    cosine = original @ direction
    sine = original[0] * direction[1] - original[1] * direction[0]
    rotation = np.array([[cosine, sine], [-sine, cosine]])
    xy = points.copy()
    selected = list(group)
    xy[selected] = (points[selected] - points[second]) @ rotation + points[first] + length * direction
    return xy


def crossing_layouts(molecule, points, rng):
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in molecule.GetBonds()])
    a, b = bonds.T
    vectors = points[b] - points[a]
    unit = np.median(np.linalg.norm(vectors, axis=1))
    plain = np.array([bond.GetBondType() == Chem.BondType.SINGLE for bond in molecule.GetBonds()])
    labeled = np.array([atom.GetAtomicNum() != 6 for atom in molecule.GetAtoms()], dtype=float)
    plain &= (labeled[a] + labeled[b]) < 2
    fraction = .5 + .12 * (labeled[a] - labeled[b])
    centers = points[a] + fraction[:, None] * vectors
    options = list(bridges(molecule))
    rng.shuffle(options)
    for bridge in options:
        first, second, group = bridge
        bond = molecule.GetBondBetweenAtoms(first, second).GetIdx()
        fixed = np.ones(len(points), dtype=bool)
        fixed[list(group)] = False
        other_atoms = fixed.copy()
        other_atoms[first] = False
        candidates = plain & other_atoms[a] & other_atoms[b]
        relative = points[other_atoms] - points[first]
        neighbors = [atom.GetIdx() for atom in molecule.GetAtomWithIdx(first).GetNeighbors()
                     if atom.GetIdx() != second]
        rays = centers - points[first]
        distance = np.linalg.norm(rays, axis=1)
        candidates &= (distance > 1.2 * unit) & (distance < 6.5 * unit)
        for other in rng.permutation(np.flatnonzero(candidates)):
            length = rng.uniform(max(4.25, 1. + distance[other] / unit), 8.5) * unit
            axis = rays[other] / distance[other]
            if abs(axis @ vectors[other]) > .74 * unit:
                continue
            cosines = (points[neighbors] - points[first]) @ axis / unit
            if (cosines > .45).any() or (cosines < -.93).any():
                continue
            nearest = relative - np.clip(relative @ axis, 0., length)[:, None] * axis
            if np.linalg.norm(nearest, axis=1).min() < .32 * unit:
                continue
            xy = place_branch(points, bridge, axis, length)
            if cdist(xy[fixed], xy[~fixed]).min() < .65 * unit:
                continue
            left, right = crossing_bonds(bonds, xy)
            if len(left) != 1 or {left[0], right[0]} != {bond, other}:
                continue
            pose = source_layout(molecule, xy, overpass=bond)
            if pose.accepted:
                yield pose, bridge, length


def draw_pair(row, output):
    if digest(Path(row['file_path'])) != row['sha256']:
        raise ValueError(row['file_path'])
    mol = Chem.MolFromSmiles(row['SMILES'])
    if mol is None or not aligned(row, mol):
        raise ValueError('Invalid molecular graph')
    with Image.open(row['file_path']) as image:
        points = np.asarray(json.loads(row['node_coords']), dtype=float) * image.size
    rng = np.random.default_rng(int(row['sha256'][:16], 16))
    with TemporaryDirectory(dir=output) as directory:
        for layout, bridge, length in crossing_layouts(mol, points, rng):
            first, second, _ = bridge
            axis = points[second] - points[first]
            factor = length / np.linalg.norm(axis)
            control = source_layout(mol, place_branch(points, bridge, axis / np.linalg.norm(axis), length))
            if not control.accepted:
                continue
            pair = []
            for crossed, pose in enumerate((control, layout)):
                data = render_layout(pose, Path(directory))
                if isinstance(data, str):
                    break
                if data['SMILES'] != row['SMILES'] or not aligned(data, mol):
                    raise ValueError('Changed molecular identity or labels')
                order = json.loads(pose.molecule.GetProp('_smilesAtomOutputOrder'))
                pair.append(dict(data, split=row['split'], source=row['sha256'], factor=factor,
                                 a=order.index(first), b=order.index(second), crossed=crossed))
            if len(pair) == 2:
                for sample in pair:
                    path = Path(sample['file_path'])
                    sample['file_path'] = str(path.replace(output / path.name))
                return pair
    return []


def validate_pairs(rows):
    sources = set()
    for pair in batched(rows, 2):
        if len(pair) != 2 or [int(row['crossed']) for row in pair] != [0, 1]:
            raise ValueError('Expected a control and a crossed drawing')
        control, crossed = pair
        fields = ('source', 'split', 'SMILES', 'a', 'b', 'factor')
        if any(control[key] != crossed[key] for key in fields) or control['source'] in sources:
            raise ValueError('Inconsistent crossing pair')
        sources.add(control['source'])
        lengths = []
        for index, row in enumerate(pair):
            xy = np.asarray(json.loads(row['node_coords']))
            edges = np.asarray(json.loads(row['edges']))[:, :2]
            left, right = crossing_bonds(edges, xy)
            focus = {int(row['a']), int(row['b'])}
            if len(left) != index or (index and all(set(edges[i]) != focus for i in (left[0], right[0]))):
                raise ValueError('Unexpected bond crossing')
            size = np.linalg.norm(xy[edges[:, 0]] - xy[edges[:, 1]], axis=1)
            order = np.lexsort(np.sort(edges, axis=1).T)
            lengths.append(size[order] / np.median(size))
        if not np.allclose(*lengths, atol=1e-6):
            raise ValueError('Bond lengths changed between drawings')
    if not sources:
        raise ValueError('No crossing pairs')


def export(args):
    args.output.mkdir(parents=True, exist_ok=False)
    render = partial(draw_pair, output=args.output)
    seen = set()
    with args.source.open() as file, (args.output / 'pairs.csv').open('x') as stream:
        rows = list(csv.DictReader(file))
        if not rows or len({r['sha256'] for r in rows}) != len(rows):
            raise ValueError('Expected distinct source drawings')
        fields = ['split', 'source', 'factor', 'a', 'b', 'crossed', 'SMILES', 'file_path',
                  'node_coords', 'edges', 'sha256']
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        with ProcessPoolExecutor(args.workers) as pool:
            for i, pair in enumerate(pool.map(render, rows), 1):
                if pair:
                    validate_pairs(pair)
                for sample in pair:
                    if sample['sha256'] in seen:
                        raise ValueError('Duplicate drawing')
                    seen.add(sample['sha256'])
                writer.writerows(pair)
                if i % 100 == 0:
                    stream.flush()
                    print(i, len(seen) // 2, flush=True)
    print(len(rows), len(seen) // 2)
    if not seen:
        raise ValueError('No crossing pairs accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    export(parser.parse_args())
