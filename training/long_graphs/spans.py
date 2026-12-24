import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from rdkit import Chem

from cyclopeptide2d import depict_source_pose
from training.long_graphs.render import render_layout
from training.long_graphs.train import digest


def bridges(molecule):
    options = []
    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        cut = Chem.RWMol(molecule)
        cut.RemoveBond(i, j)
        groups = Chem.GetMolFrags(cut)
        if len(groups) != 2:
            raise ValueError('Expected a connected graph')
        group = min(groups, key=len)
        if len(group) < 3:
            continue
        if i in group:
            i, j = j, i
        elements = {molecule.GetAtomWithIdx(k).GetAtomicNum() for k in (i, j)}
        options.append((elements != {6, 7}, -len(group), i, j, group))
    for _, _, i, j, group in sorted(options):
        yield i, j, group


def layout_at(molecule, points, bridge, factor):
    first, second, group = bridge
    xy = points.copy()
    xy[list(group)] += (points[second] - points[first]) * (factor - 1.)
    return source_layout(molecule, xy)


def source_layout(molecule, xy, *, overpass=None):
    con = Chem.Conformer(len(xy))
    con.Set3D(False)
    for i, (x, y) in enumerate(xy):
        con.SetAtomPosition(i, (float(x), -float(y), 0.))
    drawn = Chem.Mol(molecule)
    drawn.AddConformer(con)
    return depict_source_pose(drawn, overpass=overpass)


def draw_set(row, output, factors):
    if row['split'] not in {'train', 'dev', 'test'} or digest(Path(row['file_path'])) != row['sha256']:
        raise ValueError(row['file_path'])
    molecule = Chem.MolFromSmiles(row['SMILES'])
    points = np.array(json.loads(row['node_coords']), dtype=float) * 1024
    if molecule is None or points.shape != (molecule.GetNumAtoms(), 2) or not np.isfinite(points).all():
        raise ValueError('Invalid source geometry')
    with TemporaryDirectory(dir=output) as directory:
        for bridge in bridges(molecule):
            series = []
            for factor in reversed(factors):
                layout = layout_at(molecule, points, bridge, factor)
                data = render_layout(layout, Path(directory))
                if isinstance(data, str):
                    break
                if data['SMILES'] != row['SMILES']:
                    raise ValueError('Changed molecular identity')
                indices = json.loads(layout.molecule.GetProp('_smilesAtomOutputOrder'))
                a, b = (indices.index(i) for i in bridge[:2])
                series.append(dict(data, split=row['split'], source=row['sha256'], a=a, b=b, factor=factor,
                                   composition_group=row.get('composition_group', '')))
            else:
                if len({item['sha256'] for item in series}) != len(series):
                    raise ValueError('Indistinguishable bond lengths')
                for item in series:
                    path = Path(item['file_path'])
                    item['file_path'] = str(path.replace(output / path.name))
                return series[::-1]
    return []


def export(args):
    factors = sorted({1., *args.factors})
    if len(factors) < 2 or min(factors) <= 0 or not np.isfinite(factors).all():
        raise ValueError('Expected distinct positive bond length factors')
    output = args.output.resolve()
    output.mkdir(parents=True)
    counts = Counter()
    seen = set()
    fields = ['split', 'composition_group', 'source', 'factor', 'a', 'b', 'SMILES',
              'file_path', 'node_coords', 'edges', 'sha256']
    render = partial(draw_set, output=output, factors=factors)
    with args.source.open() as source, (output / 'series.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        with ProcessPoolExecutor(args.workers) as pool:
            for group in pool.map(render, csv.DictReader(source)):
                counts['input'] += 1
                if not group:
                    continue
                for row in group:
                    if row['sha256'] in seen:
                        raise ValueError('Duplicate image')
                    seen.add(row['sha256'])
                writer.writerows(group)
                counts['groups'] += 1
                if counts['groups'] % 128 == 0:
                    stream.flush()
                    print(dict(counts), flush=True)
    print(dict(counts))
    if not counts['groups']:
        raise ValueError('No accepted bond length series')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--factors', type=float, nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=4)
    export(parser.parse_args())
