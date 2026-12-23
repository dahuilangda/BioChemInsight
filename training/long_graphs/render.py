import argparse
import csv
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np
from rdkit import Chem

from cyclopeptide2d import depict, depict_source_pose, render_annotated_png, render_drawing
from training.peptide_data.svg_quality import drawing_report


DEFAULT_MAX_TOKENS = 960


def draw(source, output):
    if isinstance(source, Path):
        molecule = Chem.MolFromMolFile(str(source))
    else:
        layout = depict(source, seed=42, time_budget=15)
        if not layout.accepted:
            return 'generation'
        molecule = Chem.MolFromMolBlock(Chem.MolToMolBlock(layout.molecule))
    if molecule is None:
        return 'invalid'
    if isinstance(source, str) and Chem.MolToSmiles(molecule) != source:
        return 'roundtrip'
    if len(Chem.MolToSmiles(molecule)) + 2 * molecule.GetNumAtoms() + 2 > DEFAULT_MAX_TOKENS:
        return 'length'
    return render_layout(depict_source_pose(molecule), output)


def render_layout(layout, output):
    if not layout.accepted:
        return 'layout'
    molecule = layout.molecule
    smiles = Chem.MolToSmiles(molecule)
    order = json.loads(molecule.GetProp('_smilesAtomOutputOrder'))
    remap = {atom: i for i, atom in enumerate(order)}
    image, points, drawing = render_annotated_png(layout, width=1024, height=1024)
    if len(points) != len(order) or not np.all((points >= 0) & (points < 1024)):
        return 'coordinates'
    edges = []
    lengths = []
    for bond in drawing.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        lengths.append(np.linalg.norm(points[i] - points[j]))
        if bond.GetBondDir() == Chem.BondDir.BEGINWEDGE:
            kind = 5
        elif bond.GetBondDir() == Chem.BondDir.BEGINDASH:
            kind = 6
        elif bond.GetIsAromatic():
            kind = 4
        else:
            kind = int(bond.GetBondType())
        edges.append([remap[i], remap[j], kind])
    if np.median(lengths) < 20:
        return 'resolution'
    chiral = {a.GetIdx() for a in drawing.GetAtoms() if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED}
    if {order[i] for i, _, b in edges if b in (5, 6)} != chiral:
        return 'stereo'
    raster = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_GRAYSCALE)
    x, y, w, h = cv2.boundingRect(255 - raster)
    if min(x, y, 1024 - x - w, 1024 - y - h) < 2:
        return 'cropped'
    svg, positions = render_drawing(layout, width=1024, height=1024)
    if not np.allclose(positions, points, rtol=0, atol=0.01):
        return 'drawing_alignment'
    report = drawing_report(svg, layout.molecule, positions, scale=min(1., 1152 / (max(w, h) + 100)))
    if not report['accepted']:
        return report['reasons'][0]
    digest = hashlib.sha256(image).hexdigest()
    target = output / f'{digest}.png'
    target.write_bytes(image)
    return {
        'file_path': str(target),
        'SMILES': smiles,
        'node_coords': json.dumps((points[order] / 1024).tolist()),
        'edges': json.dumps(edges),
        'sha256': digest,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('layouts', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir()
    counts = Counter()
    seen = set()
    if args.layouts.is_dir():
        paths = sorted(args.layouts.glob('*.mol'))
    else:
        with args.layouts.open() as stream:
            paths = sorted({Chem.MolToSmiles(Chem.MolFromSmiles(r['SMILES'])) for r in csv.DictReader(stream)})
    with ProcessPoolExecutor(args.workers) as pool, (args.output / 'data.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=['file_path', 'SMILES', 'node_coords', 'edges', 'sha256'])
        writer.writeheader()
        for row in pool.map(partial(draw, output=args.output.resolve()), paths):
            if isinstance(row, str):
                counts[row] += 1
                continue
            if row['sha256'] in seen:
                counts['duplicate'] += 1
                continue
            seen.add(row['sha256'])
            writer.writerow(row)
            counts['accepted'] += 1
    print(dict(counts))
    if not counts['accepted']:
        raise ValueError('No usable drawings')


if __name__ == '__main__':
    main()
