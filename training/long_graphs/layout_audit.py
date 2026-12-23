import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from rdkit import Chem

from cyclopeptide2d.geometry import crossing_bonds


def geometry(row):
    coords = np.asarray(json.loads(row['node_coords']))
    bonds = np.asarray(json.loads(row['edges']), dtype=int)[:, :2]
    mol = Chem.MolFromSmiles(row['SMILES'])
    if not mol or coords.shape != (mol.GetNumAtoms(), 2) or len(bonds) != mol.GetNumBonds():
        raise ValueError(row['file_path'])
    lengths = np.linalg.norm(coords[bonds[:, 0]] - coords[bonds[:, 1]], axis=1)
    if not np.isfinite(lengths).all() or lengths.min() <= 0:
        raise ValueError(row['file_path'])
    rings = [len(ring) for ring in mol.GetRingInfo().AtomRings() if len(ring) >= 12]
    return dict(atoms=len(coords), crossings=len(crossing_bonds(bonds, coords)[0]),
                longest_ratio=lengths.max() / np.median(lengths), large_rings=len(rings))


def longest_line(image):
    x, y, width, height = cv2.boundingRect((image < 170).astype(np.uint8))
    if not width or not height:
        raise ValueError('No visible ink')
    crop = image[y:y + height, x:x + width]
    square = cv2.resize(crop, (1024, 1024), interpolation=cv2.INTER_AREA)
    lines = cv2.HoughLinesP((square < 170).astype(np.uint8), 1, np.pi / 720, 16,
                            minLineLength=15, maxLineGap=3)
    if lines is None:
        return 0
    endpoints = lines.reshape(-1, 4)
    return int(np.linalg.norm(endpoints[:, :2] - endpoints[:, 2:], axis=1).max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--lines', action='store_true')
    parser.add_argument('--min-atoms', type=int, default=0)
    args = parser.parse_args()
    with args.data.open() as stream, args.output.open('x') as output:
        for row in csv.DictReader(stream):
            result = dict(file_path=row['file_path'])
            if row.get('node_coords'):
                result.update(geometry(row))
                if result['atoms'] < args.min_atoms:
                    continue
            elif args.min_atoms or not args.lines:
                raise ValueError('Geometry requires annotated images')
            if args.lines:
                image = cv2.imread(row['file_path'], cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(row['file_path'])
                result['longest_line'] = longest_line(image)
            print(json.dumps(result), file=output)


if __name__ == '__main__':
    main()
