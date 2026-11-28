import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from .artifacts import digest
from .wedge_pixels import wedge_class


WEDGE_CLASSES = {'BEGINWEDGE': 5, 'BEGINDASH': 6}


def audit(source: Path) -> dict:
    totals = Counter(dict.fromkeys(('agreement', 'unresolved', 'discordant'), 0))
    records = []
    with source.open(newline='') as stream:
        for row in csv.DictReader(stream):
            totals['images'] += 1
            metadata = json.loads(row['render_quality'])
            wedges = [bond for bond in metadata['bonds'] if bond['bond_dir'] in WEDGE_CLASSES]
            if not wedges:
                continue
            path = source.parent / row['file_path']
            with Image.open(path) as image:
                if image.size != (int(row['image_width']), int(row['image_height'])):
                    raise ValueError(f'Image dimensions differ: {path}')
                size = image.size
                ink = 1 - np.asarray(image.convert('L'), dtype=np.float32) / 255
            coordinates = {
                atom['atom_index']: np.array([atom['x'], atom['y']]) * size
                for atom in metadata['atom_coordinates']
            }
            edges = []
            for bond in wedges:
                start, end = (bond[key] for key in ('begin_atom_index', 'end_atom_index'))
                actual = wedge_class(ink, coordinates[start], coordinates[end])
                expected = WEDGE_CLASSES[bond['bond_dir']]
                outcome = 'agreement' if actual == expected else 'unresolved' if actual == 0 else 'discordant'
                totals[outcome] += 1
                edges.append({'start': start, 'end': end, 'expected': expected, 'observed': actual, 'outcome': outcome})
            totals['wedge_images'] += 1
            totals['all_declared_wedges_agree'] += all(edge['outcome'] == 'agreement' for edge in edges)
            records.append({'source_id': row['source_id'], 'image_sha256': digest(path), 'edges': edges})
    return {'source_sha256': digest(source), 'totals': dict(totals), 'records': records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.csv)
    with args.out.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps(result['totals']))


if __name__ == '__main__':
    main()
