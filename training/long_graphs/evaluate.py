import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import cv2
import numpy as np
import torch
from rdkit import Chem, rdBase

from utils.MolNexTR.model import MolnextrModel


def canonical(smiles):
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol else None


def read_image(row):
    data = Path(row['file_path']).read_bytes()
    if row.get('sha256') and hashlib.sha256(data).hexdigest() != row['sha256']:
        raise ValueError(f"Image changed: {row['file_path']}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {row['file_path']}")
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data')
    parser.add_argument('output')
    parser.add_argument('--no-repair', action='store_true')
    args = parser.parse_args()
    model = MolnextrModel(args.model, torch.device('cuda'), max_inference_batch_size=16, repair_graph=not args.no_repair)
    counts = Counter()
    with open(args.data) as source, open(args.output, 'x') as output:
        for batch in batched(csv.DictReader(source), 16):
            images = [read_image(row) for row in batch]
            results = model.predict_images(images, return_graph=True)
            for row, result in zip(batch, results, strict=True):
                pred = canonical(result['predicted_smiles'])
                target = canonical(row['SMILES'])
                graph = result.get('decoded_graph', {})
                exact = pred == target if target else None
                kind = row['kind']
                counts[kind] += 1
                if target:
                    counts[kind + '_scored'] += 1
                    counts[kind + '_exact'] += exact
                counts[kind + '_connected'] += bool(pred and '.' not in pred)
                print(json.dumps(dict(**row, prediction=pred, exact=exact, target=target,
                                      atoms=graph.get('decode_atom_count'), issues=result.get('quality_issues'))),
                      file=output)
            output.flush()
            print(dict(counts), flush=True)


if __name__ == '__main__':
    main()
