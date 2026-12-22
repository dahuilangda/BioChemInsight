import argparse
import csv
import json
from collections import Counter
from itertools import batched

import cv2
import torch
from rdkit import Chem, rdBase

from utils.MolNexTR.model import MolnextrModel


def canonical(smiles):
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Chem.MolToSmiles(mol) if mol else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data')
    parser.add_argument('output')
    args = parser.parse_args()
    model = MolnextrModel(args.model, torch.device('cuda'), max_inference_batch_size=16)
    counts = Counter()
    with open(args.data) as source, open(args.output, 'x') as output:
        for batch in batched(csv.DictReader(source), 16):
            images = [cv2.imread(row['file_path']) for row in batch]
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
