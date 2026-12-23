import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import torch
from rdkit import rdBase

from training.long_graphs.evaluate import canonical
from training.long_graphs.notation import graph_reference, sequence_text
from training.long_graphs.train import configure_length, prepare
from utils.MolNexTR.chemical import _convert_graph_to_smiles
from utils.MolNexTR.model import MolnextrModel


def check(model, row):
    _, (labels, indices, edges) = prepare(model, row)
    target = model.tokenizer['chartok_coords'].sequence_to_smiles(labels[1:].tolist())
    reference = canonical(graph_reference(row))
    if not reference or target['smiles'] != sequence_text(row) or len(target['symbols']) != len(indices):
        raise ValueError(row['file_path'])
    image = cv2.imread(row['file_path'])
    result = {}
    for name, coords in [('original', json.loads(row['node_coords'])), ('grid', target['coords'])]:
        smiles, _, success, issue = _convert_graph_to_smiles(coords, target['symbols'], edges.tolist(), image=image)
        result[name] = success and canonical(smiles) == reference
        if not result[name]:
            result[name + '_error'] = issue or smiles
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--max-tokens', type=int)
    args = parser.parse_args()
    model = MolnextrModel(args.model, torch.device('cpu'))
    configure_length(model, args.max_tokens)
    counts = Counter()
    with args.data.open() as stream, args.output.open('x') as output, rdBase.BlockLogs():
        for row in csv.DictReader(stream):
            result = check(model, row)
            counts.update(total=1, original=result['original'], grid=result['grid'])
            print(json.dumps(dict(file_path=row['file_path'], **result)), file=output)
    print(json.dumps(counts))
    if not counts['total'] or min(counts['original'], counts['grid']) != counts['total']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
