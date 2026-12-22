import argparse
import csv
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, rdBase
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from utils.MolNexTR.model import MolnextrModel
from training.long_graphs.train import prepare


def elements(symbols):
    with rdBase.BlockLogs():
        atoms = [Chem.AtomFromSmiles(symbol) for symbol in symbols]
    return np.asarray([atom.GetAtomicNum() if atom else -1 for atom in atoms])


def score(target, bonds, prediction, bins):
    found = prediction['chartok_coords']
    expected = np.asarray(target['coords'])
    actual = np.asarray(found['coords']).reshape(-1, 2)
    distance = cdist(expected, actual) * (bins - 1)
    same = elements(target['symbols'])[:, None] == elements(found['symbols'])[None, :]
    valid = same & (distance <= 1.5)
    rows, columns = linear_sum_assignment(np.where(valid, distance, 1e5))
    match = {i: j for i, j in zip(rows, columns, strict=True) if valid[i, j]}
    edges = np.asarray(prediction['edges'])
    correct = sum(
        int(edges[match[i], match[j]] == value)
        for i, j, value in bonds if i in match and j in match
    )
    return Counter(
        atoms=len(expected), detected=len(actual), aligned=len(match),
        bonds=len(bonds), predicted_bonds=int(np.count_nonzero(np.triu(edges, 1))) if edges.size else 0,
        correct_bonds=correct,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    model = MolnextrModel(args.model, torch.device('cuda'))
    tokenizer = model.tokenizer['chartok_coords']
    counts = Counter()
    with args.data.open() as stream:
        for batch in batched(csv.DictReader(stream), 16):
            images, refs = zip(*(prepare(model, row) for row in batch))
            features, hiddens = model.encoder(torch.stack(images).cuda())
            results = model.decoder.decode(features, hiddens)
            for row, ref, pred in zip(batch, refs, results, strict=True):
                target = tokenizer.sequence_to_smiles(ref[0][1:].tolist())
                bonds = json.loads(row['edges'])
                if len(target['coords']) != len(ref[1]):
                    raise ValueError(row['file_path'])
                counts.update(score(target, bonds, pred, model._args.coord_bins))
    counts['atom_f1'] = 2 * counts['aligned'] / (counts['atoms'] + counts['detected'])
    counts['bond_f1'] = 2 * counts['correct_bonds'] / (counts['bonds'] + counts['predicted_bonds'])
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
