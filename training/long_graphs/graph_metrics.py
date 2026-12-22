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
    labels = elements(target['symbols'])[:, None]
    same = (labels >= 0) & (labels == elements(found['symbols'])[None, :])
    valid = same & (distance <= 1.5)
    rows, columns = linear_sum_assignment(np.where(valid, distance, 1e5))
    match = {i: j for i, j in zip(rows, columns, strict=True) if valid[i, j]}
    edges = np.asarray(prediction['edges'])
    if not len(actual) and not edges.size:
        edges = edges.reshape(0, 0)
    if edges.shape != (len(actual), len(actual)):
        raise ValueError('Atom and bond dimensions disagree')
    counts = Counter(
        images=1, decode_failures=int(bool(prediction.get('decode_quality_issue'))),
        atoms=len(expected), detected=len(actual), aligned=len(match),
        bonds=len(bonds), predicted_bonds=int(np.count_nonzero(np.triu(edges, 1))),
    )
    for i, j, value in bonds:
        if i not in match or j not in match:
            counts['unaligned_endpoint'] += 1
            continue
        predicted = edges[match[i], match[j]]
        if not predicted:
            counts['missing_bond'] += 1
            continue
        counts['connected_pairs'] += 1
        if predicted == value:
            counts['correct_bonds'] += 1
        elif predicted in (5, 6) and value in (5, 6):
            counts['reversed_wedge'] += 1
        elif value in (5, 6) and predicted == 1:
            counts['missing_wedge'] += 1
        elif predicted in (5, 6) and value == 1:
            counts['extra_wedge'] += 1
        else:
            counts['wrong_order'] += 1
    counts['extra_bonds'] = counts['predicted_bonds'] - counts['connected_pairs']
    return counts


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
