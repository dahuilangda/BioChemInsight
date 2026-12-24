import argparse
import csv
import json
import operator
from collections import Counter, defaultdict
from itertools import batched, combinations
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from rdkit import Chem, rdBase
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial.distance import cdist
from torch.nn.utils.rnn import pad_sequence

from utils.MolNexTR.components import REVERSE_EDGE_CLASSES, get_edge_prediction
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID
from training.long_graphs.revisits import repeated_points
from training.long_graphs.train import adjacent_coordinates, prepare


def elements(symbols):
    with rdBase.BlockLogs():
        atoms = [Chem.AtomFromSmiles(symbol) for symbol in symbols]
    return np.asarray([atom.GetAtomicNum() if atom else -1 for atom in atoms])


def revisits(coords, bins):
    points = np.rint(np.asarray(coords) * (bins - 1)).astype(int)
    seen = set()
    counts = Counter()
    for i, point in enumerate(points):
        quarter = i * 4 // len(points) + 1
        counts[f'atoms_q{quarter}'] += 1
        key = tuple(point)
        if key in seen:
            counts[f'revisits_q{quarter}'] += 1
        seen.add(key)
    counts['revisits'] = len(points) - len(seen)
    return counts


def branch_order(bonds, match, edges):
    parents = {}
    for i, j, _ in bonds:
        low, high = sorted((i, j))
        parents[high] = max(parents.get(high, -1), low)
    children = defaultdict(list)
    for atom, parent in parents.items():
        children[parent].append(atom)
    counts = Counter()
    for parent, neighbors in children.items():
        for a, b in combinations(sorted(neighbors), 2):
            counts['branch_pairs'] += 1
            if any(k not in match for k in (parent, a, b)):
                continue
            p, i, j = (match[k] for k in (parent, a, b))
            if p >= min(i, j):
                continue
            counts['aligned_branches'] += 1
            if j < i:
                counts['swapped_branches'] += 1
                counts['swapped_connected'] += int(bool(edges[p, i] and edges[p, j]))
    counts['images_with_swaps'] = int(counts['swapped_branches'] > 0)
    counts['images_with_connected_swaps'] = int(counts['swapped_connected'] > 0)
    return counts


def align_atoms(target, found, bins):
    expected = np.asarray(target['coords'])
    actual = np.asarray(found['coords']).reshape(-1, 2)
    distance = cdist(expected, actual) * (bins - 1)
    labels = elements(target['symbols'])[:, None]
    detected = elements(found['symbols'])
    same = (labels >= 0) & (labels == detected[None, :])
    valid = same & (distance <= 1.5)
    rows, columns = linear_sum_assignment(np.where(valid, distance, 1e5))
    match = {i: j for i, j in zip(rows, columns, strict=True) if valid[i, j]}
    return match, valid, labels[:, 0], detected


def aligned_prefix(valid):
    candidates = csr_matrix(valid.T)
    low, high = 0, min(candidates.shape) + 1
    while high - low > 1:
        end = (low + high) // 2
        assignment = maximum_bipartite_matching(candidates[:end], perm_type='column')
        if np.all(assignment >= 0):
            low = end
        else:
            high = end
    return low


def positioned_graph(symbols, bonds):
    graph = nx.DiGraph()
    for i, symbol in enumerate(symbols):
        atom = Chem.AtomFromSmiles(symbol)
        graph.add_node(i, index=i, charge=atom.GetFormalCharge(), isotope=atom.GetIsotope())
    for i, j, kind in bonds:
        graph.add_edge(i, j, kind=kind)
        graph.add_edge(j, i, kind=REVERSE_EDGE_CLASSES[kind])
    return graph


def joint_graph_match(target, bonds, found, edges, valid):
    def compatible(a, b):
        return (valid[a['index'], b['index']] and a['charge'] == b['charge']
                and a['isotope'] == b['isotope'])

    rows, cols = np.triu(edges, 1).nonzero()
    reference = positioned_graph(target['symbols'], bonds)
    predicted = positioned_graph(found['symbols'], zip(rows, cols, edges[rows, cols], strict=True))
    return nx.is_isomorphic(reference, predicted, node_match=compatible, edge_match=operator.eq)


def competing_bonds(bonds, match, valid, edges):
    counts = Counter()
    if len(match) == len(edges):
        return counts
    aligned = {j: i for i, j in match.items()}
    owners = dict(aligned)
    candidates = valid.sum(axis=0)
    for j in np.flatnonzero(candidates == 1):
        owners[j] = valid[:, j].argmax()
    reference = {tuple(sorted((a, b))) for a, b, _ in bonds}
    split = set()
    for i, j in zip(*np.triu(edges, 1).nonzero(), strict=True):
        if i in aligned and j in aligned:
            continue
        if not candidates[i] or not candidates[j]:
            counts['extra_unlocated_bonds'] += 1
        elif i not in owners or j not in owners:
            counts['extra_ambiguous_bonds'] += 1
        else:
            a, b = sorted((owners[i], owners[j]))
            if (a, b) not in reference:
                counts['extra_unrelated_bonds'] += 1
            elif edges[match[a], match[b]]:
                counts['extra_duplicate_bonds'] += 1
            else:
                counts['extra_split_bonds'] += 1
                split.add((a, b))
    counts['missing_bond_on_copy'] = len(split)
    return counts


def score(target, bonds, prediction, bins):
    found = prediction['chartok_coords']
    match, valid, labels, detected = align_atoms(target, found, bins)
    expected, actual = target['coords'], found['coords']
    edges = np.asarray(prediction['edges'])
    if not len(actual) and not edges.size:
        edges = edges.reshape(0, 0)
    if edges.shape != (len(actual), len(actual)):
        raise ValueError('Atom and bond dimensions disagree')
    indices = list(match.values())
    competing = valid.any(axis=0)
    competing[indices] = False
    contested = valid[:, competing].any(axis=1)
    counts = Counter(
        images=1, decode_failures=int(bool(prediction.get('decode_quality_issue'))),
        atoms=len(expected), detected=len(actual), aligned=len(match),
        undercount=int(len(actual) < len(expected)), overcount=int(len(actual) > len(expected)),
        same_count=int(len(actual) == len(expected)),
        same_composition=int(np.all(labels >= 0) and Counter(labels) == Counter(detected)),
        fully_aligned=int(len(expected) == len(match) == len(actual)),
        competing_detections=int(competing.sum()),
        bonds=len(bonds), predicted_bonds=int(np.count_nonzero(np.triu(edges, 1))),
    )
    prefix = len(actual) if len(match) == len(actual) else aligned_prefix(valid)
    counts['aligned_prefix'] = prefix
    if prefix < len(actual):
        key = 'first_competing_atom' if valid[:, prefix].any() else 'first_unlocated_atom'
        counts[key] = 1
    counts['joint_graph_exact'] = int(
        counts['fully_aligned'] and not counts['decode_failures'] and counts['bonds'] == counts['predicted_bonds']
        and joint_graph_match(target, bonds, found, edges, valid)
    )
    counts.update(competing_bonds(bonds, match, valid, edges))
    counts.update(branch_order(bonds, match, edges))
    counts.update(revisits(actual, bins))
    counts['reference_revisits'] = revisits(expected, bins)['revisits']
    for i, j, value in bonds:
        if i not in match or j not in match:
            counts['unaligned_endpoint'] += 1
            continue
        predicted = edges[match[i], match[j]]
        if not predicted:
            counts['missing_bond'] += 1
            if contested[i] or contested[j]:
                counts['missing_bond_with_competing_endpoint'] += 1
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
    aligned_edges = np.count_nonzero(np.triu(edges[np.ix_(indices, indices)], 1))
    counts['extra_aligned_bonds'] = int(aligned_edges) - counts['connected_pairs']
    return counts


def token_errors(logits, targets, tokenizer):
    predicted = logits.argmax(-1)
    valid = targets.ne(PAD_ID)
    errors = predicted.ne(targets) & valid
    offset = tokenizer.offset
    limit = offset + tokenizer.maxx + tokenizer.maxy
    coords = (targets >= offset) & (targets < limit)
    adjacent = adjacent_coordinates(targets, predicted, tokenizer)
    return Counter(tokens=int(valid.sum()), token_errors=int(errors.sum()),
                   coordinates=int(coords.sum()), coordinate_errors=int((coords & errors).sum()),
                   adjacent_errors=int(adjacent.sum()))


def forced_scores(model, features, refs, local_features=None):
    decoder = model.decoder.decoder
    graph = decoder['edges']
    if graph.local_image is not None:
        raise ValueError('Expected a hidden-state bond head')
    labels = pad_sequence([r[0] for r in refs], batch_first=True, padding_value=PAD_ID)
    logits, targets, hidden = decoder['chartok_coords'](
        features, labels.to(features.device), None, local_features=local_features)
    counts = token_errors(logits, targets, model.tokenizer['chartok_coords'])
    for i, (_, indices, truth) in enumerate(refs):
        prediction = graph(hidden[i:i + 1], indices[None].to(features.device))
        scores = prediction['edges'][0].movedim(0, -1)
        edges, _ = get_edge_prediction(scores.softmax(-1).cpu().numpy())
        predicted = np.triu(edges, 1)
        expected = np.triu(truth.numpy(), 1)
        counts.update(
            forced_exact=int(np.array_equal(predicted, expected)),
            forced_bonds=int(np.count_nonzero(predicted)),
            forced_correct=int(np.count_nonzero((predicted == expected) & (expected != 0))),
        )
    return counts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data', type=Path)
    parser.add_argument('--teacher-forcing', action='store_true')
    parser.add_argument('--syntax-atoms', type=int)
    args = parser.parse_args()
    model = MolnextrModel(args.model, torch.device('cuda'))
    tokenizer = model.tokenizer['chartok_coords']
    counts = Counter()
    failures = Counter()
    with args.data.open() as stream:
        for batch in batched(csv.DictReader(stream), 16):
            images, refs = zip(*(prepare(model, row, syntax_atoms=args.syntax_atoms) for row in batch))
            features, hiddens = model.encoder(torch.stack(images).cuda())
            if args.teacher_forcing:
                counts.update(forced_scores(model, features, refs, hiddens[1]))
            results = model.decoder.decode(features, hiddens)
            for row, ref, pred in zip(batch, refs, results, strict=True):
                target = tokenizer.sequence_to_smiles(ref[0][1:].tolist())
                bonds = json.loads(row['edges'])
                if len(target['coords']) != len(ref[1]):
                    raise ValueError(row['file_path'])
                metrics = score(target, bonds, pred, model._args.coord_bins)
                raw = repeated_points(pred['chartok_coords']['_token_sequence'], tokenizer)
                metrics['token_revisits'] = len(raw)
                metrics['images_with_token_revisits'] = int(bool(raw))
                counts.update(metrics)
                if metrics['decode_failures']:
                    failures.update(metrics)
    counts['atom_f1'] = 2 * counts['aligned'] / (counts['atoms'] + counts['detected'])
    counts['bond_f1'] = 2 * counts['correct_bonds'] / (counts['bonds'] + counts['predicted_bonds'])
    if args.teacher_forcing:
        counts['forced_bond_f1'] = 2 * counts['forced_correct'] / (counts['bonds'] + counts['forced_bonds'])
    print(json.dumps(dict(counts, failed_decode_metrics=failures)))


if __name__ == '__main__':
    main()
