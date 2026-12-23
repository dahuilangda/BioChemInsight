import argparse
import csv
import json
from collections import Counter, defaultdict
from itertools import batched

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.graph_metrics import elements
from training.long_graphs.train import prepare
from utils.MolNexTR.atom_history import AtomHistory
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


def transition(previous, index):
    if not previous:
        return 'root'
    gap = index - max(previous)
    if gap == 1:
        return 'next'
    if gap <= 4:
        return 'return_2_4'
    if gap <= 10:
        return 'return_5_10'
    return 'return_11_plus'


def audit(tokenizer, refs, predictions):
    labels, indices, edges = refs
    target = labels[1:].tolist()
    seq = tokenizer.sequence_to_smiles(target)
    if seq['indices'] != indices.tolist() or len(predictions) < len(target):
        raise ValueError('Atom indices do not match labels')
    types = elements(seq['symbols'])
    result = defaultdict(Counter)
    x0 = tokenizer.offset
    y0 = x0 + tokenizer.maxx
    end = y0 + tokenizer.maxy
    stereo = tokenizer.stoi['@']
    start = 0
    for i, (pos, symbol) in enumerate(zip(seq['indices'], seq['symbols'], strict=True)):
        previous = edges[i, :i].nonzero().flatten().tolist()
        atom_end = pos - 2
        split = atom_end - len(symbol)
        syntax = predictions[start:split] != target[start:split]
        tokens = zip(target[split:atom_end], predictions[split:atom_end], strict=True)
        changes = [(a, b) for a, b in tokens if a != b]
        x, y = target[atom_end:pos]
        u, v = predictions[atom_end:pos]
        if not x0 <= x < y0 <= y < end:
            raise ValueError('Expected separate x and y tokens')
        valid = x0 <= u < y0 <= v < end
        distant = valid and (x - u) ** 2 + (y - v) ** 2 > 2
        metrics = Counter(
            atoms=1, wrong_axis=(x != u) + (y != v), distant=int(distant), invalid=int(not valid),
            symbol=int(bool(changes)), syntax=int(syntax),
            stereo=int(any(stereo in pair for pair in changes)),
            other=int(any(stereo not in pair for pair in changes)),
            disrupted=int(not valid or distant or syntax or bool(changes)),
        )
        if previous:
            siblings = edges[previous[-1], i + 1:].nonzero().flatten().add(i + 1).tolist()
            if distant and siblings:
                nearby = []
                for j in siblings:
                    p = seq['indices'][j]
                    a, b = target[p - 2:p]
                    if (a - u) ** 2 + (b - v) ** 2 <= 2:
                        nearby.append(j)
                metrics['sibling'] += bool(nearby)
                metrics['same_element_sibling'] += any(types[i] >= 0 and types[j] == types[i] for j in nearby)
                metrics['same_symbol_sibling'] += any(seq['symbols'][j] == symbol for j in nearby)
            result['fork' if siblings else 'single'].update(metrics)
        result[transition(previous, i)].update(metrics)
        result['all'].update(metrics)
        if len(previous) > 1:
            result['closure'].update(metrics)
        if i:
            px, py = target[start - 2:start]
            result['outside' if max(abs(px - x), abs(py - y)) > AtomHistory.radius else 'inside'].update(metrics)
        start = pos
    return result


def predict_y(head, memory, local, labels, predictions):
    targets = labels[:, 1:]
    predicted = predictions.clone()
    start = head.tokenizer.offset
    x = (targets >= start) & (targets < start + head.tokenizer.maxx)
    valid = (predictions >= start) & (predictions < start + head.tokenizer.maxx)
    changes = (x & valid & targets.ne(predictions)).nonzero()
    for block in changes.split(8):
        if not len(block):
            continue
        batch, col = block.unbind(1)
        index = torch.arange(len(block), device=batch.device)
        prefix = labels[batch]
        prefix[index, col + 1] = predictions[batch, col]
        logits, _, _ = head(memory[batch], prefix, None, local_features=local[batch])
        predicted[batch, col + 1] = logits[index, col + 1].argmax(-1)
    return predicted


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data')
    parser.add_argument('--predict-y-from-x', action='store_true')
    args = parser.parse_args()
    model = MolnextrModel(args.model, torch.device('cuda'))
    head = model.decoder.decoder['chartok_coords']
    totals = defaultdict(Counter)
    with open(args.data) as stream:
        for rows in batched(csv.DictReader(stream), 6):
            images, refs = zip(*(prepare(model, row) for row in rows))
            memory, layers = model.encoder(torch.stack(images).cuda())
            labels = pad_sequence([r[0] for r in refs], batch_first=True, padding_value=PAD_ID).cuda()
            logits, _, _ = head(memory, labels, None, local_features=layers[1])
            ids = logits.argmax(-1)
            if args.predict_y_from_x:
                ids = predict_y(head, memory, layers[1], labels, ids)
            for ref, predictions in zip(refs, ids.tolist(), strict=True):
                for key, counts in audit(head.tokenizer, ref, predictions).items():
                    totals[key].update(counts)
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
