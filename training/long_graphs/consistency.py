import argparse
import csv
import json
from itertools import batched

import torch

from training.long_graphs.finetune import images
from training.long_graphs.graph_metrics import revisits, score
from utils.MolNexTR.model import MolnextrModel


def repeated_span(sequence, bins):
    tokens = [(round(x * (bins - 1)), round(y * (bins - 1)), symbol)
              for (x, y), symbol in zip(sequence['coords'], sequence['symbols'], strict=True)]
    best = None
    length = 0
    for offset in range(1, len(tokens)):
        run = 0
        for i in range(offset, len(tokens)):
            run = min(run + 1, offset) if tokens[i] == tokens[i - offset] else 0
            if run > length:
                length = run
                best = dict(first=i - offset - run + 1, second=i - run + 1, length=length)
    return best


def compare(original, rotated, turns, bins):
    target = original['chartok_coords'].copy()
    for _ in range(turns):
        target['coords'] = [[y, 1 - x] for x, y in target['coords']]
    bonds = [
        (i, j, value)
        for i, line in enumerate(original['edges'])
        for j, value in enumerate(line)
        if i < j and value
    ]
    return score(target, bonds, rotated, bins)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model')
    parser.add_argument('data')
    parser.add_argument('--kind', required=True)
    args = parser.parse_args()
    model = MolnextrModel(args.model, torch.device('cuda'))
    bins = model._args.coord_bins
    with open(args.data) as source:
        paths = [row['file_path'] for row in csv.DictReader(source) if row['kind'] == args.kind]
    if not paths:
        raise ValueError(args.kind)
    for batch in batched(paths, 16):
        inputs = images(model, batch)
        originals = model.decoder.decode(*model.encoder(inputs))
        for turns in (1, 2):
            rotated = inputs.rot90(turns, (-2, -1)).contiguous()
            predictions = model.decoder.decode(*model.encoder(rotated))
            for path, original, prediction in zip(batch, originals, predictions, strict=True):
                result = compare(original, prediction, turns, bins)
                print(json.dumps(dict(file_path=path, rotation=90 * turns,
                                      repeated_span=repeated_span(original['chartok_coords'], bins),
                                      original_revisits=revisits(original['chartok_coords']['coords'], bins),
                                      original_issue=original.get('decode_quality_issue'), **result)))


if __name__ == '__main__':
    main()
