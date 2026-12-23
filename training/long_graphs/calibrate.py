import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.bonds import pair_targets
from training.long_graphs.features import check_encoder, load
from training.long_graphs.finetune import reference_model
from training.long_graphs.train import digest
from utils.MolNexTR.components import REVERSE_EDGE_CLASSES
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


def token_changes(targets, original, candidate):
    valid = targets.ne(PAD_ID)
    correct = original.eq(targets)
    updated = candidate.eq(targets)
    return Counter(tokens=int(valid.sum()), lost=int((valid & correct & ~updated).sum()),
                   gained=int((valid & ~correct & updated).sum()))


def bond_classes(scores):
    forward = scores.float().softmax(1)
    reverse = forward[:, REVERSE_EDGE_CLASSES].transpose(2, 3)
    return (forward + reverse).argmax(1)


def bond_changes(targets, pairs, original, candidate):
    before = original.eq(targets)
    after = candidate.eq(targets)
    return Counter(pairs=int(pairs.sum()), lost_pairs=int((pairs & before & ~after).sum()),
                   gained_pairs=int((pairs & ~before & after).sum()))


def select_decay(metrics):
    for decay, counts in sorted(metrics.items()):
        if counts['tokens'] and not counts['lost'] and not counts['lost_pairs']:
            return decay
    raise ValueError('No setting preserved all correct reference tokens and bonds')


@torch.inference_mode()
def calibrate(checkpoint, reference, data, output):
    if output.exists():
        raise FileExistsError(output)
    samples, info = load(data, reference)
    device = torch.device('cuda')
    model = MolnextrModel(checkpoint, device)
    check_encoder(model.encoder.cpu(), reference)
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if head.density is None or not getattr(model._args, 'batch_invariant_embedding', False):
        raise ValueError('Expected a batch-independent graph density checkpoint')
    head.args.bounded_transition = head.transition is not None and head.transition.coordinates is not None
    baseline = reference_model(reference, device).decoder.decoder
    ref_head = baseline['chartok_coords']
    fields = ('stoi', 'maxx', 'maxy', 'sep_xy', 'continuous_coords')
    if any(getattr(ref_head.tokenizer, key) != getattr(head.tokenizer, key) for key in fields):
        raise ValueError('Incompatible reference vocabulary')
    metrics = {value: Counter() for value in (0, 1, 2, 4, 8, 16)}
    for batch in batched(sorted(samples, key=lambda x: len(x[2])), 10):
        features, local, labels, indices, bonds = zip(*batch, strict=True)
        features = torch.stack(features).to(device, torch.float)
        local = torch.stack(local).to(device, torch.float)
        tokens = pad_sequence(labels, batch_first=True, padding_value=PAD_ID).to(device)
        indices = pad_sequence(indices, batch_first=True).to(device)
        edges, pairs = pair_targets(bonds, indices.size(1), device)
        logits, _, hidden = ref_head(features, tokens, None, local_features=local)
        original = logits.argmax(-1)
        original_edges = bond_classes(baseline['edges'](hidden, indices)['edges'])
        for value, counts in metrics.items():
            head.density.decay = value
            logits, targets, hidden = head(features, tokens, None, local_features=local)
            predicted = bond_classes(decoder['edges'](hidden, indices)['edges'])
            counts.update(token_changes(targets, original, logits.argmax(-1)))
            counts.update(bond_changes(edges, pairs, original_edges, predicted))
    decay = select_decay(metrics)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state['args']['sparse_decay'] = decay
    if head.args.bounded_transition:
        state['args']['bounded_transition'] = True
    output.mkdir(parents=True)
    path = output / checkpoint.name
    torch.save(state, path.with_suffix('.tmp'))
    path.with_suffix('.tmp').rename(path)
    result = dict(source=digest(checkpoint), model=digest(path), reference=info['model'],
                  data=info['data'], examples=len(samples), metrics=metrics, decay=decay)
    (output / 'calibration.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('checkpoint', 'reference', 'data', 'output'):
        parser.add_argument(name, type=Path)
    calibrate(**vars(parser.parse_args()))
