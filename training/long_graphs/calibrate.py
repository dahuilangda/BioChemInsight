import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.features import check_encoder, load
from training.long_graphs.finetune import reference_model
from training.long_graphs.train import digest
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


def token_changes(targets, original, candidate):
    valid = targets.ne(PAD_ID)
    correct = original.eq(targets)
    updated = candidate.eq(targets)
    return Counter(tokens=int(valid.sum()), lost=int((valid & correct & ~updated).sum()),
                   gained=int((valid & ~correct & updated).sum()))


def select_decay(metrics):
    for decay, counts in sorted(metrics.items()):
        if counts['tokens'] and not counts['lost']:
            return decay
    raise ValueError('No setting preserved all correct reference tokens')


@torch.inference_mode()
def calibrate(checkpoint, reference, data, output):
    if output.exists():
        raise FileExistsError(output)
    samples, info = load(data, reference)
    device = torch.device('cuda')
    model = MolnextrModel(checkpoint, device)
    check_encoder(model.encoder.cpu(), reference)
    head = model.decoder.decoder['chartok_coords']
    if head.density is None or not getattr(model._args, 'batch_invariant_embedding', False):
        raise ValueError('Expected a batch-independent graph density checkpoint')
    baseline = reference_model(reference, device).decoder.decoder['chartok_coords']
    fields = ('stoi', 'maxx', 'maxy', 'sep_xy', 'continuous_coords')
    if any(getattr(baseline.tokenizer, key) != getattr(head.tokenizer, key) for key in fields):
        raise ValueError('Incompatible reference vocabulary')
    metrics = {value: Counter() for value in (0, 1, 2, 4, 8, 16)}
    for batch in batched(sorted(samples, key=lambda x: len(x[2])), 10):
        features, local, labels, _, _ = zip(*batch, strict=True)
        features = torch.stack(features).to(device, torch.float)
        local = torch.stack(local).to(device, torch.float)
        tokens = pad_sequence(labels, batch_first=True, padding_value=PAD_ID).to(device)
        original = baseline(features, tokens, None, local_features=local)[0].argmax(-1)
        for value, counts in metrics.items():
            head.density.decay = value
            logits, targets, _ = head(features, tokens, None, local_features=local)
            counts.update(token_changes(targets, original, logits.argmax(-1)))
    decay = select_decay(metrics)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state['args']['sparse_decay'] = decay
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
