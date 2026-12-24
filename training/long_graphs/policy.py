import argparse
import json
from itertools import batched
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.affinity import symbol_targets
from training.long_graphs.cached import batch_groups
from training.long_graphs.features import check_encoder, load, load_replay
from training.long_graphs.frontier import span_weights
from training.long_graphs.rollout import load_rollouts, rollout_targets
from training.long_graphs.train import configure_length, digest
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.bond_affinity import BondContinuation
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


def attach(model):
    model.decoder.requires_grad_(False)
    head = model.decoder.decoder['chartok_coords']
    affinity = head.transition.affinity if head.transition is not None else None
    if affinity is None or affinity.symbols is None or affinity.continuation is not None:
        raise ValueError('Expected an endpoint symbol checkpoint without continuation weights')
    model._args.bond_continuation = True
    affinity.continuation = BondContinuation(head.tokenizer.offset).to(next(head.parameters()).device)
    return head, affinity.continuation


def examples(data, tokenizer, trajectories=None):
    atom = torch.tensor([tokenizer.is_atom(i) for i in range(len(tokenizer))])
    indices = range(len(data)) if trajectories is None else trajectories
    for i in indices:
        memory, local, labels, positions, edges = data[i]
        lengths = span_weights(labels[None], positions[None], edges[None], 1.)[0]
        if trajectories is None:
            targets = labels[positions + 1]
            keep = targets < tokenizer.offset
            weights = lengths.triu(1).amax(1).clamp_min(1)
            yield memory, local, labels, positions[keep], targets[keep], weights[keep]
            continue
        tokens = trajectories[i]
        steps, source, dest = rollout_targets(tokens, labels, positions, edges, tokenizer)
        if len(steps):
            symbols = symbol_targets(labels, positions, atom, tokenizer.offset, tokenizer.maxx, tokenizer.maxy)
            yield memory, local, tokens, steps, symbols[dest, 2].long(), lengths[source, dest]


@torch.no_grad()
def observe(head, module, memory, local, tokens, rows, steps):
    captured = []

    def capture(layer, inputs):
        captured.extend(x[rows, steps] for x in inputs)

    hook = module.register_forward_pre_hook(capture)
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, *_ = head(memory.cuda(), tokens.cuda(), None, local_features=local.cuda())
    finally:
        hook.remove()
    return torch.cat((*captured, logits[rows, steps, :head.tokenizer.offset]), -1).half().cpu()


def encode(head, module, samples, batch_size, limits):
    states, targets, weights = [], [], []
    groups = batch_groups(samples, batch_size, *limits)
    for size, group in groups.items():
        for batch in batched(sorted(group, key=lambda row: len(row[2])), size):
            memory, local, tokens, positions, labels, spans = zip(*batch, strict=True)
            prefix = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID)
            steps = torch.cat(positions)
            rows = torch.arange(len(batch)).repeat_interleave(torch.tensor(list(map(len, positions))))
            states.append(observe(head, module, torch.stack(memory), torch.stack(local),
                                  prefix, rows.cuda(), steps.cuda()))
            targets.extend(labels)
            weights.extend(spans)
    return torch.cat(states), torch.cat(targets), torch.cat(weights)


def reference_states(head, module, batches):
    tokenizer = head.tokenizer
    states = []
    for memory, local, tokens, *_ in batches:
        _, valid = atom_cells(tokens, tokenizer.offset, tokenizer.maxx, tokenizer.maxy)
        rows, steps = valid[:, :-1].nonzero(as_tuple=True)
        states.append(observe(head, module, memory, local, tokens, rows.cuda(), steps.cuda()))
    return torch.cat(states)


def cache(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    model = MolnextrModel(args.model, torch.device('cuda'))
    check_encoder(model.encoder.cpu(), args.feature_model)
    head, module = attach(model)
    limits = configure_length(model, args.max_tokens)
    config = dict(model=digest(args.model), encoder=digest(args.feature_model), max_tokens=limits[0],
                  datasets={}, batch=args.batch, seed=args.seed)
    manifest = {}
    if args.rollouts:
        path = args.rollouts / 'manifest.json'
        manifest = json.loads(path.read_text())
        if any(manifest[k] != config[k] for k in ('model', 'encoder', 'max_tokens')):
            raise ValueError('Trajectories do not match the training configuration')
        config['trajectories'] = digest(path)
    args.output.mkdir(parents=True)
    for directory in args.data:
        data, info = load(directory, args.feature_model)
        key = info['data']
        if key in config['datasets']:
            raise ValueError('Duplicate feature set')
        trajectories = None
        if args.rollouts:
            trajectories = load_rollouts(args.rollouts, key, manifest['datasets'][key], len(data),
                                         limits[0], len(head.tokenizer))
        samples = list(examples(data, head.tokenizer, trajectories))
        states, targets, weights = encode(head, module, samples, args.batch, limits)
        path = args.output / f'{key}.pt'
        torch.save((states, targets, weights), path)
        config['datasets'][key] = dict(sha256=digest(path), images=len(samples), steps=len(states))
        print(directory.name, len(samples), len(states), flush=True)
    if args.replay:
        batches, info = load_replay(args.replay, args.feature_model)
        replay = reference_states(head, module, batches)
        path = args.output / 'replay.pt'
        torch.save(replay, path)
        config['replay'] = dict(sha256=digest(path), data=info['data'], steps=len(replay))
        print('replay', len(replay), flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(config, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('feature_model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', type=Path, nargs='+')
    parser.add_argument('--seed', type=int, default=127)
    parser.add_argument('--batch', type=int, default=12)
    parser.add_argument('--max-tokens', type=int)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--rollouts', type=Path)
    args = parser.parse_args()
    if args.batch <= 0 or bool(args.rollouts) == bool(args.replay):
        parser.error('Expected a positive batch size and exactly one of --rollouts and --replay')
    cache(args)
