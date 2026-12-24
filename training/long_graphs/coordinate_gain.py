import argparse
import json
import math
from itertools import batched
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.features import check_encoder, load, load_replay
from training.long_graphs.train import digest
from utils.MolNexTR.atom_pointer import atom_cells
from utils.MolNexTR.bond_neighborhood import CoordinateGain
from utils.MolNexTR.model import MolnextrModel
from utils.MolNexTR.tokenization import PAD_ID


@torch.no_grad()
def energy(head, memory, features, labels):
    result = []

    def measure(module, args, outputs):
        logits, _, tokens, _, _, _, scale, _ = args
        _, active = atom_cells(tokens, module.start, module.nx, module.ny)
        batch, step = active.nonzero(as_tuple=True)
        start = module.start
        mid = start + module.nx
        delta = outputs[0] - logits
        x = delta[batch, step - 2, start:mid]
        y = delta[batch, step - 1, mid:mid + module.ny]
        variance = x.var(-1, unbiased=False) + y.var(-1, unbiased=False)
        scores = torch.zeros(len(tokens), device=labels.device)
        scores.scatter_add_(0, batch, variance)
        result.append(torch.stack((scale.flatten(), scores / active.sum(-1).clamp_min(1)), -1).cpu())

    hook = head.neighborhood.register_forward_hook(measure)
    try:
        head(memory.float(), labels, None, local_features=features.float())
    finally:
        hook.remove()
    return result[0]


def estimate(head, data, batch_size):
    values = []
    device = next(head.parameters()).device
    for batch in batched(sorted(data, key=lambda r: len(r[2])), batch_size):
        memory, local, tokens = zip(*(row[:3] for row in batch), strict=True)
        labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).to(device)
        values.append(energy(head, torch.stack(memory).to(device), torch.stack(local).to(device), labels))
    return torch.cat(values)


def fit_response(module, graph, replay, replay_weight):
    for data in (graph, replay):
        if data.ndim != 2 or data.shape[1] != 2 or not torch.isfinite(data).all():
            raise ValueError('Expected finite coordinate evidence')
        scale, variance = data.unbind(1)
        if (scale < 0).any() or (scale > 1).any() or (variance < 0).any() or not variance.any():
            raise ValueError('Invalid density or coordinate evidence')
    optimizer = torch.optim.LBFGS(module.parameters(), max_iter=96, line_search_fn='strong_wolfe',
                                  tolerance_grad=1e-10, tolerance_change=1e-13)

    def objective():
        optimizer.zero_grad(set_to_none=True)
        response = module(graph[:, :1]).flatten()
        drift = module(replay[:, :1]).flatten()
        preserve = (drift.square() * replay[:, 1]).mean()
        adapt = ((1 - response).square() * graph[:, 1]).mean()
        loss = adapt + replay_weight * preserve + 1e-5 * module.weight.square()
        loss.backward()
        return loss

    optimizer.step(objective)
    return float(objective().detach())


def uncalibrated_head(model):
    head = model.decoder.decoder['chartok_coords']
    if head.neighborhood is None or head.neighborhood.response is not None:
        raise ValueError('Expected a bond neighborhood without a response curve')
    return head


def calibrate(model, graph, replay, replay_weight):
    head = uncalibrated_head(model)
    module = CoordinateGain().double()
    loss = fit_response(module, graph.double(), replay.double(), replay_weight)
    if not torch.isfinite(module.weight) or not torch.isfinite(module.bias) or module.weight.item() <= 0:
        raise ValueError('Invalid coordinate gain')
    head.neighborhood.response = module.float().to(head.pointer.positions.device)
    model._args.coordinate_gain = True
    model._args.repair_graph = False
    return dict(loss=loss, weight=module.weight.item(), bias=module.bias.item())


def train(args):
    model = MolnextrModel(args.model, torch.device('cpu'))
    check_encoder(model.encoder, args.feature_model)
    head = uncalibrated_head(model).cuda().eval().requires_grad_(False)
    args.output.mkdir(parents=True)
    replay, meta = load_replay(args.replay, args.feature_model)
    protected = torch.cat([energy(head, m.cuda(), k.cuda(), t.cuda()) for m, k, t, *_ in replay])
    del replay
    groups = {}
    for directory in args.data:
        data, info = load(directory, args.feature_model)
        key = info['data']
        if not data or key in groups or key == meta['data']:
            raise ValueError(f'Empty or repeated dataset: {directory}')
        groups[key] = estimate(head, data, args.batch)
    graph = torch.cat(list(groups.values()))
    result = calibrate(model, graph, protected, args.replay_weight)
    config = dict(arguments=vars(args), model=digest(args.model), replay=meta['data'],
                  datasets=list(groups), graph_images=len(graph), replay_images=len(protected), **result)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    torch.save(dict(encoder=model.encoder.state_dict(), decoder=model.decoder.state_dict(),
                    args=vars(model._args)), args.output / 'model.tmp')
    (args.output / 'model.tmp').rename(args.output / 'model.pth')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('model', 'feature_model', 'replay', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('data', nargs='+', type=Path)
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--replay-weight', type=float, default=1e8)
    args = parser.parse_args()
    if not math.isfinite(args.replay_weight) or min(args.batch, args.replay_weight) <= 0:
        parser.error('Expected a positive batch size and replay weight')
    train(args)
