from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs import frontier
from training.long_graphs.cached import arguments, train
from utils.MolNexTR.atom_history import AtomHistory
from utils.MolNexTR.atom_refinement import AtomRefinement
from utils.MolNexTR.graph_density import GraphDensity
from utils.MolNexTR.models.decoder import LongContext


def deposit(field, batch, points):
    height, width = field.shape[-2:]
    xy = points * points.new_tensor((width, height)) - .5
    offset = points.new_tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    cells = xy.floor()[:, None] + offset
    weight = (1 - (xy[:, None] - cells).abs()).prod(-1)
    x, y = cells.long().unbind(-1)
    field.index_put_((batch[:, None], y.clamp(0, height - 1), x.clamp(0, width - 1)), weight, accumulate=True)


def density_targets(xy, valid, edges, shape):
    maps = xy.new_zeros(shape)
    batch, atoms = valid.nonzero(as_tuple=True)
    deposit(maps[:, 0], batch, xy[batch, atoms])
    batch, i, j = edges.triu(1).nonzero(as_tuple=True)
    midpoints = .5 * (xy[batch, i] + xy[batch, j])
    deposit(maps[:, 1], batch, midpoints)
    return maps


def density_loss(maps, points, indices, edges):
    xy = pad_sequence(points, batch_first=True).to(maps.device)
    truth = density_targets(xy, indices.ne(0), edges, maps.shape)
    count = truth.sum((-2, -1))
    error = F.poisson_nll_loss(maps, truth, log_input=False, reduction='none')
    fit = error.sum((-2, -1)) / count.clamp_min(1)
    mass = F.smooth_l1_loss(maps.sum((-2, -1)).log1p(), count.log1p(), beta=.1)
    return fit.mean() + mass


def attach(model):
    args = model._args
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if head.history is not None or head.decoder.long_context is not None or 'atom_refinement' in decoder:
        raise ValueError('Expected a backbone without graph adapters')
    args.batch_invariant_embedding = True
    args.graph_density = True
    args.atom_history = True
    args.atom_refinement = True
    args.long_context_start = 0
    width, local = args.dec_hidden_size, args.encoder_dim // 4
    decoder.requires_grad_(False)
    head.density = GraphDensity(args.encoder_dim, width)
    head.history = AtomHistory(head.tokenizer, width, local)
    head.decoder.long_context = torch.nn.ModuleList(LongContext(width, 0) for _ in range(args.dec_num_layers))
    decoder['atom_refinement'] = AtomRefinement(width, local, args.coord_bins, density_scaled=True)
    return decoder.to(model.device)


if __name__ == '__main__':
    args = arguments(epochs=6, lr=3e-4, retention=2., spans=True)
    update = partial(frontier.update, span_weight=args.span_weight, density_loss=density_loss)
    train(args, attach, update, with_points=True)
