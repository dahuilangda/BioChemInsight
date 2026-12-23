from functools import partial

from training.long_graphs import frontier
from training.long_graphs.cached import arguments, train
from utils.MolNexTR.atom_refinement import AtomRefinement


def attach(model):
    decoder = frontier.attach(model, refine=True)
    args = model._args
    if 'atom_refinement' not in decoder:
        args.atom_refinement = True
        decoder['atom_refinement'] = AtomRefinement(
            args.dec_hidden_size, args.encoder_dim // 4, args.coord_bins).cuda()
    return decoder


def parameter_groups(decoder, lr, *, refinement_lr):
    original = [parameter for key, module in decoder.items() if key != 'atom_refinement'
                for parameter in module.parameters()]
    return [
        dict(params=original, lr=lr),
        dict(params=decoder['atom_refinement'].parameters(), lr=refinement_lr),
    ]


if __name__ == '__main__':
    args = arguments(epochs=4, lr=3e-6, retention=10., feature_model=True, refinement=True)
    groups = partial(parameter_groups, refinement_lr=args.refinement_lr)
    train(args, attach, frontier.update, with_points=True, parameter_groups=groups)
