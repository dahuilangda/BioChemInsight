from functools import partial

from training.long_graphs import frontier
from training.long_graphs.cached import arguments, train
from training.long_graphs.density import density_loss
from utils.MolNexTR.atom_pointer import AtomPointer


def attach(model):
    args = model._args
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if head.density is None or head.pointer is not None or 'atom_refinement' not in decoder:
        raise ValueError('Expected a graph density checkpoint without an atom pointer')
    args.atom_pointer = True
    decoder.requires_grad_(False)
    for part in (head.history, head.density, head.decoder.long_context, decoder['atom_refinement']):
        part.requires_grad_(True)
    head.pointer = AtomPointer(head.tokenizer, args.dec_hidden_size, args.encoder_dim // 4)
    return decoder.to(model.device)


def parameter_groups(decoder, lr):
    pointer = decoder['chartok_coords'].pointer
    new = set(pointer.parameters())
    adapters = [p for p in decoder.parameters() if p.requires_grad and p not in new]
    return [
        dict(params=adapters, lr=lr / 10),
        dict(params=[p for p in pointer.parameters() if p is not pointer.gain], lr=lr),
        dict(params=[pointer.gain], lr=lr * 4),
    ]


if __name__ == '__main__':
    args = arguments(epochs=4, lr=5e-4, retention=2., feature_model=True, spans=True)
    update = partial(frontier.update, span_weight=args.span_weight, density_loss=density_loss)
    train(args, attach, update, with_points=True, parameter_groups=parameter_groups)
