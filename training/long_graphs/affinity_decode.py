from functools import partial

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.bonds import pair_targets
from training.long_graphs.cached import arguments, train
from training.long_graphs.finetune import retention_loss
from training.long_graphs.frontier import span_weights
from training.long_graphs.train import coordinate_inputs
from utils.MolNexTR.tokenization import PAD_ID


def tune(model):
    decoder = model.decoder.decoder
    transition = decoder['chartok_coords'].transition
    if transition is None or transition.affinity is None:
        raise ValueError('Expected a bond affinity checkpoint')
    decoder.requires_grad_(False)
    return transition.affinity.requires_grad_(True).train()


def parameter_groups(module, lr):
    return [
        dict(params=[p for p in module.parameters() if p is not module.gain], lr=lr),
        dict(params=[module.gain], lr=lr * 20, weight_decay=0.),
    ]


def coordinate_loss(logits, labels, positions, edges, strength):
    weights = span_weights(labels, positions, edges, strength).triu(1).amax(1).clamp_min(1)
    weights = weights.masked_fill(positions.eq(0), 0.)
    loss = F.cross_entropy(logits.transpose(1, 2), labels[:, 1:], reduction='none', ignore_index=PAD_ID)
    end = positions.clamp_min(2)
    error = loss.gather(1, end - 2) + loss.gather(1, end - 1)
    return (error * weights).sum() / weights.sum().clamp_min(1)


def update(decoder, batch, replay, sampling, retention, *, strength):
    features, local, tokens, positions, bonds = zip(*batch, strict=True)
    head = decoder['chartok_coords']
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID).cuda()
    indices = pad_sequence(positions, batch_first=True).cuda()
    edges, _ = pair_targets(bonds, indices.size(1), indices.device)
    memory, grid = torch.stack(features).cuda(), torch.stack(local).cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        inputs = coordinate_inputs(head, memory, labels, sampling, local_features=grid) if sampling else labels
        logits, _, _ = head(memory, inputs, None, local_features=grid)
        loss = coordinate_loss(logits, labels, indices, edges, strength)
    loss.backward()
    memory, local, *reference = replay
    with torch.autocast('cuda', dtype=torch.bfloat16):
        kl = retention_loss(decoder, memory.cuda(), *reference, local_features=local.cuda())
    (kl * retention).backward()
    return loss.detach(), kl.detach()


if __name__ == '__main__':
    args = arguments(epochs=2, lr=5e-5, retention=1., feature_model=True, spans=True)
    train(args, tune, partial(update, strength=args.span_weight), parameter_groups=parameter_groups)
