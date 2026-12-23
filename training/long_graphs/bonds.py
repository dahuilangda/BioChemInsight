import math

import torch
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.cached import arguments, train
from training.long_graphs.finetune import bond_logits, bond_loss
from training.long_graphs.train import coordinate_inputs
from utils.MolNexTR.tokenization import PAD_ID


def attach(model):
    decoder = model.decoder.decoder
    graph = decoder['edges']
    if graph.local_image is not None:
        raise ValueError('Expected a hidden-state bond head')
    decoder.requires_grad_(False)
    return graph.requires_grad_(True)


def pair_loss(scores, edges):
    size = scores.shape[-1]
    truth = torch.zeros(len(edges), size, size, dtype=torch.long)
    valid = torch.zeros(len(edges), size, dtype=torch.bool)
    for i, bonds in enumerate(edges):
        n = len(bonds)
        truth[i, :n, :n] = bonds
        valid[i, :n] = True
    pairs = torch.triu(valid[:, :, None] & valid[:, None, :], diagonal=1)
    count = (pairs & truth.ne(0)).sum().clamp_min(1)
    logp = scores.float().log_softmax(1).gather(1, truth[:, None].to(scores.device)).squeeze(1)
    joint = torch.logaddexp(logp, logp.transpose(1, 2)) - math.log(2.)
    return -joint.masked_fill(~pairs.to(scores.device), 0.).sum() / count.to(scores.device)


@torch.no_grad()
def encode(head, memory, grid, tokens, sampling=0.):
    memory, grid, tokens = memory.cuda(), grid.cuda(), tokens.cuda()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if sampling:
            tokens = coordinate_inputs(head, memory, tokens, sampling, local_features=grid)
        _, _, hidden = head(memory, tokens, None, local_features=grid)
    return hidden.float()


def update(decoder, batch, replay, sampling, retention):
    head, graph = decoder['chartok_coords'], decoder['edges']
    memory, local, tokens, indices, bonds = zip(*batch)
    labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID)
    hidden = encode(head, torch.stack(memory), torch.stack(local), labels, sampling)
    logits = graph(hidden, pad_sequence(indices, batch_first=True).cuda())['edges']
    loss = pair_loss(logits, bonds)
    loss.backward()
    memory, local, labels, _, indices, reference = replay
    hidden = encode(head, memory, local, labels)
    kl = bond_loss(bond_logits(graph, hidden, indices), reference.cuda())
    (retention * kl).backward()
    return loss.detach(), kl.detach()


if __name__ == '__main__':
    train(arguments(epochs=3, lr=0.00005, retention=1., feature_model=True), attach, update)
