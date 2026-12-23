import torch

from training.long_graphs.cached import arguments, train
from training.long_graphs.finetune import retention_loss
from training.long_graphs.train import supervised
from utils.MolNexTR.atom_history import AtomHistory


def attach(model):
    decoder = model.decoder.decoder
    head = decoder['chartok_coords']
    if head.history is not None:
        raise ValueError('Checkpoint already uses atom history')
    decoder.requires_grad_(False)
    args = model._args
    args.atom_history = True
    head.history = AtomHistory(head.tokenizer, args.dec_hidden_size, args.encoder_dim // 4).cuda()
    return head.history


def update(decoder, batch, replay, sampling, retention):
    features, grid, labels, indices, edges = zip(*batch)
    examples = list(zip(features, labels, indices, edges, strict=True))
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = supervised(decoder, examples, coordinate_sampling=sampling, local_features=torch.stack(grid).cuda())
    loss.backward()
    memory, local, *targets = replay
    with torch.autocast('cuda', dtype=torch.bfloat16):
        kl = retention_loss(decoder, memory.cuda(), *targets, local_features=local.cuda())
    (retention * kl).backward()
    return loss.detach(), kl.detach()


if __name__ == '__main__':
    train(arguments(epochs=8, lr=0.001, retention=5.), attach, update)
