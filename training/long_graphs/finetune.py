import argparse
import csv
import json
import random
from itertools import batched
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from training.long_graphs.train import digest, prepare, supervised
from utils.MolNexTR.dataset import get_transforms
from utils.MolNexTR.model import MolnextrModel, resize_small_image_to_long_edge
from utils.MolNexTR.tokenization import PAD_ID, SOS_ID


def reference_model(path, device):
    model = MolnextrModel(path, device, max_inference_batch_size=16)
    model._args.batch_invariant_embedding = True
    return model


def images(model, paths):
    batch = []
    for path in paths:
        image = cv2.imread(path)
        if image is None:
            raise ValueError(path)
        image = resize_small_image_to_long_edge(image, model.preprocess_long_edge)
        batch.append(model.transform(image=image, keypoints=[])['image'])
    return torch.stack(batch).cuda()


def bond_logits(head, hidden, indices):
    lengths = torch.tensor([len(row) for row in indices], device=hidden.device)
    positions = pad_sequence(indices, batch_first=True).to(hidden.device)
    valid = torch.arange(positions.shape[1], device=hidden.device)[None, :] < lengths[:, None]
    pairs = valid[:, :, None] & valid[:, None, :]
    pairs.diagonal(dim1=1, dim2=2).fill_(False)
    scores = head(hidden, positions)['edges'].movedim(1, -1)
    return scores[pairs].float()


def bond_loss(logits, reference):
    if not len(logits):
        return logits.sum()
    weights = 1 - 0.99 * reference[:, 0]
    error = F.kl_div(F.log_softmax(logits / 2, dim=-1), reference, reduction='none').sum(-1)
    return 4 * (weights * error).sum() / weights.sum()


@torch.no_grad()
def references(model, manifest, batch_size):
    replay = []
    with manifest.open() as stream:
        for rows in batched(csv.DictReader(stream), 16):
            if any(row.get('split', 'train') != 'train' for row in rows):
                raise ValueError('Expected training examples only')
            paths = [row['file_path'] for row in rows]
            features, hiddens = model.encoder(images(model, paths))
            graphs = model.decoder.decode(features, hiddens)
            for path, feature, graph in zip(paths, features, graphs, strict=True):
                tokens = graph['chartok_coords']['_token_sequence']
                indices = graph['chartok_coords']['indices']
                if tokens and indices and not graph.get('decode_quality_issue'):
                    replay.append((path, feature.cpu(), torch.tensor([SOS_ID, *tokens]),
                                   torch.tensor(indices, dtype=torch.long)))
    head = model.decoder.decoder['chartok_coords']
    head.decoder.state['cache'] = None
    if not replay:
        raise ValueError('Empty replay set')
    replay.sort(key=lambda entry: len(entry[2]))
    batches = []
    for group in batched(replay, batch_size):
        paths, vectors, tokens, indices = zip(*group)
        labels = pad_sequence(tokens, batch_first=True, padding_value=PAD_ID)
        logits, target, hidden = head(torch.stack(vectors).cuda(), labels.cuda(), None)
        bonds = bond_logits(model.decoder.decoder['edges'], hidden, indices)
        probs = F.softmax(logits[target != PAD_ID] / 2, dim=-1)
        batches.append((paths, labels, probs.cpu(), indices, F.softmax(bonds / 2, dim=-1).cpu()))
    return batches


def retention(model, group):
    paths, labels, reference, indices, bonds = group
    features, layers = model.encoder(images(model, paths))
    return retention_loss(model.decoder.decoder, features, labels, reference, indices, bonds, layers[1])


def retention_loss(decoder, features, labels, reference, indices, bonds, local_features=None):
    logits, target, hidden = decoder['chartok_coords'](features, labels.cuda(), None, local_features=local_features)
    edges = bond_logits(decoder['edges'], hidden, indices)
    output = F.log_softmax(logits[target != PAD_ID].float() / 2, dim=-1)
    token_loss = F.kl_div(output, reference.cuda(), reduction='batchmean') * 4
    return token_loss + bond_loss(edges, bonds.cuda())


def expand(model):
    args = model._args
    if getattr(args, 'patch_scale', 1) != 1 or args.input_size != 384:
        raise ValueError('Expected a native 384px checkpoint')
    args.patch_scale = 3
    args.input_size *= args.patch_scale
    args.batch_invariant_embedding = True
    model.encoder.transformer.patch_embed.expand_resolution(args.patch_scale)
    model.transform = get_transforms(args.input_size, None, augment=False)


def train(args):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model = reference_model(args.model, torch.device('cuda'))
    with args.data.open() as stream:
        samples = list(csv.DictReader(stream))
    if not samples or any(row.get('split', 'train') != 'train' for row in samples):
        raise ValueError('Expected training examples only')
    args.output.mkdir(parents=True)
    config = dict(base=digest(args.model), data=digest(args.data), replay=digest(args.replay),
                  examples=len(samples), epochs=args.epochs, seed=args.seed, lr=args.lr,
                  batch=args.batch, retention=args.retention, syntax_atoms=args.syntax_atoms,
                  coordinate_sampling=args.coordinate_sampling, reference_batch_invariant=True)
    if args.initial:
        config['initial'] = digest(args.initial)
    (args.output / 'run.json').write_text(json.dumps(config, indent=2))
    replay = references(model, args.replay, args.batch)
    if args.initial:
        del model
        model = MolnextrModel(args.initial, torch.device('cuda'))
        if getattr(model._args, 'patch_scale', None) != 3 or model._args.input_size != 1152:
            raise ValueError('Expected a 1152px checkpoint')
    else:
        expand(model)
    encoder = model.encoder
    decoder = model.decoder
    optimizer = torch.optim.AdamW([
        dict(params=encoder.parameters(), lr=args.lr / 4),
        dict(params=decoder.parameters(), lr=args.lr),
    ])
    steps = (len(samples) + args.batch - 1) // args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [args.lr / 4, args.lr], epochs=args.epochs, steps_per_epoch=steps, pct_start=0.1)
    print(json.dumps(dict(steps=steps, replay_batches=len(replay))), flush=True)
    for epoch in range(args.epochs):
        order = rng.sample(samples, len(samples))
        for step, batch in enumerate(batched(order, args.batch)):
            index = (epoch * steps + step) % len(replay)
            if index == 0:
                rng.shuffle(replay)
            optimizer.zero_grad(set_to_none=True)
            inputs, targets = zip(*(prepare(model, row, syntax_atoms=args.syntax_atoms) for row in batch))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                features, layers = encoder(torch.stack(inputs).cuda())
                examples = [(f, *t) for f, t in zip(features, targets, strict=True)]
                loss = supervised(decoder.decoder, examples, coordinate_sampling=args.coordinate_sampling,
                                  local_features=layers[1])
            loss.backward()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                kl = retention(model, replay[index])
            (args.retention * kl).backward()
            norm = torch.nn.utils.clip_grad_norm_(
                [*encoder.parameters(), *decoder.parameters()], 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            if step % 50 == 0:
                print(json.dumps(dict(epoch=epoch + 1, step=step, supervised=loss.item(),
                                      retention=kl.item(), norm=norm.item())), flush=True)
        state = dict(encoder=encoder.state_dict(), decoder=decoder.state_dict(),
                     args=vars(model._args), epoch=epoch + 1)
        path = args.output / f'epoch-{epoch + 1}.pth'
        torch.save(state, path.with_suffix('.tmp'))
        path.with_suffix('.tmp').rename(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['model', 'data', 'replay', 'output']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--retention', type=float, default=5.)
    parser.add_argument('--syntax-atoms', type=int)
    parser.add_argument('--coordinate-sampling', type=float, default=0.)
    args = parser.parse_args()
    if not 0 <= args.coordinate_sampling <= 1:
        parser.error('--coordinate-sampling must be between 0 and 1')
    if args.syntax_atoms is not None and args.syntax_atoms < 0:
        parser.error('--syntax-atoms must be nonnegative')
    train(args)
