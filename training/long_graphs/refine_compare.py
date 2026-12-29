import argparse
import json
import random
from itertools import batched
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from training.long_graphs.pose_train import load, mounts, states
from training.long_graphs.train import digest
from utils.MolNexTR.atom_refiner import AtomRefiner
from utils.MolNexTR.image_pose import ImageAtomPose
from utils.MolNexTR.model import MolnextrModel
from training.long_graphs.pose_loss import pose_loss

SIDE = 96


class GridHead(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pose = ImageAtomPose(config.dec_hidden_size, config.encoder_dim // 4, refine=True,
                                  fine_width=config.encoder_dim // 8)

    def forward(self, atoms, coarse, fine, reference):
        image = self.pose.image_features(coarse, fine)
        batch, height, width, channels = image.shape
        grid = torch.stack(torch.meshgrid(((torch.arange(height, device=image.device) + .5) / height,
                                          (torch.arange(width, device=image.device) + .5) / width), indexing='ij'), -1)
        keys = self.pose.key(torch.cat((image.reshape(batch, -1, channels), grid.flatten(0, 1).expand(batch, -1, -1)), -1))
        queries = self.pose.query(atoms)
        scores = (queries @ keys.transpose(1, 2) / (96 ** .5)).unflatten(-1, (height, width))
        cells = scores.flatten(-2).argmax(-1)
        offset = self.pose.offset(torch.cat((queries, keys.gather(1, cells.unsqueeze(-1).expand(-1, -1, 96))), -1))
        points = torch.stack((cells.remainder(width), cells.divide(width, rounding_mode='floor')), -1).float() + .5 + offset.tanh() * .5
        return points / width, scores


class RefineHead(torch.nn.Module):
    def __init__(self, config, layers):
        super().__init__()
        self.refiner = AtomRefiner(config.dec_hidden_size, config.encoder_dim // 4, points=8, layers=layers)

    def forward(self, atoms, coarse, fine, reference):
        return self.refiner(atoms, coarse.permute(0, 3, 1, 2), reference)[0], None


def errors(head, model, rows, device, jitter):
    distances = []
    with torch.inference_mode():
        for part in batched(rows, 16):
            atoms, coarse, fine, target, lengths = states(model, part, device)
            reference = (target + jitter / SIDE * torch.randn_like(target)).clamp(0, 1)
            points, _ = head(atoms, coarse, fine, reference)
            valid = torch.arange(atoms.size(1), device=device)[None] < lengths[:, None]
            distances.append(((points - target) * SIDE).norm(dim=-1)[valid])
    error = torch.cat(distances).cpu().numpy()
    return {'within_1': float((error <= 1).mean()), 'within_2': float((error <= 2).mean()),
            'within_4': float((error <= 4).mean()), 'far': float((error > 16).mean()),
            'median': float(np.median(error)), 'mean': float(error.mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--heads', nargs='+', default=['grid', 'refine'])
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--encoder-lr', type=float, default=5e-5)
    parser.add_argument('--seed', type=int, default=97)
    parser.add_argument('--mount', action='append', default=[])
    parser.add_argument('--jitter', type=float, default=1.5)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.lr, args.encoder_lr) <= 0:
        raise ValueError('Invalid comparison settings')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device('cuda')
    rows = load([args.data], mounts(args.mount))
    random.Random(args.seed).shuffle(rows)
    held, training = rows[::20][:400], [row for index, row in enumerate(rows) if index % 20]
    args.output.mkdir(parents=True)
    results = {}
    for name in args.heads:
        torch.manual_seed(args.seed)
        model = MolnextrModel(args.model, device, repair_graph=False)
        model.encoder.train().requires_grad_(True)
        model.decoder.eval().requires_grad_(False)
        config = model._args
        head = (GridHead if name == 'grid' else lambda c: RefineHead(c, 3))(config).to(device)
        optimizer = torch.optim.AdamW([
            {'params': head.parameters(), 'lr': args.lr}, {'params': model.encoder.parameters(), 'lr': args.encoder_lr},
        ], fused=True)
        steps = ceil(len(training) / args.batch)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, [args.lr, args.encoder_lr], epochs=args.epochs,
                                                      steps_per_epoch=steps, pct_start=.1)
        history = []
        for epoch in range(1, args.epochs + 1):
            random.shuffle(training)
            total = torch.zeros(1, device=device, dtype=torch.float64)
            for part in batched(training, args.batch):
                atoms, coarse, fine, target, lengths = states(model, part, device, frozen=False)
                reference = (target + args.jitter / SIDE * torch.randn_like(target)).clamp(0, 1)
                points, scores = head(atoms, coarse, fine, reference)
                valid = torch.arange(atoms.size(1), device=device)[None] < lengths[:, None]
                if scores is not None:
                    padding = ~valid
                    loss, _, _ = pose_loss(scores.masked_fill(padding[:, :, None, None], -torch.inf), None, target, SIDE)
                else:
                    loss = F.smooth_l1_loss(points[valid] * SIDE, target[valid] * SIDE)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([*head.parameters(), *model.encoder.parameters()], 1., error_if_nonfinite=True)
                optimizer.step()
                schedule.step()
                total += loss.detach()
            report = errors(head, model, held, device, args.jitter)
            report.update(epoch=epoch, loss=float(total / steps))
            history.append(report)
            print(json.dumps({'head': name, **report}), flush=True)
        results[name] = history
        del model, head, optimizer
        torch.cuda.empty_cache()
    (args.output / 'config.json').write_text(json.dumps(
        {'arguments': vars(args), 'model': digest(args.model), 'training': len(training), 'validation': len(held),
         'results': results}, indent=2, default=str))


if __name__ == '__main__':
    main()
