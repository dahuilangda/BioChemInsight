from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

REACH = (4., 2., 1., .5, .5)


class DeformableSample(nn.Module):
    def __init__(self, width, points=8, reach=4):
        super().__init__()
        self.points = points
        self.reach = reach
        self.offset = nn.Linear(width, points * 2)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.weight = nn.Linear(width, points)

    def forward(self, query, image, reference):
        height, width = image.shape[-2:]
        batch, atoms, _ = query.shape
        offset = self.offset(query).tanh().view(batch, atoms, self.points, 2)
        offset = offset / torch.tensor([width, height], device=query.device) * self.reach
        sample = reference[:, :, None, :] + offset
        grid = sample * 2 - 1
        picked = F.grid_sample(image, grid.view(batch, -1, 1, 2), mode='bilinear', padding_mode='border',
                               align_corners=False).squeeze(-1).view(batch, image.size(1), atoms, self.points)
        picked = picked.permute(0, 2, 3, 1)
        weight = self.weight(query).view(batch, atoms, self.points).softmax(-1)
        return (picked * weight[..., None]).sum(2), offset


class AtomRefiner(nn.Module):
    def __init__(self, atom_width, image_widths, points=8, layers=3, uncertainty=False):
        super().__init__()
        self.layers, self.uncertainty = layers, uncertainty
        self.image_widths = tuple(image_widths)
        if not self.image_widths:
            raise ValueError('Atom refiner needs at least one feature scale')
        self.project = nn.Linear(atom_width, self.image_widths[-1])
        self.register_buffer('reach', torch.tensor(REACH[:layers]), persistent=False)
        self.sample = nn.ModuleList([
            nn.ModuleList(DeformableSample(self.project.out_features, points,
                                           reach * 2 ** (len(self.image_widths) - 1 - scale))
                          for scale in range(len(self.image_widths)))
            for reach in REACH[:layers]])
        self.mix = nn.ModuleList([nn.Linear(self.project.out_features + sum(self.image_widths), self.project.out_features)
                                  for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(self.project.out_features) for _ in range(layers)])
        self.delta = nn.ModuleList([nn.Linear(self.project.out_features, 2) for _ in range(layers)])
        for linear in self.delta:
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
        self.spread = None
        if uncertainty:
            self.spread = nn.Linear(self.project.out_features, 2)
            nn.init.zeros_(self.spread.weight)
            nn.init.zeros_(self.spread.bias)

    def forward(self, atoms, images, reference):
        images = (images,) if torch.is_tensor(images) else tuple(images)
        if len(images) != len(self.image_widths) or any(
                image.ndim != 4 or image.shape[1] != width for image, width in zip(images, self.image_widths)):
            raise ValueError('Atom refiner expects channel-first features at each of its scales')
        if any(tuple(fine.shape[-2:]) != tuple(2 * side for side in coarse.shape[-2:])
               for fine, coarse in pairwise(images)):
            raise ValueError('Atom refiner expects each finer scale at twice the resolution')
        query = self.project(atoms)
        position = reference.clone()
        trace = []
        for index in range(self.layers):
            picked = [sample(query, image, position) for sample, image in zip(self.sample[index], images, strict=True)]
            offset = picked[-1][1]
            query = self.norm[index](query + self.mix[index](torch.cat((query, *(found[0] for found in picked)), -1)))
            height, width = images[-1].shape[-2:]
            step = self.delta[index](query).tanh() / torch.tensor([width, height], device=query.device) * self.reach[index]
            position = (position + step).clamp(0, 1)
            trace.append((position, offset))
        grid = torch.stack((position[..., 0] * width - .5, position[..., 1] * height - .5), -1)
        spread = self.spread(query).clamp(-4., 2.5).exp() if self.uncertainty else None
        return position, grid, trace, spread


def similarity(source, target):
    source_mean, target_mean = source.mean(0), target.mean(0)
    centred, aimed = source - source_mean, target - target_mean
    left, singular, right = torch.linalg.svd(aimed.t() @ centred)
    turn = left @ torch.diag(torch.stack((left.new_ones(()), torch.det(left @ right)))) @ right
    scale = singular.sum() / centred.square().sum().clamp_min(1e-12)
    return scale, turn, target_mean - scale * (turn @ source_mean)


def reanchor(tokens, positions, trusted, min_atoms=6):
    anchors = trusted.nonzero().squeeze(-1)
    if anchors.numel() < min_atoms:
        return None
    keep = anchors
    for _ in range(4):
        scale, turn, shift = similarity(tokens[keep], positions[keep])
        moved = scale * (turn @ tokens.t()).t() + shift
        residual = (moved - positions).norm(dim=-1)
        near = anchors[residual[anchors] <= residual[anchors].median() * 3 + 1e-6]
        if near.numel() < min_atoms or torch.equal(near, keep):
            break
        keep = near
    spread = tokens[keep].std(dim=0)
    if near.numel() < min_atoms or not .5 <= float(scale) <= 2 or float(spread.min()) <= 0 or abs(float(torch.det(turn)) - 1) > 1e-3:
        return None
    if torch.rad2deg(torch.arccos(turn[0, 0].clamp(-1, 1))).abs() > 15:
        return None
    return scale * (turn @ tokens.t()).t() + shift
