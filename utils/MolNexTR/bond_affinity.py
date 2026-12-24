import math

import torch
from torch import nn
from torch.nn import functional as F

from .atom_pointer import refine_coordinates
from .image_pose import ImageAtomPose


class SpatialBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(8, width),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Conv2d(width, width, 1),
        )

    def forward(self, image):
        return image + self.layers(image)


class EndpointSymbols(nn.Module):
    def __init__(self, image_width, symbols):
        super().__init__()
        width = 64
        self.input = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, width))
        self.context = nn.Sequential(
            SpatialBlock(width, 1),
            SpatialBlock(width, 2),
            nn.GroupNorm(8, width),
            nn.Conv2d(width, width * 4, 1),
            nn.PixelShuffle(2),
            nn.GELU(),
        )
        self.readout = nn.Linear(width, symbols)
        self.gain = nn.Parameter(torch.ones(1))

    def sample(self, features, grid):
        image = self.input(ImageAtomPose.image_grid(features)).permute(0, 3, 1, 2)
        maps = self.context(image)
        values = F.grid_sample(maps.float(), grid, padding_mode='border', align_corners=False)
        return values.flatten(2).transpose(1, 2)

    def forward(self, attention, values):
        return self.readout(torch.bmm(attention, values)) * self.gain


class BondContinuation(nn.Module):
    def __init__(self, tokenizer):
        super().__init__()
        indices = [i for i in range(tokenizer.offset) if tokenizer.is_atom(i)]
        self.register_buffer('indices', torch.tensor(indices), persistent=False)
        self.fusion = nn.Sequential(
            nn.Linear(3 * tokenizer.offset + 4, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
            nn.Linear(64, len(indices) + 2),
        )
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, prior, evidence, state, actions):
        language = actions.float().log_softmax(-1)
        visual = evidence.float().log_softmax(-1)
        features = torch.cat((prior.float().softmax(-1), language.exp(), visual.exp(), state.float()), -1)
        visual_gain, prior_gain, bias = self.fusion(features).split((1, 1, self.indices.numel()), -1)
        active, occupied, _, scale = state.float().unbind(-1)
        strength = active.square() * (1 - occupied) * scale
        atoms = language.index_select(-1, self.indices)
        values = visual.index_select(-1, self.indices)
        delta = strength.unsqueeze(-1) * (visual_gain * values + prior_gain * atoms + bias)
        shift = atoms.logsumexp(-1, keepdim=True) - (atoms + delta).logsumexp(-1, keepdim=True)
        return torch.zeros_like(prior).index_copy(-1, self.indices, (delta + shift).to(prior.dtype))


class BondAffinity(nn.Module):
    width = 64
    channels = 24

    def __init__(self, image_width, nx, ny, symbols=None, *, continuation=None):
        super().__init__()
        self.nx, self.ny = nx, ny
        x, y = torch.linspace(-1, 1, nx), torch.linspace(-1, 1, ny)
        grid = torch.stack(torch.meshgrid(x, y, indexing='ij'), -1)
        self.register_buffer('positions', grid[None], persistent=False)
        self.input = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, self.width))
        self.context = nn.Sequential(
            *(SpatialBlock(self.width, dilation) for dilation in (1, 2, 4, 8, 4, 2, 1)),
            nn.GroupNorm(8, self.width),
            nn.Conv2d(self.width, self.width * 4, 1),
            nn.PixelShuffle(2),
            nn.GELU(),
        )
        self.output = nn.Conv2d(self.width, self.channels * 2 + 4, 1)
        self.gain = nn.Parameter(torch.ones(2))
        self.symbols = EndpointSymbols(image_width, symbols) if symbols is not None else None
        if continuation is not None and symbols is None:
            raise ValueError('Bond continuation requires endpoint symbols')
        self.continuation = continuation

    def project(self, features):
        image = self.input(ImageAtomPose.image_grid(features)).permute(0, 3, 1, 2)
        maps = self.output(self.context(image))
        grid = self.positions.expand(len(image), -1, -1, -1)
        outputs = F.grid_sample(maps.float(), grid, padding_mode='border', align_corners=False)
        query, key, offset, active, trace = outputs.flatten(2).transpose(1, 2).split(
            (self.channels, self.channels, 2, 1, 1), -1
        )
        xy = grid.flatten(1, 2)
        destination = xy + offset
        query = torch.cat((query / math.sqrt(self.channels), destination, torch.ones_like(active)), -1)
        key = torch.cat((key, 32 * xy, active - 16 * xy.square().sum(-1, keepdim=True)), -1)
        return query, key.transpose(1, 2), active, destination, trace

    def encode(self, features):
        query, key, active, _, _ = self.project(features)
        encoded = torch.cat((query, active.sigmoid()), -1), key
        if self.symbols is None:
            return encoded
        grid = self.positions.expand(len(features), -1, -1, -1)
        return *encoded, self.symbols.sample(features, grid)

    def forward(self, logits, tokens, cells, valid, weights, scale, start, anchors, key, values=None,
                *, symbol_bias=None):
        visits = anchors.gather(1, cells.unsqueeze(-1).expand(-1, -1, anchors.size(-1)))
        mass = weights * valid[:, None]
        context = torch.bmm(mass, visits.to(mass.dtype))
        current = valid[:, -context.size(1):, None]
        if self.symbols is not None:
            context = torch.where(current, visits[:, -context.size(1):].to(context.dtype), context)
        scores = torch.bmm(context[..., :-1], key.to(context.dtype)).float()
        scores = scores - scores.amax(-1, keepdim=True)
        seen = scores.gather(2, cells[:, None].expand(-1, scores.size(1), -1))
        steps = torch.arange(cells.size(1), device=cells.device)
        past = steps <= steps[-scores.size(1):, None]
        occupied = seen.masked_fill(~(past & valid[:, None]), -torch.inf).amax(-1, keepdim=True).exp()
        strength = context[..., -1:].float().square() * (1 - occupied) * scale
        symbols = logits[..., :start]
        if self.symbols is not None:
            attention = scores.softmax(-1)
            evidence = self.symbols(attention, values)
            symbols = symbols + (strength * current * evidence).to(logits.dtype)
        actions = symbols if symbol_bias is None else symbols + symbol_bias
        if self.continuation is not None:
            state = torch.cat((context[..., -1:], occupied, attention.amax(-1, keepdim=True),
                               scale.expand_as(occupied)), -1)
            actions = actions + current * self.continuation(symbols, evidence, state, actions)
        logits = torch.cat((actions, logits[..., start:]), -1)
        grid = scores.clamp_min(-16).unflatten(-1, (self.nx, self.ny))
        return refine_coordinates(logits, tokens, grid, strength * self.gain, start)
