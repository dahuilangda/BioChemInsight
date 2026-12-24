import math

import torch
from torch import nn
from torch.nn import functional as F

from .atom_pointer import atom_cells, refine_coordinates
from .bond_affinity import BondAffinity, BondContinuation
from .image_pose import ImageAtomPose


def coverage_features(valid, total, steps):
    count = valid.float().cumsum(1)[:, -steps:, None]
    return torch.cat((count.log1p() - total.log1p(), (total - count).asinh()), -1)


def displacement_bias(logits, anchors, weights):
    bins = (logits.size(-1) + 1) // 2
    mass = weights.new_zeros(*weights.shape[:2], bins)
    mass.scatter_add_(2, anchors[:, None].expand_as(weights), weights)
    windows = logits.unfold(-1, bins, 1)
    return (mass.flip(-1).unsqueeze(-1) * windows).sum(-2)


class BondForecast(nn.Module):
    kinds = 7

    def __init__(self, width, channels, nx, ny):
        super().__init__()
        self.ny = ny
        self.sizes = self.kinds, 2 * nx - 1, 2 * ny - 1
        self.predict = nn.Sequential(
            nn.Linear(width + channels, width), nn.GELU(), nn.Linear(width, sum(self.sizes))
        )
        self.gain = nn.Parameter(torch.tensor(.25))

    def forward(self, query, cells, weights):
        kind, dx, dy = self.predict(query).split(self.sizes, -1)
        x = displacement_bias(dx, cells // self.ny, weights)
        y = displacement_bias(dy, cells % self.ny, weights)
        return self.gain * x, self.gain * y, (kind, dx, dy)


class AtomTransition(nn.Module):
    channels = 64
    max_lag = 64

    def __init__(self, tokenizer, width, image_width, *, adaptive=False, coverage=False, forecast=False,
                 affinity=False, endpoint_symbols=False, continuation=False):
        super().__init__()
        self.start = tokenizer.offset
        self.nx, self.ny = tokenizer.maxx, tokenizer.maxy
        size = self.channels
        self.image = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, size))
        self.local = nn.Sequential(
            nn.Conv2d(size, size, 3, padding=1), nn.GELU(), nn.Conv2d(size, size, 3, padding=1)
        )
        self.column = nn.Parameter(torch.randn(size, self.nx, 1) * .1)
        self.row = nn.Parameter(torch.randn(size, 1, self.ny) * .1)
        self.root = nn.Parameter(torch.zeros(size))
        self.parent_query = nn.Linear(width, size + self.max_lag + 1)
        self.cell_query = nn.Sequential(
            nn.Linear(width + size, width), nn.GELU(), nn.Linear(width, size + self.nx + self.ny)
        )
        self.prior_weight = nn.Parameter(torch.tensor(.25))
        if coverage and not adaptive:
            raise ValueError('Coverage requires adaptive transitions')
        inputs = width + 3 * size + (2 if coverage else 0)
        if forecast:
            inputs += BondForecast.kinds
        self.coordinates = nn.Linear(inputs, 2) if coverage else None
        if coverage:
            nn.init.zeros_(self.coordinates.weight)
            nn.init.zeros_(self.coordinates.bias)
        self.visual_norm = nn.LayerNorm(3 * size) if adaptive else None
        self.strength = nn.Linear(inputs + 1, 2) if adaptive else None
        self.output = nn.Sequential(
            nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, self.start + width)
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)
        self.forecast = BondForecast(width, size, self.nx, self.ny) if forecast else None
        self.affinity = None
        if affinity:
            self.affinity = BondAffinity(
                image_width, self.nx, self.ny, self.start if endpoint_symbols else None,
                continuation=BondContinuation(tokenizer) if continuation else None,
            )

    def project(self, features, positions):
        local = self.image(ImageAtomPose.image_grid(features)).permute(0, 3, 1, 2)
        values = F.grid_sample(self.local(local).float(), positions.expand(len(local), -1, -1, -1),
                               padding_mode='border', align_corners=False)
        return (values + self.column + self.row).flatten(2).to(local.dtype)

    def parents(self, hidden, tokens, image):
        cells, valid = atom_cells(tokens, self.start, self.nx, self.ny)
        visits = image.transpose(1, 2).gather(1, cells[..., None].expand(-1, -1, self.channels))
        visits = torch.where(valid[..., None], visits, self.root.to(visits.dtype))
        steps = torch.arange(tokens.size(1), device=tokens.device)
        lag = steps[-hidden.size(1):, None] - steps
        allowed = (valid | steps.eq(0))[:, None] & lag.ge(0)
        query, bias = self.parent_query(hidden).split((self.channels, self.max_lag + 1), -1)
        scores = torch.bmm(query, visits.transpose(1, 2)) / math.sqrt(self.channels)
        scores = scores + bias.gather(2, lag.clamp(0, self.max_lag).expand_as(scores))
        scores = scores.masked_fill(~allowed, -torch.inf)
        weights = scores.softmax(-1)
        context = torch.bmm(weights, visits)
        return scores, context, visits[:, -hidden.size(1):], cells, valid, weights

    def forward(self, logits, hidden, tokens, image, prior, scale, total=None, attenuation=None, *affinity):
        parents, context, current, cells, valid, weights = self.parents(hidden, tokens, image)
        state = torch.cat((hidden, context), -1)
        query, x, y = self.cell_query(state).split((self.channels, self.nx, self.ny), -1)
        if self.forecast is not None:
            dx, dy, forecast = self.forecast(state, cells, weights * valid[:, None])
            x, y = x + dx, y + dy
        scores = torch.bmm(query, image) / math.sqrt(self.channels)
        scores = scores + (x.unsqueeze(-1) + y.unsqueeze(-2)).flatten(2)
        scores = scores + self.prior_weight * prior.flatten(2)
        visual = torch.bmm(scores.softmax(-1).to(image.dtype), image.transpose(1, 2))
        evidence = torch.cat((context, current, visual), -1)
        if self.visual_norm is not None:
            evidence = self.visual_norm(evidence)
        features = torch.cat((hidden, evidence), -1)
        if self.forecast is not None:
            features = torch.cat((features, forecast[0].softmax(-1).to(features.dtype)), -1)
        if self.coordinates is not None:
            progress = coverage_features(valid, total, hidden.size(1))
            features = torch.cat((features, progress.to(features.dtype)), -1)
            gains = self.coordinates(features).float().tanh() * scale
            logits = refine_coordinates(logits, tokens, scores.view_as(prior), gains, self.start)
        symbol_scale = bond_scale = scale
        if self.strength is not None:
            density = scale.expand(-1, hidden.size(1), -1)
            gains = self.strength(torch.cat((features, density), -1))
            if self.coordinates is not None:
                gains = gains + scale.clamp_min(1e-12).log()
            gains = gains.sigmoid().float()
            if attenuation is not None:
                gains = gains * attenuation
            symbol_scale, bond_scale = gains.chunk(2, -1)
        symbols, bonds = self.output(features).split((self.start, hidden.size(-1)), -1)
        bias = (symbols * symbol_scale).to(logits.dtype)
        if self.affinity is not None:
            updated = self.affinity(logits, tokens, cells, valid, weights, scale, self.start, *affinity,
                                    symbol_bias=bias)
        else:
            updated = torch.cat((logits[..., :self.start] + bias, logits[..., self.start:]), -1)
        result = updated, hidden + (bonds * bond_scale).to(hidden.dtype), parents, scores
        return (*result, forecast) if self.forecast is not None else result
