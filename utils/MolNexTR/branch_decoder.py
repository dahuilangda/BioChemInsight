import torch
from torch import nn


class BranchDecoder(nn.Module):
    def __init__(self, symbols, hidden, context, side):
        super().__init__()
        width = 192
        cells = side ** 2
        self.context = nn.LayerNorm(context)
        self.local = nn.Sequential(
            nn.Linear(context + 3 * cells, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
        )
        self.remaining = nn.Linear(width, cells + 4)
        self.action = nn.Sequential(
            nn.Linear(width + 4 + hidden + symbols, width), nn.SiLU(),
            nn.Linear(width, symbols),
        )
        nn.init.zeros_(self.action[-1].weight)
        nn.init.zeros_(self.action[-1].bias)

    def forward(self, context, bonds, visited, hidden, logits):
        features = torch.cat((self.context(context), bonds, visited, bonds * visited), -1)
        local = self.local(features)
        estimate = self.remaining(local)
        counts = estimate[..., :4].softmax(-1)
        state = torch.cat((local, counts, hidden, logits.softmax(-1)), -1)
        return self.action(state), estimate


def branch_inputs(neighborhood, image, cells, seen):
    features, field = image
    window, valid = neighborhood.window(cells)
    bonds = neighborhood.bonds(field, cells, window).sigmoid() * valid
    visited = seen.gather(-1, window).clamp_max(1) * valid
    context = features.gather(1, cells.unsqueeze(-1).expand(-1, -1, features.size(-1)))
    return context, bonds, visited
