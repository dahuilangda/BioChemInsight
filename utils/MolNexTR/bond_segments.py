import torch
from torch import nn
from torch.nn import functional as F


class BondSegmentHead(nn.Module):
    def __init__(self, image_width: int, neighbors: int):
        super().__init__()
        self.neighbors = neighbors
        channels = 32
        fractions = torch.linspace(0.2, 0.8, 5)
        width = channels * len(fractions) + 2
        self.image_projection = nn.Conv2d(image_width, channels, 1)
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 7))
        self.register_buffer('fractions', fractions, persistent=False)
        nn.init.zeros_(self.classifier[-1].weight)
        nn.init.zeros_(self.classifier[-1].bias)

    def forward(self, logits: torch.Tensor, image: torch.Tensor, points: torch.Tensor,
                valid: torch.Tensor) -> torch.Tensor:
        batch, atoms, _, labels = logits.shape
        count = min(self.neighbors, atoms)
        if count <= 0:
            return logits
        valid = valid.squeeze(-1)
        distance = torch.cdist(points.float(), points.float())
        pair_valid = valid.unsqueeze(1) & valid.unsqueeze(2)
        pair_valid &= ~torch.eye(atoms, device=points.device, dtype=torch.bool)
        neighbors = distance.masked_fill(~pair_valid, torch.inf).topk(count, largest=False).indices
        active = pair_valid.gather(2, neighbors)

        other = points[torch.arange(batch, device=points.device)[:, None, None], neighbors]
        start = points.unsqueeze(2)
        deltas = other - start
        fractions = self.fractions.to(dtype=points.dtype)
        samples = start.unsqueeze(3) + deltas.unsqueeze(3) * fractions[None, None, None, :, None]
        grid = samples.reshape(batch, atoms * count, len(fractions), 2).mul(2).sub(1)
        features = F.grid_sample(self.image_projection(image), grid, padding_mode='border', align_corners=False)
        features = features.permute(0, 2, 3, 1).reshape(batch, atoms, count, -1)
        residual = self.classifier(torch.cat((features, deltas), dim=-1)).to(logits.dtype)
        indices = neighbors.unsqueeze(-1).expand(-1, -1, -1, labels)
        return logits.scatter_add(2, indices, residual.masked_fill(~active.unsqueeze(-1), 0))
