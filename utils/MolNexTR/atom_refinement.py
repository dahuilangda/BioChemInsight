import torch
from torch import nn
from torch.nn import functional as F

from .graph_density import GraphDensity, density_scale
from .image_pose import ImageAtomPose


def bond_geometry(points, logits, valid):
    probability = logits.float().softmax(1)[:, 1:]
    incoming = probability[:, [0, 1, 2, 3, 5, 4]].transpose(2, 3)
    weights = (probability + incoming) * .5
    pairs = valid[:, :, None] & valid[:, None, :]
    pairs.diagonal(dim1=1, dim2=2).fill_(False)
    weights = weights * pairs[:, None]
    delta = points[:, None] - points[:, :, None]
    direction = delta * torch.rsqrt(1 + delta.square().sum(-1, keepdim=True))
    x, y = direction.unbind(-1)
    moments = torch.stack((torch.ones_like(x), x, y, x * y, x.square(), y.square()), -1)
    return torch.einsum('bcij,bijk->bick', weights, moments).flatten(2)


class AtomRefinement(nn.Module):
    def __init__(self, width, image_width, bins, *, density_scaled=False, decay=0.):
        super().__init__()
        self.decay = decay
        self.density_scaled = density_scaled
        self.scale = bins - 1
        axis = torch.arange(-2, 3)
        self.register_buffer('offsets', torch.cartesian_prod(axis, axis).flip(-1), persistent=False)
        self.visual = nn.Sequential(nn.LayerNorm(image_width), nn.Linear(image_width, 32))
        self.patch = nn.Sequential(nn.Linear(25 * 32, width), nn.GELU(), nn.LayerNorm(width))
        self.output = nn.Sequential(
            nn.Linear(2 * width + 36 + 2, width), nn.GELU(), nn.Linear(width, 2),
        )
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, hidden, indices, image, points, scores):
        indices = indices.to(hidden.device)
        valid = indices > 0
        atoms = hidden.gather(1, indices[..., None].expand(-1, -1, hidden.size(-1)))
        grid = self.visual(ImageAtomPose.image_grid(image)).permute(0, 3, 1, 2).float()
        dimensions = points.new_tensor(grid.shape[-2:][::-1])
        cell = points * dimensions
        center = cell.floor() + .5
        locations = (center[:, :, None] + self.offsets) * 2 / dimensions - 1
        pixels = F.grid_sample(grid, locations, align_corners=False).transpose(1, 2).flatten(2)
        geometry = bond_geometry(points * self.scale, scores, valid)
        features = torch.cat((atoms, self.patch(pixels), geometry, cell - center), dim=-1)
        residual = self.output(features).float().tanh() * valid.unsqueeze(-1)
        if self.density_scaled:
            patches = grid.size(-2) * grid.size(-1) // GraphDensity.stride ** 2
            residual = residual * density_scale(valid.sum(1)[:, None, None], patches, self.decay)
        return (points + residual / self.scale).clamp(0, 1)
