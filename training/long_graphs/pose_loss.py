import torch
from torch.nn import functional as F

RADIUS = 1.5


def cell_targets(points, side):
    x, y = (points * side).clamp(0, side - 1e-4).unbind(-1)
    cells = (y.floor() * side + x.floor()).long()
    row, column = cells.divide(side, rounding_mode='floor'), cells.remainder(side)
    axis = torch.arange(side, device=points.device, dtype=points.dtype)
    near = (axis[None, None, :, None] - row[:, :, None, None]).square() + (axis[None, None, None, :] - column[:, :, None, None]).square()
    return cells, torch.exp(-near / (2 * RADIUS ** 2))


def offset_targets(points, side):
    return points * side - (points * side).floor() - .5


def pose_loss(scores, offset, points, side):
    _cells, near = cell_targets(points, side)
    valid = scores.flatten(2).isfinite().all(-1)
    total = valid.sum().clamp_min(1)
    logp = scores.float().flatten(2).masked_fill(~valid[:, :, None], 0.).log_softmax(-1)
    target = near.flatten(2) / near.flatten(2).sum(-1, keepdim=True)
    cell = -((target * logp).sum(-1) * valid).sum() / total
    if offset is None:
        return cell, cell, scores.sum() * 0.
    error = F.smooth_l1_loss(offset.float().tanh() * .5, offset_targets(points, side), reduction='none').sum(-1)
    regression = (error * valid).sum() / total
    return cell + regression, cell, regression


class PoseAccuracy:
    def __init__(self, side):
        self.side = side
        self.errors = []

    def update(self, points, cells, offset):
        with torch.no_grad():
            predicted = torch.stack((cells.remainder(self.side), cells.divide(self.side, rounding_mode='floor')), -1)
            predicted = predicted.float() + .5 + (offset.float().tanh() * .5 if offset is not None else 0.)
            self.errors.append((predicted - points * self.side).norm(dim=-1).flatten())

    def compute(self):
        error = torch.cat(self.errors) if self.errors else torch.zeros(0)
        report = {f'within_{t}': float((error <= t).float().mean()) if error.numel() else 0. for t in (1, 2, 4)}
        report.update({'median': float(error.median()) if error.numel() else 0.,
                       'mean': float(error.mean()) if error.numel() else 0.})
        return report
