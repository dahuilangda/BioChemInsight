import numpy as np
from scipy.optimize import linear_sum_assignment


def decode_backbone_ports(probabilities: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    scores = np.asarray(probabilities, dtype=float)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("Expected a square matrix of directed link probabilities")
    if not 0 <= threshold <= 1 or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Link probabilities and acceptance threshold must be in [0, 1]")
    size = len(scores)
    gain = np.zeros((size, 2 * size))
    gain[:, :size] = scores - threshold
    np.fill_diagonal(gain[:, :size], -1.)
    source, target = linear_sum_assignment(gain, maximize=True)
    return [(int(i), int(j)) for i, j in zip(source, target, strict=True) if j < size and gain[i, j] > 0]
