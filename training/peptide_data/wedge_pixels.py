import numpy as np
from scipy.ndimage import map_coordinates


def wedge_class(ink, start, end):
    delta = end - start
    length = np.linalg.norm(delta)
    if length < 16:
        return 0
    normal = np.array([-delta[1], delta[0]]) / length
    positions = np.linspace(0.15, 0.85, 71)
    offsets = np.linspace(-0.115, 0.115, 47) * length
    grid = start + positions[:, None, None] * delta + offsets[None, :, None] * normal
    pixels = map_coordinates(ink, grid[..., ::-1].transpose(2, 0, 1), order=1)
    widths = (pixels > 0.5).sum(axis=1) * (0.23 / 46)
    profile = [np.quantile(values, 0.8) for values in np.array_split(widths, 3)]
    reverse = profile[0] > profile[2]
    narrow, middle, broad = profile[::-1] if reverse else profile
    if broad < 0.075 or broad - narrow < 0.045 or not narrow < middle < broad:
        return 0
    missing = np.mean(widths < 0.005)
    if missing < 0.12:
        return 7 if reverse else 5
    if 0.25 < missing < 0.80:
        return 8 if reverse else 6
    return 0


def apply_wedge_pixels(ink, points, states, *, shorten_labelled_end: bool = False):
    points = np.asarray(points, dtype=np.float32) * ink.shape[::-1]
    logits = states["joint_bonds"].clone()
    choices = logits[0].argmax(-1).cpu().numpy()
    assigned = np.any((choices == 5) | (choices == 6), axis=1)
    elements = states["elements"][0].argmax(-1).cpu().numpy()
    np.fill_diagonal(choices, 0)
    degree = np.count_nonzero(choices, axis=1)
    eligible = (
        (elements == 6)
        & ((degree == 3) | (degree == 4))
        & ~np.any((choices >= 2) & (choices <= 4), axis=1)
        & ~assigned
    )
    rows, columns = np.where(
        np.triu(choices == 1, k=1) & (eligible[:, None] | eligible)
    )
    candidates = {}
    for row, column in zip(rows, columns, strict=True):
        kind = wedge_class(ink, points[row], points[column])
        if not kind and shorten_labelled_end:
            for start, end, direction in ((row, column, 5), (column, row, 7)):
                if not eligible[start] or elements[end] in (0, 1, 6):
                    continue
                origin = points[start]
                delta = points[end] - origin
                if all(
                    wedge_class(ink, origin, origin + fraction * delta) == 5
                    for fraction in (0.70, 0.80)
                ):
                    kind = direction
                    break
        apex = row if kind in (5, 6) else column
        if kind and eligible[apex]:
            candidates.setdefault(apex, []).append((row, column, kind))
    for proposals in candidates.values():
        if len(proposals) != 1:
            continue
        row, column, kind = proposals[0]
        opposite = {5: 7, 6: 8, 7: 5, 8: 6}[kind]
        logits[0, row, column, kind] = logits[0, row, column].max() + 1
        logits[0, column, row, opposite] = logits[0, column, row].max() + 1
    return {**states, "joint_bonds": logits}
