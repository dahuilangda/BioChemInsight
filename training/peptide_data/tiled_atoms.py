import torch
from torch.nn import functional as F


def tiled_atom_peaks(model, image: torch.Tensor, whole_image_peaks: torch.Tensor) -> torch.Tensor:
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-2] != image.shape[-1]:
        raise ValueError("Expected a single square model input")
    if whole_image_peaks.ndim != 3 or whole_image_peaks.shape[0] != 1 or whole_image_peaks.shape[-1] != 2:
        raise ValueError("Expected normalized atom positions for a single image")
    size = image.shape[-1]
    window = round(size * 0.625)
    suggestions = []
    for top in (0, size - window):
        for left in (0, size - window):
            crop = image[:, :, top:top + window, left:left + window]
            upscaled = F.interpolate(crop, size=(size, size), mode="bilinear", align_corners=False)
            points, scores = model.head.peaks(model.encode(upscaled))
            for (x, y), score in zip(points[0].tolist(), scores.tolist(), strict=True):
                if score < 0.5:
                    continue
                if not (0.09 if left else 0) <= x <= (1 if left else 0.91):
                    continue
                if not (0.09 if top else 0) <= y <= (1 if top else 0.91):
                    continue
                suggestions.append((score, (x * window + left) / size, (y * window + top) / size))
    accumulated = whole_image_peaks[0].tolist()
    added = []
    for _, x, y in sorted(suggestions, reverse=True):
        if not any((x - a) ** 2 + (y - b) ** 2 < 0.006 ** 2 for a, b in accumulated):
            point = [x, y]
            accumulated.append(point)
            added.append(point)
    if not added:
        return whole_image_peaks
    return torch.cat((whole_image_peaks, whole_image_peaks.new_tensor(added).unsqueeze(0)), dim=1)
