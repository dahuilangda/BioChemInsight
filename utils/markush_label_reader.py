from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_LABEL_CROP_FRACTION = 0.12
_LABEL_GRID_CELL = 160
_LABEL_GRID_COLUMNS = 6


def crop_label_windows(image, points, frac: float = _LABEL_CROP_FRACTION):
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    if image is None or getattr(image, "size", 0) == 0:
        return []
    height, width = image.shape[:2]
    half = int(max(height, width) * frac) or 8
    crops = []
    for point in points or []:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            crops.append(None)
            continue
        cx, cy = int(x * width), int(y * height)
        x1, x2 = max(0, cx - half), min(width, cx + half)
        y1, y2 = max(0, cy - half), min(height, cy + half)
        crop = image[y1:y2, x1:x2]
        crops.append(crop if crop.size else None)
    return crops


def build_label_grid(crops, cell: int = _LABEL_GRID_CELL, columns: int = _LABEL_GRID_COLUMNS):
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    valid = [(index + 1, crop) for index, crop in enumerate(crops or []) if crop is not None]
    if not valid:
        return None
    rows = (len(valid) + columns - 1) // columns
    grid = np.full((rows * cell, columns * cell, 3), 255, dtype=np.uint8)
    for slot, (number, crop) in enumerate(valid):
        row, col = divmod(slot, columns)
        resized = cv2.resize(crop, (cell, cell), interpolation=cv2.INTER_CUBIC)
        grid[row * cell:(row + 1) * cell, col * cell:(col + 1) * cell] = resized
        cv2.putText(grid, str(number), (col * cell + 4, row * cell + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    return grid


def build_label_read_prompt(count: int, known_labels=None) -> str:
    known = ', '.join(known_labels) if known_labels else '(unrestricted)'
    return (
        f"The image is a grid of {count} numbered crops. Each crop shows one "
        "attachment point of a chemical structure with a superscript R-group "
        "label next to it (for example R1, R2, R31, R52). Read the label in "
        "EACH numbered crop. Transcribe exactly the number shown — do not "
        "guess from position or frequency. "
        f"Plausible labels in this document: {known}. "
        'Return JSON {"labels": [{"cell": 1, "label": "R1"}]} for every cell; '
        'use "unknown" when no label is legible.'
    )


def parse_label_read_payload(response_text: str) -> dict:
    import json
    import re
    text = str(response_text or '').strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        payload = json.loads(match.group(0))
    labels = payload.get("labels")
    if not isinstance(labels, list):
        raise ValueError("label read payload has invalid labels array")
    out = {}
    for item in labels:
        if not isinstance(item, dict):
            continue
        try:
            cell = int(item.get("cell"))
        except (TypeError, ValueError):
            continue
        label = str(item.get("label") or "").strip()
        out[cell] = label
    return {"labels": out}


def dummy_points_from_raw(raw: Any):
    points, indices = [], []
    for index, atom in enumerate(raw.get("atom_sets") or []):
        if not isinstance(atom, dict):
            continue
        if "*" not in str(atom.get("atom_symbol") or ""):
            continue
        coord = atom.get("coords")
        if isinstance(coord, (list, tuple)) and len(coord) >= 2:
            try:
                points.append([float(coord[0]), float(coord[1])])
                indices.append(index)
            except (TypeError, ValueError):
                continue
    return points, indices


def normalize_label_number(label) -> int | None:
    import re
    digits = re.findall(r"\d+", str(label or ""))
    return int(digits[0]) if digits else None


def rewrite_dummy_isotopes(smiles: str, numbers) -> str:
    import re
    if not smiles:
        return smiles
    ordered = list(numbers or [])

    def _sub(match):
        try:
            number = next(iterator)
        except StopIteration:
            return match.group(0)
        if number is None:
            return match.group(0)
        return f"[{int(number)}*]"

    if re.search(r"(?<!\d)\*", str(smiles)):
        return str(smiles)
    iterator = iter(ordered)
    return re.sub(r"\[\d+\*\]", _sub, str(smiles))


def labels_to_numbers(labels: dict, count: int) -> list:
    return [normalize_label_number(labels.get(slot)) for slot in range(count)]


class LabelReaderCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class LabelReaderDigitHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 256),
                                   nn.ReLU(), nn.Dropout(0.3))
        self.head_magnitude = nn.Linear(256, 2)
        self.head_units = nn.Linear(256, 10)
        self.head_tens = nn.Linear(256, 10)

    def forward(self, x):
        features = self.trunk(self.features(x))
        return {
            "magnitude": self.head_magnitude(features),
            "units": self.head_units(features),
            "tens": self.head_tens(features),
        }


def _load_label_reader(checkpoint_path):
    import torch
    checkpoint = torch.load(checkpoint_path, map_location="cpu",
                            weights_only=False)
    arch = checkpoint.get("arch")
    if arch == "label_reader_cnn_v2":
        model = LabelReaderDigitHead()
        model.load_state_dict(checkpoint["state_dict"])
        return model, "digit_head"
    classes = checkpoint["classes"]
    model = LabelReaderCNN(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    return model, classes


def _predict_number(model, crop_gray):
    import cv2
    import numpy as np
    import torch
    resized = cv2.resize(crop_gray, (64, 64)).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(1)
    with torch.no_grad():
        out = model(tensor)
    magnitude = int(out["magnitude"].argmax(1))
    units = int(out["units"].argmax(1))
    tens = int(out["tens"].argmax(1))
    if magnitude == 0:
        return units if units > 0 else None
    return tens * 10 + units


def read_labels_with_classifier(image, points, checkpoint_path,
                                window: int = 96):
    import torch

    import cv2
    import numpy as np

    if image is None or getattr(image, "size", 0) == 0 or not points:
        return {"labels": {}, "cells": len(points or [])}
    model, arch = _load_label_reader(checkpoint_path)
    classes = None
    if arch != "digit_head":
        classes = arch
    model.eval()

    def _read_crop(crop_gray):
        if arch == "digit_head":
            return _predict_number(model, crop_gray)
        resized = cv2.resize(crop_gray, (64, 64)).astype(np.float32) / 255.0
        tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(1)
        with torch.no_grad():
            probabilities = torch.softmax(model(tensor), dim=1)[0]
        conf, cls = probabilities.max(0)
        number = classes[int(cls)]
        return number if conf >= 0.6 else None

    height, width = image.shape[:2]
    half = window
    offsets = [(0, 0), (0.30, -0.25), (0.35, 0.05), (0.0, -0.30), (-0.15, -0.15)]
    slot_numbers = {}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for slot, point in enumerate(points):
        try:
            cx = int(float(point[0]) * width)
            cy = int(float(point[1]) * height)
        except (TypeError, ValueError, IndexError):
            continue
        votes: dict[int, int] = {}
        for ox_frac, oy_frac in offsets:
            ox = int(ox_frac * window)
            oy = int(oy_frac * window)
            x1 = max(0, min(width - 2, cx + ox - half))
            y1 = max(0, min(height - 2, cy + oy - half))
            x2 = max(x1 + 2, min(width, x1 + 2 * half))
            y2 = max(y1 + 2, min(height, y1 + 2 * half))
            crop = gray[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            number = _read_crop(crop)
            if number is not None:
                votes[number] = votes.get(number, 0) + 1
        if not votes:
            continue
        best_number, count = max(votes.items(), key=lambda kv: kv[1])
        if count >= 2:
            slot_numbers[slot] = best_number
    return {"labels": slot_numbers, "cells": len(points)}


def read_labels_for_points(image, points, known_labels=None,
                           vision_read_fn=None, audit_path=None):
    crops = crop_label_windows(image, points)
    grid = build_label_grid(crops)
    if grid is None:
        return {"labels": {}, "cells": 0}
    if vision_read_fn is None:
        from utils.llm_utils import run_vision_json_task
        def vision_read_fn(image_file, prompt, audit_path=None, metadata=None):
            return run_vision_json_task(
                task_name="read_markush_labels_grid",
                image_file=image_file,
                prompt=prompt,
                parser=parse_label_read_payload,
                audit_path=audit_path,
                metadata=metadata,
            )
    import os
    import tempfile
    handle, path = tempfile.mkstemp(suffix="_label_grid.png")
    os.close(handle)
    try:
        import cv2
        if not cv2.imwrite(path, grid):
            return {"labels": {}, "cells": len(crops)}
        try:
            payload = vision_read_fn(
                path,
                build_label_read_prompt(sum(1 for c in crops if c is not None),
                                        known_labels),
                audit_path=audit_path,
                metadata={"source": "label_offload_reader", "cells": len(crops)},
            )
        except Exception:
            return {"labels": {}, "cells": len(crops)}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    labels = {}
    for cell, label in (payload.get("labels") or {}).items():
        index = int(cell) - 1
        if 0 <= index < len(crops) and label and label.lower() != "unknown":
            labels[index] = label
    return {"labels": labels, "cells": len(crops)}
