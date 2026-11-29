from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from score_predicted_markush_anchors import read_rows


def summarize(values: list[float]) -> dict:
    if not values:
        return {"atoms": 0}
    return {"atoms": len(values), "p25_median_p75": np.quantile(values, [0.25, 0.5, 0.75]).tolist()}


def audit(folder: Path) -> dict:
    raw_errors = []
    aligned_errors = []
    anchor_errors = []
    aligned_anchor_errors = []
    rows = []
    for clean, decoded in zip(
        read_rows(folder / "matched_clean.jsonl"),
        read_rows(folder / "matched_decoded.jsonl"),
        strict=True,
    ):
        if any(clean[key] != decoded[key] for key in ("source_id", "image_sha256", "positions", "bonds")):
            raise ValueError("Coordinate rows differ in source or graph")
        with Image.open(clean["image_path"]) as im:
            dims = np.asarray(im.size)
        reference = np.asarray(clean["normalized_image_coords"]) * dims
        observed = np.asarray(decoded["normalized_image_coords"]) * dims
        edges = np.asarray([edge[:2] for edge in clean["bonds"]])
        lengths = np.linalg.norm(reference[edges[:, 0]] - reference[edges[:, 1]], axis=1)
        scale = float(np.median(lengths))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Invalid reference bond scale for {clean['source_id']}")
        coefficients = np.array([
            np.linalg.lstsq(
                np.column_stack((observed[:, dim], np.ones(len(observed)))), reference[:, dim], rcond=None
            )[0]
            for dim in range(2)
        ])
        aligned = observed * coefficients[:, 0] + coefficients[:, 1]
        raw = np.linalg.norm(reference - observed, axis=1) / scale
        residual = np.linalg.norm(reference - aligned, axis=1) / scale
        anchors = sorted({anchor for anchor, _ in clean["positions"]})
        raw_errors.extend(raw.tolist())
        aligned_errors.extend(residual.tolist())
        anchor_errors.extend(raw[anchors].tolist())
        aligned_anchor_errors.extend(residual[anchors].tolist())
        rows.append({
            "source_id": clean["source_id"],
            "fit_scale": coefficients[:, 0].tolist(),
            "fit_translation_pixels": coefficients[:, 1].tolist(),
            "median_error": float(np.median(raw)),
            "median_aligned_error": float(np.median(residual)),
        })
    return {
        "raw": summarize(raw_errors),
        "fit_with_reference": summarize(aligned_errors),
        "raw_virtual_anchors": summarize(anchor_errors),
        "fit_virtual_anchors_with_reference": summarize(aligned_anchor_errors),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.folder)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}))


if __name__ == "__main__":
    main()
