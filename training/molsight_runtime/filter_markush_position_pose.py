from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def position_residuals(row: dict) -> list[float | None]:
    path = Path(row["image_path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image hash differs for {path}")
    with Image.open(io.BytesIO(data)) as image:
        gray = np.asarray(image.convert("L"))
    height, width = gray.shape
    distance = cv2.distanceTransform((gray >= 230).astype(np.uint8), cv2.DIST_L2, 5)
    coords = np.asarray(row["normalized_image_coords"]) * [width - 1, height - 1]
    virtual = {anchor for anchor, _ in row["positions"]}
    edges = np.asarray([(a, b) for a, b, _ in row["bonds"] if a not in virtual and b not in virtual])
    if not len(edges):
        return [None] * len(row["positions"])
    start, end = coords[edges].transpose(1, 0, 2)
    scale = float(np.median(np.linalg.norm(end - start, axis=1)))
    if scale <= 0:
        raise ValueError(f"Degenerate bond lengths for {path}")
    weights = np.linspace(0.23, 0.77, 7)[None, :, None]
    points = start[:, None] * (1 - weights) + end[:, None] * weights
    x, y = np.rint(points).astype(np.intp).transpose(2, 0, 1)
    residuals = np.quantile(distance[y, x], 0.75, axis=1) / scale
    scores = np.full(len(coords), np.inf)
    np.minimum.at(scores, edges[:, 0], residuals)
    np.minimum.at(scores, edges[:, 1], residuals)
    results = []
    for _, candidates in row["positions"]:
        candidate_edges = np.isin(edges, candidates).all(axis=1)
        edge_score = np.max(residuals[candidate_edges], initial=0.0)
        score = float(max(np.max(scores[candidates]), edge_score))
        results.append(score if np.isfinite(score) else None)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-residual", type=float, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.max_residual) or args.max_residual <= 0:
        parser.error("--max-residual must be positive and finite")
    with args.source.open(encoding="utf-8") as source, args.output.open("x", encoding="utf-8") as output:
        for line in source:
            row = json.loads(line)
            residuals = position_residuals(row)
            row["position_pose_residuals"] = residuals
            row["position_pose_accepted"] = [
                score is not None and score <= args.max_residual for score in residuals
            ]
            print(json.dumps(row), file=output)


if __name__ == "__main__":
    main()
