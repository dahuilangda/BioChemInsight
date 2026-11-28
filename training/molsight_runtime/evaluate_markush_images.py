import argparse
import hashlib
import io
import json
from pathlib import Path

import torch
from fit_peptide_router import load_encoder
from molsight.benchmark_formats import compare
from molsight.inference import predict_images
from molsight.prepared import ImageReader, file_hash
from molsight.structure import StructureError
from PIL import Image


def read_panel(path, root):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError("Expected nonempty Markush panel with unique IDs")
    for row in rows:
        path = (root / row["image"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Panel image path escapes dataset root")
        payload = path.read_bytes()
        yield row, path, hashlib.sha256(payload).hexdigest(), payload


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    model = load_encoder(args.checkpoint, args.vocab, args.device)
    model.max_len = args.max_len
    reader = ImageReader()
    panel = list(read_panel(args.panel, args.root.resolve()))
    results = []
    for start in range(0, len(panel), args.batch_size):
        batch = panel[start : start + args.batch_size]
        images = torch.stack(
            [
                reader(
                    {"file_path": str(path), "image_sha256": checksum},
                    args.input_size,
                )
                for row, path, checksum, _ in batch
            ]
        ).to(args.device)
        predictions = predict_images(model, images)
        for (row, _, checksum, payload), prediction, terminated in zip(
            batch, predictions["smiles"], predictions["terminated"], strict=True
        ):
            gold = row["cxsmiles_standard"]
            try:
                scores = compare(gold, prediction, prediction_format="bracket-r")
                supported = True
            except StructureError:
                scores, supported = {}, False
            results.append(
                {
                    "id": str(row["id"]),
                    "image_sha256": checksum,
                    "image_dimensions": Image.open(io.BytesIO(payload)).size,
                    "gold": gold,
                    "prediction": prediction,
                    "terminated": terminated,
                    "gold_supported": supported,
                    **scores,
                }
            )
        if len(results) % 20 < args.batch_size or len(results) == len(panel):
            print(
                json.dumps({"completed": len(results), "total": len(panel)}), flush=True
            )
    report = {
        "panel_sha256": file_hash(args.panel),
        "checkpoint_sha256": file_hash(args.checkpoint),
        "vocabulary_sha256": file_hash(args.vocab),
        "input_size": args.input_size,
        "max_len": args.max_len,
        "gold_supported": sum(row["gold_supported"] for row in results),
        "literal_exact": sum(row.get("literal_exact", False) for row in results),
        "records": len(results),
        "rows": results,
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser()
    for key in ("checkpoint", "vocab", "panel", "root", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.input_size, args.max_len, args.batch_size) < 1:
        parser.error("Image, decoding and batch sizes must be positive")
    run(args)


if __name__ == "__main__":
    main()
