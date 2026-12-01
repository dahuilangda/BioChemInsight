from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from train_markush_label_ocr import LabelReader, decode, load


def evaluate(
    clean: Path, decoded: Path, training: Path, checkpoint: Path, device: str
) -> dict:
    with clean.open(encoding="utf-8") as stream:
        clean_rows = [json.loads(line) for line in stream]
    with decoded.open(encoding="utf-8") as stream:
        decoded_rows = [json.loads(line) for line in stream]
    for first, second in zip(clean_rows, decoded_rows, strict=True):
        if {k: v for k, v in first.items() if k != "bbox"} != {k: v for k, v in second.items() if k != "bbox"}:
            raise ValueError("Paired crops differ outside their bounding boxes")
    with training.open(encoding="utf-8") as stream:
        seen = {json.loads(line)["label"] for line in stream}
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    alphabet = state["alphabet"]
    reader = LabelReader(len(alphabet) + 1).to(device).eval()
    reader.load_state_dict(state["model"], strict=True)
    predictions = {}
    with torch.inference_mode():
        for mode, path in (("clean", clean), ("decoded", decoded)):
            images, _ = load(path)
            predictions[mode] = [
                decode(tokens, alphabet)
                for batch in images.split(64)
                for tokens in reader(batch.to(device)).argmax(-1).tolist()
            ]
    totals = Counter()
    rows = []
    for row, clean_text, decoded_text in zip(
        clean_rows, predictions["clean"], predictions["decoded"], strict=True
    ):
        label = row["label"]
        group = "seen" if label in seen else "unseen"
        totals.update({
            group: 1,
            f"{group}_clean": int(clean_text == label),
            f"{group}_decoded": int(decoded_text == label),
        })
        rows.append({
            "source_id": row["source_id"],
            "atom_index": row["atom_index"],
            "label": label,
            "clean_prediction": clean_text,
            "decoded_prediction": decoded_text,
        })
    return {"totals": dict(totals), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("clean", "decoded", "training", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = evaluate(args.clean, args.decoded, args.training, args.checkpoint, args.device)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result["totals"]))


if __name__ == "__main__":
    main()
