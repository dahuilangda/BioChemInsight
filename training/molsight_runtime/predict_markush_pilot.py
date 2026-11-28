import json
from hashlib import file_digest
from pathlib import Path

from glyph.markush.inference import MarkushPredictor

from score_markush_pilot import read_jsonl


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def predict_panel(
    panel: Path,
    image_root: Path,
    checkpoint: Path,
    base_model: Path,
    output: Path,
) -> None:
    adapter = checkpoint / "adapter_model.safetensors"
    base_weights = sorted(base_model.glob("*.safetensors"))
    if not base_weights:
        raise FileNotFoundError(f"No base model weights in {base_model}")
    sources = {
        "panel": _digest(panel),
        "adapter": _digest(adapter),
        "base_weights": {path.name: _digest(path) for path in base_weights},
    }
    model = MarkushPredictor(checkpoint=checkpoint, base_model=base_model)
    rows = read_jsonl(panel)
    with output.open("x", buffering=1) as stream:
        for start in range(0, len(rows), 2):
            batch = rows[start : start + 2]
            paths = [image_root / row["image"] for row in batch]
            hashes = [_digest(path) for path in paths]
            predictions = model.predict_many(paths, batch_size=2)
            for row, checksum, prediction in zip(batch, hashes, predictions, strict=True):
                print(
                    json.dumps({
                        "id": str(row["id"]),
                        "image_sha256": checksum,
                        "prediction": prediction.cxsmiles or "",
                    }),
                    file=stream,
                )
    sources["predictions"] = _digest(output)
    with output.with_suffix(".sources.json").open("x") as stream:
        json.dump(sources, stream, indent=2)
        stream.write("\n")
