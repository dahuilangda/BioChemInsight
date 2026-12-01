import json
from fcntl import LOCK_EX, LOCK_NB, flock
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
    rows = read_jsonl(panel)
    journal = output.with_suffix(".run.json")
    completed_path = output.with_suffix(".sources.json")
    with journal.open("a+") as entry:
        flock(entry, LOCK_EX | LOCK_NB)
        entry.seek(0)
        recorded = entry.read()
        if recorded:
            if json.loads(recorded) != sources:
                raise ValueError("Prediction inputs or checkpoint changed since the original run")
        elif output.exists():
            raise ValueError("Existing predictions have no matching run record")
        else:
            json.dump(sources, entry, indent=2)
            entry.write("\n")
            entry.flush()

        content = output.read_bytes() if output.exists() else b""
        last_newline = content.rfind(b"\n") + 1
        saved = [json.loads(line) for line in content[:last_newline].splitlines()]
        if len(saved) > len(rows):
            raise ValueError("Saved predictions exceed the evaluation panel")
        for row, prediction in zip(rows, saved):
            if (
                prediction["id"] != str(row["id"])
                or prediction["image_sha256"] != _digest(image_root / row["image"])
            ):
                raise ValueError("Saved predictions do not match the evaluation prefix")
        if completed_path.exists():
            if len(saved) != len(rows) or last_newline != len(content):
                raise ValueError("Completed predictions do not cover the evaluation panel")
            finished = {**sources, "predictions": _digest(output)}
            if json.loads(completed_path.read_bytes()) != finished:
                raise ValueError("Completed prediction data changed")
            return
        if last_newline != len(content):
            with output.open("r+b") as stream:
                stream.truncate(last_newline)

        start_at = len(saved)
        with output.open("a", buffering=1) as stream:
            if start_at < len(rows):
                model = MarkushPredictor(checkpoint=checkpoint, base_model=base_model)
                for start in range(start_at - start_at % 2, len(rows), 2):
                    batch = rows[start : start + 2]
                    paths = [image_root / row["image"] for row in batch]
                    hashes = [_digest(path) for path in paths]
                    predictions = model.predict_many(paths, batch_size=2)
                    for offset, (row, checksum, prediction) in enumerate(
                        zip(batch, hashes, predictions, strict=True)
                    ):
                        if start + offset < start_at:
                            continue
                        print(
                            json.dumps({
                                "id": str(row["id"]),
                                "image_sha256": checksum,
                                "prediction": prediction.cxsmiles or "",
                            }),
                            file=stream,
                        )
        sources["predictions"] = _digest(output)
        pending = completed_path.with_suffix(".tmp")
        with pending.open("w") as stream:
            json.dump(sources, stream, indent=2)
            stream.write("\n")
        pending.replace(completed_path)
