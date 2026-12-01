import argparse
import hashlib
import json
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

PROMPT = (
    "Extract the Markush structure from this patent image.\n"
    "Do not include an Sg section unless the source image explicitly shows a "
    "repeating group or polymer bracket.\n"
    "Target format: return <markush><cxsmi>...</cxsmi><stable>...</stable></markush>; "
    "the <cxsmi> value must use cxsmiles_opt."
)


def reply(record):
    print(json.dumps(record, ensure_ascii=False), flush=True)


def image_path(value: object) -> Path:
    if not isinstance(value, str) or not Path(value).is_file():
        raise ValueError("Image not found")
    return Path(value).resolve()


def recognize(request, predictor, parser, *, batch_size=2):
    if not isinstance(request, dict):
        raise TypeError("Expected a JSON object")
    if "image_paths" not in request:
        path = image_path(request.get("image_path"))
        with redirect_stdout(sys.stderr):
            prediction = predictor.predict(path)
        return format_prediction(prediction, parser)
    files = request["image_paths"]
    if "image_path" in request or not isinstance(files, list) or not files:
        raise ValueError("Expected a nonempty image_paths list or one image_path")
    paths = [image_path(value) for value in files]
    with redirect_stdout(sys.stderr):
        predictions = predictor.predict_many(paths, batch_size=batch_size)
    results = [
        {"image_path": file, **format_prediction(prediction, parser)}
        for file, prediction in zip(files, predictions, strict=True)
    ]
    return {"ok": all(row["ok"] for row in results), "results": results}


def format_prediction(prediction, parser):
    try:
        document = parser(prediction.cxsmiles)
    except ValueError:
        document = None
    has_markush = document is not None and any(
        kind in {"a", "r", "rc", "sgroup", "repeat", "variation"}
        for kind, _ in document.semantic_labels
    )
    result = {
        "ok": has_markush,
        "parse_success": document is not None,
        "cxsmiles": prediction.cxsmiles,
        "stable": prediction.stable,
        "raw": prediction.raw,
    }
    if document is None:
        result["error"] = "Prediction is not parseable"
    elif not has_markush:
        result["error"] = "No supported Markush annotations in prediction"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    adapter = args.adapter.resolve()
    base = args.base_model.resolve()
    weights = adapter / "adapter_model.safetensors"
    adapter_config = adapter / "adapter_config.json"
    base_config = base / "config.json"
    if not all(path.is_file() for path in (weights, adapter_config, base_config)):
        parser.error("Expected local adapter and base-model directories")
    if min(args.max_new_tokens, args.batch_size) < 1:
        parser.error("--max-new-tokens and --batch-size must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    runtime = Path(__file__).resolve().parents[1] / "training" / "molsight_runtime"
    sys.path.insert(0, str(runtime))
    with redirect_stdout(sys.stderr):
        from glyph.markush.inference import MarkushPredictor
        from molsight.structure import parse_structure

        predictor = MarkushPredictor(
            checkpoint=adapter,
            base_model=base,
            device=args.device,
            prompt=PROMPT,
            max_new_tokens=args.max_new_tokens,
        ).load()
    with weights.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    reply(
        {
            "event": "ready",
            "runtime": "markushglyph",
            "adapter_sha256": checksum,
            "base_model": str(base),
            "device": args.device,
            "max_new_tokens": args.max_new_tokens,
            "batch_size": args.batch_size,
        }
    )
    for line in sys.stdin:
        try:
            result = recognize(
                json.loads(line), predictor, parse_structure, batch_size=args.batch_size
            )
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            result = {"ok": False, "error": str(exc)}
        reply(result)


if __name__ == "__main__":
    main()
