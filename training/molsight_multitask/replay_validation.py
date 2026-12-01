import argparse
import json
import os
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from pathlib import Path
from types import SimpleNamespace

import torch

from fit import evaluate, runtime_signature, validation_indices
from molsight.checkpoint import load_parameters, model_state
from molsight.evaluation import aggregate
from molsight.model import MolsightModel
from molsight.prepared import PreparedDataset, file_hash
from molsight.tokenizer import CharTokenizer


def replay_validation(
    checkpoint_path: Path, peptide_tags: Path, device: torch.device, *, progress=None, journal: Path | None = None,
) -> dict:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    plan = checkpoint["plan"]
    if plan["schema_version"] != "molsight_chemical_multitask_v1":
        raise ValueError("Expected a joint training checkpoint")
    config = plan["experiment"]
    if file_hash(peptide_tags) != plan["peptide_tags_sha256"]:
        raise ValueError("Peptide tags differ from the checkpoint")
    dataset = PreparedDataset(config["manifest"], "validation", max_len=config["max_len"])
    if dataset.manifest_sha256 != plan["manifest_sha256"]:
        raise ValueError("Validation manifest differs from the checkpoint")
    vocabulary = dataset.specification["vocabulary"]
    tokenizer = CharTokenizer(vocabulary)
    if file_hash(vocabulary) != plan["vocabulary_sha256"] or tokenizer.stoi != checkpoint["vocabulary"]:
        raise ValueError("Vocabulary differs from the checkpoint")
    limits = {"complete": 128, "peptide": 192}
    selected, metadata = validation_indices(
        dataset, {domain: limits.get(domain, 64) for domain in config["weights"]}, peptide_tags
    )
    if selected != checkpoint["validation_indices"]:
        raise ValueError("Validation cohort differs from the checkpoint")

    model = MolsightModel(SimpleNamespace(**plan["configuration"]), tokenizer)
    load_parameters(
        model, model_state(checkpoint), source_vocabulary=checkpoint["vocabulary"],
        target_vocabulary=tokenizer.stoi,
    )
    model.requires_grad_(False).eval().to(device)
    batch_size = config["eval_batch_size"]
    encode_individually = config.get("eval_encode_individually", False)
    runtime = runtime_signature()
    checkpoint_sha256 = file_hash(checkpoint_path)
    completed = []
    on_batch = None
    if journal is not None:
        provenance = {
            "checkpoint_sha256": checkpoint_sha256,
            "runtime": runtime,
            "replay_sha256": file_hash(Path(__file__)),
            "cublas_workspace": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "device": str(device),
            "batch_size": batch_size,
            "encode_individually": encode_individually,
        }
        if device.type == "cuda":
            provenance["gpu"] = torch.cuda.get_device_name(device)
        if journal.exists():
            saved = json.loads(journal.read_text(encoding="utf-8"))
            if saved["provenance"] != provenance:
                raise ValueError("Validation journal provenance differs")
            completed = saved["records"]

        def save_batch(rows):
            completed.extend(rows)
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=journal.parent, delete=False,
            ) as stream:
                temporary = Path(stream.name)
                try:
                    json.dump({"provenance": provenance, "records": completed}, stream)
                    stream.close()
                    temporary.replace(journal)
                finally:
                    temporary.unlink(missing_ok=True)

        on_batch = save_batch
    started = perf_counter()
    metrics, rows = evaluate(
        model, dataset, selected, metadata, device=device, rank=0, world_size=1,
        batch_size=batch_size, precision="fp32", encode_individually=encode_individually,
        progress=progress, completed=completed, on_batch=on_batch,
    )
    baseline = checkpoint["baseline"]
    regression = None
    if baseline:
        regression = any(
            metrics[domain]["resolved_exact"]
            < baseline[domain]["resolved_exact"] - config["retention_tolerance"]
            for domain in config["retention_domains"]
        )
    expected_sources = plan["runtime"]["sources"]
    actual_sources = runtime["sources"]
    source_differences = sorted(
        key for key in expected_sources.keys() | actual_sources.keys()
        if expected_sources.get(key) != actual_sources.get(key)
    )
    return {
        "checkpoint_sha256": checkpoint_sha256,
        "update": checkpoint["update"],
        "runtime": runtime,
        "runtime_source_differences": source_differences,
        "seconds": perf_counter() - started,
        "device": str(device),
        "world_size": 1,
        "training_world_size": plan["world_size"],
        "precision": "fp32",
        "batch_size": batch_size,
        "encode_individually": encode_individually,
        "metrics": metrics,
        "records": rows,
        "peptide_strata": aggregate(rows, group_by="peptide_stratum"),
        "input_resolutions": aggregate(rows, group_by="input_size"),
        "retention_regression": regression,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay validation for a joint training checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--peptide-tags", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda:0"))
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Report path already exists")
    if args.journal is not None and args.journal.resolve() == args.out.resolve():
        parser.error("Journal and report paths must differ")
    next_report = 32

    def progress(done, total):
        nonlocal next_report
        if done >= next_report or done == total:
            print(json.dumps({"evaluated": done, "total": total}), file=sys.stderr, flush=True)
            next_report = done + 32

    report = replay_validation(args.checkpoint, args.peptide_tags, args.device, progress=progress, journal=args.journal)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
