import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from molsight.checkpoint import load_parameters, model_configuration, model_state
from molsight.model import MolsightModel
from molsight.prepared import PreparedDataset, file_hash
from molsight.routed_helm import DOMAINS, pool_features
from molsight.tokenizer import CharTokenizer


def load_encoder(checkpoint, vocabulary, device):
    payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    tokenizer = CharTokenizer(vocabulary)
    if payload["vocabulary"] != tokenizer.stoi:
        raise ValueError("Router vocabulary must match the checkpoint")
    config = SimpleNamespace(**payload["plan"]["configuration"])
    state = model_state(payload)
    if any(
        getattr(config, key) != value
        for key, value in model_configuration(state).items()
    ):
        raise ValueError("Checkpoint architecture differs from its recorded plan")
    config.compile_layers = False
    config.use_checkpoint = False
    model = MolsightModel(config, tokenizer)
    load_parameters(model, state)
    return model.requires_grad_(False).eval().to(device)


def select(dataset, per_domain):
    dataset._open()
    rows = dataset.table.select(
        ["category", "component", "record_key", "input_size"]
    ).to_pylist()
    counts, seen, buckets = Counter(), set(), defaultdict(list)
    for index in sorted(range(len(rows)), key=lambda i: rows[i]["record_key"]):
        row = rows[index]
        label = row["category"]
        if (
            label not in DOMAINS
            or row["component"] in seen
            or counts[label] >= per_domain
        ):
            continue
        counts[label] += 1
        seen.add(row["component"])
        buckets[row["input_size"]].append((index, label, row["record_key"]))
    if any(counts[label] != per_domain for label in DOMAINS):
        raise ValueError("Insufficient disjoint routing examples")
    return buckets, seen


@torch.inference_mode()
def collect(model, dataset, buckets, device, batch_size):
    features, labels, keys = [], [], []
    for group in buckets.values():
        for start in range(0, len(group), batch_size):
            batch = group[start : start + batch_size]
            images = torch.stack([dataset[i]["image"] for i, _, _ in batch]).to(device)
            features.append(
                pool_features(model, model.get_image_features(images)).float().cpu()
            )
            labels.extend(DOMAINS.index(label) for _, label, _ in batch)
            keys.extend(key for _, _, key in batch)
    return torch.cat(features), torch.tensor(labels), keys


def run(args):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = load_encoder(args.checkpoint, args.vocab, args.device)
    train = PreparedDataset(args.manifest, "train")
    val = PreparedDataset(args.manifest, "validation")
    train_buckets, train_components = select(train, args.train_per_domain)
    val_buckets, val_components = select(val, args.validation_per_domain)
    if train_components & val_components:
        raise ValueError("Router cohorts share a component")
    x, y, train_keys = collect(
        model, train, train_buckets, args.device, args.batch_size
    )
    z, labels, validation_keys = collect(
        model, val, val_buckets, args.device, args.batch_size
    )
    x, y, z = x.clone(), y.clone(), z.clone()
    mean, scale = x.mean(dim=0), x.std(dim=0).clamp_min(1e-4)
    x, z = (x - mean) / scale, (z - mean) / scale
    head = torch.nn.Linear(x.shape[1], len(DOMAINS))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01, weight_decay=0.1)
    for _ in range(100):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(head(x), y).backward()
        optimizer.step()
    with torch.inference_mode():
        scores = head(z).softmax(dim=-1)
    peptide = scores[:, DOMAINS.index("peptide")]
    report = {
        "checkpoint_sha256": file_hash(args.checkpoint),
        "manifest_sha256": train.manifest_sha256,
        "train_keys": train_keys,
        "threshold": args.threshold,
        "predictions": [
            {"record_key": key, "category": DOMAINS[label], "peptide_score": score}
            for key, label, score in zip(
                validation_keys, labels.tolist(), peptide.tolist(), strict=True
            )
        ],
        "routed": {
            domain: int(((labels == index) & (peptide >= args.threshold)).sum())
            for index, domain in enumerate(DOMAINS)
        },
        "validation_per_domain": args.validation_per_domain,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    torch.save(
        {
            "model": head.state_dict(),
            "mean": mean,
            "scale": scale,
            "domains": DOMAINS,
            "checkpoint_sha256": report["checkpoint_sha256"],
            "threshold": args.threshold,
        },
        args.out / "router.pth",
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["routed"]))


def main():
    parser = argparse.ArgumentParser()
    for name in ("manifest", "checkpoint", "vocab", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-per-domain", type=int, default=128)
    parser.add_argument("--validation-per-domain", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()
    if (
        min(args.train_per_domain, args.validation_per_domain, args.batch_size) < 1
        or not 0 < args.threshold < 1
    ):
        parser.error(
            "Positive sample counts and a threshold between zero and one are required"
        )
    run(args)


if __name__ == "__main__":
    main()
