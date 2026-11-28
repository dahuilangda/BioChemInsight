import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch
from fit_peptide_router import load_encoder
from molsight.benchmark_formats import compare
from molsight.helm_targets import load_helm_library
from molsight.inference import predict_images
from molsight.prepared import ImageReader, file_hash
from molsight.routed_helm import RoutedHelm


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    router = torch.load(args.router, map_location="cpu", weights_only=True)
    general_hash = file_hash(args.general)
    if router["checkpoint_sha256"] != general_hash:
        raise ValueError("Router was fitted to a different general checkpoint")
    general = load_encoder(args.general, args.vocab, args.device)
    specialist = load_encoder(args.specialist, args.vocab, args.device)
    specialist.max_len = args.max_helm_len
    library = load_helm_library(args.helm_library)
    recognizer = RoutedHelm(general, specialist, router, library=library)
    reader = ImageReader()
    rows = []
    groups = defaultdict(Counter)
    for path in args.pairs:
        for pair in json.loads(path.read_bytes()):
            images = reader(pair, pair["input_size"]).unsqueeze(0).to(args.device)
            baseline = predict_images(general, images)
            routed = recognizer.predict(images)[0]
            before = compare(
                pair["SMILES"], baseline["smiles"][0], prediction_format="bracket-r"
            )
            after = compare(
                pair["SMILES"], routed["smiles"], prediction_format="bracket-r"
            )
            group = pair["panel_group"]
            rows.append(
                {
                    "record_key": pair["record_key"],
                    "group": group,
                    "route": routed,
                    "general": baseline["smiles"][0],
                    "general_scores": before,
                    "routed_scores": after,
                }
            )
            counts = groups[group]
            counts["records"] += 1
            counts["sent_to_specialist"] += (
                routed["peptide_score"] >= router["threshold"]
            )
            counts["accepted_helm"] += routed["source"] == "helm"
            counts["general_exact"] += before["resolved_exact"]
            counts["routed_exact"] += after["resolved_exact"]
    if not rows or len({row["record_key"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct nonempty evaluation records")
    report = {
        "general_sha256": general_hash,
        "specialist_sha256": file_hash(args.specialist),
        "router_sha256": file_hash(args.router),
        "input_sha256": {str(path): file_hash(path) for path in args.pairs},
        "threshold": router["threshold"],
        "max_helm_len": args.max_helm_len,
        "helm_library_digest": library.digest,
        "groups": groups,
        "records": rows,
    }
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(groups))


def main():
    parser = argparse.ArgumentParser()
    for name in ("general", "specialist", "router", "vocab", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pairs", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-helm-len", type=int, default=256)
    parser.add_argument("--helm-library", help="PeptideCore library snapshot path or builtin:extended")
    args = parser.parse_args()
    if args.max_helm_len < 2:
        parser.error("HELM decode length must include termination")
    run(args)


if __name__ == "__main__":
    main()
