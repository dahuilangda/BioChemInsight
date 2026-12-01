"""Measure layout acceptance and runtime on fixed molecular inputs."""

import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from rdkit import rdBase
from threadpoolctl import threadpool_info, threadpool_limits

import cyclopeptide2d
from cyclopeptide2d import depict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=350)
    parser.add_argument("--budget", type=float, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--blas-threads", type=int, default=1, help="BLAS threads per process")
    parser.add_argument("--require-cuda", action="store_true", help="Fail if any run uses no CUDA layers")
    args = parser.parse_args()
    if args.repeats < 1 or args.maxiter < 1 or args.budget <= 0:
        parser.error("Repeats, iterations and budget must be positive")
    if args.blas_threads < 1:
        parser.error("BLAS threads must be positive")
    cases = json.loads(args.cases.read_text())
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Cases require unique identifiers")
    directory = Path(cyclopeptide2d.__file__).parent
    sources = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.glob("*.py"))
    }
    result = {
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "rdkit": rdBase.rdkitVersion,
        },
        "source_directory": str(directory),
        "sources": sources,
        "maxiter": args.maxiter,
        "requested_device": args.device,
        "budget_seconds": args.budget,
        "repeats": args.repeats,
        "records": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.blas_threads, user_api="blas"):
        result["blas_threads"] = args.blas_threads
        result["blas_backends"] = [
            {key: item[key] for key in ("internal_api", "version", "num_threads")}
            for item in threadpool_info() if item["user_api"] == "blas"
        ]
        for case in cases:
            runs = []
            for repeat in range(args.repeats):
                start = time.monotonic()
                layout = depict(
                    case["smiles"],
                    seed=case.get("seed", 0),
                    maxiter=args.maxiter,
                    time_budget=args.budget,
                    device=args.device,
                )
                runs.append(
                    {
                        "repeat": repeat,
                        "seconds": time.monotonic() - start,
                        "accepted": layout.accepted,
                        "report": layout.report,
                    }
                )
            result["records"].append({"case": case, "runs": runs})
            print(
                json.dumps(
                    {
                        "id": case["id"],
                        "accepted": [run["accepted"] for run in runs],
                        "seconds": [run["seconds"] for run in runs],
                    }
                ),
                flush=True,
            )
            args.out.write_text(json.dumps(result, indent=2) + "\n")
    result["sources_unchanged"] = all(
        hashlib.sha256((directory / name).read_bytes()).hexdigest() == value
        for name, value in sources.items()
    )
    timings = [run["seconds"] for record in result["records"] for run in record["runs"]]
    devices = Counter(
        run["report"].get("search_device", "unknown")
        for record in result["records"] for run in record["runs"]
    )
    accelerated = sum(
        run["report"].get("accelerated_search_layers", 0) > 0
        for record in result["records"] for run in record["runs"]
    )
    result["summary"] = {
        "cases": len(cases),
        "runs": len(timings),
        "accepted_runs": sum(
            run["accepted"] for record in result["records"] for run in record["runs"]
        ),
        "search_devices": dict(devices),
        "accelerated_runs": accelerated,
        "median_seconds": float(np.median(timings)),
        "p95_seconds": float(np.percentile(timings, 95)),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if args.require_cuda and accelerated != len(timings):
        parser.exit(1, f"CUDA search ran in {accelerated}/{len(timings)} layouts\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
