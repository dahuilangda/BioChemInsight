from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.MolNexTR.confidence import STATISTICS, logit, rotate_page, same_structure

ORIGINAL = "original"
PAGE_TYPES = ("complete", "labelled")
THRESHOLDS = (0.9, 0.92, 0.95, 0.98)
REPLACEMENT_EDGES = (0.3, 0.5, 0.7)
EDGES = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0001)
BONDS = {"single": 1, "double": 2, "triple": 3, "aromatic": 4, "solid wedge": 5, "dashed wedge": 6}


def file_digest(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def angle_in_degrees(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def load_gold(path, molscribe):
    import pandas as pd

    sys.path.insert(0, str(molscribe))
    from molscribe.evaluate import Validation

    targets = pd.read_csv(path)
    if "file_path" not in targets.columns or targets["file_path"].isna().any():
        raise ValueError(f"{path} needs a file_path on every row")
    gold = Validation(targets)
    if gold.numbered is None and gold.converted is None:
        raise ValueError(f"{path} has no gold graphs to score against")
    return gold, targets


def page_record(gold, path, index, view, output):
    from molscribe.evaluate import bond_matrix

    stats = output.get("decode_statistics")
    read = ""
    if stats is not None:
        atoms = output["atom_sets"]
        edges = [(*bond["endpoints"], BONDS[bond["bond_type"]]) for bond in output["bond_sets"]]
        graph = ([tuple(atom["coords"]) for atom in atoms], [atom["atom_symbol"] for atom in atoms],
                 bond_matrix(edges, len(atoms)))
        page = gold.printed[index] if gold.printed is not None else ()
        read = gold._reading(graph, page, numbered=gold.numbered is not None)
    target = (gold.numbered or gold.converted).smiles[index]
    return {"path": path, "view": view, "decoded": stats is not None, "right": stats is not None and read == target,
            "smiles": output.get("predicted_smiles") or "", "stats": stats}


def record(args):
    import cv2
    import torch
    from utils.MolNexTR.model import MolnextrModel

    gold, targets = load_gold(args.csv, args.molscribe)
    model = MolnextrModel(args.checkpoint, device=torch.device(args.device))
    model.max_inference_batch_size = 1
    views = list(dict.fromkeys((ORIGINAL, *args.views.split(","))))
    pages = list(range(len(targets)))[args.shard::args.parts]
    paths = [str(path) for path in targets["file_path"].tolist()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w") as stream:
        stream.write(json.dumps({"header": True, "checkpoint_sha256": file_digest(args.checkpoint),
                                 "decode_batch": 1, "views": views}) + "\n")
        for done, index in enumerate(pages, 1):
            image = cv2.cvtColor(cv2.imread(paths[index]), cv2.COLOR_BGR2RGB)
            for view in views:
                output = model.predict_images(
                    [image if view == ORIGINAL else rotate_page(image, float(view))],
                    return_atoms_bonds=True, return_confidence=True, return_statistics=True)[0]
                stream.write(json.dumps(page_record(gold, paths[index], index, view, output)) + "\n")
            stream.flush()
            print(f"{done}/{len(pages)}", flush=True)


def load_pages(paths, checkpoint, views=(ORIGINAL,)):
    digest, pages = file_digest(checkpoint), {}
    for path in paths:
        with Path(path).open() as stream:
            first = stream.readline()
            if not first:
                raise ValueError(f"{path} is empty")
            header = json.loads(first)
            if not header.get("header"):
                raise ValueError(f"{path} starts without a recording header")
            if header.get("checkpoint_sha256") != digest:
                raise ValueError("every recording must come from the checkpoint being fitted")
            if header.get("decode_batch") != 1:
                raise ValueError(f"{path} was recorded {header.get('decode_batch')} pages per decoder call")
            missing = [view for view in views if view not in header.get("views", ())]
            if missing:
                raise ValueError(f"{path} was recorded without the views {missing}")
            for line in stream:
                item = json.loads(line)
                if item.get("header"):
                    raise ValueError(f"{path} holds a second recording header")
                page = pages.setdefault(item["path"], {"path": item["path"], "views": {}})
                if item["view"] in page["views"]:
                    raise ValueError(f"{path} records {item['path']} twice")
                page["views"][item["view"]] = item
    incomplete = [page["path"] for page in pages.values() if any(view not in page["views"] for view in views)]
    if incomplete:
        raise ValueError(f"{len(incomplete)} pages are recorded without the views {list(views)}, e.g. {incomplete[0]}")
    return list(pages.values())


def decoded(pages):
    return [row for page in pages for row in page["views"].values() if row["decoded"]]


def features(rows):
    return np.asarray([[row["stats"][name] for name in STATISTICS] for row in rows], dtype=np.float64)


def page_type(page):
    origin = page["views"].get(ORIGINAL)
    if origin is None or not origin["decoded"]:
        return "complete"
    return "labelled" if origin["stats"]["labels"] > 0 else "complete"


def stage_one(kind, seed=0):
    layer = MLPClassifier(hidden_layer_sizes=(32,), activation="tanh", alpha=1e-3, max_iter=400,
                          early_stopping=True, n_iter_no_change=15, random_state=seed) if kind == "mlp" \
        else LogisticRegression(C=1.0, max_iter=5000)
    return make_pipeline(StandardScaler(), layer)


def stage_two():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def scored(model, rows):
    if not rows:
        return {}
    return {(row["path"], row["view"]): float(value)
            for row, value in zip(rows, model.predict_proba(features(rows))[:, 1])}


def out_of_fold(pages, kind, network_seed=0):
    train = [page for page in pages if page["views"].get(ORIGINAL, {}).get("decoded")]
    target = np.array([page["views"][ORIGINAL]["right"] for page in train])
    scores = {}
    for seen, held in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(train)), target):
        part = decoded([train[i] for i in seen])
        model = stage_one(kind, network_seed).fit(features(part), np.array([row["right"] for row in part]))
        scores.update(scored(model, decoded([train[i] for i in held])))
    return scores


def cascade_row(page, scores, angles):
    origin = page["views"][ORIGINAL]
    row = [logit(scores.get((page["path"], ORIGINAL), 0.0))]
    for angle in angles:
        view = page["views"][angle]
        agrees = view["decoded"] and same_structure(origin["smiles"], view["smiles"])
        row += [logit(scores.get((page["path"], angle), 0.0)) if view["decoded"] else logit(0.0), float(agrees)]
    return row


def reviewable(page, angles):
    origin = page["views"].get(ORIGINAL)
    return origin is not None and origin["decoded"] and all(angle in page["views"] for angle in angles)


def views_overrule(page, angles):
    origin, first = page["views"][ORIGINAL], page["views"][angles[0]]
    return bool(origin["decoded"] and first["decoded"] and first["smiles"]) and not same_structure(
        origin["smiles"], first["smiles"]) and all(
        page["views"][angle]["decoded"] and same_structure(first["smiles"], page["views"][angle]["smiles"])
        for angle in angles[1:])


def overridden(pages, score, reviewed, angles, below):
    return [index for index, page in enumerate(pages)
            if reviewed[index] and score[index] < below and views_overrule(page, angles)]


def replacement_rule(candidates, view_below):
    gains = {}
    for edge in (edge for edge in REPLACEMENT_EDGES if edge <= view_below):
        chosen = [(original, view) for value, original, view in candidates if value < edge]
        original, view = sum(right for right, _ in chosen), sum(right for _, right in chosen)
        gains[edge] = (view - original, len(chosen), view)
        print(json.dumps({"replacement_edge": edge, "replaced": len(chosen), "original_right": original,
                          "views_right": view, "net_gain": view - original}), flush=True)
    edge = max(gains, key=lambda value: gains[value][0]) if gains else None
    net, count, view = gains[edge] if gains else (0, 0, 0)
    rule = {"below": edge, "confidence": round(view / count, 4)} if net > 0 else None
    print(json.dumps({"replacement_rule": rule}), flush=True)
    return rule


def cascade(pages, scores, two, angles, below):
    first = np.array([scores.get((page["path"], ORIGINAL), 0.0) for page in pages])
    reviewed = np.array([two is not None and reviewable(page, angles) and first[index] < below
                        for index, page in enumerate(pages)])
    if reviewed.any():
        rows = [cascade_row(page, scores, angles) for index, page in enumerate(pages) if reviewed[index]]
        first[reviewed] = two.predict_proba(np.asarray(rows, dtype=np.float64))[:, 1]
    return first, reviewed


def plan(model):
    scaler, layer = model.steps[0][1], model.steps[1][1]
    head = {"center": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    if isinstance(layer, MLPClassifier):
        head["hidden"] = [[coef.T.tolist(), bias.tolist()] for coef, bias in zip(layer.coefs_[:-1], layer.intercepts_[:-1])]
        head["weight"], head["bias"] = layer.coefs_[-1].ravel().tolist(), float(layer.intercepts_[-1][0])
    else:
        head["hidden"], head["weight"], head["bias"] = [], layer.coef_[0].tolist(), float(layer.intercept_[0])
    return head


def auc(score, target):
    score, target = np.asarray(score, dtype=float), np.asarray(target, dtype=bool)
    if not target.any() or target.all():
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score):
        ranks[score == value] = ranks[score == value].mean()
    return float((ranks[target].sum() - target.sum() * (target.sum() + 1) / 2) / (target.sum() * (~target).sum()))


def operating(name, pages, score, reviewed, angles=(), rule=None):
    target = np.array([page["views"].get(ORIGINAL, {}).get("right", False) for page in pages], dtype=bool)
    chosen = overridden(pages, score, reviewed, angles, rule["below"]) if rule else []
    before = int(target[chosen].sum())
    after = int(sum(pages[index]["views"][angles[0]]["right"] for index in chosen))
    generator = np.random.default_rng(0)
    boots = [value for pick in (generator.integers(0, len(target), len(target)) for _ in range(200))
             if not math.isnan(value := auc(score[pick], target[pick]))]
    value = auc(score, target)
    line = {"set": name, "pages": int(len(target)), "exact": round(float(target.mean()), 4),
            "auc": None if math.isnan(value) else round(value, 4), "reviewed": round(float(reviewed.mean()), 4),
            "ci": [round(float(np.quantile(boots, 0.025)), 4), round(float(np.quantile(boots, 0.975)), 4)] if boots else None}
    line["kept"] = {str(threshold): [int((score >= threshold).sum()),
                                     round(float(target[score >= threshold].mean()), 4) if (score >= threshold).any() else None,
                                     int((~target & (score >= threshold)).sum())] for threshold in THRESHOLDS}
    if rule:
        line["replaced"] = [len(chosen), before, after]
        line["exact_after_replacement"] = round(float(target.mean()) + (after - before) / max(len(target), 1), 4)
    line["reliability"] = [
        [EDGES[index], EDGES[index + 1], int(((score >= EDGES[index]) & (score < EDGES[index + 1])).sum()),
         round(float(score[(score >= EDGES[index]) & (score < EDGES[index + 1])].mean()), 3),
         round(float(target[(score >= EDGES[index]) & (score < EDGES[index + 1])].mean()), 3)]
        for index in range(len(EDGES) - 1) if ((score >= EDGES[index]) & (score < EDGES[index + 1])).sum()]
    print(json.dumps(line), flush=True)


def fit_pages(pages, angles, kind, seed, below, name):
    outcomes = np.array([page["views"][ORIGINAL]["right"] for page in pages if page["views"].get(ORIGINAL, {}).get("decoded")])
    if outcomes.size == 0 or np.bincount(outcomes, minlength=2).min() < 5:
        raise ValueError(f"the decoded {name} pages hold fewer than five of one outcome")
    folds = out_of_fold(pages, kind, seed)
    rows = decoded(pages)
    model = stage_one(kind, seed).fit(features(rows), np.array([row["right"] for row in rows]))
    operating(f"train {name} stage one out of fold", pages, *cascade(pages, folds, None, angles, below))
    reviewed = [(page, page["views"][ORIGINAL]["right"]) for page in pages
                if reviewable(page, angles) and folds.get((page["path"], ORIGINAL), 0.0) < below]
    matrix = np.asarray([cascade_row(page, folds, angles) for page, _ in reviewed], dtype=np.float64)
    target = np.array([right for _, right in reviewed])
    if target.size == 0 or np.bincount(target, minlength=2).min() < 5:
        raise ValueError(f"the reviewed {name} pages hold fewer than five of one outcome")
    out = np.zeros(len(reviewed))
    for seen, held in StratifiedKFold(5, shuffle=True, random_state=1).split(matrix, target):
        out[held] = stage_two().fit(matrix[seen], target[seen]).predict_proba(matrix[held])[:, 1]
    operating(f"train {name} stage two out of fold", [page for page, _ in reviewed], out, np.ones(len(reviewed), dtype=bool))
    two = stage_two().fit(matrix, target)
    print(json.dumps({"page_type": name, "pages": len(pages), "reviewed_pages": len(reviewed),
                      "stage_two_coef": two.steps[1][1].coef_.round(4).tolist(),
                      "stage_two_intercept": float(two.steps[1][1].intercept_[0])}), flush=True)
    scores = {**folds, **{(page["path"], ORIGINAL): value for (page, _), value in zip(reviewed, out)}}
    cascade_scores = np.array([scores.get((page["path"], ORIGINAL), 0.0) for page in pages])
    reviewed_pages = np.array([page["path"] in {page_["path"] for page_, _ in reviewed} for page in pages])
    candidates = [(cascade_scores[index], pages[index]["views"][ORIGINAL]["right"], pages[index]["views"][angles[0]]["right"])
                  for index in overridden(pages, cascade_scores, reviewed_pages, angles, 1.0)]
    return model, two, candidates


def routed(pages, heads, angles, below):
    score, reviewed = np.zeros(len(pages)), np.zeros(len(pages), dtype=bool)
    for name, (model, two) in heads.items():
        index = [i for i, page in enumerate(pages) if page_type(page) == name]
        if index:
            part = [pages[i] for i in index]
            score[index], reviewed[index] = cascade(part, scored(model, decoded(part)), two, angles, below)
    return score, reviewed


def export(model, two):
    return {**plan(model), **{"view_" + key: value for key, value in plan(two).items()}}


def fit(args):
    angles = list(dict.fromkeys(args.views.split(",")))
    train = load_pages(args.records, args.checkpoint, (ORIGINAL, *angles))
    if not train:
        raise ValueError("the training recordings hold no pages")
    heads, candidates = {}, []
    for name in PAGE_TYPES:
        part = [page for page in train if page_type(page) == name]
        if not part:
            raise ValueError(f"the training recordings hold no {name} pages")
        model, two, found = fit_pages(part, angles, args.kind, args.seed, args.view_below, name)
        heads[name] = (model, two)
        candidates += found
    rule = replacement_rule(candidates, args.view_below)
    print(json.dumps({"train_pages": len(train), "train_decoded_rows": len(decoded(train)),
                      "train_row_exact": round(float(np.mean([row["right"] for row in decoded(train)])), 4)}), flush=True)
    for name, paths in args.eval:
        pages = load_pages(paths, args.checkpoint, (ORIGINAL, *angles))
        operating(f"{name} stage one", pages, *routed(pages, {key: (model, None) for key, (model, _) in heads.items()},
                                                      angles, args.view_below), angles=angles)
        operating(f"{name} cascade", pages, *routed(pages, heads, angles, args.view_below), angles=angles,
                  rule=rule)
    head = {"base_checkpoint_sha256": file_digest(args.checkpoint), "features": list(STATISTICS),
            "view_angles": [float(angle) for angle in angles], "view_below": args.view_below,
            **{name: export(model, two) for name, (model, two) in heads.items()}}
    if rule:
        head["view_replacement"] = rule
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(head))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    recorder = commands.add_parser("record")
    recorder.add_argument("--checkpoint", required=True)
    recorder.add_argument("--csv", required=True, help="page manifest with file_path, SMILES and the gold graph columns")
    recorder.add_argument("--out", required=True)
    recorder.add_argument("--molscribe", default=str(ROOT / "experiments/raster_to_coords/MolScribe"))
    recorder.add_argument("--views", default="17,-31", help="rotation angles decoded besides the page itself")
    recorder.add_argument("--shard", type=int, default=0)
    recorder.add_argument("--parts", type=int, default=1)
    recorder.add_argument("--device", default="cuda")
    recorder.set_defaults(run=record)
    fitter = commands.add_parser("fit")
    fitter.add_argument("--checkpoint", required=True)
    fitter.add_argument("--records", nargs="+", required=True)
    fitter.add_argument("--eval", action="append", default=[], metavar="NAME=RECORDING[,RECORDING...]")
    fitter.add_argument("--out", required=True)
    fitter.add_argument("--kind", choices=("logit", "mlp"), default="logit")
    fitter.add_argument("--seed", type=int, default=0)
    fitter.add_argument("--views", default="17,-31")
    fitter.add_argument("--view-below", type=float, default=0.98, help="stage one score under which the views are decoded")
    fitter.set_defaults(run=fit)
    args = parser.parse_args()
    angles = [angle.strip() for angle in args.views.split(",")]
    if any(not angle_in_degrees(angle) for angle in angles):
        parser.error("--views takes rotation angles in degrees such as 17,-31")
    args.views = ",".join(angles)
    if args.command == "fit":
        if any("=" not in item for item in args.eval):
            parser.error("--eval takes NAME=RECORDING")
        args.eval = [(item.split("=", 1)[0], item.split("=", 1)[1].split(",")) for item in args.eval]
    args.run(args)


if __name__ == "__main__":
    main()
