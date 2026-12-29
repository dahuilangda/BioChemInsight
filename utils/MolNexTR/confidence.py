from __future__ import annotations

import json
import math
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from rdkit import Chem, RDLogger

from .tokenization import EOS_ID, UNK_ID

RDLogger.DisableLog("rdApp.*")

TOKEN_CATEGORIES = ("symbol", "syntax", "coord")
STATISTICS = tuple(
    f"{category}_{stat}"
    for category in TOKEN_CATEGORIES
    for stat in ("n", "min", "mean", "q10", "low50", "low90")
) + (
    "margin_min", "margin_mean", "entropy_max", "entropy_mean", "labels",
    "n_atoms", "n_bonds", "issue_n", "valid", "fragments", "heavy", "rings", "dummies", "charged",
    "atom_min", "atom_mean", "atom_q10", "atom_q25", "bond_min", "bond_mean",
)


def is_label(symbol: str) -> bool:
    text = symbol[1:-1] if symbol.startswith("[") and symbol.endswith("]") else symbol
    if text in ("", "*"):
        return text == "*"
    try:
        return Chem.AtomFromSmiles(f"[{text}]") is None
    except Exception:
        return True


def token_category(token: int, tokenizer) -> str | None:
    if token == EOS_ID:
        return None
    if tokenizer.offset <= token < tokenizer.offset + tokenizer.maxx + tokenizer.maxy:
        return "coord"
    text = str(tokenizer.itos.get(token, ""))
    if text.isalpha() or text in ("*", "[", "]") or token == UNK_ID:
        return "symbol"
    return "syntax"


def spread(values) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": len(values),
        "min": float(values.min()) if len(values) else 1.0,
        "mean": float(values.mean()) if len(values) else 1.0,
        "q10": float(np.quantile(values, 0.1)) if len(values) else 1.0,
        "low50": int((values < 0.5).sum()),
        "low90": int((values < 0.9).sum()),
    }


def token_statistics(token_ids, token_scores, second_scores, entropy_scores, tokenizer) -> dict[str, float]:
    groups = {name: [] for name in TOKEN_CATEGORIES}
    margins, entropies = [], []
    for token, first, second, entropy in zip(token_ids, token_scores, second_scores, entropy_scores, strict=True):
        category = token_category(int(token), tokenizer)
        if category is None:
            continue
        groups[category].append(first)
        if category != "coord":
            margins.append(first - second)
            entropies.append(entropy)
    stats = {f"{name}_{stat}": value for name, values in groups.items() for stat, value in spread(values).items()}
    stats["margin_min"] = float(min(margins)) if margins else 1.0
    stats["margin_mean"] = float(np.mean(margins)) if margins else 1.0
    stats["entropy_max"] = float(max(entropies)) if entropies else 0.0
    stats["entropy_mean"] = float(np.mean(entropies)) if entropies else 0.0
    return stats


def graph_statistics(smiles, issues, atom_scores, bond_scores) -> dict[str, float]:
    stats = {"n_atoms": len(atom_scores), "n_bonds": len(bond_scores), "issue_n": len(issues),
             "valid": 0, "fragments": 0, "heavy": 0, "rings": 0, "dummies": 0, "charged": 0}
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is not None:
        stats.update({
            "valid": 1,
            "fragments": len(Chem.GetMolFrags(mol)),
            "heavy": mol.GetNumHeavyAtoms(),
            "rings": mol.GetRingInfo().NumRings(),
            "dummies": sum(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()),
            "charged": sum(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()),
        })
    atoms, bonds = spread(atom_scores), spread(bond_scores)
    stats.update({
        "atom_min": atoms["min"],
        "atom_mean": atoms["mean"],
        "atom_q10": atoms["q10"],
        "atom_q25": float(np.quantile(atom_scores, 0.25)) if atoms["n"] else 1.0,
        "bond_min": bonds["min"],
        "bond_mean": bonds["mean"],
    })
    return stats


def decode_statistics(prediction: dict, smiles: str, issues, tokenizer) -> dict[str, float]:
    chartok = prediction["chartok_coords"]
    stats = token_statistics(
        chartok.get("_token_sequence") or [],
        chartok.get("token_scores") or [],
        chartok.get("second_scores") or [],
        chartok.get("entropy_scores") or [],
        tokenizer,
    )
    stats["labels"] = sum(is_label(symbol) for symbol in chartok.get("symbols") or [])
    stats.update(graph_statistics(
        smiles,
        issues,
        chartok.get("atom_scores") or [],
        [score for score in (prediction.get("edge_scores") or {}).values() if score is not None],
    ))
    return stats


def rotation_matrix(shape, angle: float) -> np.ndarray:
    height, width = shape[:2]
    side = int(math.ceil(math.hypot(height, width)))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    matrix[0, 2] += (side - width) / 2
    matrix[1, 2] += (side - height) / 2
    return matrix


def rotate_page(image, angle: float):
    matrix = rotation_matrix(image.shape, angle)
    side = int(math.ceil(math.hypot(*image.shape[:2])))
    return cv2.warpAffine(image, matrix, (side, side), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))


def pose_matrix(pose: dict) -> np.ndarray:
    return np.vstack((np.asarray(pose["normalized_to_pixels"], dtype=np.float64), [0.0, 0.0, 1.0]))


def view_to_page(points, page: np.ndarray, view: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    back = np.vstack((cv2.invertAffineTransform(np.asarray(rotation, dtype=np.float64)), [0.0, 0.0, 1.0]))
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.concatenate((points, np.ones((len(points), 1))), axis=1)
    transform = np.linalg.inv(np.asarray(page, dtype=np.float64)) @ back @ np.asarray(view, dtype=np.float64)
    return homogeneous @ transform[:2, :].T


def to_atom_box(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    low, span = points.min(axis=0), np.ptp(points, axis=0)
    return (points - low) / np.where(span > 0, span, 1.0)


def same_structure(first: str, second: str) -> bool:
    if not first or not second:
        return False
    if first == second:
        return True
    mols = [Chem.MolFromSmiles(value) for value in (first, second)]
    return None not in mols and Chem.MolToSmiles(mols[0]) == Chem.MolToSmiles(mols[1])


def logit(score: float) -> float:
    score = min(max(float(score), 1e-6), 1.0 - 1e-6)
    return math.log(score / (1.0 - score))


def sigmoid(value: float) -> float:
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    growth = math.exp(value)
    return growth / (1.0 + growth)


class Network:
    def __init__(self, payload: dict, prefix: str, width: int):
        try:
            vectors = [np.asarray(payload[prefix + name], dtype=np.float64) for name in ("center", "scale", "weight")]
            hidden = [(np.asarray(weight, dtype=np.float64), np.asarray(bias, dtype=np.float64))
                      for weight, bias in payload.get(prefix + "hidden", [])]
            self.bias = float(payload[prefix + "bias"])
        except KeyError as error:
            raise ValueError(f"Confidence head is missing {error.args[0]}") from None
        except (TypeError, ValueError):
            raise ValueError("Confidence head is malformed") from None
        depth = width
        for matrix, offset in hidden:
            if matrix.ndim != 2 or matrix.shape[1] != depth or offset.shape != (matrix.shape[0],):
                raise ValueError("Confidence head is malformed")
            depth = matrix.shape[0]
        self.center, self.scale, weight = vectors
        if self.center.shape != (width,) or self.scale.shape != (width,) or weight.shape != (depth,):
            raise ValueError("Confidence head is malformed")
        parts = [self.center, self.scale, weight, np.asarray(self.bias), *(part for pair in hidden for part in pair)]
        if not all(np.isfinite(part).all() for part in parts) or (self.scale <= 0).any():
            raise ValueError("Confidence head is malformed")
        self.hidden, self.weight = hidden, weight

    def __call__(self, values: np.ndarray) -> float:
        x = (values - self.center) / self.scale
        for matrix, offset in self.hidden:
            x = np.tanh(x @ matrix.T + offset)
        return sigmoid(float(x @ self.weight + self.bias))


PAGE_TYPES = ("complete", "labelled")


class DecodeConfidence:
    def __init__(self, payload: dict):
        try:
            self.features = tuple(payload["features"])
            self.view_below = float(payload["view_below"])
            self.view_angles = tuple(float(angle) for angle in payload.get("view_angles", ()))
            specs = [payload[name] for name in PAGE_TYPES]
        except KeyError as error:
            raise ValueError(f"Confidence head is missing {error.args[0]}") from None
        except (TypeError, ValueError):
            raise ValueError("Confidence head is malformed") from None
        if not 0 < self.view_below <= 1 or not all(math.isfinite(angle) for angle in self.view_angles):
            raise ValueError("Confidence head is malformed")
        self.networks = {name: self._networks(spec) for name, spec in zip(PAGE_TYPES, specs, strict=True)}
        replacement = payload.get("view_replacement")
        if replacement is not None:
            try:
                self.view_replacement = float(replacement["below"]), float(replacement["confidence"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("Confidence head is malformed") from None
            if (not all(math.isfinite(value) and 0 <= value <= 1 for value in self.view_replacement)
                    or not self.view_angles or self.view_replacement[0] > self.view_below):
                raise ValueError("Confidence head is malformed")
        else:
            self.view_replacement = None
        self.long_graph = None
        if payload.get("long_graph") is not None:
            try:
                weight = payload["long_graph"]["weight"]
                self.long_graph = (float(weight[0]), float(weight[1]), float(payload["long_graph"]["bias"]))
            except (KeyError, IndexError, TypeError, ValueError):
                raise ValueError("Confidence head is malformed") from None
            if not all(math.isfinite(value) for value in self.long_graph):
                raise ValueError("Confidence head is malformed")

    def _networks(self, spec: dict) -> tuple[Network, Network | None]:
        page = Network(spec, "", len(self.features))
        view = Network(spec, "view_", 1 + 2 * len(self.view_angles)) if self.view_angles else None
        return page, view

    @classmethod
    def load(cls, path, checkpoint) -> "DecodeConfidence":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Confidence head is malformed")
        digest = sha256()
        with Path(checkpoint).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if payload.get("base_checkpoint_sha256") != digest.hexdigest():
            raise ValueError("Confidence head base checkpoint does not match")
        features = payload.get("features")
        if (
            not isinstance(features, list)
            or not features
            or not all(isinstance(name, str) for name in features)
            or not set(features) <= set(STATISTICS)
        ):
            raise ValueError("Confidence head uses unknown statistics")
        if "labels" not in features:
            raise ValueError("Confidence head needs the labels statistic")
        return cls(payload)

    @staticmethod
    def page_type(stats: dict[str, float]) -> str:
        return "labelled" if stats["labels"] > 0 else "complete"

    def reviews(self, score: float) -> bool:
        return bool(self.view_angles) and score < self.view_below

    def replaces(self, score: float, readings: list[str]) -> bool:
        rule = self.view_replacement
        if rule is None or score >= rule[0] or not readings[1]:
            return False
        return (all(same_structure(readings[1], other) for other in readings[2:])
                and not same_structure(readings[1], readings[0]))

    def score(self, stats: dict[str, float], page_type: str | None = None) -> float:
        network = self.networks[page_type or self.page_type(stats)][0]
        return network(np.asarray([stats[name] for name in self.features], dtype=np.float64))

    def long_score(self, score: float, atoms: int) -> float:
        if self.long_graph is None:
            return score
        slope, length, bias = self.long_graph
        return sigmoid(slope * logit(score) + length * float(atoms) + bias)

    def rescore(self, score: float, views: list[tuple[float, bool]], page_type: str) -> float:
        network = self.networks[page_type][1]
        if network is None or len(views) != len(self.view_angles):
            raise ValueError("Confidence head expects one reading per view angle")
        values = [logit(score)]
        for view_score, agrees in views:
            values.extend((logit(view_score), float(agrees)))
        return network(np.asarray(values, dtype=np.float64))
