import hashlib
import json
from pathlib import Path

import torch

from .evaluation import compare
from .prepared import PreparedDataset


def load_helm_library(source):
    from peptidecore import MonomerLibrary, core_library, extended_library

    if source is None:
        return core_library()
    if source == "builtin:extended":
        return extended_library()
    return MonomerLibrary.from_json(Path(source).read_text(encoding="utf-8"))


class HelmTargets:
    def __init__(self, path, manifest_sha256, tokenizer, max_len, *, library=None):
        self.library = load_helm_library(None) if library is None else library
        payload = path.read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        source = json.loads(payload)
        if (
            source["schema_version"] != 1
            or source["manifest_sha256"] != manifest_sha256
            or source["library_digest"] != self.library.digest
        ):
            raise ValueError(
                "HELM targets do not match the admitted dataset and monomer library"
            )
        self.rows = {}
        for row in source["records"]:
            key = row["record_key"]
            if key in self.rows:
                raise ValueError(f"Repeated HELM target: {key}")
            tokens, _ = tokenizer.smiles_to_sequence(
                row["helm"], charwise_tokenizer=True
            )
            if len(tokens) > max_len:
                raise ValueError(f"HELM target exceeds the token budget: {key}")
            self.rows[key] = (row["split"], row["image_sha256"], row["helm"], tokens)

    def text_for(self, key):
        target = self.rows.get(key)
        return target[2] if target is not None else None

    def lookup(self, row, split):
        if row["category"] != "peptide":
            return None, row["token_ids"]
        target = self.rows.get(row["record_key"])
        if target is None or target[:2] != (split, row["image_sha256"]):
            raise ValueError(f"Missing or mismatched HELM target: {row['record_key']}")
        return target[2:]


class HelmPreparedDataset(PreparedDataset):
    def __init__(self, manifest, split, targets, **kwargs):
        super().__init__(manifest, split, **kwargs)
        self.helm_targets = targets

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        row = self.table.slice(index, 1).to_pylist()[0]
        helm, tokens = self.helm_targets.lookup(row, self.split)
        if helm is not None:
            sample["label"] = torch.tensor(tokens, dtype=torch.long)
        return sample


def compare_helm(gold, prediction, target_helm, *, library=None):
    from peptidecore import PeptideError, from_helm, to_helm

    if not prediction.startswith("PEPTIDE"):
        return {
            **compare(gold, prediction),
            "helm_parse_success": False,
            "helm_text_exact": False,
        }
    try:
        result = from_helm(prediction, library=library)
    except PeptideError:
        return {
            **compare(gold, prediction),
            "helm_parse_success": False,
            "helm_text_exact": False,
        }
    return {
        **compare(gold, result.smiles),
        "helm_parse_success": True,
        "helm_text_exact": to_helm(result.graph) == target_helm,
    }
