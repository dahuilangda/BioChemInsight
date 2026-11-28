import hashlib
import json
from dataclasses import replace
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


def compact_helm(text: str) -> str:
    from peptidecore import parse_helm, to_helm

    graph = parse_helm(text)
    if len(graph.chains) != 1 or len(graph.connections) != 1:
        return text
    chain, = graph.chains
    link, = graph.connections
    if chain.identifier != "PEPTIDE1" or chain.polymer_type != "PEPTIDE":
        return text
    endpoints = {(p.chain, p.position, p.attachment) for p in (link.source, link.target)}
    if endpoints != {("PEPTIDE1", 1, "R1"), ("PEPTIDE1", len(chain.monomers), "R2")}:
        return text
    linear = to_helm(replace(graph, connections=()))
    return linear.removesuffix("$$$$V2.0") + "!"


def expand_compact_helm(text: str) -> str:
    from peptidecore import parse_helm

    if not text.startswith("PEPTIDE1{") or not text.endswith("}!"):
        return text
    body = text[:-1]
    graph = parse_helm(body + "$$$$V2.0")
    if len(graph.chains) != 1:
        return text
    size = len(graph.chains[0].monomers)
    return body + f"$PEPTIDE1,PEPTIDE1,1:R1-{size}:R2$$$V2.0"


class HelmTargets:
    def __init__(self, path, manifest_sha256, tokenizer, max_len, *, library=None, compact_head_to_tail=False):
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
            text = compact_helm(row["helm"]) if compact_head_to_tail else row["helm"]
            tokens, _ = tokenizer.smiles_to_sequence(text, charwise_tokenizer=True)
            if len(tokens) > max_len:
                raise ValueError(f"HELM target exceeds the token budget: {key}")
            self.rows[key] = (row["split"], row["image_sha256"], row["helm"], tokens)

    def __getstate__(self):
        return {**self.__dict__, "library": self.library.to_json()}

    def __setstate__(self, state):
        from peptidecore import MonomerLibrary

        self.__dict__.update(state)
        self.library = MonomerLibrary.from_json(state["library"])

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
        expanded = expand_compact_helm(prediction)
        result = from_helm(expanded, library=library)
    except PeptideError:
        return {
            **compare(gold, prediction),
            "helm_parse_success": False,
            "helm_text_exact": False,
        }
    return {
        **compare(gold, result.smiles),
        "helm_parse_success": True,
        "helm_text_exact": (compact_helm(target_helm) == prediction if expanded != prediction
                            else to_helm(result.graph) == target_helm),
    }
