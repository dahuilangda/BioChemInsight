import json
import pickle

import pytest

pytest.importorskip("peptidecore")

from molsight.helm_targets import HelmTargets, compare_helm
from molsight.tokenizer import CharTokenizer
from peptidecore import core_library, from_helm, to_helm


def test_helm_targets_and_image_only_scoring(tmp_path):
    record = from_helm("PEPTIDE1{A.G.K}$PEPTIDE1,PEPTIDE1,3:R2-1:R1$$$V2.0")
    helm = to_helm(record.graph)
    row = {"record_key": "key", "image_sha256": "image", "split": "train", "helm": helm}
    path = tmp_path / "targets.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "manifest_sha256": "manifest",
                "library_digest": core_library().digest,
                "records": [row],
            }
        )
    )
    vocab = tmp_path / "vocab.json"
    tokens = ["<pad>", "<sos>", "<eos>", *sorted(set(helm))]
    vocab.write_text(json.dumps({tok: index for index, tok in enumerate(tokens)}))
    tokenizer = CharTokenizer(vocab)
    targets = HelmTargets(path, "manifest", tokenizer, 100)
    value, encoded = targets.lookup({**row, "category": "peptide"}, "train")
    restored = pickle.loads(pickle.dumps(targets))
    assert restored.library.digest == targets.library.digest
    assert restored.lookup({**row, "category": "peptide"}, "train") == (value, encoded)
    assert tokenizer.sequence_to_smiles(encoded[1:])["smiles"] == value == helm
    with pytest.raises(ValueError, match="mismatched HELM"):
        targets.lookup({**row, "category": "peptide", "image_sha256": "other"}, "train")
    assert compare_helm(record.smiles, helm, helm)["resolved_exact"]
    assert compare_helm(record.smiles, helm, helm)["helm_text_exact"]
    linear = "PEPTIDE1{A.G.K}$$$$V2.0"
    assert compare_helm(record.smiles, linear, helm)["helm_parse_success"]
    assert not compare_helm(record.smiles, linear, helm)["resolved_exact"]


def test_compact_head_to_tail_reconstructs_exact_stereochemistry():
    from molsight.helm_targets import compact_helm, compare_helm, expand_compact_helm
    from peptidecore import from_helm

    full = "PEPTIDE1{G.[dA].K}$PEPTIDE1,PEPTIDE1,3:R2-1:R1$$$V2.0"
    compact = compact_helm(full)
    assert compact == "PEPTIDE1{G.[dA].K}!"
    assert from_helm(expand_compact_helm(compact)).smiles == from_helm(full).smiles
    assert compare_helm(from_helm(full).smiles, compact, full)["helm_text_exact"]

    sidechain = "PEPTIDE1{C.A.C}$PEPTIDE1,PEPTIDE1,1:R3-3:R3$$$V2.0"
    assert compact_helm(sidechain) == sidechain
