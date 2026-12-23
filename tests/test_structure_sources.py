from types import SimpleNamespace

import pytest

from utils.extraction_ledger import ExtractionLedger
from utils.MolNexTR.dataset import TrainDataset
from utils.MolNexTR.model import long_graph_issue
from utils.MolNexTR.tokenization import EOS_ID


def test_training_keeps_complete_target_or_rejects_row():
    label = [1] * 680 + [EOS_ID]
    tokenizer = SimpleNamespace(continuous_coords=False, smiles_to_sequence=lambda *args, **kwargs: (label, [679]))
    data = SimpleNamespace(args=SimpleNamespace(), phase2_sep=False, tokenizer={'chartok_coords': tokenizer})
    ref = {}
    TrainDataset._process_chartok_coords(data, 0, ref, 'C', edges=[[0]])
    assert ref['chartok_coords'].tolist() == label
    assert ref['atom_indices'].tolist() == [679]
    data.args.chartok_max_len = 480
    with pytest.raises(ValueError, match='target length'):
        TrainDataset._process_chartok_coords(data, 0, {}, 'C', edges=[[0]])


def test_long_graph_must_be_connected():
    prediction = {'decode_atom_count': 150}
    assert long_graph_issue(prediction, 'C' * 150) is None
    assert long_graph_issue(prediction, 'C' * 149 + '.C') == 'molnextr_disconnected_long_graph'
    assert long_graph_issue(prediction, '') == 'molnextr_invalid_long_graph'
    assert long_graph_issue({'decode_atom_count': 2}, '[Na+].[Cl-]') is None


def test_source_only_is_not_a_recognized_structure(tmp_path):
    ledger = ExtractionLedger(tmp_path)
    ledger.finalize_from_rows([dict(PAGE_NUM=1, STRUCTURE_TYPE='source_only', SEGMENT_FILE='crop.png')], [])
    coverage = ledger.coverage()
    assert coverage['source_only'] == 1
    assert coverage['accepted'] == coverage['filtered'] == 0


def test_rejected_structure_stays_editable_without_a_smiles():
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from structure_parser import prediction_draft
    from utils.structure_drafts import normalize_draft, validate_correction

    mol = Chem.MolFromSmiles("CCC.C")
    rdDepictor.Compute2DCoords(mol)
    block = Chem.MolToMolBlock(mol)
    assert prediction_draft(SimpleNamespace(raw={"draft_molblock": block}, molblock="")) == block
    assert prediction_draft(SimpleNamespace(raw={}, molblock=block)) == block
    assert not prediction_draft(SimpleNamespace(raw={}, molblock="broken"))
    row = dict(SMILES="C1", MOLBLOCK=block, STRUCTURE_TYPE="complete_compound")
    normalize_draft(row)
    assert row["SMILES"] == row["MOLBLOCK"] == ""
    assert row["STRUCTURE_TYPE"] == "source_only"
    assert row["DRAFT_MOLBLOCK"] == block
    with pytest.raises(ValueError, match="fragments"):
        validate_correction("CCC.C", block)
    for kind in ("sequence_only", "markush", "fragment"):
        other = dict(SMILES="", MOLBLOCK=block, STRUCTURE_TYPE=kind)
        normalize_draft(other)
        assert "DRAFT_MOLBLOCK" not in other
        assert other["MOLBLOCK"] == block


def test_correction_requires_matching_stereochemistry():
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from utils.structure_drafts import validate_correction

    mol = Chem.MolFromSmiles("F[C@H](Cl)Br")
    rdDepictor.Compute2DCoords(mol)
    block = Chem.MolToMolBlock(mol)
    validate_correction("F[C@H](Cl)Br", block)
    with pytest.raises(ValueError, match="stereochemistry"):
        validate_correction("F[C@@H](Cl)Br", block)


def test_rejected_graph_exposes_only_an_opt_in_draft(tmp_path, monkeypatch):
    import requests
    from services import structure_api

    crop = tmp_path / "crop.png"
    crop.touch()
    primary = {"smiles": "C1", "ok": True, "source_molblock": "raw", "model": {"version": "v1"}}
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: primary)
    monkeypatch.setattr(structure_api, "STRUCTURE_RECOGNITION_URL", "http://recognition/recognize")
    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: response)
    assert "draft_molblock" not in structure_api._recognize_file(str(crop))
    assert structure_api._recognize_file(str(crop), include_image_pose=True) == {
        "smiles": "", "ok": False, "error": "recognition_failed", "draft_molblock": "raw", "model": primary["model"]}
