from rdkit import Chem
from rdkit.Chem import rdDepictor

import pipeline

MOLBLOCK = Chem.MolToMolBlock(Chem.MolFromSmiles("CCO"))


def test_rejected_structure_stays_as_an_editable_draft():
    record = {"SMILES": "CCO", "MOLBLOCK": MOLBLOCK, "STRUCTURE_TYPE": "complete_compound",
              "IS_COMPLETE_COMPOUND": True, "FILTERED_OUT": False}
    pipeline._reject_structure(record, "missing group")
    assert record["SMILES"] == "" and record["MOLBLOCK"] == ""
    assert record["REJECTED_ORIG_SMILES"] == "CCO" and record["REJECTED_ORIG_MOLBLOCK"] == MOLBLOCK
    assert record["FILTERED_OUT"] is False
    assert record["STRUCTURE_TYPE"] == "source_only" and record["IS_COMPLETE_COMPOUND"] is False
    assert record["STRUCTURE_RECOVERY_STATUS"] == "needs_correction"
    assert record["DRAFT_MOLBLOCK"] == MOLBLOCK
    assert record["STRUCTURE_CONFIDENCE_REVIEW"] == "rejected:missing group"


def test_rejected_structure_falls_back_to_the_raw_decode():
    record = {"SMILES": "CCO", "MOLBLOCK": "", "MOLNEXTR_RAW_MOLBLOCK": MOLBLOCK, "FILTERED_OUT": False}
    pipeline._reject_structure(record, "missing group")
    assert record["FILTERED_OUT"] is False and record["DRAFT_MOLBLOCK"] == MOLBLOCK


def test_rejected_structure_without_a_readable_pose_is_filtered():
    record = {"SMILES": "CCO", "MOLBLOCK": "", "MOLNEXTR_RAW_MOLBLOCK": "", "FILTERED_OUT": False}
    pipeline._reject_structure(record, "missing group")
    assert record["FILTERED_OUT"] is True and "DRAFT_MOLBLOCK" not in record


def test_rejected_structure_without_a_2d_pose_is_filtered():
    mol = Chem.MolFromSmiles("CCO")
    rdDepictor.Compute2DCoords(mol)
    mol.GetConformer().Set3D(True)
    record = {"SMILES": "CCO", "MOLBLOCK": Chem.MolToMolBlock(mol), "FILTERED_OUT": False}
    pipeline._reject_structure(record, "missing group")
    assert record["FILTERED_OUT"] is True and "DRAFT_MOLBLOCK" not in record
