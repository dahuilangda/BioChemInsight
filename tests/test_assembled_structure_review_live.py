"""Live test of the A2 post-assembly visual review against the configured
vision model (requires VISUAL_MODEL_URL in constants.py).

Opt-in only: skipped unless LIVE_VISION_TESTS=1, so the regular suite
never reaches the vision model. When enabled, this module pins the
perception provider to gemma for itself — the model is the subject.

Builds two three-panel composites:
  1. CORRECT  : scaffold [1*]C1CCCCC1 + fragment *CC assembled as CCC1CCCCC1
     (fragment attached at the labeled R1 site) -> model should say consistent.
  2. WRONG    : the same scaffold + fragment, but the assembled molecule shows
     the ethyl attached at a DIFFERENT ring position (1-ethylcyclohexane vs
     2-ethylcyclohexane) -> model should reject (attachment site mismatch).

Run: LIVE_VISION_TESTS=1 python tests/test_assembled_structure_review_live.py
"""
from __future__ import annotations
import os
import sys
import tempfile

import pytest

if not os.environ.get("LIVE_VISION_TESTS"):
    pytest.skip("live vision-model test; set LIVE_VISION_TESTS=1 to run",
                allow_module_level=True)
os.environ["PERCEPTION_PROVIDER"] = "gemma"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
import cv2
import numpy as np

import pipeline
from utils.llm_utils import review_assembled_structure

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def render(smiles: str, w: int = 420, h: int = 300) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(w, h)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    path = tempfile.mktemp(suffix=".png")
    with open(path, "wb") as handle:
        handle.write(drawer.GetDrawingText())
    img = cv2.imread(path)
    return img


def panel(img, h: int = 300) -> np.ndarray:
    scale = h / max(1, img.shape[0])
    return cv2.resize(img, (max(1, int(img.shape[1] * scale)), h))


def composite(scaffold_smiles: str, fragment_smiles: str, assembled_smiles: str) -> str:
    parts = [panel(render(scaffold_smiles)), panel(render(fragment_smiles)), panel(render(assembled_smiles))]
    composite_img = cv2.hconcat(parts)
    path = tempfile.mktemp(suffix="_review.png")
    cv2.imwrite(path, composite_img)
    return path


def make_assembly(assembled_smiles: str) -> dict:
    return {
        "record_id": "live_test",
        "compound_id": "Ex1",
        "scaffold_ref": "s1",
        "fragment_refs": ["f1"],
        "variable_positions": ["R1"],
        "assembled_smiles": assembled_smiles,
        "assembled_molblock": Chem.MolToMolBlock(Chem.MolFromSmiles(assembled_smiles)),
    }


def main() -> None:
    scaffold = {"ref": "s1", "structure_type": "markush",
                "smiles": "[1*]C1CCCCC1", "variable_positions": ["R1"]}
    fragment = {"ref": "f1", "structure_type": "fragment", "smiles": "*CC"}

    # Correct: ethyl at position 1 (the R1 site).
    correct_img = composite("[1*]C1CCCCC1", "*CC", "CCC1CCCCC1")
    correct = review_assembled_structure(
        correct_img,
        make_assembly("CCC1CCCCC1"),
        scaffold,
        [fragment],
        audit_path=os.path.join(REPO, "output", "a2_live_test_correct.jsonl"),
        metadata={"test": "correct_assembly"},
    )
    print("CORRECT case:", {k: correct.get(k) for k in ("consistent", "confidence", "issues", "evidence")})

    # Wrong: ethyl at position 2 (different ring carbon).
    wrong_img = composite("[1*]C1CCCCC1", "*CC", "CC1CCCCC1C")
    wrong = review_assembled_structure(
        wrong_img,
        make_assembly("CC1CCCCC1C"),
        scaffold,
        [fragment],
        audit_path=os.path.join(REPO, "output", "a2_live_test_wrong.jsonl"),
        metadata={"test": "wrong_attachment_site"},
    )
    print("WRONG case:", {k: wrong.get(k) for k in ("consistent", "confidence", "issues", "evidence")})


if __name__ == "__main__":
    main()
