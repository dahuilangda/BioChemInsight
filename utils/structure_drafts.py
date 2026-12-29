from math import isfinite

from rdkit import Chem, rdBase

from utils.kekule import molblock_kekule
from utils.molecule_2d_layout import normalize_molblock_header


def read_draft(block):
    if not isinstance(block, str) or not block.strip():
        return None
    try:
        with rdBase.BlockLogs():
            mol = Chem.MolFromMolBlock(normalize_molblock_header(block), sanitize=False, removeHs=False)
        if mol is None or not mol.GetNumAtoms() or not mol.GetNumConformers():
            return None
        pose = mol.GetConformer()
        if pose.Is3D() or not all(isfinite(v) for point in pose.GetPositions() for v in point):
            return None
        mol.UpdatePropertyCache(strict=False)
        return mol
    except (ValueError, RuntimeError):
        return None


def kekulize_draft(block):
    mol = read_draft(block)
    if mol is None:
        return None
    return molblock_kekule(mol, includeStereo=False)


def normalize_draft(row, raw_block=None):
    draft = row.pop("DRAFT_MOLBLOCK", None)
    if row.get("SEQUENCE_SMILES") or row.get("STRUCTURE_TYPE") not in (None, "", "complete_compound", "source_only"):
        return
    if str(row.get("RESULT_ONLY")).lower() == "true":
        return
    block = draft or row.get("MOLBLOCK") or raw_block
    if not block:
        return
    smiles = str(row.get("SMILES") or "").strip()
    if smiles:
        if row.get("STRUCTURE_REVIEW_SOURCE") == "user":
            return
        with rdBase.BlockLogs():
            if Chem.MolFromSmiles(smiles) is not None:
                return
        block = row.get("MOLBLOCK") or raw_block or draft
    if read_draft(block) is not None:
        row.update(SMILES="", MOLBLOCK="", DRAFT_MOLBLOCK=block, STRUCTURE_TYPE="source_only",
                   IS_COMPLETE_COMPOUND="false", STRUCTURE_RECOVERY_STATUS="needs_correction")


def validate_correction(smiles, block):
    if not isinstance(smiles, str) or not smiles.strip() or not isinstance(block, str) or not block.strip():
        raise ValueError("Draw a structure before saving.")
    with rdBase.BlockLogs():
        graph = Chem.MolFromMolBlock(normalize_molblock_header(block))
        notation = Chem.MolFromSmiles(smiles)
    if graph is None or notation is None or not graph.GetNumAtoms():
        raise ValueError("Check atom valences and bond orders before saving.")
    if any(atom.GetNumRadicalElectrons() or not atom.GetAtomicNum() for atom in graph.GetAtoms()):
        raise ValueError("Check the open bonds before saving.")
    if len(Chem.GetMolFrags(graph)) != 1:
        raise ValueError("Connect the fragments or remove the extra atoms before saving.")
    if Chem.MolToSmiles(graph) != Chem.MolToSmiles(notation):
        raise ValueError("The drawing and SMILES disagree. Check the bonds and stereochemistry.")
