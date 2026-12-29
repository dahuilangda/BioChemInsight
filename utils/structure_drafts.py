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


class CorrectionError(ValueError):
    def __init__(self, message, atoms=(), bonds=()):
        super().__init__(message)
        self.atoms = sorted(atoms)
        self.bonds = sorted(bonds)


def _chemistry_problems(mol):
    atoms, bonds = set(), set()
    if mol is None:
        return atoms, bonds
    with rdBase.BlockLogs():
        try:
            problems = Chem.DetectChemistryProblems(mol)
        except Exception:
            return atoms, bonds
        for problem in problems:
            for name, target in (("GetAtomIdx", atoms), ("GetBondIdx", bonds), ("GetAtomIndices", atoms)):
                getter = getattr(problem, name, None)
                if getter is None:
                    continue
                try:
                    found = getter()
                except Exception:
                    continue
                target.update(found if isinstance(found, (tuple, list)) else (found,))
    return atoms, bonds


def _stereo_sites(graph):
    atoms = {atom.GetIdx() for atom in graph.GetAtoms() if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED}
    bonds = {bond.GetIdx() for bond in graph.GetBonds() if bond.GetStereo() != Chem.BondStereo.STEREONONE}
    return atoms, bonds


def _drawing_mismatch(graph, notation):
    def plain(mol):
        copy = Chem.Mol(mol)
        Chem.RemoveStereochemistry(copy)
        return copy
    with rdBase.BlockLogs():
        if Chem.MolToSmiles(plain(graph)) == Chem.MolToSmiles(plain(notation)):
            return _stereo_sites(graph)
        if graph.GetNumAtoms() >= notation.GetNumAtoms():
            matches = plain(graph).GetSubstructMatches(plain(notation), uniquify=False, maxMatches=1)
            if matches:
                return set(range(graph.GetNumAtoms())) - set(matches[0]), set()
    return set(), set()


def validate_correction(smiles, block):
    if not isinstance(smiles, str) or not smiles.strip() or not isinstance(block, str) or not block.strip():
        raise CorrectionError("Draw a structure before saving.")
    with rdBase.BlockLogs():
        draft = Chem.MolFromMolBlock(normalize_molblock_header(block), sanitize=False, removeHs=False)
        notation = Chem.MolFromSmiles(smiles)
    open_atoms = [] if draft is None else [atom.GetIdx() + 1 for atom in draft.GetAtoms() if atom.GetNumRadicalElectrons() or not atom.GetAtomicNum()]
    if open_atoms:
        raise CorrectionError("Check the open bonds before saving.", open_atoms)
    with rdBase.BlockLogs():
        graph = Chem.MolFromMolBlock(normalize_molblock_header(block))
    if graph is None or notation is None or not graph.GetNumAtoms():
        atoms, bonds = _chemistry_problems(draft)
        raise CorrectionError("Check atom valences and bond orders before saving.", (index + 1 for index in atoms), (index + 1 for index in bonds))
    fragments = Chem.GetMolFrags(graph)
    if len(fragments) != 1:
        stray = set(range(graph.GetNumAtoms())) - set(max(fragments, key=len))
        bonds = [bond.GetIdx() + 1 for bond in graph.GetBonds() if stray.issuperset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))]
        raise CorrectionError("Connect the fragments or remove the extra atoms before saving.", (index + 1 for index in stray), bonds)
    if Chem.MolToSmiles(graph) != Chem.MolToSmiles(notation):
        atoms, bonds = _drawing_mismatch(graph, notation)
        raise CorrectionError("The drawing and SMILES disagree. Check the bonds and stereochemistry.", (index + 1 for index in atoms), (index + 1 for index in bonds))
