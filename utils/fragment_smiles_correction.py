from __future__ import annotations

from typing import Any

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    _HAS_RDKIT = True
except ImportError:
    Chem = None
    AllChem = None
    DataStructs = None
    _HAS_RDKIT = False


def _strip_dummy(mol) -> Chem.Mol | None:
    if mol is None:
        return None
    rw = Chem.RWMol(mol)
    dummy_ids = [a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 0]
    for idx in sorted(dummy_ids, reverse=True):
        rw.RemoveAtom(idx)
    stripped = rw.GetMol()
    try:
        Chem.SanitizeMol(stripped)
    except Exception:
        return None
    if len(Chem.GetMolFrags(stripped)) != 1:
        return None
    return stripped


def _mol_from_smiles(smiles: str) -> Chem.Mol | None:
    if not smiles or Chem is None:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None:
        return None
    return mol


def _tanimoto(mol_a, mol_b) -> float:
    if mol_a is None or mol_b is None or AllChem is None or DataStructs is None:
        return 0.0
    try:
        fp_a = AllChem.GetMorganFingerprintAsBitVect(mol_a, 2, nBits=1024)
        fp_b = AllChem.GetMorganFingerprintAsBitVect(mol_b, 2, nBits=1024)
        return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))
    except Exception:
        return 0.0


def _atom_count(mol) -> int:
    if mol is None:
        return 0
    return mol.GetNumAtoms()


def _validate_fragment_smiles(smiles: str) -> bool:
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return False
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(dummies) != 1:
        return False
    if dummies[0].GetDegree() != 1:
        return False
    return len(Chem.GetMolFrags(mol)) == 1


def _canonical_smiles(mol) -> str | None:
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def _ring_signature(mol) -> tuple | None:
    if mol is None:
        return None
    try:
        ri = mol.GetRingInfo()
        if not ri or ri.NumRings() == 0:
            return None
        return tuple(sorted(len(r) for r in ri.AtomRings()))
    except Exception:
        return None


def _is_isomorphic(mol_a, mol_b) -> bool:
    if mol_a is None or mol_b is None:
        return False
    canon_a = _canonical_smiles(mol_a)
    canon_b = _canonical_smiles(mol_b)
    return canon_a is not None and canon_a == canon_b


def _mcs_coverage(mol_a, mol_b) -> float:
    if mol_a is None or mol_b is None or Chem is None:
        return 0.0
    try:
        from rdkit.Chem import rdFMCS
        mcs = rdFMCS.FindMCS([mol_a, mol_b])
        num = mcs.numAtoms
        denom = max(mol_a.GetNumAtoms(), mol_b.GetNumAtoms())
        return num / denom if denom else 0.0
    except Exception:
        return 0.0


def _looks_truncated(smiles: str) -> bool:
    stripped = smiles.replace('*', '').strip()
    if not stripped:
        return False
    mol = _mol_from_smiles(smiles)
    if mol is None:
        return False
    non_dummy = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 0]
    return len(non_dummy) <= 2


def correct_fragment_smiles(
    molnextr_smiles: str,
    vlm_smiles: str,
    molnextr_quality_issues: str = '',
) -> dict[str, Any]:
    if not _HAS_RDKIT:
        return {
            'status': 'keep_molnextr',
            'corrected_smiles': molnextr_smiles,
            'similarity': 0.0,
            'mcs_coverage': 0.0,
            'atom_diff': 0,
            'reason': 'rdkit_unavailable',
        }

    mx = _mol_from_smiles(molnextr_smiles)
    vlm = _mol_from_smiles(vlm_smiles)

    if vlm is None or not vlm_smiles.strip():
        return {
            'status': 'keep_molnextr',
            'corrected_smiles': molnextr_smiles,
            'similarity': 0.0,
            'mcs_coverage': 0.0,
            'atom_diff': 0,
            'reason': 'vlm_smiles_unparseable',
        }

    mx_stripped = _strip_dummy(mx) if mx is not None else None
    vlm_stripped = _strip_dummy(vlm)

    if mx_stripped is None or vlm_stripped is None:
        return {
            'status': 'keep_molnextr',
            'corrected_smiles': molnextr_smiles,
            'similarity': 0.0,
            'mcs_coverage': 0.0,
            'atom_diff': 0,
            'reason': 'stripped_parse_failed',
        }

    similarity = _tanimoto(mx_stripped, vlm_stripped)
    mcs_coverage = _mcs_coverage(mx_stripped, vlm_stripped)
    atom_diff = _atom_count(vlm_stripped) - _atom_count(mx_stripped)
    isomorphic = _is_isomorphic(mx_stripped, vlm_stripped)
    vlm_valid = _validate_fragment_smiles(vlm_smiles)
    has_quality_issues = bool(molnextr_quality_issues and molnextr_quality_issues.strip())
    mx_truncated = _looks_truncated(molnextr_smiles)
    ring_match = _ring_signature(mx_stripped) == _ring_signature(vlm_stripped)

    if isomorphic:
        return {
            'status': 'no_change',
            'corrected_smiles': molnextr_smiles,
            'similarity': similarity,
            'mcs_coverage': mcs_coverage,
            'atom_diff': 0,
            'reason': 'isomorphic',
        }

    if mx_truncated:
        if vlm_valid and atom_diff <= 12:
            return {
                'status': 'accepted',
                'corrected_smiles': vlm_smiles,
                'similarity': similarity,
                'mcs_coverage': mcs_coverage,
                'atom_diff': atom_diff,
                'reason': 'molnextr_truncated_vlm_recovered',
            }
        return {
            'status': 'keep_molnextr',
            'corrected_smiles': molnextr_smiles,
            'similarity': similarity,
            'mcs_coverage': mcs_coverage,
            'atom_diff': atom_diff,
            'reason': 'molnextr_truncated_vlm_invalid',
        }

    if has_quality_issues:
        if mcs_coverage >= 0.7 and abs(atom_diff) <= 2 and vlm_valid:
            return {
                'status': 'accepted',
                'corrected_smiles': vlm_smiles,
                'similarity': similarity,
                'mcs_coverage': mcs_coverage,
                'atom_diff': atom_diff,
                'reason': 'quality_issue_simple_correction',
            }
        return {
            'status': 'keep_molnextr',
            'corrected_smiles': molnextr_smiles,
            'similarity': similarity,
            'mcs_coverage': mcs_coverage,
            'atom_diff': atom_diff,
            'reason': 'quality_issue_uncertain',
        }

    if mcs_coverage < 0.5:
        return {
            'status': 'rejected',
            'corrected_smiles': molnextr_smiles,
            'similarity': similarity,
            'mcs_coverage': mcs_coverage,
            'atom_diff': atom_diff,
            'reason': 'vlm_and_molnextr_diverge',
        }

    if mcs_coverage >= 0.95 and abs(atom_diff) <= 1:
        if vlm_valid:
            return {
                'status': 'accepted',
                'corrected_smiles': vlm_smiles,
                'similarity': similarity,
                'mcs_coverage': mcs_coverage,
                'atom_diff': atom_diff,
                'reason': 'simple_atom_correction',
            }
        return {
            'status': 'keep_molnextr',
            'corrected_smiles': molnextr_smiles,
            'similarity': similarity,
            'mcs_coverage': mcs_coverage,
            'atom_diff': atom_diff,
            'reason': 'vlm_smiles_invalid_fragment',
        }

    both_ringed = (
        _ring_signature(mx_stripped) is not None
        and _ring_signature(vlm_stripped) is not None
    )
    if both_ringed and ring_match and abs(atom_diff) == 1 and vlm_valid:
        return {
            'status': 'accepted',
            'corrected_smiles': vlm_smiles,
            'similarity': similarity,
            'mcs_coverage': mcs_coverage,
            'atom_diff': atom_diff,
            'reason': 'ring_match_single_atom_correction',
        }

    return {
        'status': 'keep_molnextr',
        'corrected_smiles': molnextr_smiles,
        'similarity': similarity,
        'mcs_coverage': mcs_coverage,
        'atom_diff': atom_diff,
        'reason': 'medium_divergence',
    }
