from __future__ import annotations

from typing import Any

from rdkit import Chem

HETERO_SYMBOLS = ("N", "O", "S", "P")


def _find_single_dummy(mol: Chem.Mol) -> int | None:
    dummies = [
        a.GetIdx()
        for a in mol.GetAtoms()
        if a.GetAtomicNum() == 0 or a.GetSymbol() in ("*", "R", "R#")
    ]
    return dummies[0] if len(dummies) == 1 else None


def _is_carbonyl_carbon(mol: Chem.Mol, idx: int) -> bool:
    atom = mol.GetAtomWithIdx(idx)
    if atom.GetSymbol() != "C":
        return False
    for n in atom.GetNeighbors():
        b = mol.GetBondBetweenAtoms(idx, n.GetIdx())
        if b is not None and n.GetSymbol() == "O" and b.GetBondType() == Chem.BondType.DOUBLE:
            return True
    return False


def _drop_ghost_and_rebond(mol: Chem.Mol, dummy_idx: int, ghost_idx: int, target_idx: int, bond_type: Chem.BondType) -> str | None:
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(target_idx).SetAtomMapNum(98)
    for n in mol.GetAtomWithIdx(ghost_idx).GetNeighbors():
        b = mol.GetBondBetweenAtoms(ghost_idx, n.GetIdx())
        if b is not None:
            rw.RemoveBond(ghost_idx, n.GetIdx())
    rw.RemoveAtom(ghost_idx)
    repaired = rw.GetMol()
    new_dummy = _find_single_dummy(repaired)
    new_target = None
    for atom in repaired.GetAtoms():
        if atom.GetAtomMapNum() == 98:
            new_target = atom.GetIdx()
            break
    if new_dummy is None or new_target is None:
        return None
    try:
        rw2 = Chem.RWMol(repaired)
        rw2.GetAtomWithIdx(new_target).SetAtomMapNum(0)
        if rw2.GetBondBetweenAtoms(new_dummy, new_target) is None:
            rw2.AddBond(new_dummy, new_target, bond_type)
        repaired = rw2.GetMol()
        Chem.SanitizeMol(repaired)
        if _find_single_dummy(repaired) is None:
            return None
        return Chem.MolToMolBlock(repaired)
    except Exception:
        return None


def _path_to_heteroatom(mol: Chem.Mol, start_idx: int, exclude: int, max_depth: int = 3) -> list[int] | None:
    from collections import deque
    queue: deque[tuple[int, list[int]]] = deque([(start_idx, [start_idx])])
    visited: set[int] = {start_idx, exclude}
    while queue:
        curr, path = queue.popleft()
        if len(path) > max_depth:
            continue
        atom = mol.GetAtomWithIdx(curr)
        for nb in atom.GetNeighbors():
            nbidx = nb.GetIdx()
            if nbidx in visited:
                continue
            nbsym = nb.GetSymbol()
            if nbsym in HETERO_SYMBOLS:
                return path + [nbidx]
            if nbsym == "C":
                visited.add(nbidx)
                queue.append((nbidx, path + [nbidx]))
    return None


def _collect_carbon_subtree(mol: Chem.Mol, start_idx: int, exclude: int, dummy_idx: int | None = None) -> tuple[set[int], bool]:
    visited: set[int] = {start_idx}
    stack = [start_idx]
    while stack:
        curr = stack.pop()
        atom = mol.GetAtomWithIdx(curr)
        for nb in atom.GetNeighbors():
            nbidx = nb.GetIdx()
            if nbidx == exclude or nbidx in visited or nbidx == dummy_idx:
                continue
            if nb.GetSymbol() not in ("C", "H"):
                return visited, False
            if nb.GetSymbol() == "C" and nb.IsInRing():
                return visited, False
            visited.add(nbidx)
            stack.append(nbidx)
    return visited, True


def _drop_carbon_branches(mol: Chem.Mol, center_idx: int, branch_indices: list[tuple[int, str]]) -> str | None:
    rw = Chem.RWMol(mol)
    dummy_idx = _find_single_dummy(mol)

    atoms_to_remove: set[int] = set()
    for bidx, _ in branch_indices:
        subtree, is_safe = _collect_carbon_subtree(mol, bidx, center_idx, dummy_idx)
        if not is_safe:
            return None
        atoms_to_remove.update(subtree)

    if not atoms_to_remove:
        return None

    for aidx in atoms_to_remove:
        atom = rw.GetAtomWithIdx(aidx)
        for nb in list(atom.GetNeighbors()):
            b = rw.GetBondBetweenAtoms(aidx, nb.GetIdx())
            if b is not None:
                rw.RemoveBond(aidx, nb.GetIdx())

    for aidx in sorted(atoms_to_remove, reverse=True):
        rw.RemoveAtom(aidx)

    repaired = rw.GetMol()
    try:
        Chem.SanitizeMol(repaired)
        if _find_single_dummy(repaired) is None:
            return None
        if len(Chem.GetMolFrags(repaired)) != 1:
            return None
        return Chem.MolToMolBlock(repaired)
    except Exception:
        return None


def repair_ghost_attachment_carbon(molblock: str, mask_context: dict[str, Any] | None = None) -> tuple[str, str]:
    if not molblock:
        return molblock, "not_applicable"
    mol = Chem.MolFromMolBlock(molblock, sanitize=False)
    if mol is None:
        return molblock, "unparseable"
    dummy_idx = _find_single_dummy(mol)
    if dummy_idx is None:
        return molblock, "not_applicable"
    dummy = mol.GetAtomWithIdx(dummy_idx)
    dummy_neighbors = [n.GetIdx() for n in dummy.GetNeighbors()]
    if len(dummy_neighbors) != 1:
        return molblock, "not_applicable"
    ghost_idx = dummy_neighbors[0]
    ghost = mol.GetAtomWithIdx(ghost_idx)
    if ghost.GetSymbol() != "C":
        return molblock, "not_applicable"
    others = [
        (n.GetIdx(), n.GetSymbol())
        for n in ghost.GetNeighbors()
        if n.GetIdx() != dummy_idx
    ]

    carbon_branches = [(idx, sym) for idx, sym in others if sym == "C"]
    heteros = [(idx, sym) for idx, sym in others if sym in HETERO_SYMBOLS]
    norm_coords = (mask_context or {}).get("atom_norm_coords") or []

    def _on_attachment_mark(atom_idx: int) -> bool:
        if not mask_context or not (0 <= atom_idx < len(norm_coords)):
            return False
        point = norm_coords[atom_idx]
        if point is None:
            return False
        px, py = float(point[0]), float(point[1])
        return _point_in_masks(
            px, 1.0 - py, mask_context, classes=("wavy", "asterisk"), expand=0.2,
        )

    ghost_on_mark = _on_attachment_mark(ghost_idx)

    if ghost_on_mark and carbon_branches and len(heteros) == 1:
        target_idx, _ = heteros[0]
        if all(sym in HETERO_SYMBOLS or sym == "C" for _, sym in others):
            new_block = _drop_carbon_branches(mol, ghost_idx, carbon_branches)
            if new_block is not None:
                return new_block, "repaired_amino"

    if ghost_on_mark and not heteros and len(carbon_branches) >= 2:
        leads_to_hetero = []
        dead_end_carbons = []
        for cidx, _ in carbon_branches:
            path = _path_to_heteroatom(mol, cidx, exclude=ghost_idx, max_depth=3)
            if path is not None:
                leads_to_hetero.append((cidx, path))
            else:
                dead_end_carbons.append((cidx, _))
        if len(leads_to_hetero) == 1 and dead_end_carbons:
            chain_cidx, hetero_path = leads_to_hetero[0]
            target_hetero_idx = hetero_path[-1]
            atoms_to_remove: set[int] = set()
            abort = False
            for cidx, _ in dead_end_carbons:
                subtree, is_safe = _collect_carbon_subtree(mol, cidx, ghost_idx, dummy_idx)
                if not is_safe:
                    abort = True
                    break
                atoms_to_remove.update(subtree)
            if abort:
                return molblock, "not_applicable"
            for intermediate_c in hetero_path[:-1]:
                atoms_to_remove.add(intermediate_c)

            rw = Chem.RWMol(mol)
            rw.GetAtomWithIdx(target_hetero_idx).SetAtomMapNum(99)
            for aidx in atoms_to_remove:
                atom = rw.GetAtomWithIdx(aidx)
                for nb in list(atom.GetNeighbors()):
                    b = rw.GetBondBetweenAtoms(aidx, nb.GetIdx())
                    if b is not None:
                        rw.RemoveBond(aidx, nb.GetIdx())
            for aidx in sorted(atoms_to_remove, reverse=True):
                rw.RemoveAtom(aidx)

            repaired = rw.GetMol()
            new_dummy = _find_single_dummy(repaired)
            if new_dummy is None:
                return molblock, "not_applicable"
            new_center_atoms = repaired.GetAtomWithIdx(new_dummy).GetNeighbors()
            if len(new_center_atoms) != 1:
                return molblock, "not_applicable"
            new_center_idx = new_center_atoms[0].GetIdx()

            new_hetero_idx = None
            for atom in repaired.GetAtoms():
                if atom.GetAtomMapNum() == 99:
                    new_hetero_idx = atom.GetIdx()
                    break
            if new_hetero_idx is None or new_hetero_idx == new_center_idx:
                return molblock, "not_applicable"
            if repaired.GetBondBetweenAtoms(new_center_idx, new_hetero_idx) is None:
                rw2 = Chem.RWMol(repaired)
                rw2.AddBond(new_center_idx, new_hetero_idx, Chem.BondType.SINGLE)
                repaired = rw2.GetMol()
            rw3 = Chem.RWMol(repaired)
            for atom in rw3.GetAtoms():
                if atom.GetAtomMapNum() == 99:
                    atom.SetAtomMapNum(0)
            repaired = rw3.GetMol()

            try:
                Chem.SanitizeMol(repaired)
                if _find_single_dummy(repaired) is None:
                    return molblock, "not_applicable"
                if len(Chem.GetMolFrags(repaired)) != 1:
                    return molblock, "not_applicable"
                return Chem.MolToMolBlock(repaired), "repaired_amino_delayed"
            except Exception:
                return molblock, "not_applicable"

    if ghost_on_mark and len(others) == 1:
        c_idx, c_sym = others[0]
        if c_sym == "C" and _is_carbonyl_carbon(mol, c_idx):
            new_block = _drop_ghost_and_rebond(mol, dummy_idx, ghost_idx, c_idx, Chem.BondType.SINGLE)
            if new_block is not None:
                return new_block, "repaired_amide"

    if mask_context and len(others) == 1:
        idx, sym = others[0]
        if sym in HETERO_SYMBOLS:
            norm_coords = mask_context.get("atom_norm_coords") or []
            if 0 <= dummy_idx < len(norm_coords) and norm_coords[dummy_idx] is not None:
                dx, dy = norm_coords[dummy_idx]
                far_from_mark = not _point_in_masks(
                    dx, 1.0 - dy, mask_context, classes=("wavy", "asterisk"),
                    expand=0.15,
                )
                if far_from_mark and _has_attachment_mark(mask_context):
                    gt_bond = mol.GetBondBetweenAtoms(ghost_idx, idx)
                    bt = gt_bond.GetBondType() if gt_bond is not None else Chem.BondType.SINGLE
                    new_block = _drop_ghost_and_rebond(mol, dummy_idx, ghost_idx, idx, bt)
                    if new_block is not None:
                        return new_block, "repaired_mask"

    return molblock, "not_applicable"


def apply_ghost_repair(result: dict[str, Any], *, expected_type: str, mask_context: dict[str, Any] | None = None) -> dict[str, Any]:
    if str(expected_type or "").strip().lower() not in {"fragment", "markush"}:
        return result
    if not isinstance(result, dict):
        return result
    molblock = result.get("predicted_molfile") or ""
    if not molblock:
        return result
    new_block, status = repair_ghost_attachment_carbon(molblock, mask_context=mask_context)
    if not status.startswith("repaired"):
        return result
    new_smiles = ""
    try:
        m = Chem.MolFromMolBlock(new_block, sanitize=False)
        if m is not None:
            Chem.SanitizeMol(m)
            if len(Chem.GetMolFrags(m)) != 1:
                return result
            new_smiles = Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)
    except Exception:
        new_smiles = ""
    if not new_smiles:
        return result
    result["predicted_molfile"] = new_block
    result["predicted_smiles"] = new_smiles
    existing = result.get("graph_ghost_repair")
    result["graph_ghost_repair"] = {"status": status, **(existing if isinstance(existing, dict) else {})}
    return result


def _point_in_masks(cx: float, cy: float, mask_context: dict[str, Any] | None, classes: tuple[str, ...] | None = None, expand: float = 0.0) -> bool:
    if not mask_context:
        return False
    detections = mask_context.get("detections") or []
    for det in detections:
        if classes and det.get("class") not in classes:
            continue
        dcx = float(det.get("cx", -1))
        dcy = float(det.get("cy", -1))
        bw = float(det.get("bw", 0)) + expand
        bh = float(det.get("bh", 0)) + expand
        if bw <= 0 or bh <= 0:
            continue
        if dcx - bw / 2 <= cx <= dcx + bw / 2 and dcy - bh / 2 <= cy <= dcy + bh / 2:
            return True
    return False


def _has_attachment_mark(mask_context: dict[str, Any] | None, classes: tuple[str, ...] = ("wavy", "asterisk")) -> bool:
    if not mask_context:
        return False
    return any(d.get("class") in classes for d in (mask_context.get("detections") or []))
