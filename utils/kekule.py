from itertools import combinations

from rdkit import Chem, rdBase

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE


def _allowed_valences(mol):
    table = Chem.GetPeriodicTable()
    allowed = {}
    for atom in mol.GetAtoms():
        number = atom.GetAtomicNum()
        try:
            allowed[atom.GetIdx()] = max(table.GetValenceList(number)) if number else 0
        except Exception:
            allowed[atom.GetIdx()] = 0
    return allowed


def _pyrrole_candidates(mol):
    five = [set(ring) for ring in Chem.GetSymmSSSR(mol) if len(ring) == 5]
    return [
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.GetAtomicNum() == 7 and atom.GetIsAromatic() and atom.GetFormalCharge() == 0
        and atom.GetDegree() == 2 and not atom.GetNumExplicitHs()
        and all(bond.GetIsAromatic() for bond in atom.GetBonds())
        and any(atom.GetIdx() in ring for ring in five)
    ]


def _kekulized(mol):
    work = Chem.RWMol(mol)
    Chem.Kekulize(work, clearAromaticFlags=True)
    return Chem.MolToMolBlock(work, kekulize=False)


def _ring_plan(mol, bonds, doubled, used, allowed):
    taken, load, plan = set(doubled), dict(used), []
    for offset, bond in enumerate(bonds):
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        order = DOUBLE if offset % 2 == 0 else SINGLE
        if len(bonds) % 2 and offset == len(bonds) - 1:
            order = SINGLE
        if order == DOUBLE and (a in taken or b in taken or load[a] >= allowed[a] or load[b] >= allowed[b]):
            order = SINGLE
        plan.append((bond, order))
        if order == DOUBLE:
            taken.update((a, b))
            load[a] += 1
            load[b] += 1
    nitrogens = sum(
        1 for bond, order in plan if order == DOUBLE
        and any(mol.GetAtomWithIdx(index).GetAtomicNum() == 7 for index in (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
    )
    return (nitrogens, -sum(order == DOUBLE for _, order in plan)), plan, taken, load


def _alternate(mol):
    allowed = _allowed_valences(mol)
    used = dict.fromkeys(allowed, 0)
    doubled = set()
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        order = 1 if bond.GetIsAromatic() else int(round(bond.GetBondTypeAsDouble()))
        used[a] += order
        used[b] += order
        if order == 2:
            doubled.update((a, b))
    for ring in sorted((list(ring) for ring in Chem.GetSymmSSSR(mol)), key=len):
        bonds = [bond for a, b in zip(ring, ring[1:] + ring[:1])
                 if (bond := mol.GetBondBetweenAtoms(a, b)).GetIsAromatic()]
        if not bonds:
            continue
        rotated = [bonds[index:] + bonds[:index] for index in range(len(bonds))]
        _, plan, doubled, used = min(
            (_ring_plan(mol, candidate, doubled, used, allowed) for candidate in rotated),
            key=lambda item: item[0],
        )
        for bond, order in plan:
            bond.SetBondType(order)
            bond.SetIsAromatic(False)
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            bond.SetBondType(SINGLE)
            bond.SetIsAromatic(False)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(False)


def molblock_kekule(mol, **options):
    with rdBase.BlockLogs():
        try:
            return Chem.MolToMolBlock(mol, kekulize=True, **options)
        except Exception:
            pass
        if not any(bond.GetIsAromatic() for bond in mol.GetBonds()):
            return Chem.MolToMolBlock(mol, kekulize=False, **options)
        Chem.FastFindRings(mol)
        candidates = _pyrrole_candidates(mol)
        for size in range(len(candidates), 0, -1):
            for chosen in combinations(candidates, size):
                work = Chem.RWMol(mol)
                for index in chosen:
                    work.GetAtomWithIdx(index).SetNumExplicitHs(1)
                    work.GetAtomWithIdx(index).SetNoImplicit(True)
                try:
                    return _kekulized(work)
                except Exception:
                    continue
        work = Chem.RWMol(mol)
        _alternate(work)
        return Chem.MolToMolBlock(work, kekulize=False, **options)
