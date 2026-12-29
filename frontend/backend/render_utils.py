from __future__ import annotations

from rdkit import Chem


def get_atom_render_label(atom: Chem.Atom) -> str:
    for prop_name in ("molFileAlias", "atomLabel"):
        try:
            if atom.HasProp(prop_name):
                label = atom.GetProp(prop_name).strip()
                if label:
                    return label
        except Exception:
            continue

    try:
        label = Chem.GetAtomAlias(atom).strip()
        if label:
            return label
    except Exception:
        pass
    return ""


def over_valent_labels(mol: Chem.Mol) -> dict[int, str]:
    table = Chem.GetPeriodicTable()
    labels: dict[int, str] = {}
    for atom in mol.GetAtoms():
        if not atom.GetAtomicNum():
            continue
        try:
            allowed = max(table.GetValenceList(atom.GetAtomicNum()))
        except Exception:
            continue
        if atom.GetValence(Chem.ValenceType.EXPLICIT) > allowed:
            labels[atom.GetIdx()] = f"{atom.GetSymbol()}?"
    return labels


def apply_atom_render_labels(drawer, mol: Chem.Mol) -> None:
    draw_options = drawer.drawOptions()
    for atom in mol.GetAtoms():
        label = get_atom_render_label(atom)
        if label:
            draw_options.atomLabels[atom.GetIdx()] = label
