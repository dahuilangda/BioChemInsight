""" chemical rules"""
import copy
import importlib.util
from pathlib import Path
import functools
import itertools
import string
import traceback
import numpy as np
import multiprocessing
import rdkit
from rdkit.Chem import rdFMCS, rdDepictor
import rdkit.Chem as Chem
rdkit.RDLogger.DisableLog('rdApp.*')
from SmilesPE.pretokenizer import atomwise_tokenizer
from .abbrs import RGROUP_SYMBOLS, ABBREVIATIONS, VALENCES, FORMULA_REGEX,SUBSTITUTIONS
import difflib
import re


class FunctionalGroupExpansionError(ValueError):
    """Raised when a predicted Markush/abbreviation atom cannot be expanded exactly."""


NUMBERED_DUMMY_ALIAS_RE = re.compile(r"^\[(\d+)\*\]$")
EMBEDDED_VARIABLE_RE = re.compile(r"(?<![A-Za-z])[RXYQW](?![a-z])|(?<=[A-Z])[RXYQW]")


def _load_label_classifier():
    path = Path(__file__).resolve().parents[1] / 'markush_labels.py'
    spec = importlib.util.spec_from_file_location('_markush_labels', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.is_markush_label


_is_variable_label = _load_label_classifier()

# Group-18 atomic numbers (He, Ne, Ar, Kr, Xe, Rn). Noble-gas atoms form no
# covalent bonds, so a BONDED decoded symbol whose only chemical reading is a
# noble gas (e.g. 'Me' misread as 'Ne') cannot be an element reading; see
# _expand_functional_group, where such labels are routed to the existing
# R-group/attachment semantics and flagged non-fatally.
NOBLE_GAS_ATOMIC_NUMBERS = frozenset({2, 10, 18, 36, 54, 86})

# Characters that legitimately occur in decoded atom symbols / abbreviation
# keys (letters, digits, and the SMILES/Markush punctuation used by the vocab
# and by ABBREVIATIONS/RGROUP_SYMBOLS, e.g. 'R#', 'R'', 't-Bu', 'B(OH)2',
# '[1*]'). Anything else at a symbol edge is a layout/segmentation artifact.
_SYMBOL_CORE_CHARS = set(string.ascii_letters + string.digits + "()*+-[]#%@':")

_WHITESPACE_RUN_RE = re.compile(r"\s+")

# Edge-only artifact punctuation: printable ASCII outside _SYMBOL_CORE_CHARS.
# Only stripped at the two ends of a symbol; the interior is never rewritten.
_SYMBOL_EDGE_ARTIFACTS = "".join(
    ch for ch in (chr(code) for code in range(0x21, 0x7F))
    if ch not in _SYMBOL_CORE_CHARS
)


def canonicalize_symbol_spelling(symbol):
    """Map a garbled spelling of a KNOWN symbol onto the known symbol itself.

    Decoded atom symbols are contiguous vocab tokens: they never contain
    whitespace, and the tables never use edge punctuation outside
    _SYMBOL_CORE_CHARS. Whitespace runs and foreign edge punctuation can
    therefore only be recognition/layout artifacts ('M e' for 'Me',
    'OMe,' for 'OMe', 'EtOH ' for 'EtOH'). A normalized candidate is accepted
    ONLY on an exact ABBREVIATIONS/RGROUP_SYMBOLS hit (closed world), so this
    can never invent chemistry — it can only route a garbled spelling of a
    known symbol through the existing exact-hit paths. Symbols that are exact
    table hits, that parse as real atoms, or that contain no artifacts are
    returned unchanged.
    """
    text = str(symbol or "")
    if not text or text in ABBREVIATIONS or text in RGROUP_SYMBOLS:
        return text
    candidates = []
    collapsed = _WHITESPACE_RUN_RE.sub("", text)
    if collapsed != text:
        candidates.append(collapsed)
    trimmed = collapsed.strip(_SYMBOL_EDGE_ARTIFACTS)
    if trimmed != collapsed:
        candidates.append(trimmed)
    for candidate in candidates:
        if candidate and candidate != text and (
            candidate in ABBREVIATIONS or candidate in RGROUP_SYMBOLS
        ):
            return candidate
    return text


def _is_noble_gas_label(symbol) -> bool:
    """True when the label text reads as a group-18 element symbol."""
    text = str(symbol or "").strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text:
        return False
    try:
        return Chem.GetPeriodicTable().GetAtomicNumber(text) in NOBLE_GAS_ATOMIC_NUMBERS
    except Exception:
        return False


def _is_noble_gas_fragment(mol) -> bool:
    """True when every atom of the expanded fragment is a noble gas."""
    if mol is None:
        return False
    atoms = list(mol.GetAtoms())
    return bool(atoms) and all(
        atom.GetAtomicNum() in NOBLE_GAS_ATOMIC_NUMBERS for atom in atoms
    )


# Element symbols that double as Markush letters. Which reading holds is a
# property of the atom's context, so _variable_letter_atoms decides per atom.
MARKUSH_LETTERS = frozenset({"B", "K", "U", "V", "W", "Y"})
R_LETTER_RE = re.compile(r"R[a-z]")
R_GROUP_IN_LABEL_RE = re.compile(r"R\d")
FORMULA_ELEMENTS = frozenset({
    "H", "B", "C", "N", "O", "F", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "K", "Ca", "Ti", "Fe", "Ni", "Cu",
    "Zn", "As", "Se", "Br", "Ag", "Sn", "I", "Hg", "Pt",
})
FORMULA_ATOM_CAP = 24


def _bare_label(symbol) -> str:
    text = str(symbol or "").strip()
    return text[1:-1].strip() if text.startswith("[") and text.endswith("]") else text


def _has_attachment_point(mol) -> bool:
    """Whether an expanded fragment carries a free valence to attach with."""
    return any(a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())


def _variable_letter_text(symbol) -> bool:
    """Bare letters the classifier's table-based rules do not cover: a bare
    Markush letter, a bare R-letter. Bare noble gases are handled by the
    noble-gas rescue below, so they are excluded here."""
    if str(symbol).startswith("["):
        return False
    text = _bare_label(symbol)
    if _is_noble_gas_label(text):
        return False
    return text in MARKUSH_LETTERS or bool(R_LETTER_RE.fullmatch(text))


def _labelled_atom(symbol) -> Chem.Atom:
    atom = Chem.Atom("*")
    atom.SetProp("atomLabel", _bare_label(symbol))
    return atom


def _closes_ring(edges, atom: int, first: int, second: int) -> bool:
    """Whether a path from first to second avoids atom, i.e. atom sits on a ring."""
    seen = {first}
    frontier = [first]
    while frontier:
        current = frontier.pop()
        for other in range(len(edges)):
            if other in seen or other == atom or not edges[current][other]:
                continue
            if other == second:
                return True
            seen.add(other)
            frontier.append(other)
    return False


def _variable_letter_atoms(symbols, edges) -> set:
    """Indices of bracket element tokens that read as Markush letters here: a
    bonded noble gas, or an uncharged atom of degree one or two on single
    bonds to carbon whose symbol doubles as a variable letter and which does
    not close a ring. Boron must be terminal."""
    table = Chem.GetPeriodicTable()
    chosen = set()
    for i, symbol in enumerate(symbols):
        symbol = str(symbol)
        if not (symbol.startswith("[") and symbol.endswith("]")):
            continue
        text = _bare_label(symbol)
        try:
            number = table.GetAtomicNumber(text)
        except Exception:
            continue
        bonds = [j for j in range(len(symbols)) if j != i and edges[i][j]]
        if number in NOBLE_GAS_ATOMIC_NUMBERS and bonds:
            chosen.add(i)
            continue
        if not 0 < len(bonds) <= 2:
            continue
        if text not in MARKUSH_LETTERS and not R_LETTER_RE.fullmatch(text):
            continue
        # A substituent variable only hangs off the carbon skeleton; an atom
        # bonded to oxygen, a halogen, nitrogen, phosphorus or sulfur is the
        # element (tungstates, vanadyls, boronic acids, catalysts).
        if text == "B" and len(bonds) != 1:
            continue
        if len(bonds) == 2 and _closes_ring(edges, i, *bonds):
            continue
        if all(edges[i][j] in (1, 5, 6)
               and _atom_from_predicted_symbol(symbols[j]).GetSymbol() == "C"
               for j in bonds):
            chosen.add(i)
    return chosen


def _abbreviation_atoms(symbol) -> int:
    mol = Chem.MolFromSmiles(ABBREVIATIONS[symbol].smiles)
    return mol.GetNumAtoms() if mol is not None else 12


def _formula_tokens(symbol) -> list[str] | None:
    """Tokens of a condensed formula the parser may read: counts of at most
    three digits, balanced parentheses, listed abbreviations, R-group markers
    and element symbols that occur in formula text. The tokens must spell the
    whole symbol, so no character of an unlisted abbreviation is dropped or
    split, and the group may not exceed FORMULA_ATOM_CAP atoms."""
    if len(symbol) > 20:
        return None
    tokens = FORMULA_REGEX.findall(symbol)
    if "".join(tokens) != symbol:
        return None
    atoms = 0
    last = 0
    depth = 0
    for token in tokens:
        if token.isdigit():
            if len(token) > 3:
                return None
            atoms += last * (int(token) - 1)
            last *= int(token)
        elif token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth < 0:
                return None
        else:
            if token in ABBREVIATIONS:
                last = _abbreviation_atoms(token)
            elif token in FORMULA_ELEMENTS or R_LETTER_RE.fullmatch(token):
                last = 1
            else:
                return None
            atoms += last
        if atoms > FORMULA_ATOM_CAP:
            return None
    return tokens if depth == 0 else None


def get_smiles_stereo_list(smiles):
    pat = re.compile(r'\[C@[\w\d]*\]|\[C@@[\w\d]*\]')
    lst = []
    for m in pat.finditer(smiles):
        if '@@' in m.group():
            lst.append('@@')
        else:
            lst.append('@')
    return lst

def flip_stereo_in_smiles(smiles, flip_indices):
    pat = re.compile(r'\[C@[\w\d]*\]|\[C@@[\w\d]*\]')
    matches = list(pat.finditer(smiles))
    assert len(matches) >= max(flip_indices, default=-1) + 1, "索引越界"
    smiles_new = smiles
    offset = 0
    for idx in flip_indices:
        m = matches[idx]
        start, end = m.start() + offset, m.end() + offset
        orig = smiles_new[start:end]
        if '@@' in orig:
            flipped = orig.replace('@@', '@')
        else:
            flipped = orig.replace('@', '@@')
        smiles_new = smiles_new[:start] + flipped + smiles_new[end:]
        offset += len(flipped) - len(orig)
    return smiles_new

def chirality_sign(coords):
    p0, p1, p2 = coords[:3]
    v1 = np.array([p1.x - p0.x, p1.y - p0.y])
    v2 = np.array([p2.x - p0.x, p2.y - p0.y])
    cross = v1[0]*v2[1] - v1[1]*v2[0]
    return np.sign(cross)

def align_chirality(smiles1, smiles2):
    try:
        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)

        # 1. Find MCS
        res = rdFMCS.FindMCS([mol1, mol2],
                             atomCompare=rdFMCS.AtomCompare.CompareElements,
                             bondCompare=rdFMCS.BondCompare.CompareOrder)
        mcs_mol = Chem.MolFromSmarts(res.smartsString)
        match1 = mol1.GetSubstructMatch(mcs_mol)
        match2 = mol2.GetSubstructMatch(mcs_mol)
        if not match1 or not match2:
            print("MCS映射失败，输出原始smiles2")
            return smiles2
        #print(f"mol1 MCS atoms: {match1}")
        #print(f"mol2 MCS atoms: {match2}")

        # 2. 2D coords for spatial arrangement comparison
        rdDepictor.Compute2DCoords(mol1)
        rdDepictor.Compute2DCoords(mol2)
        coords1 = [mol1.GetConformer().GetAtomPosition(i) for i in match1]
        coords2 = [mol2.GetConformer().GetAtomPosition(i) for i in match2]
        sign1 = chirality_sign(coords1)
        sign2 = chirality_sign(coords2)
        #print(f"mol1骨架排列: {sign1}，mol2骨架排列: {sign2}")
        is_mirror = (sign1 != sign2)

        # 3. Find chiral centers
        chiral1 = list(Chem.FindMolChiralCenters(mol1, includeUnassigned=False, includeCIP=True))
        chiral2 = list(Chem.FindMolChiralCenters(mol2, includeUnassigned=False, includeCIP=True))
        #print(f"mol1 chiral centers: {chiral1}")
        #print(f"mol2 chiral centers: {chiral2}")

        if len(chiral1) == 0:
            # 没有绝对手性，按SMILES手性符号逐一对齐
            stereo1 = get_smiles_stereo_list(smiles1)
            stereo2 = get_smiles_stereo_list(smiles2)
            #print("smiles1手性符号顺序:", stereo1)
            #print("smiles2手性符号顺序:", stereo2)
            flip_indices = []
            for i, (s1, s2) in enumerate(zip(stereo1, stereo2)):
                target = s1 if not is_mirror else ('@@' if s1 == '@' else '@')
                if s2 != target:
                    flip_indices.append(i)
            #print("需要flip的手性符号索引:", flip_indices)
            output_smiles2 = flip_stereo_in_smiles(smiles2, flip_indices)
            #print("对齐后smiles2:", output_smiles2)
            return output_smiles2
        if len(chiral1) != 0 and len(chiral2) != len(chiral1):
            #print("mol1,2有多个手性中心单没对齐，直接输出原始smiles2")
            return smiles2

        # 正常对齐手性（绝对R/S对齐）
        mol2_edit = Chem.RWMol(mol2)
        chiral1_dict = dict(chiral1)
        chiral2_dict = dict(chiral2)
        for i, idx1 in enumerate(match1):
            idx2 = match2[i]
            if idx1 in chiral1_dict:
                ref_chirality = chiral1_dict[idx1]
                if is_mirror:
                    ref_chirality = {'R':'S','S':'R'}.get(ref_chirality, ref_chirality)
                rs2 = chiral2_dict.get(idx2, None)
                #print(f"mol1原子{idx1}({ref_chirality}) <-> mol2原子{idx2}({rs2})")
                if rs2 is None:
                    pass
                elif ref_chirality == rs2:
                    pass
                else:
                    atom = mol2_edit.GetAtomWithIdx(idx2)
                    tag = atom.GetChiralTag()
                    if tag == Chem.CHI_TETRAHEDRAL_CW:
                        atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CCW)
                    elif tag == Chem.CHI_TETRAHEDRAL_CCW:
                        atom.SetChiralTag(Chem.CHI_TETRAHEDRAL_CW)

        mol2_new = mol2_edit.GetMol()
        Chem.SanitizeMol(mol2_new)
        smiles2_new = Chem.MolToSmiles(mol2_new, isomericSmiles=True)
        #print("手性对齐后的smiles2:", smiles2_new)
        return smiles2_new

    except Exception as e:
        print(f"发生异常，输出原始smiles2: {e}")
        return smiles2
    







def is_valid_mol(s, format_='atomtok'):
    if format_ == 'atomtok':
        mol = Chem.MolFromSmiles(s)
    elif format_ == 'inchi':
        if not s.startswith('InChI=1S'):
            s = f"InChI=1S/{s}"
        mol = Chem.MolFromInchi(s)
    else:
        raise NotImplemented
    return mol is not None


def _convert_smiles_to_inchi(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        inchi = Chem.MolToInchi(mol)
    except:
        inchi = None
    return inchi


def convert_smiles_to_inchi(smiles_list, num_workers=16):
    with multiprocessing.Pool(num_workers) as p:
        inchi_list = p.map(_convert_smiles_to_inchi, smiles_list, chunksize=128)
    n_success = sum([x is not None for x in inchi_list])
    r_success = n_success / len(inchi_list)
    inchi_list = [x if x else 'InChI=1S/H2O/h1H2' for x in inchi_list]
    return inchi_list, r_success


def merge_inchi(inchi1, inchi2):
    replaced = 0
    inchi1 = copy.deepcopy(inchi1)
    for i in range(len(inchi1)):
        if inchi1[i] == 'InChI=1S/H2O/h1H2':
            inchi1[i] = inchi2[i]
            replaced += 1
    return inchi1, replaced


def _get_num_atoms(smiles):
    try:
        return Chem.MolFromSmiles(smiles).GetNumAtoms()
    except:
        return 0


def get_num_atoms(smiles, num_workers=16):
    if type(smiles) is str:
        return _get_num_atoms(smiles)
    with multiprocessing.Pool(num_workers) as p:
        num_atoms = p.map(_get_num_atoms, smiles)
    return num_atoms


def normalize_nodes(nodes, flip_y=True):
    x, y = nodes[:, 0], nodes[:, 1]
    minx, maxx = min(x), max(x)
    miny, maxy = min(y), max(y)
    x = (x - minx) / max(maxx - minx, 1e-6)
    if flip_y:
        y = (maxy - y) / max(maxy - miny, 1e-6)
    else:
        y = (y - miny) / max(maxy - miny, 1e-6)
    return np.stack([x, y], axis=1)


def _verify_chirality(mol, coords, symbols, edges, debug=False):
    try:
        n = mol.GetNumAtoms()
        
        # Make a temp mol to find chiral centers
        mol_tmp = mol.GetMol()
        
        Chem.SanitizeMol(mol_tmp)
        #print(f"n: {n}", f"mol_tmp: {mol_tmp}")

        chiral_tags = ['[C@]', '[C@@]', '[C@H]', '[C@@H]']
        declared = {i for i, sym in enumerate(symbols) if any(tag in sym for tag in chiral_tags)}
        potential = {idx for idx, _ in Chem.FindMolChiralCenters(
            mol_tmp, includeUnassigned=True, includeCIP=False, useLegacyImplementation=False)}
        chiral_center_ids = sorted(declared | potential)
        if debug:
            print(f"chiral_center_ids (from symbols): {chiral_center_ids}")
        
        # correction to clear pre-condition violation (for some corner cases)
        for bond in mol.GetBonds():
            if bond.GetBondType() == Chem.BondType.SINGLE:
                bond.SetBondDir(Chem.BondDir.NONE)

        # Create conformer from 2D coordinate
        conf = Chem.Conformer(n)
        conf.Set3D(True)
        for i, (x, y) in enumerate(coords):
            conf.SetAtomPosition(i, (x, 1 - y, 0))
        mol.AddConformer(conf)
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol)
        # NOTE: seems that only AssignStereochemistryFrom3D can handle double bond E/Z
        # So we do this first, remove the conformer and add back the 2D conformer for chiral correction

        mol.RemoveAllConformers()
        conf = Chem.Conformer(n)
        conf.Set3D(False)
        for i, (x, y) in enumerate(coords):
            conf.SetAtomPosition(i, (x, 1 - y, 0))
        mol.AddConformer(conf)

        # Magic, inferring chirality from coordinates and BondDir. DO NOT CHANGE.
        Chem.SanitizeMol(mol)
        Chem.AssignChiralTypesFromBondDirs(mol)
        Chem.AssignStereochemistry(mol, force=True)

        # Second loop to reset any wedge/dash bond to be starting from the chiral center)
        for i in chiral_center_ids:
            for j in range(n):
                if edges[i][j] == 5:
                    # assert edges[j][i] == 6
                    mol.RemoveBond(i, j)
                    mol.AddBond(i, j, Chem.BondType.SINGLE)
                    mol.GetBondBetweenAtoms(i, j).SetBondDir(Chem.BondDir.BEGINWEDGE)
                elif edges[i][j] == 6:
                    # assert edges[j][i] == 5
                    mol.RemoveBond(i, j)
                    mol.AddBond(i, j, Chem.BondType.SINGLE)
                    mol.GetBondBetweenAtoms(i, j).SetBondDir(Chem.BondDir.BEGINDASH)
            Chem.AssignChiralTypesFromBondDirs(mol)
            Chem.AssignStereochemistry(mol, force=True)

        # reset chiral tags for non-carbon atom
        for atom in mol.GetAtoms():
            if atom.GetSymbol() != "C":
                atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
        mol = mol.GetMol()

    except Exception as e:
        if debug:
            raise e
        pass
    return mol


def _parse_tokens(tokens: list):
    """
    Parse tokens of condensed formula into list of pairs `(elt, num)`
    where `num` is the multiplicity of the atom (or nested condensed formula) `elt`
    Used by `_parse_formula`, which does the same thing but takes a formula in string form as input
    """
    elements = []
    i = 0
    j = 0
    while i < len(tokens):
        if tokens[i] == '(':
            while j < len(tokens) and tokens[j] != ')':
                j += 1
            elt = _parse_tokens(tokens[i + 1:j])
        else:
            elt = tokens[i]
        j += 1
        if j < len(tokens) and tokens[j].isnumeric():
            num = int(tokens[j])
            j += 1
        else:
            num = 1
        elements.append((elt, num))
        i = j
    return elements


def _parse_formula(formula: str):
    """
    Parse condensed formula into list of pairs `(elt, num)`
    where `num` is the subscript to the atom (or nested condensed formula) `elt`
    Example: "C2H4O" -> [('C', 2), ('H', 4), ('O', 1)]
    """
    tokens = FORMULA_REGEX.findall(formula)
    # if ''.join(tokens) != formula:
    #     tokens = FORMULA_REGEX_BACKUP.findall(formula)
    return _parse_tokens(tokens)


def _expand_carbon(elements: list):
    """
    Given list of pairs `(elt, num)`, output single list of all atoms in order,
    expanding carbon sequences (CaXb where a > 1 and X is halogen) if necessary
    Example: [('C', 2), ('H', 4), ('O', 1)] -> ['C', 'H', 'H', 'C', 'H', 'H', 'O'])
    """
    expanded = []
    i = 0
    while i < len(elements):
        elt, num = elements[i]
        # expand carbon sequence
        if elt == 'C' and num > 1 and i + 1 < len(elements):
            next_elt, next_num = elements[i + 1]
            quotient, remainder = next_num // num, next_num % num
            for _ in range(num):
                expanded.append('C')
                for _ in range(quotient):
                    expanded.append(next_elt)
            for _ in range(remainder):
                expanded.append(next_elt)
            i += 2
        # recurse if `elt` itself is a list (nested formula)
        elif isinstance(elt, list):
            new_elt = _expand_carbon(elt)
            for _ in range(num):
                expanded.append(new_elt)
            i += 1
        # simplest case: simply append `elt` `num` times
        else:
            for _ in range(num):
                expanded.append(elt)
            i += 1
    return expanded


def _expand_abbreviation(abbrev):
    """
    Expand abbreviation into its SMILES; also converts [Rn] to [n*]
    Used in `_condensed_formula_list_to_smiles` when encountering abbrev. in condensed formula
    """
    if abbrev in ABBREVIATIONS:
        return ABBREVIATIONS[abbrev].smiles
    if abbrev in RGROUP_SYMBOLS or (abbrev[0] == 'R' and abbrev[1:].isdigit()):
        if abbrev[1:].isdigit():
            return f'[{abbrev[1:]}*]'
        return '*'
    return f'[{abbrev}]'


def _get_bond_symb(bond_num):
    """
    Get SMILES symbol for a bond given bond order
    Used in `_condensed_formula_list_to_smiles` while writing the SMILES string
    """
    if bond_num == 0:
        return '.'
    if bond_num == 1:
        return ''
    if bond_num == 2:
        return '='
    if bond_num == 3:
        return '#'
    return ''


def _condensed_formula_list_to_smiles(formula_list, start_bond, end_bond=None, direction=None):
    """
    Converts condensed formula (in the form of a list of symbols) to smiles
    Input:
    `formula_list`: e.g. ['C', 'H', 'H', 'N', ['C', 'H', 'H', 'H'], ['C', 'H', 'H', 'H']] for CH2N(CH3)2
    `start_bond`: # bonds attached to beginning of formula
    `end_bond`: # bonds attached to end of formula (deduce automatically if None)
    `direction` (1, -1, or None): direction in which to process the list (1: left to right; -1: right to left; None: deduce automatically)
    Returns:
    `smiles`: smiles corresponding to input condensed formula
    `bonds_left`: bonds remaining at the end of the formula (for connecting back to main molecule); should equal `end_bond` if specified
    `num_trials`: number of trials
    `success` (bool): whether conversion was successful
    """
    # `direction` not specified: try left to right; if fails, try right to left
    if direction is None:
        num_trials = 1
        for dir_choice in [1, -1]:
            smiles, bonds_left, trials, success = _condensed_formula_list_to_smiles(formula_list, start_bond, end_bond, dir_choice)
            num_trials += trials
            if success:
                return smiles, bonds_left, num_trials, success
        return None, None, num_trials, False
    assert direction == 1 or direction == -1

    def dfs(smiles, bonds_left, cur_idx, add_idx):
        """
        `smiles`: SMILES string so far
        `cur_idx`: index (in list `formula`) of current atom (i.e. atom to which subsequent atoms are being attached)
        `cur_flat_idx`: index of current atom in list of atom tokens of SMILES so far
        `bonds_left`: bonds remaining on current atom for subsequent atoms to be attached to
        `add_idx`: index (in list `formula`) of atom to be attached to current atom
        `add_flat_idx`: index of atom to be added in list of atom tokens of SMILES so far
        Note: "atom" could refer to nested condensed formula (e.g. CH3 in CH2N(CH3)2)
        """
        num_trials = 1
        # end of formula: return result
        if (direction == 1 and add_idx == len(formula_list)) or (direction == -1 and add_idx == -1):
            if end_bond is not None and end_bond != bonds_left:
                return smiles, bonds_left, num_trials, False
            return smiles, bonds_left, num_trials, True

        # no more bonds but there are atoms remaining: conversion failed
        if bonds_left <= 0:
            return smiles, bonds_left, num_trials, False
        to_add = formula_list[add_idx]  # atom to be added to current atom

        if isinstance(to_add, list):  # "atom" added is a list (i.e. nested condensed formula): assume valence of 1
            if bonds_left > 1:
                # "atom" added does not use up remaining bonds of current atom
                # get smiles of "atom" (which is itself a condensed formula)
                add_str, val, trials, success = _condensed_formula_list_to_smiles(to_add, 1, None, direction)
                if val > 0:
                    add_str = _get_bond_symb(val + 1) + add_str
                num_trials += trials
                if not success:
                    return smiles, bonds_left, num_trials, False
                # put smiles of "atom" in parentheses and append to smiles; go to next atom to add to current atom
                result = dfs(smiles + f'({add_str})', bonds_left - 1, cur_idx, add_idx + direction)
            else:
                # "atom" added uses up remaining bonds of current atom
                # get smiles of "atom" and bonds left on it
                add_str, bonds_left, trials, success = _condensed_formula_list_to_smiles(to_add, 1, None, direction)
                num_trials += trials
                if not success:
                    return smiles, bonds_left, num_trials, False
                # append smiles of "atom" (without parentheses) to smiles; it becomes new current atom
                result = dfs(smiles + add_str, bonds_left, add_idx, add_idx + direction)
            smiles, bonds_left, trials, success = result
            num_trials += trials
            return smiles, bonds_left, num_trials, success

        # atom added is a single symbol (as opposed to nested condensed formula)
        for val in VALENCES.get(to_add, [1]):  # try all possible valences of atom added
            add_str = _expand_abbreviation(to_add)  # expand to smiles if symbol is abbreviation
            if bonds_left > val:  # atom added does not use up remaining bonds of current atom; go to next atom to add to current atom
                if cur_idx >= 0:
                    add_str = _get_bond_symb(val) + add_str
                result = dfs(smiles + f'({add_str})', bonds_left - val, cur_idx, add_idx + direction)
            else:  # atom added uses up remaining bonds of current atom; it becomes new current atom
                if cur_idx >= 0:
                    add_str = _get_bond_symb(bonds_left) + add_str
                result = dfs(smiles + add_str, val - bonds_left, add_idx, add_idx + direction)
            trials, success = result[2:]
            num_trials += trials
            if success:
                return result[0], result[1], num_trials, success
            if num_trials > 10000:
                break
        return smiles, bonds_left, num_trials, False

    cur_idx = -1 if direction == 1 else len(formula_list)
    add_idx = 0 if direction == 1 else len(formula_list) - 1
    return dfs('', start_bond, cur_idx, add_idx)


def get_smiles_from_symbol(symbol, mol, atom, bonds):
    """
    Convert symbol (abbrev. or condensed formula) to smiles
    If condensed formula, determine parsing direction and num. bonds on each side using coordinates
    """
    if symbol in ABBREVIATIONS:
        return ABBREVIATIONS[symbol].smiles
    if _formula_tokens(symbol) is None:
        return None

    total_bonds = int(sum([bond.GetBondTypeAsDouble() for bond in bonds]))
    formula_list = _expand_carbon(_parse_formula(symbol))
    smiles, bonds_left, num_trails, success = _condensed_formula_list_to_smiles(formula_list, total_bonds, None)
    if success:
        return smiles
    return None


def _replace_functional_group(smiles):
    smiles = smiles.replace('<unk>', 'C')
    for i, r in enumerate(RGROUP_SYMBOLS):
        symbol = f'[{r}]'
        if symbol in smiles:
            if r[0] == 'R' and r[1:].isdigit():
                smiles = smiles.replace(symbol, f'[{int(r[1:])}*]')
            else:
                smiles = smiles.replace(symbol, '*')
    # For unknown tokens (i.e. rdkit cannot parse), replace them with [{isotope}*], where isotope is an identifier.
    tokens = atomwise_tokenizer(smiles)
    new_tokens = []
    mappings = {}  # isotope : symbol
    isotope = 50
    for token in tokens:
        if token[0] == '[':
            parsed_atom = None if token[1:-1] in ABBREVIATIONS else Chem.AtomFromSmiles(token)
            if parsed_atom is None:
                while f'[{isotope}*]' in smiles or f'[{isotope}*]' in new_tokens:
                    isotope += 1
                placeholder = f'[{isotope}*]'
                mappings[isotope] = token[1:-1]
                new_tokens.append(placeholder)
                continue
        new_tokens.append(token)
    smiles = ''.join(new_tokens)
    return smiles, mappings


def convert_smiles_to_mol(smiles):
    if smiles is None or smiles == '':
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
    except:
        return None
    return mol


BOND_TYPES = {1: Chem.rdchem.BondType.SINGLE, 2: Chem.rdchem.BondType.DOUBLE, 3: Chem.rdchem.BondType.TRIPLE}


def _num_swaps_to_interconvert(orders):
    n = len(orders)
    seen = [False] * n
    nswaps = 0
    for i in range(n):
        if not seen[i]:
            j = i
            while orders[j] != i:
                j = orders[j]
                if j >= n:
                    raise ValueError("_num_swaps_to_interconvert: index outside range")
                seen[j] = True
                nswaps += 1
    return nswaps

    
def _expand_functional_group(mol, mappings, debug=True):
    notes = []

    def _need_expand(mol, mappings):
        return any([len(Chem.GetAtomAlias(atom)) > 0 for atom in mol.GetAtoms()]) or len(mappings) > 0

    if _need_expand(mol, mappings):
        mol_w = Chem.RWMol(mol)
        num_atoms = mol_w.GetNumAtoms()

        # 重置所有原子的自由基电子
        for atom in mol_w.GetAtoms():
            atom.SetNumRadicalElectrons(0)

        atoms_to_remove = []

        for i in range(num_atoms):
            atom = mol_w.GetAtomWithIdx(i)
            if atom.GetSymbol() != '*':
                continue

            # Expansion is driven by the atom's canonical label when present
            # (atomLabel, possibly artifact-normalized by
            # _atom_from_predicted_symbol); the raw molFileAlias glyph is
            # display/review metadata. Isotope mappings (SMILES decode path)
            # keep priority, as before.
            symbol = Chem.GetAtomAlias(atom)
            if atom.HasProp('atomLabel') and atom.GetProp('atomLabel'):
                symbol = atom.GetProp('atomLabel')
            isotope = atom.GetIsotope()
            if isotope > 0 and isotope in mappings:
                symbol = mappings[isotope]

            if not (isinstance(symbol, str) and len(symbol) > 0):
                continue
            # A label the decoder read as a bracket token ([PPh3], [CO2R1])
            # is printed text; a bare symbol comes from the SMILES path.
            alias = Chem.GetAtomAlias(atom)
            decoded = str(alias).startswith("[") and str(alias).endswith("]")

            # 裸 '*' 是 SMILES 通配符附件点（attachment point，atomic num 0，无缩写别名），
            # 必须原样保留，不能当成可展开的官能团缩写——否则 get_smiles_from_symbol('*')
            # 解析失败并抛 functional_group_expansion_failed:*（MoE specialist 的 fragment/
            # markush 输出正是裸 '*'，这是导致组装产出空 SMILES 的根因）。与 R-group 标记同理。
            if symbol == '*':
                continue

            if symbol in RGROUP_SYMBOLS or NUMBERED_DUMMY_ALIAS_RE.fullmatch(symbol) or symbol == 'R#':
                continue
            if _is_variable_label(symbol) or _variable_letter_text(symbol):
                atom.SetProp('atomLabel', symbol)
                continue

            bonds = atom.GetBonds()
            if decoded and (not bonds or EMBEDDED_VARIABLE_RE.search(symbol)):
                notes.append(f"superatom_label_kept:{symbol}")
                atom.SetProp('atomLabel', symbol)
                continue
            sub_smiles = get_smiles_from_symbol(symbol, mol_w, atom, bonds)

            # 从 SMILES 获得官能团分子
            mol_r = convert_smiles_to_mol(sub_smiles)
            # A bonded noble-gas label ('Me' misread as 'Ne', 'Kr', 'He', ...)
            # is chemically impossible as an element: group-18 atoms carry no
            # valence, so the expansion can never supply the attachment point
            # the graph asserts. Treat it like an R-group marker — keep the
            # labeled attachment point instead of discarding the whole
            # molecule — and flag it so gates/review still see the rescue.
            # Deliberately placed BEFORE any bond mutation so the `continue`
            # leaves the graph untouched (mirrors the RGROUP_SYMBOLS skip).
            if atom.GetDegree() > 0 and (
                _is_noble_gas_label(symbol) or _is_noble_gas_fragment(mol_r)
            ):
                notes.append(f"superatom_label_kept:{symbol}")
                if debug:
                    print(
                        f"Keeping bonded noble-gas label {symbol!r} as a labeled "
                        "attachment point (superatom_label_kept)"
                    )
                continue
            if mol_r is not None and not _has_attachment_point(mol_r):
                mol_r = None
            if mol_r is None:
                # Printed text the tables do not list: keep the decoded
                # label as a labeled attachment point, flagged like the
                # noble-gas rescue, so the molecule survives.
                if decoded:
                    notes.append(f"superatom_label_kept:{symbol}")
                    atom.SetProp('atomLabel', symbol)
                    atom.SetIsotope(0)
                    if debug:
                        print(f"Keeping unlisted label {symbol!r} as a labeled attachment point")
                    continue
                raise FunctionalGroupExpansionError(
                    f"functional_group_expansion_failed:{symbol}"
                )
            if decoded and sum(1 for a in mol_r.GetAtoms() if a.GetNumRadicalElectrons()) > len(bonds):
                notes.append(f"superatom_label_kept:{symbol}")
                atom.SetProp('atomLabel', symbol)
                atom.SetIsotope(0)
                continue

            # ====== 记录原始键信息 & 可能受影响的手性中心 ======
            bond_infos = []
            chiral_centers_affected = set()
            bonds_list = list(bonds)

            for bond in bonds_list:
                adj_idx = bond.GetOtherAtomIdx(i)
                bond_infos.append(
                    (
                        adj_idx,
                        int(round(bond.GetBondTypeAsDouble())),
                        bond.GetBondDir()
                    )
                )
                adj_atom = mol_w.GetAtomWithIdx(adj_idx)
                if adj_atom.GetChiralTag() != Chem.rdchem.ChiralType.CHI_UNSPECIFIED:
                    chiral_centers_affected.add(adj_idx)
            if any(order == 3 and mol_w.GetAtomWithIdx(adj_idx).GetAtomicNum() in (8, 16, 34, 52) for adj_idx, order, _ in bond_infos):
                raise FunctionalGroupExpansionError(f"functional_group_attachment_over_valent:{symbol}")

            # ====== 类 molzip_like：连接前标记手性中心邻居顺序 ======
            chiral_mark_dict = {}  # {chiral_idx: mark_name}
            for chiral_idx in chiral_centers_affected:
                chiral_atom = mol_w.GetAtomWithIdx(chiral_idx)
                tag = chiral_atom.GetChiralTag()
                if tag not in (
                    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
                    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
                ):
                    continue

                mark_name = f"__expand_chiral_mark_{chiral_idx}"
                chiral_mark_dict[chiral_idx] = mark_name

                neighbors_before = list(chiral_atom.GetNeighbors())
                order = 0
                for nbr in neighbors_before:
                    nbr.SetIntProp(mark_name, order)
                    order += 1

                if debug:
                    print(f"  Marking neighbor order of chiral center {chiral_idx} (before expansion)")
                    for idx_nb, nbr in enumerate(neighbors_before):
                        if nbr.HasProp(mark_name):
                            print(
                                f"    Neighbor {nbr.GetIdx()}: order {nbr.GetIntProp(mark_name)} "
                                f"(the {idx_nb}-th in GetNeighbors order)"
                            )

            if debug:
                print(f"Expanding functional group {symbol} (atom {i})")
                print(f"  bond_infos: {bond_infos}")
                print(f"  chiral_centers_affected: {chiral_centers_affected}")

            # ====== 断开 * 与主体之间的所有键，并用自由基“记”键阶 ======
            adjacent_indices = [bond.GetOtherAtomIdx(i) for bond in bonds_list]
            for adjacent_idx in adjacent_indices:
                mol_w.RemoveBond(i, adjacent_idx)

            adjacent_atoms = [mol_w.GetAtomWithIdx(adj_idx) for adj_idx in adjacent_indices]
            for adjacent_atom, bond in zip(adjacent_atoms, bonds_list):
                adjacent_atom.SetNumRadicalElectrons(int(bond.GetBondTypeAsDouble()))

            bonding_atoms_w = adjacent_indices  # 主体侧连接点

            if debug:
                print(f"  Main molecule connection points (bonding_atoms_w): {bonding_atoms_w}")

            # ====== 分析 sub_smiles 中的连接点顺序（官能团侧） ======
            sub_smiles_atoms = []
            if sub_smiles:
                try:
                    temp_mol = Chem.MolFromSmiles(sub_smiles)
                    if temp_mol:
                        for atm in temp_mol.GetAtoms():
                            if atm.GetNumRadicalElectrons() > 0:
                                sub_smiles_atoms.append(atm.GetIdx())
                        for atm in temp_mol.GetAtoms():
                            if atm.GetSymbol() == '*':
                                sub_smiles_atoms.append(atm.GetIdx())
                except Exception as e:
                    if debug:
                        print(f"  Failed to parse sub_smiles: {e}")

            bonding_atoms_r = []

            # 方法 1：按 sub_smiles 中自由基顺序确定连接点
            if sub_smiles and len(sub_smiles_atoms) > 0:
                base_idx = mol_w.GetNumAtoms()
                for star_idx in sub_smiles_atoms:
                    # star_idx 是 mol_r 中的原子 index
                    bonding_atoms_r.append(base_idx + star_idx)

            if len(bonding_atoms_r) == 0:
                raise FunctionalGroupExpansionError(
                    f"missing_functional_group_attachment_point:{symbol}"
                )
            if len(bonding_atoms_r) == 1 and len(bonding_atoms_w) > 1:
                bonding_atoms_r *= len(bonding_atoms_w)

            if debug:
                print(f"  Functional group connection points (bonding_atoms_r estimated): {bonding_atoms_r}")
                print(f"  sub_smiles: {sub_smiles}")
                print(f"  sub_smiles_atoms: {sub_smiles_atoms}")

            # ====== Combine 主体与官能团 ======
            combo = Chem.CombineMols(mol_w, mol_r)
            mol_w = Chem.RWMol(combo)

            # ====== 决定最终配对的 target_atoms（官能团侧连接点） ======
            target_atoms = []
            if len(bonding_atoms_r) == len(bonding_atoms_w):
                target_atoms = bonding_atoms_r
                if debug:
                    print(f"  Connection points count matches, matching in order: {bonding_atoms_w} -> {target_atoms}")
            elif len(bonding_atoms_r) >= len(bonding_atoms_w):
                target_atoms = bonding_atoms_r[:len(bonding_atoms_w)]
                if debug:
                    print(f"  More functional group connection points, taking first {len(bonding_atoms_w)}: {target_atoms}")
            else:
                raise FunctionalGroupExpansionError(
                    "functional_group_attachment_count_mismatch:"
                    f"{symbol}:main={len(bonding_atoms_w)}:group={len(bonding_atoms_r)}"
                )

            # ====== 加键 + 继承方向 + 传递手性标记 ======
            mol_w.UpdatePropertyCache(strict=False)
            carried = [(mol_w.GetAtomWithIdx(idx).GetTotalNumHs(),
                        mol_w.GetAtomWithIdx(idx).GetNumRadicalElectrons() or int(mol_w.GetAtomWithIdx(idx).GetAtomicNum() == 0))
                       for idx in target_atoms]
            spent = {}
            for info, target_idx in zip(bond_infos, target_atoms):
                adj_idx, order_val, bond_dir = info
                order_val = max(1, min(3, order_val))
                mol_w.GetAtomWithIdx(adj_idx).SetNumRadicalElectrons(order_val)
                spent[target_idx] = spent.get(target_idx, 0) + order_val

                # 避免重复加键
                existing_bond = mol_w.GetBondBetweenAtoms(adj_idx, target_idx)
                if existing_bond is None:
                    mol_w.AddBond(
                        adj_idx,
                        target_idx,
                        order=BOND_TYPES.get(order_val, Chem.rdchem.BondType.SINGLE),
                    )

                new_bond = mol_w.GetBondBetweenAtoms(adj_idx, target_idx)
                if new_bond is not None and bond_dir != Chem.BondDir.NONE:
                    new_bond.SetBondDir(bond_dir)

                # ====== 核心修正：从 dummy(*) 继承手性邻居顺序标记 ======
                # i 是当前正在展开的 '*' 原子索引
                dummy_atom = mol_w.GetAtomWithIdx(i)
                for chiral_idx, mark_name in chiral_mark_dict.items():
                    if dummy_atom.HasProp(mark_name):
                        adj_order = dummy_atom.GetIntProp(mark_name)
                        target_atom = mol_w.GetAtomWithIdx(target_idx)
                        target_atom.SetIntProp(mark_name, adj_order)
                        if debug:
                            print(
                                f"  Transferring mark: dummy atom {i} (order {adj_order}, chiral center {chiral_idx})"
                                f" -> new atom {target_idx}"
                            )

            for target_idx, (hydrogen_count, free) in zip(target_atoms, carried):
                target_atom = mol_w.GetAtomWithIdx(target_idx)
                if target_atom.GetFormalCharge():
                    continue
                room = hydrogen_count + free - spent.get(target_idx, 0)
                if room < 0:
                    raise FunctionalGroupExpansionError(f"functional_group_attachment_over_valent:{symbol}")
                if room != hydrogen_count:
                    target_atom.SetNumExplicitHs(room)
                    target_atom.SetNoImplicit(True)

            # ====== 连接后恢复手性（和 molzip_like 相同思想） ======
            for chiral_idx in chiral_centers_affected:
                if chiral_idx not in chiral_mark_dict:
                    continue

                mark_name = chiral_mark_dict[chiral_idx]
                chiral_atom = mol_w.GetAtomWithIdx(chiral_idx)
                tag = chiral_atom.GetChiralTag()

                if tag not in (
                    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
                    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
                ):
                    continue

                neighbors_after = list(chiral_atom.GetNeighbors())
                orders_after = []
                all_have_mark = True
                for nbr in neighbors_after:
                    if not nbr.HasProp(mark_name):
                        all_have_mark = False
                        break
                    orders_after.append(nbr.GetIntProp(mark_name))

                if all_have_mark and len(orders_after) > 0:
                    if debug:
                        print(f"  Chiral center {chiral_idx}: neighbor order after connection {orders_after}")
                    try:
                        if set(orders_after) == set(range(len(orders_after))):
                            nswaps = _num_swaps_to_interconvert(orders_after)
                            if debug:
                                print(f"  Number of swaps: {nswaps}")
                            if nswaps % 2 == 1:
                                if tag == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW:
                                    chiral_atom.SetChiralTag(
                                        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW
                                    )
                                    if debug:
                                        print(f"  Flipping chiral center {chiral_idx}: CW -> CCW")
                                elif tag == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW:
                                    chiral_atom.SetChiralTag(
                                        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW
                                    )
                                    if debug:
                                        print(f"  Flipping chiral center {chiral_idx}: CCW -> CW")
                        else:
                            if debug:
                                print(
                                    f"  Warning: Neighbor marks of chiral center {chiral_idx} are not a valid permutation: {orders_after}"
                                )
                    except Exception as e:
                        if debug:
                            print(f"  Error calculating number of swaps (chiral center {chiral_idx}): {e}")
                else:
                    if debug:
                        missing = [
                            nbr.GetIdx()
                            for nbr in neighbors_after
                            if not nbr.HasProp(mark_name)
                        ]
                        print(
                            f"  Chiral center {chiral_idx}: Some neighbors lack marks, cannot determine chirality change (neighbors missing marks: {missing})"
                        )

            # 清除临时自由基
            for atm_idx in bonding_atoms_w:
                mol_w.GetAtomWithIdx(atm_idx).SetNumRadicalElectrons(0)
            for atm_idx in bonding_atoms_r:
                if 0 <= atm_idx < mol_w.GetNumAtoms():
                    mol_w.GetAtomWithIdx(atm_idx).SetNumRadicalElectrons(0)

            # 局部 sanitize（不强制重算立体化学）
            try:
                Chem.SanitizeMol(mol_w)
            except Exception as e:
                if debug:
                    print(f"Warning: Failed to sanitize after expanding {symbol}: {e}")

            # 记录要删除的 '*' 原子
            atoms_to_remove.append(i)

        # ====== 删除所有 * 原子（从大 index 开始） ======
        atoms_to_remove = sorted(set(atoms_to_remove), reverse=True)
        for idx in atoms_to_remove:
            if idx < mol_w.GetNumAtoms():
                mol_w.RemoveAtom(idx)

        # 清理临时手性标记属性
        for atom in mol_w.GetAtoms():
            for prop in list(atom.GetPropNames()):
                if prop.startswith("__expand_chiral_mark"):
                    atom.ClearProp(prop)

        # 最终 sanitize
        try:
            Chem.SanitizeMol(mol_w)
        except Exception as e:
            if debug:
                print("Warning: Failed to final sanitize after expanding functional groups:", e)

        smiles = Chem.MolToSmiles(mol_w, isomericSmiles=True)
        mol = mol_w.GetMol()
    else:
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        mol = mol

    return smiles, mol, notes



def _atom_from_predicted_symbol(symbol):
    bracketed = symbol.startswith("[") and symbol.endswith("]")
    normalized = symbol[1:-1] if bracketed else symbol
    table_hit = normalized in RGROUP_SYMBOLS or normalized in ABBREVIATIONS
    if table_hit and not (normalized.endswith('*') and normalized[:-1].isdigit()):
        atom = Chem.Atom("*")
        if normalized in RGROUP_SYMBOLS and normalized[0] == 'R' and normalized[1:].isdigit():
            atom.SetIsotope(int(normalized[1:]))
        atom.SetProp('atomLabel', normalized)
        return atom
    parsed_atom = None
    try:
        parsed_atom = Chem.AtomFromSmiles(symbol)
    except Exception:
        parsed_atom = None
    if parsed_atom is not None:
        parsed_atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
        return parsed_atom
    # Last resort: the symbol is neither an exact table hit nor a parsable
    # atom. Before falling back to an opaque labeled dummy, tolerate
    # whitespace/punctuation artifacts for KNOWN symbols only ('M e' -> 'Me');
    # canonicalize_symbol_spelling returns the input unchanged unless the
    # cleaned spelling is an exact ABBREVIATIONS/RGROUP_SYMBOLS key.
    canonical = canonicalize_symbol_spelling(normalized)
    if canonical != normalized:
        atom = Chem.Atom("*")
        if canonical[0] == 'R' and canonical[1:].isdigit():
            atom.SetIsotope(int(canonical[1:]))
        atom.SetProp('atomLabel', canonical)
        return atom
    atom = Chem.Atom("*")
    atom.SetProp('atomLabel', normalized)
    return atom


def _scaled_graph_coords(coords, image=None):
    if image is None:
        return coords
    height, width, _ = image.shape
    ratio = width / height
    return [[x * ratio * 10, y * 10] for x, y in coords]


def _set_graph_2d_conformer(mol, coords):
    mol.RemoveAllConformers()
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(False)
    for i, (x, y) in enumerate(coords):
        conf.SetAtomPosition(i, (x, 1 - y, 0))
    mol.AddConformer(conf, assignId=True)
    return mol


# Bond-order drop preference: lower = remove first when repairing an over-valent
# atom. Single/wedge bonds are the most disposable; aromatic/double/triple are
# preserved in preference. Matches the valence accounting in
# _max_bond_valence_weight above (aromatic counts 1.0 — chemically correct, so
# valid fused-ring junction atoms are never wrongly flagged).
_BOND_DROP_RANK = {1: 0, 5: 1, 6: 1, 4: 2, 2: 3, 3: 4}


def _max_bond_valence_weight(edge_value: int) -> float:
    v = int(edge_value)
    if v == 2:
        return 2.0
    if v == 3:
        return 3.0
    if v in (1, 4, 5, 6):
        return 1.0
    return 0.0


def _extract_element(symbol) -> str:
    """Extract the periodic-table element name from a predicted atom symbol.

    Handles bracketed ([C@H], [nH], [13*], [SiH2]) and bare (C, c, Cl, Si)
    forms. Returns the uppercase element name, or "" for wildcards/unknowns.
    """
    text = str(symbol or "").strip()
    if not text:
        return ""
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1]
        if inner.endswith("*"):
            return ""
        # Try uppercase first (e.g. [C@H] → C, [SiH2] → Si, [NH+] → N)
        m = re.match(r"([A-Z][a-z]?)", inner)
        if m:
            return m.group(1).upper()
        # Try lowercase aromatic (e.g. [nH] → N, [o] → O, [s] → S)
        m = re.match(r"([a-z])", inner)
        if m:
            return m.group(1).upper()
        return ""
    if text in ("*", "") or text.startswith("R"):
        return ""
    if len(text) == 1:
        return text.upper()
    return text.upper()


def _valence_cap_for_symbol(symbol: str) -> float:
    """Max permitted valence for a predicted atom symbol."""
    element = _extract_element(symbol)
    if not element:
        return 1.0  # wildcard/attachment point
    allowed = VALENCES.get(element)
    if not allowed:
        return 99.0
    return float(max(allowed))


def _is_attachment_symbol(symbol) -> bool:
    text = str(symbol or "").strip()
    if not text:
        return False
    if text.startswith("[") and text.endswith("]") and text[1:-1].endswith("*"):
        return True
    return text == "*" or text.startswith("R")


def repair_hypervalent_edges(symbols, edges):
    """Drop bonds from over-valent atoms until the graph sanitizes.

    Valid graphs are returned unchanged. For over-valent graphs, removes
    the lowest-priority bond (dummy bonds first, then lower bond orders)
    on each flagged atom until rdkit accepts the molecule.
    """
    n = len(symbols)
    if n == 0 or edges is None:
        return edges

    code_to_type = {
        1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE,
        4: Chem.BondType.AROMATIC, 5: Chem.BondType.SINGLE, 6: Chem.BondType.SINGLE,
    }

    def build_mol():
        mol = Chem.RWMol()
        for s in symbols:
            try:
                atom = _atom_from_predicted_symbol(s)
            except Exception:
                atom = Chem.Atom(0) if s == "*" else Chem.Atom(6)
            mol.AddAtom(atom)
        for i in range(n):
            for j in range(i + 1, n):
                bt = code_to_type.get(int(edges[i][j]))
                if bt is not None:
                    mol.AddBond(i, j, bt)
        return mol

    # Fast path: valid graph returned unchanged.
    try:
        Chem.SanitizeMol(build_mol())
        return edges
    except Exception:
        pass

    # Repair loop: remove the weakest-priority bond from each over-valent atom.
    # ONLY act on explicit-valence violations ("greater than permitted"); other
    # sanitize failures (kekulization, aromaticity, radical) are left untouched
    # so we don't over-repair chemically-different problems.
    edges = [list(row) for row in edges]
    for _ in range(2 * n + 4):
        try:
            Chem.SanitizeMol(build_mol())
            break
        except Exception as e:
            msg = str(e)
        if "valence" not in msg.lower() and "greater than permitted" not in msg.lower():
            break
        am = re.search(r"atom\s*#?\s*(\d+)", msg)
        if not am:
            break
        worst = int(am.group(1))
        if worst >= n:
            break
        # Remove the lowest-priority bond (dummy first, then low bond order).
        # Orphaning a dummy is acceptable — it keeps the SMILES valid.
        best_key, best_drop = None, None
        for j in range(n):
            if j == worst:
                continue
            a, b = (worst, j) if worst < j else (j, worst)
            code = int(edges[a][b])
            if not code:
                continue
            attachment = 0 if _is_attachment_symbol(symbols[j]) else 1
            rank = _BOND_DROP_RANK.get(code, 0)
            key = (attachment, rank)
            if best_drop is None or key < best_drop:
                best_drop, best_key = key, (a, b)
        if best_key is None:
            break
        a, b = best_key
        edges[a][b] = 0
        edges[b][a] = 0
    return edges


def re_bond_orphan_dummies(symbols, edges, coords):
    """Re-attach orphaned dummy atoms (degree 0 after hypervalence repair) to the
    nearest backbone atom that has remaining valence.

    ``repair_hypervalent_edges`` removes bonds from over-valent atoms, preferring
    dummy bonds. When a dummy's only bond is removed, it becomes a disconnected
    component (.[n*]). This function re-bonds each such orphan to the nearest
    non-dummy atom that still has valence room, restoring graph connectivity.

    No-op when there are no orphans, or when coords are unavailable (returns the
    edges unchanged). Only adds single bonds (dummy attachment points are single-
    bond by convention). Never bonds to an atom that would become hypervalent.
    """
    n = len(symbols)
    if n == 0 or edges is None or coords is None:
        return edges
    if len(coords) < n:
        return edges

    edges = [list(row) for row in edges]

    def _degree(atom_index):
        return sum(1 for v in edges[atom_index] if int(v) > 0)

    for i in range(n):
        if not _is_attachment_symbol(symbols[i]):
            continue
        if _degree(i) > 0:
            continue  # already bonded, not an orphan

        # Find nearest backbone atom with valence room.
        best_j = -1
        best_dist = float("inf")
        xi, yi = float(coords[i][0]), float(coords[i][1])
        for j in range(n):
            if j == i:
                continue
            if _is_attachment_symbol(symbols[j]):
                continue
            used = sum(_max_bond_valence_weight(v) for v in edges[j])
            cap_j = _valence_cap_for_symbol(symbols[j])
            # Leave room for implicit H on common elements (rdkit adds H to
            # unfilled C/N/O/S/P/B/Si). Bracketed spellings ([C@H], [nH], etc.)
            # are normalized via the same element-extraction as _valence_cap.
            elem_j = _extract_element(symbols[j])
            needs_h_room = elem_j in ("C", "N", "O", "S", "P", "B", "SI")
            room_needed = 2.0 if needs_h_room else 1.0
            if used + room_needed > cap_j + 1e-6:
                continue
            xj, yj = float(coords[j][0]), float(coords[j][1])
            d = (xi - xj) ** 2 + (yi - yj) ** 2
            if d < best_dist:
                best_dist = d
                best_j = j

        if best_j >= 0:
            a, b = (i, best_j) if i < best_j else (best_j, i)
            edges[a][b] = 1
            edges[b][a] = 1

    return edges


def _recover_aromatic_hydrogen(molecule: Chem.Mol) -> Chem.RWMol | None:
    if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
        return None
    candidates = [
        atom.GetIdx()
        for atom in molecule.GetAtoms()
        if atom.GetAtomicNum() == 7
        and atom.GetIsAromatic()
        and atom.GetFormalCharge() == 0
        and atom.GetNumExplicitHs() == 0
        and atom.GetDegree() == 2
        and all(bond.GetBondType() == Chem.BondType.AROMATIC for bond in atom.GetBonds())
    ]
    if not candidates:
        return None

    with rdkit.rdBase.BlockLogs():
        try:
            Chem.SanitizeMol(Chem.Mol(molecule))
        except Chem.KekulizeException:
            pass
        except ValueError:
            return None
        else:
            return None

        recovered = None
        for index in candidates:
            proposal = Chem.RWMol(molecule)
            nitrogen = proposal.GetAtomWithIdx(index)
            nitrogen.SetNumExplicitHs(1)
            nitrogen.SetNoImplicit(True)
            try:
                Chem.SanitizeMol(Chem.Mol(proposal))
            except ValueError:
                continue
            if recovered is not None:
                return None
            recovered = proposal
    return recovered



def _has_aromatic_nitrogen_hydrogen(molecule: Chem.Mol) -> bool:
    return any(atom.GetAtomicNum() == 7 and atom.GetIsAromatic() and atom.GetNumExplicitHs()
               for atom in molecule.GetAtoms())


def _molblock_with_aromatic_hydrogen(molecule: Chem.Mol) -> str:
    if _has_aromatic_nitrogen_hydrogen(molecule):
        try:
            return Chem.MolToMolBlock(molecule, kekulize=True)
        except Chem.KekulizeException:
            pass
    return Chem.MolToMolBlock(molecule, kekulize=False)


def _molblock_with_verified_stereo(block: str, molecule: Chem.Mol, smiles: str) -> str:
    with rdkit.rdBase.BlockLogs():
        original = Chem.MolFromMolBlock(block, removeHs=False)
        if original is None or Chem.MolToSmiles(original) == smiles:
            return block
        try:
            verified = Chem.MolToMolBlock(molecule)
        except ValueError:
            return block
        parsed = Chem.MolFromMolBlock(verified, removeHs=False)
        if parsed is None or Chem.MolToSmiles(parsed) != smiles:
            return block
        if original.GetNumAtoms() != parsed.GetNumAtoms():
            return block
        for left, right in zip(original.GetAtoms(), parsed.GetAtoms()):
            if (left.GetAtomicNum(), left.GetIsotope(), left.GetFormalCharge()) != (
                right.GetAtomicNum(), right.GetIsotope(), right.GetFormalCharge()
            ):
                return block
        original_edges = {frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())) for bond in original.GetBonds()}
        verified_edges = {frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())) for bond in parsed.GetBonds()}
        if original_edges != verified_edges:
            return block
        if not np.array_equal(original.GetConformer().GetPositions(), parsed.GetConformer().GetPositions()):
            return block
        return verified


def _repaired_edges(coords, symbols, edges):
    """The bond matrix a molecule is built from, and the atoms that read as
    Markush letters here: over-valent atoms are relieved first, then orphaned
    attachment points are re-attached."""
    letters = _variable_letter_atoms(symbols, edges)
    edges = repair_hypervalent_edges([s if i not in letters else "*" for i, s in enumerate(symbols)], edges)
    return re_bond_orphan_dummies(symbols, edges, coords), letters


def _convert_graph_to_smiles(coords, symbols, edges, image=None, debug=False,
                             return_notes=False):
    edges, letters = _repaired_edges(coords, symbols, edges)
    mol = Chem.RWMol()
    n = len(symbols)
    ids = []
    for i in range(n):
        symbol = symbols[i]
        atom = _labelled_atom(symbol) if i in letters else _atom_from_predicted_symbol(symbol)

        if atom.GetSymbol() == '*':
            atom.SetProp('molFileAlias', symbol)

        idx = mol.AddAtom(atom)
        assert idx == i
        ids.append(idx)

    for i in range(n):
        for j in range(i + 1, n):
            if edges[i][j] == 1:
                mol.AddBond(ids[i], ids[j], Chem.BondType.SINGLE)
            elif edges[i][j] == 2:
                mol.AddBond(ids[i], ids[j], Chem.BondType.DOUBLE)
            elif edges[i][j] == 3:
                mol.AddBond(ids[i], ids[j], Chem.BondType.TRIPLE)
            elif edges[i][j] == 4:
                mol.AddBond(ids[i], ids[j], Chem.BondType.AROMATIC)
            elif edges[i][j] == 5:
                mol.AddBond(ids[i], ids[j], Chem.BondType.SINGLE)
                mol.GetBondBetweenAtoms(ids[i], ids[j]).SetBondDir(Chem.BondDir.BEGINWEDGE)
            elif edges[i][j] == 6:
                mol.AddBond(ids[i], ids[j], Chem.BondType.SINGLE)
                mol.GetBondBetweenAtoms(ids[i], ids[j]).SetBondDir(Chem.BondDir.BEGINDASH)

    recovered = _recover_aromatic_hydrogen(mol)
    if recovered is not None:
        mol = recovered

    try:
        pred_smiles = rdkit.Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    except Exception as e:
        pred_smiles = '<invalid>'
    pred_molblock = ''
    success = False
    quality_issue = ''
    try:
        coords = _scaled_graph_coords(coords, image=image)
        graph_mol = _set_graph_2d_conformer(mol.GetMol(), coords)
        # MolBlock is the graph output and must preserve predicted 2D pose,
        # including Markush dummy/R-group atoms, before later text expansion.
        pred_molblock = _molblock_with_aromatic_hydrogen(graph_mol)

        mol = _verify_chirality(mol, coords, symbols, edges, debug)
        smiles1 = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        #print(f"after_chirality_SMILES: {smiles1}")
        pred_smiles, mol, expand_notes = _expand_functional_group(mol, {}, debug)
        with rdkit.rdBase.BlockLogs():
            if not pred_smiles or Chem.MolFromSmiles(pred_smiles) is None:
                raise ValueError("molnextr_invalid_graph_smiles")
        if (_has_aromatic_nitrogen_hydrogen(graph_mol)
                and all(atom.GetAtomicNum() and not Chem.GetAtomAlias(atom) for atom in graph_mol.GetAtoms())):
            pred_molblock = _molblock_with_verified_stereo(pred_molblock, mol, pred_smiles)
        if recovered is not None:
            expand_notes.append("aromatic_hydrogen_recovered")
        success = True
    except Exception as e:
        quality_issue = str(e) or e.__class__.__name__
        if debug:
            print(traceback.format_exc())
        success = False
        expand_notes = []

    # Non-fatal notes (e.g. 'superatom_label_kept:Ne') travel separately from
    # quality_issue: quality_issue stays non-empty iff success is False, the
    # invariant every convert_graph_to_smiles caller relies on.
    if return_notes:
        payload = (pred_smiles, pred_molblock, success, quality_issue, list(expand_notes))
    else:
        payload = (pred_smiles, pred_molblock, success, quality_issue)
    if debug:
        return (pred_smiles, pred_molblock, mol, success, quality_issue,
                list(expand_notes))
    return payload


def convert_graph_to_smiles(coords, symbols, edges, images=None, num_workers=16,
                            return_notes=False):
    if images is None:
        args_zip = zip(coords, symbols, edges)
    else:
        args_zip = zip(coords, symbols, edges, images)

    # Default 4-tuple return is preserved for all existing callers; non-fatal
    # notes are opt-in so multiprocessing workers and training-side callers
    # are unaffected.
    worker = _convert_graph_to_smiles
    if return_notes:
        worker = functools.partial(_convert_graph_to_smiles, return_notes=True)

    if num_workers <= 1:
        results = itertools.starmap(worker, args_zip)
        results = list(results)
    else:
        with multiprocessing.Pool(num_workers) as p:
            results = p.starmap(worker, args_zip, chunksize=128)

    if return_notes:
        smiles_list, molblock_list, success, quality_issues, quality_notes = zip(*results)
        r_success = np.mean(success)
        return smiles_list, molblock_list, r_success, quality_issues, [
            list(notes) for notes in quality_notes
        ]
    smiles_list, molblock_list, success, quality_issues = zip(*results)
    r_success = np.mean(success)
    return smiles_list, molblock_list, r_success, quality_issues


def _postprocess_smiles(smiles, coords=None, symbols=None, edges=None, molblock=False,
                        debug=False, return_notes=False):
    if type(smiles) is not str or smiles == '':
        if return_notes:
            return '', '', False, '', []
        return '', '', False, ''
    mol = None
    pred_molblock = ''
    quality_issue = ''
    expand_notes = []
    try:
        pred_smiles = smiles
        pred_smiles, mappings = _replace_functional_group(pred_smiles)
        if coords is not None and symbols is not None and edges is not None:
            pred_smiles = pred_smiles.replace('@', '').replace('/', '').replace('\\', '')
            mol = Chem.RWMol(Chem.MolFromSmiles(pred_smiles, sanitize=False))
            mol = _verify_chirality(mol, coords, symbols, edges, debug)
        else:
            mol = Chem.MolFromSmiles(pred_smiles, sanitize=False)
        # pred_smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        if molblock:
            pred_molblock = Chem.MolToMolBlock(mol)
        pred_smiles, mol, expand_notes = _expand_functional_group(mol, mappings, debug=debug)
        with rdkit.rdBase.BlockLogs():
            if not pred_smiles or Chem.MolFromSmiles(pred_smiles) is None:
                raise ValueError("invalid_expanded_smiles")
        success = True
    except Exception as e:
        quality_issue = str(e) or e.__class__.__name__
        if debug:
            print(traceback.format_exc())
        pred_smiles = ''
        pred_molblock = ''
        success = False
        expand_notes = []
    if debug:
        return pred_smiles, pred_molblock, mol, success, quality_issue, list(expand_notes)
    if return_notes:
        return pred_smiles, pred_molblock, success, quality_issue, list(expand_notes)
    return pred_smiles, pred_molblock, success, quality_issue


def postprocess_smiles(smiles, coords=None, symbols=None, edges=None, molblock=False,
                       num_workers=16, return_notes=False):
    worker = _postprocess_smiles
    if return_notes:
        worker = functools.partial(_postprocess_smiles, return_notes=True)
    with multiprocessing.Pool(num_workers) as p:
        if coords is not None and symbols is not None and edges is not None:
            results = p.starmap(worker, zip(smiles, coords, symbols, edges), chunksize=128)
        else:
            results = p.map(worker, smiles, chunksize=128)
    if return_notes:
        smiles_list, molblock_list, success, quality_issues, quality_notes = zip(*results)
        r_success = np.mean(success)
        return smiles_list, molblock_list, r_success, quality_issues, [
            list(notes) for notes in quality_notes
        ]
    smiles_list, molblock_list, success, quality_issues = zip(*results)
    r_success = np.mean(success)
    return smiles_list, molblock_list, r_success, quality_issues


def _keep_main_molecule(smiles, debug=False):
    try:
        mol = Chem.MolFromSmiles(smiles)
        frags = Chem.GetMolFrags(mol, asMols=True)
        if len(frags) > 1:
            num_atoms = [m.GetNumAtoms() for m in frags]
            main_mol = frags[np.argmax(num_atoms)]
            smiles = Chem.MolToSmiles(main_mol)
    except Exception as e:
        if debug:
            print(traceback.format_exc())
    return smiles


def keep_main_molecule(smiles, num_workers=16):
    with multiprocessing.Pool(num_workers) as p:
        results = p.map(_keep_main_molecule, smiles, chunksize=128)
    return results
