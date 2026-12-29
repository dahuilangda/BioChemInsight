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
from rdkit import Geometry
from rdkit.Chem import rdFMCS, rdDepictor
import rdkit.Chem as Chem
rdkit.RDLogger.DisableLog('rdApp.*')
from SmilesPE.pretokenizer import atomwise_tokenizer
from .abbrs import RGROUP_SYMBOLS, ABBREVIATIONS, VALENCES, FORMULA_REGEX,SUBSTITUTIONS
import difflib
import re


class FunctionalGroupExpansionError(ValueError):
    pass


NUMBERED_DUMMY_ALIAS_RE = re.compile(r"^\[(\d+)\*\]$")
EMBEDDED_VARIABLE_RE = re.compile(r"(?<![A-Za-z])[RXYQW](?![a-z])|(?<=[A-Z])[RXYQW]")


def _load_label_classifier():
    path = Path(__file__).resolve().parents[1] / 'markush_labels.py'
    spec = importlib.util.spec_from_file_location('_markush_labels', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.is_markush_label


_is_variable_label = _load_label_classifier()

NOBLE_GAS_ATOMIC_NUMBERS = frozenset({2, 10, 18, 36, 54, 86})

MAX_FORMAL_CHARGE = 8
MAX_EXPLICIT_HYDROGENS = 9

_SYMBOL_CORE_CHARS = set(string.ascii_letters + string.digits + "()*+-[]#%@':")

_WHITESPACE_RUN_RE = re.compile(r"\s+")

_SYMBOL_EDGE_ARTIFACTS = "".join(
    ch for ch in (chr(code) for code in range(0x21, 0x7F))
    if ch not in _SYMBOL_CORE_CHARS
)


def canonicalize_symbol_spelling(symbol):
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
    if mol is None:
        return False
    atoms = list(mol.GetAtoms())
    return bool(atoms) and all(
        atom.GetAtomicNum() in NOBLE_GAS_ATOMIC_NUMBERS for atom in atoms
    )


MARKUSH_LETTERS = frozenset({"B", "K", "U", "V", "W", "Y"})
R_LETTER_RE = re.compile(r"R[a-z]")
HALOGEN_SYMBOLS = frozenset({"F", "Cl", "Br", "I"})
CHALCOGEN_SYMBOLS = frozenset({"O", "S"})
CARBON_NEIGHBORS = frozenset({"*", "C"})
NITROGEN_NEIGHBORS = frozenset({"*", "C", "N"})
VARIABLE_LETTER_RULES = {
    "B": (1, CARBON_NEIGHBORS),
    "K": (3, NITROGEN_NEIGHBORS),
    "U": (3, None),
    "V": (3, None),
    "W": (3, None),
    "Y": (3, None),
}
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
    return any(a.GetAtomicNum() == 0 or a.GetNumRadicalElectrons() > 0 for a in mol.GetAtoms())


def _plain_letter(symbol) -> str:
    text = _bare_label(symbol)
    if text in MARKUSH_LETTERS or R_LETTER_RE.fullmatch(text):
        return text
    return ""


def _variable_letter_text(symbol) -> bool:
    text = str(symbol)
    if text.startswith("[") or _is_noble_gas_label(text):
        return False
    return bool(_plain_letter(text))


def _labelled_atom(symbol) -> Chem.Atom:
    atom = Chem.Atom("*")
    atom.SetProp("atomLabel", _bare_label(symbol))
    return atom


def _atom_marks(symbols) -> list[str]:
    marks = []
    for symbol in symbols:
        mark = _atom_from_predicted_symbol(symbol).GetSymbol()
        marks.append("*" if mark == "*" or _plain_letter(symbol) else mark)
    return marks


def _blocks_variable_letter(edges, marks, atom, neighbor, allowed) -> bool:
    mark = marks[neighbor]
    if allowed is not None:
        return mark not in allowed
    return mark in HALOGEN_SYMBOLS or (
        edges[atom][neighbor] in (2, 3) and mark in CHALCOGEN_SYMBOLS
    )


def _variable_letter_atoms(symbols, edges) -> set:
    if edges is None:
        return set()
    table = Chem.GetPeriodicTable()
    marks = _atom_marks(symbols)
    chosen = set()
    for i, symbol in enumerate(symbols):
        text = _bare_label(symbol)
        try:
            number = table.GetAtomicNumber(text)
        except Exception:
            continue
        bonds = [j for j in range(len(symbols)) if j != i and edges[i][j]]
        if number in NOBLE_GAS_ATOMIC_NUMBERS and bonds:
            chosen.add(i)
            continue
        if text in VARIABLE_LETTER_RULES:
            limit, allowed = VARIABLE_LETTER_RULES[text]
        elif R_LETTER_RE.fullmatch(text):
            limit, allowed = 1, None
        else:
            continue
        if not 0 < len(bonds) <= limit:
            continue
        if any(_blocks_variable_letter(edges, marks, i, j, allowed) for j in bonds):
            continue
        chosen.add(i)
    return chosen


LABEL_DIGITS_RE = re.compile(r"\d+")


def variable_numbers(labels):
    numbers_of, taken, order = {}, set(), []
    for index, label in enumerate(labels):
        if label and label not in numbers_of:
            numbers_of[label] = 0
            order.append((index, label))
    for index, label in order:
        match = LABEL_DIGITS_RE.search(label)
        number = int(match.group()) if match and int(match.group()) else 0
        if number and number not in taken:
            numbers_of[label] = number
            taken.add(number)
    for index, label in order:
        if not numbers_of[label]:
            numbers_of[label] = index + 1
            while numbers_of[label] in taken:
                numbers_of[label] += 1
            taken.add(numbers_of[label])
    return [numbers_of[label] if label else 0 for label in labels]


def _labelled_dummies(symbols, mol):
    dummies = []
    for index, atom in enumerate(mol.GetAtoms()):
        if atom.GetAtomicNum() == 0:
            label = atom.GetProp('atomLabel') if atom.HasProp('atomLabel') else _bare_label(symbols[index])
            dummies.append((atom, label if label not in ('', '*') else '*'))
    return dummies


def _markush_graph(dummies):
    return any(label != '*' and (_is_variable_label(label) or EMBEDDED_VARIABLE_RE.search(label))
               for _, label in dummies)


def _number_variables(dummies):
    if all(label == '*' for _, label in dummies):
        return
    numbers = variable_numbers([label for _, label in dummies])
    for (atom, _), number in zip(dummies, numbers, strict=True):
        atom.SetIsotope(number)


def _abbreviation_atoms(symbol) -> int:
    mol = Chem.MolFromSmiles(ABBREVIATIONS[symbol].smiles)
    return mol.GetNumAtoms() if mol is not None else 12


def _formula_tokens(symbol) -> list[str] | None:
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

        res = rdFMCS.FindMCS([mol1, mol2],
                             atomCompare=rdFMCS.AtomCompare.CompareElements,
                             bondCompare=rdFMCS.BondCompare.CompareOrder)
        mcs_mol = Chem.MolFromSmarts(res.smartsString)
        match1 = mol1.GetSubstructMatch(mcs_mol)
        match2 = mol2.GetSubstructMatch(mcs_mol)
        if not match1 or not match2:
            print("MCS映射失败，输出原始smiles2")
            return smiles2

        rdDepictor.Compute2DCoords(mol1)
        rdDepictor.Compute2DCoords(mol2)
        coords1 = [mol1.GetConformer().GetAtomPosition(i) for i in match1]
        coords2 = [mol2.GetConformer().GetAtomPosition(i) for i in match2]
        sign1 = chirality_sign(coords1)
        sign2 = chirality_sign(coords2)
        is_mirror = (sign1 != sign2)

        chiral1 = list(Chem.FindMolChiralCenters(mol1, includeUnassigned=False, includeCIP=True))
        chiral2 = list(Chem.FindMolChiralCenters(mol2, includeUnassigned=False, includeCIP=True))

        if len(chiral1) == 0:
            stereo1 = get_smiles_stereo_list(smiles1)
            stereo2 = get_smiles_stereo_list(smiles2)
            flip_indices = []
            for i, (s1, s2) in enumerate(zip(stereo1, stereo2)):
                target = s1 if not is_mirror else ('@@' if s1 == '@' else '@')
                if s2 != target:
                    flip_indices.append(i)
            output_smiles2 = flip_stereo_in_smiles(smiles2, flip_indices)
            return output_smiles2
        if len(chiral1) != 0 and len(chiral2) != len(chiral1):
            return smiles2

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


def _declared_centers(symbols):
    tags = {'[C@]', '[C@@]', '[C@H]', '[C@@H]'}
    return {i for i, symbol in enumerate(symbols) if symbol in tags}


def _verify_chirality(mol, coords, symbols, edges, debug=False):
    try:
        n = mol.GetNumAtoms()

        mol_tmp = mol.GetMol()

        Chem.SanitizeMol(mol_tmp)

        declared = _declared_centers(symbols)
        potential = {idx for idx, _ in Chem.FindMolChiralCenters(
            mol_tmp, includeUnassigned=True, includeCIP=False, useLegacyImplementation=False)}
        chiral_center_ids = sorted(declared | potential)
        if debug:
            print(f"chiral_center_ids (from symbols): {chiral_center_ids}")

        for bond in mol.GetBonds():
            if bond.GetBondType() == Chem.BondType.SINGLE:
                bond.SetBondDir(Chem.BondDir.NONE)

        conf = Chem.Conformer(n)
        conf.Set3D(True)
        for i, (x, y) in enumerate(coords):
            conf.SetAtomPosition(i, (x, 1 - y, 0))
        mol.AddConformer(conf)
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistryFrom3D(mol)

        mol.RemoveAllConformers()
        conf = Chem.Conformer(n)
        conf.Set3D(False)
        for i, (x, y) in enumerate(coords):
            conf.SetAtomPosition(i, (x, 1 - y, 0))
        mol.AddConformer(conf)

        Chem.SanitizeMol(mol)
        Chem.AssignChiralTypesFromBondDirs(mol)
        Chem.AssignStereochemistry(mol, force=True)

        for i in chiral_center_ids:
            for j in range(n):
                if j in declared and i not in declared:
                    continue
                bond = mol.GetBondBetweenAtoms(i, j)
                if bond is None or bond.GetBondType() != Chem.BondType.SINGLE:
                    continue
                if edges[i][j] == 5:
                    bond.SetBondDir(Chem.BondDir.BEGINWEDGE)
                elif edges[i][j] == 6:
                    bond.SetBondDir(Chem.BondDir.BEGINDASH)
            Chem.AssignChiralTypesFromBondDirs(mol)
            Chem.AssignStereochemistry(mol, force=True)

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
    tokens = FORMULA_REGEX.findall(formula)
    return _parse_tokens(tokens)


def _expand_carbon(elements: list):
    expanded = []
    i = 0
    while i < len(elements):
        elt, num = elements[i]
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
        elif isinstance(elt, list):
            new_elt = _expand_carbon(elt)
            for _ in range(num):
                expanded.append(new_elt)
            i += 1
        else:
            for _ in range(num):
                expanded.append(elt)
            i += 1
    return expanded


def _expand_abbreviation(abbrev):
    if abbrev in ABBREVIATIONS:
        return ABBREVIATIONS[abbrev].smiles
    if abbrev in RGROUP_SYMBOLS or (abbrev[0] == 'R' and abbrev[1:].isdigit()):
        if abbrev[1:].isdigit():
            return f'[{abbrev[1:]}*]'
        return '*'
    return f'[{abbrev}]'


def _get_bond_symb(bond_num):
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
        num_trials = 1
        if (direction == 1 and add_idx == len(formula_list)) or (direction == -1 and add_idx == -1):
            if end_bond is not None and end_bond != bonds_left:
                return smiles, bonds_left, num_trials, False
            return smiles, bonds_left, num_trials, True

        if bonds_left <= 0:
            return smiles, bonds_left, num_trials, False
        to_add = formula_list[add_idx]

        if isinstance(to_add, list):
            if bonds_left > 1:
                add_str, val, trials, success = _condensed_formula_list_to_smiles(to_add, 1, None, direction)
                if val > 0:
                    add_str = _get_bond_symb(val + 1) + add_str
                num_trials += trials
                if not success:
                    return smiles, bonds_left, num_trials, False
                result = dfs(smiles + f'({add_str})', bonds_left - 1, cur_idx, add_idx + direction)
            else:
                add_str, bonds_left, trials, success = _condensed_formula_list_to_smiles(to_add, 1, None, direction)
                num_trials += trials
                if not success:
                    return smiles, bonds_left, num_trials, False
                result = dfs(smiles + add_str, bonds_left, add_idx, add_idx + direction)
            smiles, bonds_left, trials, success = result
            num_trials += trials
            return smiles, bonds_left, num_trials, success

        for val in VALENCES.get(to_add, [1]):
            add_str = _expand_abbreviation(to_add)
            if bonds_left > val:
                if cur_idx >= 0:
                    add_str = _get_bond_symb(val) + add_str
                result = dfs(smiles + f'({add_str})', bonds_left - val, cur_idx, add_idx + direction)
            else:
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
    tokens = atomwise_tokenizer(smiles)
    new_tokens = []
    mappings = {}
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


def _expand_functional_group(mol, mappings, debug=True, keep_labels=False):
    notes = []

    def _need_expand(mol, mappings):
        return any([len(Chem.GetAtomAlias(atom)) > 0 for atom in mol.GetAtoms()]) or len(mappings) > 0

    if _need_expand(mol, mappings):
        mol_w = Chem.RWMol(mol)
        num_atoms = mol_w.GetNumAtoms()

        for atom in mol_w.GetAtoms():
            atom.SetNumRadicalElectrons(0)

        atoms_to_remove = []

        for i in range(num_atoms):
            atom = mol_w.GetAtomWithIdx(i)
            if atom.GetSymbol() != '*':
                continue

            symbol = Chem.GetAtomAlias(atom)
            if atom.HasProp('atomLabel') and atom.GetProp('atomLabel'):
                symbol = atom.GetProp('atomLabel')
            isotope = atom.GetIsotope()
            if isotope > 0 and isotope in mappings:
                symbol = mappings[isotope]

            if not (isinstance(symbol, str) and len(symbol) > 0):
                continue
            alias = Chem.GetAtomAlias(atom)
            decoded = str(alias).startswith("[") and str(alias).endswith("]")

            if symbol == '*':
                continue

            if symbol in RGROUP_SYMBOLS or NUMBERED_DUMMY_ALIAS_RE.fullmatch(symbol) or symbol == 'R#':
                continue
            if keep_labels and (symbol in ABBREVIATIONS or _formula_tokens(symbol) is not None):
                atom.SetProp('atomLabel', symbol)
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

            mol_r = convert_smiles_to_mol(sub_smiles)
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
                if decoded:
                    notes.append(f"superatom_label_kept:{symbol}")
                    atom.SetProp('atomLabel', symbol)
                    if isotope in mappings:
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
                if isotope in mappings:
                    atom.SetIsotope(0)
                continue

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

            chiral_mark_dict = {}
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

            adjacent_indices = [bond.GetOtherAtomIdx(i) for bond in bonds_list]
            for adjacent_idx in adjacent_indices:
                mol_w.RemoveBond(i, adjacent_idx)

            adjacent_atoms = [mol_w.GetAtomWithIdx(adj_idx) for adj_idx in adjacent_indices]
            for adjacent_atom, bond in zip(adjacent_atoms, bonds_list):
                adjacent_atom.SetNumRadicalElectrons(int(bond.GetBondTypeAsDouble()))

            bonding_atoms_w = adjacent_indices

            if debug:
                print(f"  Main molecule connection points (bonding_atoms_w): {bonding_atoms_w}")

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

            if sub_smiles and len(sub_smiles_atoms) > 0:
                base_idx = mol_w.GetNumAtoms()
                for star_idx in sub_smiles_atoms:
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

            combo = Chem.CombineMols(mol_w, mol_r)
            mol_w = Chem.RWMol(combo)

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

            for atm_idx in bonding_atoms_w:
                mol_w.GetAtomWithIdx(atm_idx).SetNumRadicalElectrons(0)
            for atm_idx in bonding_atoms_r:
                if 0 <= atm_idx < mol_w.GetNumAtoms():
                    mol_w.GetAtomWithIdx(atm_idx).SetNumRadicalElectrons(0)

            try:
                Chem.SanitizeMol(mol_w)
            except Exception as e:
                if debug:
                    print(f"Warning: Failed to sanitize after expanding {symbol}: {e}")

            atoms_to_remove.append(i)

        atoms_to_remove = sorted(set(atoms_to_remove), reverse=True)
        for idx in atoms_to_remove:
            if idx < mol_w.GetNumAtoms():
                mol_w.RemoveAtom(idx)

        for atom in mol_w.GetAtoms():
            for prop in list(atom.GetPropNames()):
                if prop.startswith("__expand_chiral_mark"):
                    atom.ClearProp(prop)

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
    if (
        parsed_atom is not None
        and abs(parsed_atom.GetFormalCharge()) <= MAX_FORMAL_CHARGE
        and parsed_atom.GetNumExplicitHs() <= MAX_EXPLICIT_HYDROGENS
    ):
        parsed_atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_UNSPECIFIED)
        return parsed_atom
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
    text = str(symbol or "").strip()
    if not text:
        return ""
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1]
        if inner.endswith("*"):
            return ""
        m = re.match(r"([A-Z][a-z]?)", inner)
        if m:
            return m.group(1).upper()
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
    element = _extract_element(symbol)
    if not element:
        return 1.0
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

    try:
        Chem.SanitizeMol(build_mol())
        return edges
    except Exception:
        pass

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
            continue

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
    letters = _variable_letter_atoms(symbols, edges)
    edges = repair_hypervalent_edges([s if i not in letters else "*" for i, s in enumerate(symbols)], edges)
    return re_bond_orphan_dummies(symbols, edges, coords), letters


_MAX_GRAPH_DEGREE = 8


def _overloaded_graph(edges):
    return any(sum(1 for kind in row if kind) > _MAX_GRAPH_DEGREE for row in edges)


def _convert_graph_to_smiles(coords, symbols, edges, image=None, debug=False,
                             return_notes=False, *, repair=True, markush=True):
    if repair:
        edges, letters = _repaired_edges(coords, symbols, edges)
    else:
        letters = _variable_letter_atoms(symbols, edges)
    if _overloaded_graph(edges):
        if debug:
            return '<invalid>', '', None, False, 'molnextr_overloaded_graph', []
        if return_notes:
            return '<invalid>', '', False, 'molnextr_overloaded_graph', []
        return '<invalid>', '', False, 'molnextr_overloaded_graph'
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
    dummies = _labelled_dummies(symbols, mol)
    markush = markush and _markush_graph(dummies)
    if markush:
        _number_variables(dummies)

    declared = _declared_centers(symbols)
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
            elif edges[i][j] in (5, 6):
                start, end = (j, i) if j in declared and i not in declared else (i, j)
                direction = Chem.BondDir.BEGINWEDGE if edges[start][end] == 5 else Chem.BondDir.BEGINDASH
                mol.AddBond(start, end, Chem.BondType.SINGLE)
                mol.GetBondBetweenAtoms(start, end).SetBondDir(direction)

    recovered = _recover_aromatic_hydrogen(mol) if repair else None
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
        pred_molblock = _molblock_with_aromatic_hydrogen(graph_mol)

        mol = _verify_chirality(mol, coords, symbols, edges, debug)
        smiles1 = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        pred_smiles, mol, expand_notes = _expand_functional_group(mol, {}, debug, keep_labels=markush)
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

    if return_notes:
        payload = (pred_smiles, pred_molblock, success, quality_issue, list(expand_notes))
    else:
        payload = (pred_smiles, pred_molblock, success, quality_issue)
    if debug:
        return (pred_smiles, pred_molblock, mol, success, quality_issue,
                list(expand_notes))
    return payload


def convert_graph_to_smiles(coords, symbols, edges, images=None, num_workers=16,
                            return_notes=False, *, repair=True, markush=True):
    if images is None:
        args_zip = zip(coords, symbols, edges)
    else:
        args_zip = zip(coords, symbols, edges, images)

    worker = functools.partial(_convert_graph_to_smiles, return_notes=return_notes, repair=repair, markush=markush)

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


DRAFT_SCALE = 25.0


def draft_molblock(coords, symbols, edges):
    mol = Chem.RWMol()
    for symbol in symbols:
        atom = _atom_from_predicted_symbol(symbol)
        if atom.GetSymbol() == '*':
            atom.SetProp('molFileAlias', symbol)
        mol.AddAtom(atom)
    orders = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE,
              4: Chem.BondType.AROMATIC, 5: Chem.BondType.SINGLE, 6: Chem.BondType.SINGLE}
    for i in range(len(symbols) - 1):
        for j in range(i + 1, len(symbols)):
            kind = edges[i][j]
            if not kind:
                continue
            start, end = (j, i) if kind == 6 else (i, j)
            mol.AddBond(start, end, orders[kind])
            if kind in (5, 6):
                direction = Chem.BondDir.BEGINWEDGE if edges[start][end] == 5 else Chem.BondDir.BEGINDASH
                mol.GetBondBetweenAtoms(start, end).SetBondDir(direction)
    conformer = Chem.Conformer(len(symbols))
    conformer.Set3D(False)
    for index, (x, y) in enumerate(coords):
        conformer.SetAtomPosition(index, Geometry.Point3D(float(x) * DRAFT_SCALE, -float(y) * DRAFT_SCALE, 0.0))
    mol.AddConformer(conformer)
    mol.UpdatePropertyCache(strict=False)
    try:
        return Chem.MolToMolBlock(mol, kekulize=False, includeStereo=False)
    except (ValueError, RuntimeError):
        return ''
