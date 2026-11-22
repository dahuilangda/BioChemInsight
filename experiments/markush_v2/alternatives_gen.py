"""Alternatives generator: alternatives supervision is provided 100% by the
renderer.

Selects a group family by the dummy attachment-site context and expands 2-5
concrete members; every alternative string is validated by RDKit
substitution + sanitization (chemical validity guarantee). The symbol ->
family assignment is deduplicated within a scaffold (different symbols get
different families; multiple sites with the same symbol share one family --
symbol semantic consistency). The fragment library supports assembly
enumeration (same format as enumerate_molecules).
"""
from __future__ import annotations

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

# Group families: member string -> (fragment SMILES, attach_idx)
FAMILIES: dict[str, dict[str, tuple[str, int]]] = {
    'halogen': {
        'F': ('N[C@H](C(F)(F)F)C(=O)O', 0),
        'Cl': ('N[C@H](C(Cl)(Cl)Cl)C(=O)O', 0),
        'Br': ('N[C@H](C(Br)(Br)Br)C(=O)O', 0),
        'I': ('N[C@H](C(I)(I)I)C(=O)O', 0),
    },
    'alkyl_linear': {
        'Me': ('N[C@H](C)C(=O)O', 0),
        'Et': ('N[C@H](CC)C(=O)O', 0),
        'nPr': ('N[C@H](CCC)C(=O)O', 0),
        'iPr': ('N[C@H](C(C)C)C(=O)O', 0),
        'nBu': ('N[C@H](CCCC)C(=O)O', 0),
        'sBu': ('N[C@H](C(C)CC)C(=O)O', 0),
        'iBu': ('N[C@H](CC(C)C)C(=O)O', 0),
        'tBu': ('N[C@H](C(C)(C)C)C(=O)O', 0),
    },
    'alkyl_long': {
        'nPe': ('N[C@H](CCCCC)C(=O)O', 0),
        'nHx': ('N[C@H](CCCCCC)C(=O)O', 0),
        'nHp': ('N[C@H](CCCCCCC)C(=O)O', 0),
        'nOc': ('N[C@H](CCCCCCCC)C(=O)O', 0),
        'cHxM': ('N[C@H](CC1CCCCC1)C(=O)O', 0),
        'PhCH2CH2': ('N[C@H](CCc1ccccc1)C(=O)O', 0),
    },
    'cycloalkyl': {
        'cPr': ('N[C@H](C1CC1)C(=O)O', 0),
        'cBu': ('N[C@H](C1CCC1)C(=O)O', 0),
        'cPn': ('N[C@H](C1CCCC1)C(=O)O', 0),
        'cHx': ('N[C@H](C1CCCCC1)C(=O)O', 0),
        'ACPC': ('N1C[C@@H](CC1)C(=O)O', 0),
        'BCP': ('N[C@H](CC12CC(C1)C2)C(=O)O', 0),
    },
    'aryl': {
        'Ph': ('N[C@H](c1ccccc1)C(=O)O', 0),
        '4FPh': ('N[C@H](c1ccc(F)cc1)C(=O)O', 0),
        '4ClPh': ('N[C@H](c1ccc(Cl)cc1)C(=O)O', 0),
        '4BrPh': ('N[C@H](c1ccc(Br)cc1)C(=O)O', 0),
        '4MePh': ('N[C@H](c1ccc(C)cc1)C(=O)O', 0),
        '3Py': ('N[C@H](c1cnccc1)C(=O)O', 0),
        '4Py': ('N[C@H](c1ccncc1)C(=O)O', 0),
        '2Thi': ('N[C@H](c1cccs1)C(=O)O', 0),
    },
    'benzyl': {
        'Bn': ('N[C@H](Cc1ccccc1)C(=O)O', 0),
        '4FBn': ('N[C@H](Cc1ccc(F)cc1)C(=O)O', 0),
        '4ClBn': ('N[C@H](Cc1ccc(Cl)cc1)C(=O)O', 0),
        '4MeBn': ('N[C@H](Cc1ccc(C)cc1)C(=O)O', 0),
        '4OMBn': ('N[C@H](Cc1ccc(OC)cc1)C(=O)O', 0),
        '3,4diMeOBn': ('N[C@H](Cc1ccc(OC)c(OC)c1)C(=O)O', 0),
    },
    'hydroxy': {
        'OH': ('N[C@@H](CO)C(=O)O', 0),
        'CH2OH': ('N[C@H](CO)C(=O)O', 0),
        'SH': ('N[C@@H](CS)C(=O)O', 0),
        'tBuOH': ('N[C@H](C(C)(C)O)C(=O)O', 0),
        'CH2CH2OH': ('N[C@H](CCO)C(=O)O', 0),
        'CH2CH2CH2OH': ('N[C@H](CCCO)C(=O)O', 0),
    },
    'amino': {
        'NH2': ('N[C@@H](CC(N)=O)C(=O)O', 0),
        'NHMe': ('N[C@@H](CNC)C(=O)O', 0),
        'NHEt': ('N[C@@H](CCNC)C(=O)O', 0),
        'NMe2': ('N[C@@H](CN(C)C)C(=O)O', 0),
        'morph': ('N[C@@H](CC1NCCCO1)C(=O)O', 0),
        'piperaz': ('N[C@@H](CN1CCNCC1)C(=O)O', 0),
        'NHAc': ('N[C@@H](CNC(C)=O)C(=O)O', 0),
        'NHCbz': ('N[C@@H](CN(C(=O)OCC1=CC=CC=C1))C(=O)O', 0),
        'guanidino': ('N[C@@H](CCCNC(N)=N)C(=O)O', 0),
        'NH2guan': ('N[C@@H](CCN)C(=O)O', 0),
    },
    'carboxyl': {
        'COOH': ('N[C@@H](CC(O)=O)C(=O)O', 0),
        'CO2Me': ('N[C@@H](CC(=O)OC)C(=O)O', 0),
        'CO2Et': ('N[C@@H](CC(=O)OCC)C(=O)O', 0),
        'CO2tBu': ('N[C@@H](CC(=O)OC(C)(C)C)C(=O)O', 0),
        'CONH2': ('N[C@@H](CC(N)=O)C(=O)O', 0),
        'CONMe2': ('N[C@@H](CC(N(C)C)=O)C(=O)O', 0),
        'GluCOOH': ('N[C@@H](CCC(O)=O)C(=O)O', 0),
        'GlnCONH2': ('N[C@@H](CCC(N)=O)C(=O)O', 0),
        'LysNH2': ('N[C@@H](CCCCN)C(=O)O', 0),
        'LysAc': ('N[C@@H](CCCCNC(C)=O)C(=O)O', 0),
        'OrnNH2': ('N[C@@H](CCCN)C(=O)O', 0),
        'hGlu': ('N[C@@H](CCCC(O)=O)C(=O)O', 0),
    },
    'electronwith': {
        'CN': ('N[C@H](CC#N)C(=O)O', 0),
        'NO2': ('N[C@H](c1ccc([N+](=O)[O-])cc1)C(=O)O', 0),
        'CF3': ('N[C@H](C(F)(F)F)C(=O)O', 0),
        'CF2H': ('N[C@H](C(F)(F))C(=O)O', 0),
        'C2F5': ('N[C@H](C(F)(F)C(F)(F)(F))C(=O)O', 0),
        'OCF3': ('N[C@H](OC(F)(F)F)C(=O)O', 0),
        'SCN': ('N[C@H](CSC#N)C(=O)O', 0),
        'NCO': ('N[C@H](CN=C=O)C(=O)O', 0),
    },
    'carbonyl': {
        'CHO': ('N[C@@H](C=O)C(=O)O', 0),
        'COMe': ('N[C@@H](CC(=O)C)C(=O)O', 0),
        'COEt': ('N[C@@H](CCC(=O)CC)C(=O)O', 0),
        'COPh': ('N[C@@H](CC(=O)c1ccccc1)C(=O)O', 0),
        'CHOHPh': ('N[C@@H](C(O)c1ccccc1)C(=O)O', 0),
        'COCF3': ('N[C@@H](CC(=O)C(F)(F)F)C(=O)O', 0),
    },
    'alkene_alkyne': {
        'vinyl': ('N[C@H](C=C)C(=O)O', 0),
        'allyl': ('N[C@H](CC=C)C(=O)O', 0),
        'proparg': ('N[C@H](CC#C)C(=O)O', 0),
        'crotyl': ('N[C@H](CC=C(C)C)C(=O)O', 0),
        'prenyl': ('N[C@H](CC=C(C)C)C(=O)O', 0),
        'styrenyl': ('N[C@H](CC=Cc1ccccc1)C(=O)O', 0),
    },
    'heteroaryl': {
        '2Pyr': ('N[C@H](c1ccccn1)C(=O)O', 0),
        '3Pyr': ('N[C@H](c1cnccc1)C(=O)O', 0),
        '4Pyr': ('N[C@H](c1ccncc1)C(=O)O', 0),
        '2Thi': ('N[C@H](c1cccs1)C(=O)O', 0),
        '3Thi': ('N[C@H](c1ccsc1)C(=O)O', 0),
        '2Fur': ('N[C@H](c1ccco1)C(=O)O', 0),
        '3Fur': ('N[C@H](c1ccoc1)C(=O)O', 0),
        'Imz': ('N[C@H](Cc1cnc[nH]1)C(=O)O', 0),
        'Pyraz': ('N[C@H](Cc1cn[nH]c1)C(=O)O', 0),
        'Oxz': ('N[C@H](Cc1occc1)C(=O)O', 0),
        'Thz': ('N[C@H](Cc1nccs1)C(=O)O', 0),
        'Bimz': ('N[C@H](Cc1nc2ccccc2[nH]1)C(=O)O', 0),
        'Ind3': ('N[C@H](Cc1c[nH]c2ccccc12)C(=O)O', 0),
        'Ind5': ('N[C@H](Cc1c[nH]c2c(OC)cccc12)C(=O)O', 0),
    },
    'aa_residue': {
        'Ala': ('N[C@H](C)C(=O)O', 0),
        'Arg': ('N[C@@H](CCCNC(N)=N)C(=O)O', 0),
        'Asn': ('N[C@@H](CC(N)=O)C(=O)O', 0),
        'Asp': ('N[C@@H](CC(O)=O)C(=O)O', 0),
        'Cys': ('N[C@@H](CS)C(=O)O', 0),
        'Gln': ('N[C@@H](CCC(N)=O)C(=O)O', 0),
        'Glu': ('N[C@@H](CCC(O)=O)C(=O)O', 0),
        'Gly': ('NCC(=O)O', 0),
        'His': ('N[C@@H](Cc1cnc[nH]1)C(=O)O', 0),
        'Ile': ('N[C@@H]([C@H](C)CC)C(=O)O', 0),
        'Leu': ('N[C@@H](CC(C)C)C(=O)O', 0),
        'Lys': ('N[C@@H](CCCCN)C(=O)O', 0),
        'Met': ('N[C@@H](CCSC)C(=O)O', 0),
        'Phe': ('N[C@@H](Cc1ccccc1)C(=O)O', 0),
        'Pro': ('N1CCC[C@H]1C(=O)O', 0),
        'Ser': ('N[C@@H](CO)C(=O)O', 0),
        'Thr': ('N[C@@H]([C@H](C)O)C(=O)O', 0),
        'Trp': ('N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O', 0),
        'Tyr': ('N[C@@H](Cc1ccc(O)cc1)C(=O)O', 0),
        'Val': ('N[C@@H](C(C)C)C(=O)O', 0),
    },
    'mod_aa': {
        'Nle': ('N[C@@H](CCCC)C(=O)O', 0),
        'Cit': ('N[C@@H](CCNC(=O)N)C(=O)O', 0),
        'Sar': ('CN(C)CC(=O)O', 0),
        'Aib': ('CC(C)(N)C(=O)O', 0),
        'Hyp': ('OC1C[C@H](N[C@@H]1C(=O)O)C(=O)O', 0),
        'Phg': ('N[C@@H](c1ccccc1)C(=O)O', 0),
        'Cha': ('N[C@@H](CC1CCCCC1)C(=O)O', 0),
        'Chg': ('N[C@@H](C1CCCCC1)C(=O)O', 0),
        'Abu': ('N[C@H](CC)C(=O)O', 0),
        'Nva': ('N[C@H](CCC)C(=O)O', 0),
        'tLe': ('N[C@H](C(C)(C)C)C(=O)O', 0),
        'hPhe': ('N[C@@H](CCC1=CC=CC=C1)C(=O)O', 0),
        'Aea': ('NCCOCC(=O)O', 0),
        'Biotin': ('N[C@@H](CCCCN(C(=O)CCC1SCC2(C1)NC(=O)N2)c1ccccc1)C(=O)O', 0),
        'Oic': ('N1[C@H]2CCCC2[C@@H]1C(=O)O', 0),
    },
}

# Attachment context -> candidate families (in priority order)
_AROMATIC_C = ['halogen', 'alkyl_linear', 'alkoxy', 'electronwith', 'heteroaryl', 'benzyl', 'carbonyl']
_ALIPHATIC_C = ['alkyl_linear', 'halogen', 'hydroxy', 'cycloalkyl']
_N_ATTACH = ['amino', 'carboxyl', 'alkyl_linear', 'heteroaryl']
_O_ATTACH = ['hydroxy', 'alkyl_linear', 'carboxyl']
_FALLBACK = ['halogen', 'alkyl_linear']


def attach_context(mol, dummy_idx: int) -> str:
    """Classify the dummy attachment-site context (aromatic C / aliphatic C /
    N / O / other)."""
    dummy = mol.GetAtomWithIdx(dummy_idx)
    neighbors = [n for n in dummy.GetNeighbors() if n.GetAtomicNum() != 0]
    if not neighbors:
        return 'fallback'
    n = neighbors[0]
    sym = n.GetSymbol()
    if sym == 'N':
        return 'N'
    if sym == 'O':
        return 'O'
    if sym == 'C':
        if n.GetIsAromatic():
            return 'aromatic_C'
        return 'aliphatic_C'
    return 'fallback'


_CONTEXT_FAMILIES = {
    'aromatic_C': ['halogen', 'aryl', 'electronwith', 'heteroaryl', 'benzyl',
                   'carbonyl', 'alkyl_linear'],
    'aliphatic_C': ['alkyl_linear', 'cycloalkyl', 'halogen', 'alkene_alkyne'],
    'N': ['amino', 'carboxyl', 'heteroaryl', 'alkyl_linear'],
    'O': ['hydroxy', 'carboxyl', 'alkyl_linear'],
    'fallback': ['halogen', 'alkyl_linear', 'cycloalkyl'],
}


def _members_valid(mol, dummy_idx: int, family: str, frag_lib) -> list[str]:
    """Validate family members via RDKit substitution + sanitization
    (hard chemical-validity guarantee)."""
    valid = []
    for alt, (frag_smiles, attach) in FAMILIES[family].items():
        frag = Chem.MolFromSmiles(frag_smiles)
        if frag is None:
            continue
        try:
            from rflow_semantic import substitute_dummy
            rw = substitute_dummy(mol, dummy_idx, frag, attach)
            m = rw.GetMol()
            Chem.SanitizeMol(m)
            rdMolDescriptors.CalcMolFormula(m)
            valid.append(alt)
        except Exception:
            continue
    return valid


def assign_alternatives(core_smiles: str, labels: dict[str, str],
                        rng) -> dict[str, list[str]] | None:
    """Generate the alternatives list per symbol (2-5 entries). Different
    symbols within a scaffold get deduplicated families; every entry is
    validated by RDKit substitution. Returns {symbol: [alts]}; None if
    unusable."""
    mol = Chem.MolFromSmiles(core_smiles)
    if mol is None:
        return None
    dummies = [(a.GetIdx(), labels.get(str(a.GetIdx()), ''))
               for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if not dummies:
        return None
    frag_lib = {alt: (smi, at)
                for fam in FAMILIES.values()
                for alt, (smi, at) in fam.items()}
    used_families: set[str] = set()
    out: dict[str, list[str]] = {}
    seen_pairs = set()
    for idx, symbol in dummies:
        if not symbol or symbol in out:
            continue
        ctx = attach_context(mol, idx)
        candidates = [f for f in _CONTEXT_FAMILIES[ctx] if f not in used_families]
        if not candidates:
            candidates = [f for f in _CONTEXT_FAMILIES[ctx]]
        chosen = None
        order = rng.permutation(len(candidates))
        for fi in order:
            fam = candidates[int(fi)]
            members = _members_valid(mol, idx, fam, frag_lib)
            if len(members) >= 2:
                chosen = fam
                break
        if chosen is None:
            continue
        members = _members_valid(mol, idx, chosen, frag_lib)
        rng.shuffle(members)
        k = int(rng.integers(2, min(5, len(members)) + 1))
        alts = sorted(members[:k])
        key = (symbol, tuple(alts))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        used_families.add(chosen)
        out[symbol] = alts
    return out or None


def fragment_library(alts: list[str]) -> dict[str, tuple]:
    """Alternative string -> (frag_mol, attach_idx) (enumerate_molecules format)."""
    lib = {}
    for fam in FAMILIES.values():
        for alt, (smi, at) in fam.items():
            if alt in alts and alt not in lib:
                lib[alt] = (Chem.MolFromSmiles(smi), at)
    return lib
