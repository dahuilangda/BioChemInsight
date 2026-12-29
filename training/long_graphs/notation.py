import json
import re

from rdkit import Chem
from SmilesPE.pretokenizer import atomwise_tokenizer

from utils.MolNexTR.abbrs import RGROUP_SYMBOLS
from utils.MolNexTR.chemical import variable_numbers


def indexed_graph(molecule):
    graph = Chem.Mol(molecule)
    for atom in graph.GetAtoms():
        atom.SetAtomMapNum(atom.GetIdx() + 1)
        if not atom.GetAtomicNum():
            atom.SetIsotope(0)
    return Chem.MolToSmiles(graph)


def source_labels(smiles, cxsmiles):
    params = Chem.SmilesParserParams()
    params.removeHs = False
    if not cxsmiles:
        raise ValueError('Missing source notation')
    source = Chem.MolFromSmiles(cxsmiles, params)
    target = Chem.MolFromSmiles(smiles, params)
    if source is None or target is None or indexed_graph(source) != indexed_graph(target):
        raise ValueError('Source graph or atom order changed')
    labels = {}
    for atom in source.GetAtoms():
        if atom.GetAtomicNum():
            continue
        if not atom.HasProp('atomLabel'):
            raise ValueError('Missing attachment label')
        labels[atom.GetIdx()] = atom.GetProp('atomLabel')
    if not labels:
        raise ValueError('Missing attachment labels')
    return labels


def sequence_text(row):
    smiles = row['SMILES']
    if not row.get('atom_labels'):
        return smiles
    labels = json.loads(row['atom_labels'])
    if not isinstance(labels, dict) or not labels:
        raise ValueError('Expected indexed attachment labels')
    tokens = atomwise_tokenizer(smiles)
    if ''.join(tokens) != smiles:
        raise ValueError('Incomplete source notation')
    index = 0
    for i, token in enumerate(tokens):
        if not (token.isalpha() or token.startswith('[') or token == '*'):
            continue
        if token == '*' or re.fullmatch(r'\[\d*\*\]', token):
            label = labels.pop(str(index), None)
            if label not in RGROUP_SYMBOLS or '*' in label:
                raise ValueError('Unsupported attachment label')
            tokens[i] = f'[{label}]'
        index += 1
    if labels:
        raise ValueError('Unexpected attachment label')
    return ''.join(tokens)


def graph_reference(row):
    if not row.get('atom_labels'):
        return row['SMILES']
    molecule = Chem.MolFromSmiles(row['SMILES'])
    labels = json.loads(row['atom_labels'])
    for index, label in labels.items():
        if molecule.GetAtomWithIdx(int(index)).GetAtomicNum() or label not in RGROUP_SYMBOLS or '*' in label:
            raise ValueError('Invalid attachment label')
    dummies = [atom for atom in molecule.GetAtoms() if not atom.GetAtomicNum()]
    for atom, number in zip(dummies, variable_numbers([labels.get(str(atom.GetIdx()), '*') for atom in dummies]), strict=True):
        atom.SetIsotope(number)
    return Chem.MolToSmiles(molecule)
