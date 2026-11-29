import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from molscribe.tokenizer import CharTokenizer
from rdkit import Chem, rdBase


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('positions', type=Path)
    parser.add_argument('vocabulary', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    tokenizer = CharTokenizer(64, str(options.vocabulary), sep_xy=True)
    with options.positions.open() as stream:
        position_rows = {
            row['row_index'] for line in stream if (row := json.loads(line))['position_anchors']
        }
    amide = Chem.MolFromSmarts('[CX3](=[OX1])-[NX3]')
    counts = Counter()
    with options.source.open(newline='') as source, NamedTemporaryFile(
        mode='w', newline='', dir=options.output.parent, delete=True
    ) as target, rdBase.BlockLogs():
        rows = csv.DictReader(source)
        fields = rows.fieldnames or []
        required = {'SMILES', 'pseudo_coords', 'node_coords'}
        if not required.issubset(fields) or 'macrocycle_replay' in fields:
            raise ValueError('Invalid training table columns')
        writer = csv.DictWriter(target, fieldnames=[*fields, 'macrocycle_replay'])
        writer.writeheader()
        for index, row in enumerate(rows):
            replay = False
            counts['rows'] += 1
            if index not in position_rows and row['pseudo_coords'].lower() == 'false' and row['node_coords']:
                tokens, atoms = tokenizer.smiles_to_sequence(row['SMILES'])
                if 768 <= len(tokens) + 2 * len(atoms) <= 1600:
                    counts['long_with_coordinates'] += 1
                    mol = Chem.MolFromSmiles(row['SMILES'])
                    if mol is not None and mol.GetNumAtoms() == len(atoms):
                        amides = {frozenset((c, n)) for c, _, n in mol.GetSubstructMatches(amide)}
                        for ring in mol.GetRingInfo().AtomRings():
                            if len(ring) >= 24 and sum(
                                frozenset(pair) in amides for pair in zip(ring, (*ring[1:], ring[0]), strict=True)
                            ) >= 4:
                                replay = True
                                break
            counts['replay'] += replay
            writer.writerow({**row, 'macrocycle_replay': replay})
        if not counts['replay']:
            raise ValueError('No replay rows met the selection criteria')
        target.flush()
        options.output.hardlink_to(target.name)
    print(json.dumps(counts))


if __name__ == '__main__':
    main()
