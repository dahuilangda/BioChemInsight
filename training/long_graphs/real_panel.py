import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import Chem, rdBase


def select(rows):
    amide = Chem.MolFromSmarts('NC(=O)')
    claims = defaultdict(set)
    candidates = {}
    with rdBase.BlockLogs():
        for row in rows:
            path = Path(row['file_path'])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            smiles = row['SMILES']
            mol = Chem.MolFromSmiles(smiles)
            claims[digest].add(Chem.MolToSmiles(mol) if mol else None)
            if not mol or '.' in smiles or mol.GetNumAtoms() < 80:
                continue
            if len(mol.GetSubstructMatches(amide)) < 6:
                continue
            key = Chem.MolToSmiles(mol, isomericSmiles=False)
            domain = 'rgroup' if any(not a.GetAtomicNum() for a in mol.GetAtoms()) else 'defined'
            size = 'large' if mol.GetNumAtoms() >= 120 else 'medium'
            candidates.setdefault(key, dict(kind=f'{domain}_{size}', file_path=str(path),
                                            SMILES=smiles, sha256=digest))
    return sorted((r for r in candidates.values() if len(claims[r['sha256']]) == 1),
                  key=lambda r: (r['kind'], r['file_path']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.source.open() as stream:
        rows = select(csv.DictReader(stream))
    if not rows:
        raise ValueError('No eligible images')
    with args.output.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(dict(Counter(row['kind'] for row in rows)))


if __name__ == '__main__':
    main()
