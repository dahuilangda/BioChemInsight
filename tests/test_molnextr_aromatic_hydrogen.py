import pytest
from rdkit import Chem

from utils.MolNexTR.chemical import _recover_aromatic_hydrogen


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("c1ccnc1", "c1cc[nH]c1"),
        ("c1cncn1", None),
        ("c1ccncc1", None),
        ("*c1ccnc1", None),
    ],
)
def test_aromatic_hydrogen_requires_an_unambiguous_kekulization_repair(raw, expected):
    molecule = Chem.MolFromSmiles(raw, sanitize=False)
    before = Chem.MolToSmiles(molecule)
    recovered = _recover_aromatic_hydrogen(molecule)
    assert (Chem.MolToSmiles(recovered) if recovered is not None else None) == expected
    assert Chem.MolToSmiles(molecule) == before
