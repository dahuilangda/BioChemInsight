from rdkit import Chem
from rdkit.Chem import rdDepictor

from utils.MolNexTR.stereo_head import chartok_stereo_extension


def test_chartok_stereo_preserves_coordinates_in_aromatic_molfile():
    baseline = "CC(O)Cc1c[nH]c2ccccc12"
    decoded = "<sos>C[C@H](O)Cc1c[nH]c2ccccc12"
    source = Chem.MolFromSmiles(baseline)
    rdDepictor.Compute2DCoords(source)
    original = Chem.MolToMolBlock(source, kekulize=False)

    result = chartok_stereo_extension(baseline, original, decoded)

    assert result is not None
    smiles, molfile = result
    written = Chem.MolFromMolBlock(molfile)
    before = Chem.MolFromMolBlock(original, sanitize=False)
    assert smiles == Chem.MolToSmiles(Chem.MolFromSmiles(decoded.removeprefix("<sos>")))
    assert Chem.MolToSmiles(written) == smiles
    assert (written.GetConformer().GetPositions() == before.GetConformer().GetPositions()).all()


def test_chartok_stereo_rejects_backbone_and_double_bond_changes():
    baseline = "F/C=C(/Cl)C(O)Br"
    source = Chem.MolFromSmiles(baseline)
    rdDepictor.Compute2DCoords(source)
    molfile = Chem.MolToMolBlock(source)

    assert chartok_stereo_extension(baseline, molfile, "F/C=C(/Cl)[C@H](O)I") is None
    assert chartok_stereo_extension(baseline, molfile, "F/C=C(/Cl)[C@H](O)Br") is not None

    assert chartok_stereo_extension(baseline, molfile, "F/C=C(\\Cl)[C@H](O)Br") is None



def test_chartok_stereo_ignores_tags_on_achiral_atoms():
    baseline = "CC(C)O"
    source = Chem.MolFromSmiles(baseline)
    rdDepictor.Compute2DCoords(source)

    assert chartok_stereo_extension(baseline, Chem.MolToMolBlock(source), "C[C@H](C)O") is None
