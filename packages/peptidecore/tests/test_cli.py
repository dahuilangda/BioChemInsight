import json

from peptidecore.cli import main


def test_sequence_round_trip(capsys, monkeypatch):
    assert main(["to-smiles", "AGK"]) == 0
    smiles = capsys.readouterr().out

    from io import StringIO

    monkeypatch.setattr("sys.stdin", StringIO(smiles))
    assert main(["from-smiles", "--format", "sequence", "-"]) == 0
    assert capsys.readouterr().out == "AGK\n"


def test_cyclic_structure_retains_explicit_closure(capsys):
    helm = "PEPTIDE1{A.G.K}$PEPTIDE1,PEPTIDE1,3:R2-1:R1$$$V2.0"
    assert main(["to-smiles", "--format", "helm", helm]) == 0
    smiles = capsys.readouterr().out.strip()
    assert main(["from-smiles", "--format", "helm", smiles]) == 0
    reconstructed = capsys.readouterr().out.strip()
    assert "$PEPTIDE1,PEPTIDE1,1:R1-3:R2" in reconstructed
    assert main(["to-smiles", "--format", "helm", reconstructed]) == 0
    assert capsys.readouterr().out.strip() == smiles


def test_partial_decomposition_retains_diagnostics(capsys):
    assert main(["from-smiles", "--format", "helm", "[Xe]"]) == 2
    result = capsys.readouterr()
    assert not result.out
    assert json.loads(result.err)["status"] == "partial"
