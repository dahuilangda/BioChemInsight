import json

from peptidecore import MonomerLibrary, core_library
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


def test_monomer_catalog_search(capsys):
    assert main(["monomers", "d-alanine"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["digest"]
    assert [row["symbol"] for row in result["monomers"]] == ["dA"]


def test_commands_use_selected_snapshot(tmp_path, capsys):
    library = MonomerLibrary((core_library().get("G"),), name="glycine")
    snapshot = tmp_path / "library.json"
    snapshot.write_text(library.to_json(), encoding="utf-8")
    assert main(["monomers", "--library", str(snapshot)]) == 0
    assert json.loads(capsys.readouterr().out)["digest"] == library.digest
    assert main(["to-smiles", "--library", str(snapshot), "AG"]) == 2
    assert "unknown_monomer" in capsys.readouterr().err


def test_named_sequence_round_trip(capsys):
    assert main(["to-smiles", "a [dA][Aib]g"]) == 0
    smiles = capsys.readouterr().out.strip()

    assert main(["from-smiles", "--format", "named-sequence", smiles]) == 0
    assert capsys.readouterr().out == "A[dA][Aib]G\n"

    assert main(["from-smiles", "--format", "sequence", smiles]) == 2
    assert "sequence_information_loss" in capsys.readouterr().err


def test_named_sequence_rejects_invalid_syntax(capsys):
    for text in ("A[]G", "A[d A]G", "A[[dA]]G", "A[dAG", "A[dA]X"):
        assert main(["to-smiles", text]) == 2
        assert "unsupported_sequence_symbol" in capsys.readouterr().err

    assert main(["to-smiles", "--format", "fasta", ">peptide\nA[dA]G"]) == 2
    assert "unsupported_sequence_symbol" in capsys.readouterr().err


def test_sequence_rejects_unicode_letters_that_uppercase_to_residues(capsys):
    for text in ("AßG", "AıG", "AſG", "A[dA]ßG"):
        assert main(["to-smiles", text]) == 2
        assert "unsupported_sequence_symbol" in capsys.readouterr().err

    assert main(["to-smiles", "--format", "fasta", ">peptide\nAßG"]) == 2
    assert "unsupported_sequence_symbol" in capsys.readouterr().err
