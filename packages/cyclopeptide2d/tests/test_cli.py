import json

import pytest

from cyclopeptide2d.cli import main

SMILES = "N1CC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC(=O)NCC1=O"


def test_cli_writes_accepted_structure(tmp_path):
    args = ["--smiles", SMILES, "--maxiter", "150", "--out", str(tmp_path)]
    assert main([*args, "--width", "350", "--height", "520"]) == 0
    assert json.loads((tmp_path / "report.json").read_text())["qa_pass"]
    assert (tmp_path / "structure.mol").is_file()
    svg = (tmp_path / "structure.svg").read_text()
    assert "width='350px'" in svg and "height='520px'" in svg


def test_cli_invalid_input_writes_report_only(tmp_path):
    assert main(["--smiles", "NCC(=O)*", "--out", str(tmp_path)]) == 2
    report = json.loads((tmp_path / "report.json").read_text())
    assert report == {"qa_pass": False, "error": "input_contains_unresolved_atoms"}
    assert not (tmp_path / "structure.mol").exists()
    assert not (tmp_path / "structure.svg").exists()


@pytest.mark.parametrize("options", [[], ["--format", "HELM"], ["--format", "helm"]])
def test_cli_draws_cyclic_helm_from_stdin(tmp_path, monkeypatch, options):
    from io import StringIO

    helm = "PEPTIDE1{G.G.G.G.G.G.G.G}$PEPTIDE1,PEPTIDE1,8:R2-1:R1$$$V2.0"
    monkeypatch.setattr("sys.stdin", StringIO(helm))
    assert main(["--sequence", "-", *options, "--maxiter", "150", "--out", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["qa_pass"]
    assert report["chemical_record"]["source"]["text"] == helm
    assert "<svg" in (tmp_path / "structure.svg").read_text()


def test_cli_routes_file_to_batch_with_ordered_reports(tmp_path, monkeypatch):
    from cyclopeptide2d import cli
    from cyclopeptide2d.api import LayoutResult

    source = tmp_path / "peptides.smi"
    source.write_text("CCC\n\nCCO\n", encoding="utf-8")

    def draw(entries, **options):
        assert entries == ["CCC", "CCO"]
        assert options["device"] == "cuda:all"
        return [LayoutResult(None, {"qa_pass": False, "input": text}) for text in entries]

    monkeypatch.setattr(cli, "depict_many", draw)
    target = tmp_path / "results"
    assert main(["--smiles-file", str(source), "--device", "cuda:all", "--out", str(target)]) == 2
    for index, text in enumerate(("CCC", "CCO"), start=1):
        report = json.loads((target / str(index) / "report.json").read_text())
        assert report["input"] == text


def test_cli_rejected_rerun_clears_previous_structure(tmp_path, monkeypatch):
    from cyclopeptide2d import cli
    from cyclopeptide2d.api import LayoutResult

    source = tmp_path / "input.smi"
    source.write_text(f"{SMILES}\n")
    destination = tmp_path / "drawings"
    args = ["--smiles-file", str(source), "--out", str(destination)]
    assert main(args) == 0
    numbered = destination / "1"
    assert (numbered / "structure.svg").is_file()

    monkeypatch.setattr(cli, "depict_many", lambda *a, **kw: [LayoutResult(None, {"qa_pass": False})])
    assert main(args) == 2
    assert not (numbered / "structure.svg").exists()
    assert not (numbered / "structure.mol").exists()
    assert not json.loads((numbered / "report.json").read_text())["qa_pass"]


@pytest.mark.parametrize("options", [[], ["--cpu-workers", "2"]])
def test_cli_batch_draws_valid_entries_around_invalid_input(tmp_path, options):
    source = tmp_path / "input.smi"
    source.write_text(f"{SMILES}\nNCC(=O)*\n{SMILES}\n")
    destination = tmp_path / "drawings"
    assert main(["--smiles-file", str(source), *options, "--out", str(destination)]) == 2
    assert (destination / "1" / "structure.svg").is_file()
    assert (destination / "3" / "structure.svg").is_file()
    rejected = destination / "2"
    assert not (rejected / "structure.svg").exists()
    assert json.loads((rejected / "report.json").read_text()) == {
        "qa_pass": False,
        "error": "input_contains_unresolved_atoms",
    }


def test_cli_batch_draws_named_sequences_around_invalid_input(tmp_path):
    pytest.importorskip("peptidecore")
    from peptidecore import from_sequence
    from rdkit import Chem

    source = tmp_path / "peptides.txt"
    text = "A[dA][Aib]G"
    source.write_text(f"{text}\nA[]G\n{text}\n", encoding="utf-8")
    target = tmp_path / "drawings"
    args = ["--sequence-file", str(source), "--format", "sequence", "--out", str(target)]

    assert main(args) == 2
    assert "unsupported_sequence_symbol" in (target / "2/report.json").read_text()
    assert not (target / "2/structure.mol").exists()
    for index in ("1", "3"):
        molecule = Chem.MolFromMolFile(str(target / index / "structure.mol"))
        assert Chem.MolToSmiles(molecule) == from_sequence(text).smiles
    assert (target / "1/structure.svg").read_bytes() == (target / "3/structure.svg").read_bytes()
