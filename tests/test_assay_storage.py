import json
from pathlib import Path

import pandas as pd

from frontend.backend import main as backend


def test_internal_csv_keeps_category_symbols_verbatim(tmp_path):
    path = tmp_path / "assays.csv"
    backend._write_csv(pd.DataFrame([{"COMPOUND_ID": "1", "Activity": "++"}, {"COMPOUND_ID": "2", "Activity": "+"}]), path)
    assert path.read_text(encoding="utf-8-sig").splitlines()[1].endswith(",++")


def test_reading_restores_symbols_escaped_by_older_versions(tmp_path):
    path = tmp_path / "assays.csv"
    path.write_text("COMPOUND_ID,Activity,Name\n1,'++,'O'Brien\n2,c,plain\n", encoding="utf-8-sig")
    rows = backend._load_csv_records(path, tmp_path)
    assert [row["Activity"] for row in rows] == ["++", "c"]
    assert rows[0]["Name"] == "'O'Brien"


def test_condition_suffixed_assays_fold_into_the_requested_assay():
    base = "ALK Mut CRBN · Mean Emax"
    variant = f"{base} · TR-FRET ternary"
    def value(compound, symbol):
        return {"value": symbol, "endpoint": "Mean Emax", "target": "ALK Mut CRBN", "unit": "",
                "assay_match": {"value_verified_by": "read_measurement_table", "best_requested_assay": compound}}
    records, _ = backend._records_from_assay_results({base: {"1": value(base, "+")}, variant: {"2": value(variant, "++")}}, [base])
    by_id = {row["COMPOUND_ID"]: row for row in records}
    assert by_id["1"][base] == "+" and by_id["2"][base] == "++"
    assert variant not in by_id["2"]


def test_unrequested_assays_keep_their_own_column():
    base, other = "Assay A · IC50", "Assay B · IC50"
    def value(name, symbol):
        return {"value": symbol, "endpoint": "IC50", "target": "X", "unit": "nM",
                "assay_match": {"value_verified_by": "read_measurement_table", "best_requested_assay": name}}
    records, _ = backend._records_from_assay_results({base: {"1": value(base, "5")}, other: {"2": value(other, "7")}}, [base])
    columns = {row["COMPOUND_ID"]: [k for k in row if "__" not in k and k != "COMPOUND_ID"] for row in records}
    assert columns == {"1": ["Assay A · IC50 (nM)"], "2": ["Assay B · IC50 (nM)"]}


def test_export_still_escapes_formula_prefixes(tmp_path):
    source = tmp_path / "assays.csv"
    backend._write_csv(pd.DataFrame([{"COMPOUND_ID": "1", "Activity": "++"}]), source)
    exported = backend._export_result_table(source).decode("utf-8-sig").splitlines()
    assert exported[1].endswith(",'++")
