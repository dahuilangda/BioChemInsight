from utils.document_harness import DocumentHarness


def _page(page, sequences):
    return {"page_num": page, "ok": True, "compounds": [], "sequences": sequences,
            "sequence_entries": [], "rgroup_definitions": [], "page_summary": ""}


def _sequence(seq_id, codes, text, **extra):
    entry = {"seq_id": seq_id, "sequence_one_letter": codes, "sequence_text": text, "cyclic": False,
             "source_label": "", "chain_role": "", "in_sequence_listing": None,
             "first_residue": None, "last_residue": None, "declared_length": None}
    entry.update(extra)
    return entry


def test_a_sequence_whose_only_reading_is_unverified_is_incomplete():
    harness = DocumentHarness("document.pdf")
    harness.page_entities = [_page(1, [
        _sequence("5", "", "GIGTKIL GVGALF", notation_unverified=True),
        _sequence("6", "GSK", "G S K"),
    ])]
    rows = {row["SEQUENCE_REF"]: row for row in harness.sequence_rows([])}
    assert (rows["5"]["SEQUENCE_SMILES"], rows["5"]["SEQUENCE_STATUS"]) == ("", "incomplete")
    assert rows["5"]["SEQUENCE_TEXT"] == "GIGTKIL GVGALF"
    assert rows["6"]["SEQUENCE_SMILES"] and rows["6"]["SEQUENCE_STATUS"] != "incomplete"


def test_two_readings_of_one_sequence_behind_a_label_are_a_reported_conflict():
    harness = DocumentHarness("document.pdf")
    harness.page_entities = [_page(3, [
        _sequence("7", codes, codes, source_labels=["P2"], source_label="P2") for codes in ("ACGT", "ACGA")
    ])]
    row = {"COMPOUND_ID": "P2", "PAGE_NUM": 3, "SMILES": ""}
    assert harness.reconcile_structures([row]) == [row]
    assert (row["SEQUENCE_REF"], row["SEQUENCE_STATUS"]) == ("7", "source_conflict")
    report = harness.coverage_report([row])
    assert [item["action"] for item in report["corrections"]] == ["conflicting_sequence_records"]
