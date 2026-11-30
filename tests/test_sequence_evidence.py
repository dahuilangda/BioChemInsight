from utils.sequence_evidence import sequence_evidence


def _page(page, sequence, first, last, length=None):
    return {
        "page_num": page,
        "sequences": [{
            "seq_id": "7",
            "sequence_one_letter": sequence,
            "sequence_text": "",
            "cyclic": False,
            "first_residue": first,
            "last_residue": last,
            "declared_length": length,
        }],
    }


def test_numbered_sequence_uses_every_contiguous_source_span():
    first = _page(4, "ACD", 1, 3, 5)
    second = _page(5, "EF", 4, 5)
    merged, = sequence_evidence([first, second])
    assert merged["status"] == "complete"
    assert merged["sequence_one_letter"] == "ACDEF"
    assert merged["source_pages"] == [4, 5]


def test_missing_residue_leaves_the_transcribed_spans_incomplete():
    first = _page(4, "AC", 1, 2, 5)
    second = _page(5, "EF", 4, 5)
    records = sequence_evidence([first, second])
    assert [row["status"] for row in records] == ["incomplete", "incomplete"]
    assert [row["sequence_one_letter"] for row in records] == ["AC", "EF"]


def test_chain_role_uses_explicit_sequence_reference_and_keeps_its_page():
    sequence = _page(4, "ACD", 1, 3, 3)
    annotation = {
        "page_num": 2,
        "sequences": [],
        "sequence_annotations": [{
            "seq_id": "7",
            "chain_role": "Heavy chain",
            "source_label": "",
            "evidence": "The heavy chain is sequence 7.",
        }],
    }
    record, = sequence_evidence([annotation, sequence])
    assert record["chain_role"] == "Heavy chain"
    assert record["annotation_pages"] == [2]
    assert record["source_pages"] == [4]


def test_modified_notation_keeps_its_printed_text_and_compound_link():
    from utils.document_harness import DocumentHarness

    page = _page(3, "", 1, 3, 3)
    page["sequences"][0].update(seq_id="", source_label="Example compound", sequence_text="cyclo(D-Ala–Gly–Pro)")
    harness = DocumentHarness("source.pdf")
    harness.page_entities = [page]
    rows = [{"COMPOUND_ID": "Example compound"}, {"COMPOUND_ID": "Unlinked"}]
    harness._attach_sequence_evidence(rows)
    assert rows[0]["SEQUENCE_TEXT"] == "cyclo(D-Ala–Gly–Pro)"
    assert rows[0]["SEQUENCE_EVIDENCE_PAGES"] == "[3]"
    assert "SEQUENCE_TEXT" not in rows[1]


def test_header_only_page_supplies_length_for_residues_on_the_next_page():
    header = _page(4, "", None, None, 5)
    sequence = _page(5, "ACDEF", 1, 5)
    merged, = sequence_evidence([header, sequence])
    assert (merged["status"], merged["source_pages"]) == ("complete", [4, 5])


def test_compound_keeps_the_sequence_printed_beside_its_source():
    from utils.document_harness import DocumentHarness

    pages = [_page(3, "", 1, 3, 3), _page(4, "", 1, 3, 3)]
    for page, notation in zip(pages, ("Ala–Gly–Pro", "A–G–P"), strict=True):
        page["sequences"][0].update(seq_id="", source_label="Example compound", sequence_text=notation)
    harness = DocumentHarness("source.pdf")
    harness.page_entities = pages
    rows = [{"COMPOUND_ID": "Example compound", "PAGE_NUM": "3"}]
    harness._attach_sequence_evidence(rows)
    assert rows[0]["SEQUENCE_TEXT"] == "Ala–Gly–Pro"
    assert rows[0]["SEQUENCE_EVIDENCE_PAGES"] == "[3]"


def test_standalone_sequence_can_match_declared_length_without_printed_indices():
    page = _page(3, "ACDEF", None, None, 5)
    entry = page["sequences"][0]
    entry["in_sequence_listing"] = False
    record, = sequence_evidence([page])
    assert record["status"] == "complete"
    assert record["first_residue"] is None
    assert record["last_residue"] is None

    entry["sequence_one_letter"] = "ACDE"
    record, = sequence_evidence([page])
    assert record["status"] == "incomplete"
