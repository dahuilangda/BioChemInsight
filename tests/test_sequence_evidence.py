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
