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
