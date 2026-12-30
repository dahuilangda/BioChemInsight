import os

from utils import file_utils


def test_only_the_appended_lines_are_parsed_again(tmp_path, monkeypatch):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"n": 1}\n{"n": 2}\n', encoding="utf-8")
    parsed = []
    original = file_utils.json.loads

    def counting(text):
        parsed.append(text)
        return original(text)

    monkeypatch.setattr(file_utils.json, "loads", counting)

    assert [row["n"] for row in file_utils.read_jsonl(path)] == [1, 2]
    assert [row["n"] for row in file_utils.read_jsonl(path)] == [1, 2]
    with open(path, "a", encoding="utf-8") as handle:
        handle.write('{"n": 3}\n')
    os.utime(path, ns=(10 ** 15, 10 ** 15))

    assert [row["n"] for row in file_utils.read_jsonl(path)] == [1, 2, 3]
    assert len(parsed) == 3


def test_a_half_written_last_line_waits_for_its_newline(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"n": 1}\n{"n": 2', encoding="utf-8")

    assert [row["n"] for row in file_utils.read_jsonl(path)] == [1]
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("}\n")
    assert [row["n"] for row in file_utils.read_jsonl(path)] == [1, 2]
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("not json\n{\"n\": 4}")
    assert [row["n"] for row in file_utils.read_jsonl(path)] == [1, 2, 4]


def test_a_rewritten_or_replaced_file_is_read_from_the_start(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"n": 1}\n', encoding="utf-8")
    file_utils.read_jsonl(path)

    path.write_text('{"n": 1}\n{"n": 9}\n', encoding="utf-8")
    os.utime(path, ns=(10 ** 15, 10 ** 15))
    assert [row["n"] for row in file_utils.read_jsonl(path)] == [1, 9]

    replacement = tmp_path / "new.jsonl"
    replacement.write_text('{"n": 5}\n', encoding="utf-8")
    os.replace(replacement, path)
    assert [row["n"] for row in file_utils.read_jsonl(path)] == [5]

    path.write_text('{"n": 1, "broken\n', encoding="utf-8")
    assert file_utils.read_jsonl(path) == []

    path.write_text('{"n": 5}\n{"n": 6, "taller": true}\n', encoding="utf-8")
    assert [row["n"] for row in file_utils.read_jsonl(path)] == [5, 6]


def test_rows_handed_out_do_not_share_the_cached_list(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"n": 1}\n', encoding="utf-8")

    first = file_utils.read_jsonl(path)
    first.append({"n": 99})
    assert file_utils.read_jsonl(path) == [{"n": 1}]

    path.unlink()
    assert file_utils.read_jsonl(path) == []
    path.write_text('{"n": 3}\n', encoding="utf-8")
    assert file_utils.read_jsonl(path) == [{"n": 3}]
