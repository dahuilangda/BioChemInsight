import json

from frontend.backend import main as backend


def test_groups_for_the_same_pages_merge_and_the_newest_candidate_wins(tmp_path):
    path = tmp_path / "markush_relationships.json"
    stale = {"ref": "p3_1", "page": 3, "smiles": "CC", "review": "old"}
    path.write_text(json.dumps([
        {"group_id": 0, "source_pages": [1, 2], "structure_candidates": [{"ref": "p1_1"}, {"ref": "p2_1"}]},
        {"group_id": 1, "source_pages": [3], "plan": {"old": True}, "structure_candidates": [stale, {"ref": "p3_2"}]},
        "not a group",
        {"source_pages": [3], "plan": {"new": True},
         "structure_candidates": [{"ref": "p3_1", "page": 3, "smiles": "CCC"}, {"ref": ""}, "junk"]},
    ]))
    groups = backend._load_markush_relationships(path)
    assert [group["source_pages"] for group in groups] == [[1, 2], [3]]
    assert (groups[1]["group_id"], groups[1]["plan"]) == (1, {"new": True})
    assert [candidate.get("ref") for candidate in groups[1]["structure_candidates"]] == ["p3_1", "p3_2", ""]
    assert groups[1]["structure_candidates"][0]["smiles"] == "CCC"
    assert backend._load_markush_relationships(tmp_path / "missing.json") == []
    assert backend._merge_markush_groups(groups) == groups
