import json
import zipfile

from frontend.backend import workspace_archive as archive


def workspace(revisions, rows):
    return archive.Workspace(
        source=archive.ArchiveSource(id="a" * 32, name="sample.pdf", sha256="b" * 64, included=False),
        type="structure_extraction", view=archive.WorkspaceView(), rows=rows, structures=[0], filtered=[],
        assays=[], relationships=[], annotations={}, revisions=revisions, current_revision="r1",
    )


def read(path, staging):
    staging.mkdir()
    return archive.read_workspace(path, staging)


def test_revision_carries_portable_changes(tmp_path):
    writer = archive.ArchiveWriter()
    event = {"revision": "r1", "base_revision": "0", "saved_at": "2026-12-29T00:00:00Z",
             "actor": {"kind": "browser_session", "label": "Browser 1"}, "reason": "user_edit",
             "records": [{"RECORD_ID": "1", "COMPOUND_ID": "A", "SMILES": "CCO", "PAGE_IMAGE_FILE": "page.png"}],
             "after_records": [{"RECORD_ID": "1", "COMPOUND_ID": "A", "SMILES": "CCN", "PAGE_IMAGE_FILE": "page.png",
                                "STRUCTURE_REVIEW_SOURCE": "user"}]}
    revision = writer.revision(event, tmp_path)
    assert (revision.before, revision.after) == ([0], [1])
    assert [change["operation"] for change in revision.changes] == ["update"]
    assert {field["field"]: (field["before"], field["after"]) for field in revision.changes[0]["fields"]} == {
        "SMILES": ("CCO", "CCN"), "STRUCTURE_REVIEW_SOURCE": (None, "user"),
    }
    path = tmp_path / "workspace.bci"
    writer.write(path, workspace([revision], writer.rows), None)
    with zipfile.ZipFile(path) as zipped:
        stored = json.loads(zipped.read(archive.MANIFEST_MEMBER))["revisions"][0]
    assert stored["changes"] == revision.changes
    assert read(path, tmp_path / "staging").revisions[0].changes == revision.changes


def test_revision_without_changes_still_loads(tmp_path):
    manifest = workspace([], [{"RECORD_ID": "1", "COMPOUND_ID": "A", "SMILES": "CCO"}]).model_dump()
    manifest["revisions"] = [{"revision": "r1", "base_revision": "0", "saved_at": "2026-12-29T00:00:00Z",
                              "actor": {"kind": "unknown", "label": "Legacy edit"}, "reason": "user_edit",
                              "restore_of": None, "before": [0], "after": [0]}]
    path = tmp_path / "workspace.bci"
    with zipfile.ZipFile(path, "w") as zipped:
        zipped.writestr(archive.MANIFEST_MEMBER, json.dumps(manifest))
    assert read(path, tmp_path / "staging").revisions[0].changes == []
