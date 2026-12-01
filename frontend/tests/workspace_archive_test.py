from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from frontend.backend.workspace_archive import (
    ArchiveError,
    ArchiveSource,
    ArchiveWriter,
    Revision,
    Workspace,
    WorkspaceView,
    read_workspace,
    restore_paths,
)


class WorkspaceArchiveTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.staging = self.root / "staging"
        self.staging.mkdir()
        self.archive = self.root / "workspace.bci"

    def write_archive(self):
        box = self.root / "highlight_1_1.json"
        box.write_text("[0,1,2,3]")
        row = {"RECORD_ID": "a", "BOX_COORDS_FILE": str(box)}
        writer = ArchiveWriter()
        before = writer.record_refs([row], self.root)
        after = writer.record_refs([{**row, "COMPOUND_ID": "B"}], self.root)
        current = writer.record_refs([{**row, "COMPOUND_ID": "B"}], self.root)
        self.assertEqual(after, current)
        workspace = Workspace(
            source=ArchiveSource(id="1" * 32, name="source.pdf", sha256="0" * 64, included=False),
            type="structure_extraction",
            view=WorkspaceView.model_validate({
                "layout": {"pageSize": 25, "query": {"sorts": [{"column": "compound", "descending": True}]},
                           "hidden": ["activity"], "rows": ["a"], "widths": {"compound": 180}, "columns": ["compound"]},
            }),
            rows=writer.rows, structures=current, filtered=[], assays=[], relationships=[], annotations={},
            current_revision="r1", revisions=[Revision(revision="r1", base_revision="0", saved_at="2026-12-01T00:00:00",
                                                       actor={}, reason=None, restore_of=None, before=before, after=after)],
        )
        writer.write(self.archive, workspace, None)
        return workspace

    def test_round_trip_reuses_rows_and_assets(self):
        expected = self.write_archive()
        with ZipFile(self.archive) as archive:
            self.assertEqual(2, len(archive.namelist()))
        restored = read_workspace(self.archive, self.staging)
        self.assertEqual(expected, restored)
        evidence = self.staging / "evidence"
        row = restore_paths(restored.rows[0], evidence, evidence)
        path = Path(row["BOX_COORDS_FILE"])
        self.assertEqual("highlight_1_1.json", path.name)
        self.assertEqual("[0,1,2,3]", path.read_text())

    def test_rejects_archive_member_outside_format(self):
        self.write_archive()
        with ZipFile(self.archive, "a") as archive:
            archive.writestr("../outside", "unexpected")
        with self.assertRaises(ArchiveError):
            read_workspace(self.archive, self.staging)
        self.assertFalse((self.root / "outside").exists())

    def test_rejects_external_artifact_reference(self):
        with self.assertRaises(ArchiveError):
            restore_paths({"SEGMENT_FILE": "/outside.png"}, self.staging, self.staging)
