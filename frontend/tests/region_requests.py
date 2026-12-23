import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from frontend.backend.task_database import TaskDatabase
from frontend.backend.task_connection import credential_digest


def check_coordinates(root: Path):
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from utils.pose_refinement import recover_source_coordinates

    molecule = Chem.MolFromSmiles("CCO")
    rdDepictor.Compute2DCoords(molecule)
    block = Chem.MolToMolBlock(molecule)
    crop = root / "crop.png"
    aligned = recover_source_coordinates("OCC", crop, block)
    assert Chem.MolToSmiles(Chem.MolFromMolBlock(aligned)) == "CCO"
    crop.write_bytes(b"fixture")
    with patch("utils.structure_recognition._load_molnextr") as load:
        load.return_value.predict_image_files.return_value = [{"predicted_molfile": block}]
        assert recover_source_coordinates("CCN", crop, block) is None
        load.return_value.predict_image_files.assert_called_once()


def check_regions(root: Path):
    database = TaskDatabase.initialize(root / "tasks.db")
    os.environ["TASK_DATABASE_PATH"] = str(database.path)
    os.environ["METER_DIR"] = str(root / "metering")
    from frontend.backend import main

    client = TestClient(main.app, base_url="https://testserver")
    region = dict(page=1, x=0.1, y=0.2, w=0.3, h=0.4)
    pdf = SimpleNamespace(stored_path=root / "input.pdf", total_pages=1)
    endpoint = "/api/pdfs/example/regions/"
    headers = {"X-Task-Session": "workbench"}
    with patch.object(main, "_ensure_pdf_or_404", return_value=pdf):
        assert client.post(endpoint + "text", json=region, headers=headers).status_code == 401
        assert client.post("/api/task-sessions").status_code == 204
        for operation in main.REGION_OPERATIONS:
            reader = Mock(return_value={"result": operation})
            with patch.dict(main.REGION_OPERATIONS, {operation: reader}):
                response = client.post(endpoint + operation, json=region, headers=headers)
                assert response.status_code == 200, response.text
                assert response.json() == reader.return_value
                assert client.post(endpoint + operation, json={**region, "x": 0.9}).status_code == 422
                reader.assert_called_once_with(pdf.stored_path, main.ManualRegionRequest(**region))
    from utils.api_harness import HarnessResultError

    with main.fitz.open() as document:
        document.new_page()
        document.save(pdf.stored_path)
    with patch.object(main, "_ensure_pdf_or_404", return_value=pdf):
        for code, status in (("recognition_failed", 422), ("recognition_unavailable", 503)):
            failure = HarnessResultError({"ok": False, "error": code})
            with patch("utils.api_harness.APIHarness.image", side_effect=failure):
                response = client.post(endpoint + "recognize", json=region, headers=headers)
                assert response.status_code == status, response.text

        from rdkit import Chem
        from rdkit.Chem import rdDepictor

        def draw(smiles):
            mol = Chem.MolFromSmiles(smiles, sanitize=False)
            rdDepictor.Compute2DCoords(mol)
            return Chem.MolToMolBlock(mol, kekulize=False)

        draft = draw("C(C)(C)(C)(C)C")
        failure = HarnessResultError({"ok": False, "error": "recognition_failed", "draft_molblock": draft})
        with patch("utils.api_harness.APIHarness.image", side_effect=failure):
            response = client.post(endpoint + "recognize", json=region, headers=headers)
            assert response.status_code == 200, response.text
            row = response.json()
            assert row["DRAFT_MOLBLOCK"] == draft
            assert row["SMILES"] == row["MOLBLOCK"] == ""
            assert row["STRUCTURE_TYPE"] == "source_only"
            assert Path(row["SEGMENT_FILE"]).is_file() and Path(row["BOX_COORDS_FILE"]).is_file()
        render = dict(smiles="", width=280, height=220, molblock=draft, structure_type="draft")
        preview = client.post("/api/chem/render", json=render)
        assert preview.status_code == 200, preview.text
        assert preview.json()["image"].startswith("data:image/png")
        assert client.post("/api/chem/render", json=dict(render, smiles="CC")).status_code == 422
        batch = client.post("/api/chem/render-batch", json={"items": [dict(render, key="draft")]})
        assert batch.json()["results"][0]["image"] == preview.json()["image"]
        correction = "/api/chem/validate-correction"
        for smiles, block in [("CC", draft), ("CC", draw("CO")), ("C.C", draw("C.C")), ("CC", "broken")]:
            assert client.post(correction, json=dict(smiles=smiles, molblock=block)).status_code == 422
        assert client.post(correction, json=dict(smiles="OCC", molblock=draw("CCO"))).status_code == 204
        assert main._normalize_records([row], root)[0]["DRAFT_MOLBLOCK"] == draft
        corrected = dict(row, SMILES="CCO", MOLBLOCK=draw("CCO"))
        assert "DRAFT_MOLBLOCK" not in main._normalize_records([corrected], root)[0]
        csv = root / "structures.csv"
        main._write_workspace_records(csv, [row, corrected], [])
        exported = main._export_result_table(csv).decode("utf-8-sig")
        assert "DRAFT_MOLBLOCK" not in exported and "CCO" in exported
        from zipfile import ZipFile

        task = SimpleNamespace(id="result", result_path=str(csv), data=[row, corrected], type="full_pipeline")
        with ZipFile(main._build_results_zip(task, root)) as archive:
            for name in ("structures.csv", "raw_task_records.json"):
                assert b"DRAFT_MOLBLOCK" not in archive.read(name)

    with database.connect() as db:
        for table in ("tasks", "queue_jobs"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0

    owner = credential_digest(client.cookies[main.WORKBENCH_COOKIE])
    manager = main.task_manager
    with database.transaction() as db:
        for kind in ("full_pipeline", "region_extraction", "region_extraction"):
            task = manager.create(kind, metadata={"browser_owner": owner})
            manager.save(task, db, create=True)
    jobs = client.get("/api/tasks?limit=1").json()
    assert jobs["total_count"] == jobs["pending_count"] == jobs["total_pages"] == 1
    assert jobs["tasks"][0]["type"] == "full_pipeline"
    assert client.get("/api/tasks?task_type=region_extraction").json()["tasks"] == []


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check_regions(Path(directory))
        check_coordinates(Path(directory))
