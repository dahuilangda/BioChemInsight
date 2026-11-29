"""BioChemInsight document, structure and chemistry API."""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, asynccontextmanager
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import requests
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.document_ledger import (Contradiction, DocumentLedger,
                                      EvidenceRecord, FigureEntity, Gap,
                                      GapReason, Resolution, SequenceEntity)
from services.figure_fsm import FigureFSM, ReasonCode, TerminalState
from fastapi.responses import JSONResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

@asynccontextmanager
async def _lifespan(app: FastAPI):
    try:
        yield
    finally:
        from utils.markushglyph_service import shutdown_markushglyph_service

        await asyncio.to_thread(shutdown_markushglyph_service)


app = FastAPI(
    title="BioChemInsight Structure API",
    description="Structure detection, recognition and verification, compound identity, "
                "document text extraction and sequence interpretation.",
    version="1.1",
    lifespan=_lifespan,
)

STRUCTURE_RECOGNITION_URL = os.environ.get("STRUCTURE_RECOGNITION_URL", "")
OCR_SERVICE_URL = os.environ.get("OCR_SERVICE_URL", "http://localhost:8010")
PEPTIDE_LAYOUT_DEVICE = os.environ.get("PEPTIDE_LAYOUT_DEVICE", "cpu")
_OCR_TIMEOUT_SECONDS = 180.0

os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("MOLSIGHT_GPU", "0"))

_DETECT_LOCK = threading.Lock()
_DETECTOR_READY = False


def _detect_boxes(page_bgr: np.ndarray, conf: float) -> list:
    from utils.page_detector import detect_structures_on_page

    global _DETECTOR_READY
    with _DETECT_LOCK:
        boxes = detect_structures_on_page(page_bgr, conf=conf)
        _DETECTOR_READY = True
    boxes.sort(key=lambda b: b[4], reverse=True)
    kept: list[list[float]] = []
    for box in boxes:
        x0, y0, x1, y1, score = box
        duplicate = False
        for k in kept:
            ix0, iy0 = max(x0, k[0]), max(y0, k[1])
            ix1, iy1 = min(x1, k[2]), min(y1, k[3])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            inter = (ix1 - ix0) * (iy1 - iy0)
            smaller = min((x1 - x0) * (y1 - y0), (k[2] - k[0]) * (k[3] - k[1]))
            if inter / smaller > 0.7:
                duplicate = True
                break
        if not duplicate:
            kept.append([x0, y0, x1, y1, score])
    return kept


def _decode_upload(contents: bytes) -> np.ndarray:
    arr = np.frombuffer(contents, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("request body is not a decodable image")
    return image


def _crop_payload(page_bgr: np.ndarray, bbox: list[int], include: bool) -> dict:
    x0, y0, x1, y1 = bbox
    crop = page_bgr[y0:y1, x0:x1]
    item = {"bbox": [int(v) for v in bbox]}
    if include and crop.size:
        ok, buf = cv2.imencode(".png", crop)
        if ok:
            item["crop_png_base64"] = base64.b64encode(buf.tobytes()).decode()
    return item


def _recognize_file(
    image_path: str, *, include_image_pose: bool = False, unique_pose_cells: bool = False,
) -> dict:
    if STRUCTURE_RECOGNITION_URL:
        params = {}
        if include_image_pose:
            params["include_image_pose"] = "true"
            if unique_pose_cells:
                params["unique_pose_cells"] = "true"
        try:
            with open(image_path, "rb") as crop:
                response = requests.post(
                    STRUCTURE_RECOGNITION_URL,
                    files={"file": ("structure.png", crop, "image/png")},
                    timeout=(5, 160),
                    **({"params": params} if params else {}),
                )
            response.raise_for_status()
            primary = response.json()
        except requests.RequestException:
            return {"smiles": "", "ok": False, "error": "recognition_unavailable"}
        if primary["ok"] and _valid_smiles(primary["smiles"]):
            return primary

    from utils.molsight_service import molsight_service

    result = molsight_service().predict(image_path)
    smiles = (result.get("smiles") or "") if result.get("ok") else ""
    if not _valid_smiles(smiles):
        smiles = ""
    return {"smiles": smiles, "ok": bool(smiles),
            "error": None if smiles else "recognition_failed"}


@app.get("/healthz")
def healthz() -> dict:
    return {
        "status": "ok",
        "capabilities": ["structure_detection", "structure_recognition"],
    }


@app.post("/v1/structures/detect")
def detect_structures(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    include_crops: bool = Query(False, alias="include_crops"),
):
    """Detect structure bounding boxes on a page image."""
    contents = file.file.read()
    try:
        page = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    boxes = _detect_boxes(page, conf)
    return {
        "count": len(boxes),
        "structures": [_crop_payload(page, b[:4], include_crops) | {"score": round(b[4], 4)}
                       for b in boxes],
    }


@app.post("/v1/structures/recognize")
def recognize_structure(
    file: UploadFile = File(...), include_image_pose: bool = False, unique_pose_cells: bool = False,
):
    """Recognize a structure in a cropped image."""
    contents = file.file.read()
    try:
        image = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        cv2.imwrite(tmp.name, image)
        try:
            pose_options = {"include_image_pose": True} if include_image_pose else {}
            if include_image_pose and unique_pose_cells:
                pose_options["unique_pose_cells"] = True
            result = _recognize_file(tmp.name, **pose_options)
        finally:
            os.unlink(tmp.name)
    return result


@app.post("/v1/structures/recognize-markush")
def recognize_markush(file: UploadFile = File(...)):
    from utils.markushglyph_service import markushglyph_service

    service = markushglyph_service()
    if not service.enabled:
        raise HTTPException(status_code=503, detail="markush_recognition_unavailable")
    contents = file.file.read()
    try:
        _decode_upload(contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with tempfile.NamedTemporaryFile(suffix=".png") as image:
        image.write(contents)
        image.flush()
        return service.predict(image.name)


@app.post("/v1/structures/recognize-markush-batch")
def recognize_markush_batch(files: list[UploadFile] = File(...)):
    from utils.markushglyph_service import markushglyph_service

    service = markushglyph_service()
    if not service.enabled:
        raise HTTPException(status_code=503, detail="markush_recognition_unavailable")
    with ExitStack() as stack:
        paths = []
        for index, file in enumerate(files):
            contents = file.file.read()
            try:
                _decode_upload(contents)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail={"index": index, "error": str(exc)}) from exc
            image = stack.enter_context(tempfile.NamedTemporaryFile(suffix=".png"))
            image.write(contents)
            image.flush()
            paths.append(image.name)
        return {"results": service.predict_many(paths)}


@app.post("/v1/structures/parse")
def parse_page(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    include_crops: bool = Query(False, alias="include_crops"),
):
    """Detect and recognize structures on a page."""
    contents = file.file.read()
    try:
        page = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    boxes = _detect_boxes(page, conf)
    structures = []
    tmp_paths = []
    try:
        for b in boxes:
            x0, y0, x1, y1 = [int(v) for v in b[:4]]
            crop = page[y0:y1, x0:x1]
            item = {"bbox": [x0, y0, x1, y1], "score": round(float(b[4]), 4)}
            if include_crops and crop.size:
                ok, buf = cv2.imencode(".png", crop)
                if ok:
                    item["crop_png_base64"] = base64.b64encode(buf.tobytes()).decode()
            if crop.size:
                tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                cv2.imwrite(tmp.name, crop)
                tmp_paths.append(tmp.name)
                item["recognition"] = _recognize_file(tmp.name)
            else:
                item["recognition"] = {"ok": False, "error": "empty crop"}
            structures.append(item)
    finally:
        for path in tmp_paths:
            os.unlink(path)
    return {"count": len(structures), "structures": structures}



_ID_PATTERNS = [
    (re.compile(r"SEQ\s*ID(?:\s*NO)?\.?\s*[:.]?\s*(\d{1,5})", re.IGNORECASE), "seq_id"),
    (re.compile(r"COMPOUND(?:\s*(?:NO|NUMBER))?\.?\s*[:.]?\s*"
                r"([0-9]{1,4}[A-Za-z]?|[IVXLCDM]+(?:-[0-9]{1,3})?)",
                re.IGNORECASE), "compound_id"),
    (re.compile(r"EXAMPLE(?:\s*(?:NO|NUMBER))?\.?\s*[:.]?\s*(\d{1,4}[A-Za-z]?)",
                re.IGNORECASE), "example_id"),
    (re.compile(r"FORMULA\s*\(?\s*([IVXLCDM]{1,4})\s*\)?", re.IGNORECASE), "formula_id"),
]


def _extract_id_candidates(text: str) -> list[dict]:
    found = []
    seen = set()
    for pattern, kind in _ID_PATTERNS:
        for match in pattern.finditer(text or ""):
            key = (kind, match.group(1).lower())
            if key in seen:
                continue
            seen.add(key)
            found.append({"kind": kind, "id": match.group(1),
                          "span": match.group(0).strip()})
    return found


def _label_bands(page: np.ndarray, bbox: list[int]) -> list[dict]:
    """Figure-label regions: the band under the box (patent convention) and
    a slim band above, both padded to give the OCR engine some margin."""
    h, w = page.shape[:2]
    x0, y0, x1, y1 = bbox
    box_h = max(1, y1 - y0)
    under_px = int(min(max(0.22 * box_h, 50), 300))
    above_px = int(min(max(0.08 * box_h, 24), 120))
    pad_x = int(0.05 * max(1, x1 - x0))
    bands = [
        {"position": "below", "bbox": [max(0, x0 - pad_x), y1,
                                       min(w, x1 + pad_x), min(h, y1 + under_px)]},
        {"position": "above", "bbox": [max(0, x0 - pad_x), max(0, y0 - above_px),
                                       min(w, x1 + pad_x), y0]},
    ]
    for band in bands:
        bx0, by0, bx1, by1 = band["bbox"]
        if bx1 <= bx0 or by1 <= by0:
            band["image"] = None
            continue
        crop = page[by0:by1, bx0:bx1]
        framed = cv2.copyMakeBorder(crop, 16, 16, 16, 16,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255))
        band["image"] = framed
    return bands


def _ocr_image(image: np.ndarray, timeout: float = _OCR_TIMEOUT_SECONDS) -> str:
    """Read document text from one image."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("band encode failed")
    resp = requests.post(f"{OCR_SERVICE_URL}/v1/image-to-markdown",
                         files={"file": ("band.png", buf.tobytes(), "image/png")},
                         timeout=30)
    resp.raise_for_status()
    job_id = resp.json()["job_id"]
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = requests.get(f"{OCR_SERVICE_URL}/v1/jobs/{job_id}", timeout=15).json()
        state = status.get("status")
        if state == "completed":
            result = requests.get(
                f"{OCR_SERVICE_URL}/v1/jobs/{job_id}/result", timeout=15).json()
            return "\n".join(result.get("page_markdowns") or [])
        if state == "failed":
            raise RuntimeError(f"OCR job failed: {status.get('error')}")
        time.sleep(1.5)
    raise TimeoutError(f"OCR job {job_id} did not finish in {timeout:.0f}s")


@app.post("/v1/documents/compound-labels", summary="Read printed compound labels")
def read_compound_labels(
    file: UploadFile = File(...),
    page: int = Form(..., ge=1),
    boxes: str = Form(...),
):
    """Read numbered labels adjacent to structure boxes from the PDF text layer.

    Boxes use normalized page coordinates in left, top, right, bottom order.
    The response follows the submitted box order. Unresolved labels are null.
    """
    import fitz
    from utils.compound_labels import resolve_compound_labels

    try:
        regions = json.loads(boxes)
        if not isinstance(regions, list) or not regions or len(regions) > 512:
            raise ValueError
        for region in regions:
            if not isinstance(region, list) or any(type(value) not in (int, float) for value in region):
                raise ValueError
            x0, y0, x1, y1 = region
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError
    except (ValueError, TypeError):
        return JSONResponse(status_code=400, content={"error": "Invalid normalized page boxes"})
    try:
        with fitz.open(stream=file.file.read(), filetype="pdf") as document:
            if page > len(document):
                return JSONResponse(status_code=400, content={"error": "Page outside document"})
            source = document[page - 1]
            width, height = source.rect.width, source.rect.height
            matches = resolve_compound_labels(source, [
                (x0 * width, y0 * height, x1 * width, y1 * height)
                for x0, y0, x1, y1 in regions
            ])
    except (ValueError, RuntimeError):
        return JSONResponse(status_code=400, content={"error": "Unable to read PDF page"})
    labels = []
    for index in range(len(regions)):
        match = matches.get(index)
        if match:
            x0, y0, x1, y1 = match["bbox"]
            match["bbox"] = [x0 / width, y0 / height, x1 / width, y1 / height]
        labels.append(match)
    return {"page": page, "labels": labels}


@app.post("/v1/structures/identify-id")
def identify_compound_id(
    file: UploadFile = File(...),
    bbox: str | None = Form(default=None),
    conf: float = Query(0.25, ge=0.05, le=0.95),
):
    """Compound/sequence ID printed near a structure figure.

    Give the page plus one bbox (JSON list [x0,y0,x1,y1]); without bbox the
    page is auto-detected and every box is labelled. Returns the OCR text of
    the label bands and structured ID candidates.

    sync endpoint: FastAPI runs it in a worker thread, so the serial OCR
    calls cannot stall the event loop."""
    contents = file.file.read()
    try:
        page = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    if bbox:
        try:
            boxes = [[float(v) for v in json.loads(bbox)]]
            if len(boxes[0]) != 4:
                raise ValueError
        except (ValueError, json.JSONDecodeError):
            return JSONResponse(status_code=400,
                                content={"error": "bbox must be a JSON [x0,y0,x1,y1]"})
    else:
        boxes = [b[:4] for b in _detect_boxes(page, conf)]
    results = []
    for box in boxes:
        bbox_int = [int(v) for v in box]
        entry: dict = {"bbox": bbox_int, "ids": [], "bands": []}
        for band in _label_bands(page, bbox_int):
            if band["image"] is None:
                continue
            try:
                text = _ocr_image(band["image"])
            except Exception as exc:
                entry["bands"].append({"position": band["position"],
                                       "error": str(exc)[:200]})
                continue
            entry["bands"].append({"position": band["position"], "text": text.strip()})
            entry["ids"].extend(_extract_id_candidates(text))
        results.append(entry)
    return {"count": len(results), "structures": results}



@app.post("/v1/structures/route")
async def route_structure(
    file: UploadFile = File(...),
    smiles: str = Form(...),
    structure_type: str = Form(default=""),
):
    """Markush-vs-complete routing decision for one structure.

    Combines the declared type, chemistry facts (dummy atoms on the decoded
    SMILES) and, when the image is readable, the VLM arbiter's judgment on
    whether the decode broke the macrocycle."""
    contents = await file.read()
    tmp_path = None
    try:
        image = _decode_upload(contents)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            cv2.imwrite(tmp.name, image)
            tmp_path = tmp.name
        from utils.structure_router import judge

        decision = judge(structure_type, smiles, tmp_path)
        return _route_decision(decision)
    except ImportError as exc:
        return JSONResponse(status_code=503,
                            content={"error": f"routing deps unavailable: {exc}"})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": str(exc)[:300]})
    finally:
        if tmp_path:
            os.unlink(tmp_path)




_harness_lock = threading.Lock()
_harness_sessions: dict[str, Any] = {}


def _peptide_harness(session_id: str = "__default__"):
    with _harness_lock:
        if session_id not in _harness_sessions:
            from utils.peptide_harness import PeptideResolutionHarness
            _harness_sessions[session_id] = PeptideResolutionHarness("HARNESS")
    return _harness_sessions[session_id]


def _drop_harness_session(session_id: str) -> None:
    _harness_sessions.pop(session_id, None)


_MEASUREMENT_SESSIONS: dict[str, Any] = {}
_MEASUREMENT_SESSION_TTL = 4 * 3600.0


def _measurement_session_store(session_id: str, session: Any) -> None:
    now = time.monotonic()
    stale = [k for k, (_, stamp) in _MEASUREMENT_SESSIONS.items()
             if now - stamp > _MEASUREMENT_SESSION_TTL]
    for key in stale:
        _MEASUREMENT_SESSIONS.pop(key, None)
    _MEASUREMENT_SESSIONS[session_id] = (session, now)


def _measurement_review_response(session_id: str, session, prompt: dict | None) -> dict:
    return {
        "session_id": session_id,
        "done": prompt is None,
        "result": session.result,
        "prompt": {key: prompt[key] for key in ("task_name", "prompt", "response_schema")} if prompt else None,
    }


@app.post("/v1/harness/measurement-review/start")
def harness_measurement_review_start(payload: dict = Body(...)):
    import uuid

    from utils.measurement_review import MeasurementReviewSession

    source = str(payload.get("source") or "")
    if not source.strip():
        return JSONResponse(status_code=400, content={"error": "source is empty"})
    session_id = uuid.uuid4().hex
    session = MeasurementReviewSession(
        source, max_revisions=payload.get("max_revisions", 1))
    try:
        prompt = session.next_prompt()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _measurement_session_store(session_id, session)
    return _measurement_review_response(session_id, session, prompt)


@app.post("/v1/harness/measurement-review/{session_id}/submit")
def harness_measurement_review_submit(session_id: str, payload: dict = Body(...)):
    entry = _MEASUREMENT_SESSIONS.get(session_id)
    if entry is None:
        return JSONResponse(status_code=404, content={"error": "unknown session"})
    session, _ = entry
    answer = payload.get("answer")
    if answer is None:
        return JSONResponse(status_code=400, content={"error": "answer is empty"})
    from utils.model_harness import ModelContractError

    try:
        prompt = session.submit(str(answer))
    except ModelContractError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _measurement_session_store(session_id, session)
    return _measurement_review_response(session_id, session, prompt)


_HARNESS_ROWS: dict[str, list] = {}


@app.post("/v1/harness/rows")
def harness_store_rows(payload: dict = Body(...)):
    import uuid

    session_id = uuid.uuid4().hex
    rows = payload.get("rows") or []
    if not isinstance(rows, list):
        return JSONResponse(status_code=422, content={"error": "rows must be a list"})
    _HARNESS_ROWS[session_id] = rows
    return {"session_id": session_id, "rows": len(rows)}


@app.post("/v1/harness/evidence-ladder")
def harness_evidence_ladder(payload: dict = Body(...)):
    session_id = str(payload.get("session_id") or "")
    rows = _HARNESS_ROWS.get(session_id)
    if rows is None:
        return JSONResponse(status_code=404,
                            content={"error": f"unknown session: {session_id}"})
    from utils.peptide_harness import rows_from_json, write_results_csv

    path = os.path.join("/tmp", f"harness_rows_{session_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)
    row_objs = rows_from_json(path)
    harness = _peptide_harness(session_id)
    harness.bootstrap(row_objs)
    out_dir = os.path.join("/tmp", "harness-results")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{session_id}.csv")
    write_results_csv(harness, csv_path, row_objs)
    os.unlink(path)
    _HARNESS_ROWS.pop(session_id, None)
    _drop_harness_session(session_id)
    import csv as _csv
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        results = list(_csv.DictReader(fh))
    return {"session_id": session_id, "rows": len(results),
            "results": results}


@app.get("/v1/harness/sar")
def harness_sar(session_id: str):
    import csv as _csv

    csv_path = os.path.join("/tmp/harness-results", f"{session_id}.csv")
    if not os.path.isfile(csv_path):
        return JSONResponse(status_code=404,
                            content={"error": f"no results for session: {session_id}"})
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        rows = list(_csv.DictReader(fh))
    verified = [r for r in rows if r.get("status") == "verified"]
    deferred = [r for r in rows if r.get("status") == "deferred"]
    failed = [r for r in rows if r.get("status") == "failed"]
    return {"session_id": session_id, "verified": verified,
            "deferred": deferred, "failed": failed,
            "counts": {"verified": len(verified), "deferred": len(deferred),
                       "failed": len(failed), "total": len(rows)}}


@app.get("/v1/harness/review-url")
def harness_review_url(task_id: str):
    from utils.frontend import review_workspace_url
    return {"task_id": task_id, "url": review_workspace_url(task_id)}


@app.get("/v1/harness/perception/requests")
def perception_requests():
    """Vision calls the pipeline awaits when PERCEPTION_PROVIDER=agent:
    each carries a rendered sheet, the prompt and its request_id."""
    from utils.perception_provider import pending_requests
    return {"requests": pending_requests()}


@app.post("/v1/harness/perception/{request_id}/answer")
def perception_answer(request_id: str, payload: dict = Body(...)):
    """Submit the answer text for one pending perception request (the
    pipeline's own parser consumes it verbatim)."""
    import os as _os
    from utils.perception_provider import answer_request
    result = answer_request(request_id, str(payload.get("answer") or ""))
    if "error" in result:
        code = 404 if result["error"] == "unknown request" else 422
        return JSONResponse(status_code=code, content=result)
    return result


@app.post("/v1/agent-mode/start")
def agent_mode_start(payload: dict = Body(...)):
    from services.agent_mode import create_session
    pdf_path = str(payload.get("pdf_path") or "")
    output_dir = str(payload.get("output_dir") or "/tmp/agent-mode-output")
    if not pdf_path:
        return JSONResponse(status_code=400, content={"error": "pdf_path is required"})
    return create_session(pdf_path, output_dir,
                          overwrite=bool(payload.get("overwrite")),
                          style=payload.get("style"))


@app.post("/v1/agent-mode/{session_id}/structure-decisions")
def agent_mode_structure_decisions(session_id: str, payload: dict = Body(...)):
    from services.agent_mode import record_structure_decisions
    decisions = payload.get("decisions") or []
    try:
        result = record_structure_decisions(
            session_id, decisions, output_dir_hint=payload.get("output_dir"))
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    if result.get("error") == "unknown session":
        return JSONResponse(status_code=404, content=result)
    return result


@app.post("/v1/agent-mode/{session_id}/measurements")
def agent_mode_measurements(session_id: str, payload: dict = Body(...)):
    from services.agent_mode import record_measurements
    observations = payload.get("observations") or []
    try:
        result = record_measurements(
            session_id, observations, output_dir_hint=payload.get("output_dir"))
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    if result.get("error") == "unknown session":
        return JSONResponse(status_code=404, content=result)
    return result


@app.post("/v1/agent-mode/{session_id}/notation-rows")
def agent_mode_notation_rows(session_id: str, payload: dict = Body(...)):
    from services.agent_mode import record_notation_rows
    rows = payload.get("rows") or []
    try:
        result = record_notation_rows(
            session_id, rows, output_dir_hint=payload.get("output_dir"))
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    if result.get("error") == "unknown session":
        return JSONResponse(status_code=404, content=result)
    return result


@app.post("/v1/agent-mode/{session_id}/monomer-dictionary")
def agent_mode_monomer_dictionary(session_id: str, payload: dict = Body(...)):
    from services.agent_mode import (get_session,
                                     record_monomer_dictionary)
    entries = payload.get("entries") or []
    try:
        result = record_monomer_dictionary(
            session_id, entries, output_dir_hint=payload.get("output_dir"))
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    if result.get("error") == "unknown session":
        return JSONResponse(status_code=404, content=result)
    return result


@app.post("/v1/agent-mode/{session_id}/run-chemistry")
def agent_mode_run_chemistry(session_id: str, payload: dict = Body(default={})):
    from services.agent_mode import run_chemistry
    output_dir = str(payload.get("output_dir") or "") if hasattr(payload, "get") else ""
    result = run_chemistry(session_id, output_dir or None)
    if result.get("error") == "unknown session":
        return JSONResponse(status_code=404, content=result)
    return result


@app.get("/v1/agent-mode/{session_id}/result")
def agent_mode_result(session_id: str, output_dir: str = ""):
    from services.agent_mode import get_result
    result = get_result(session_id, output_dir or None)
    if "error" in result:
        return JSONResponse(status_code=404, content=result)
    return result


@app.post("/v1/harness/similarity")
def harness_similarity(payload: dict = Body(...)):
    from rdkit import Chem
    from rdkit import DataStructs
    from rdkit.Chem import AllChem

    a = Chem.MolFromSmiles(str(payload.get("smiles_a") or ""))
    b = Chem.MolFromSmiles(str(payload.get("smiles_b") or ""))
    if a is None or b is None:
        return JSONResponse(status_code=422, content={"error": "invalid smiles"})
    fp_a = AllChem.GetMorganFingerprintAsBitVect(a, 2)
    fp_b = AllChem.GetMorganFingerprintAsBitVect(b, 2)
    tanimoto = DataStructs.TanimotoSimilarity(fp_a, fp_b)
    return {"tanimoto": round(tanimoto, 4)}


@app.post("/v1/harness/inchikey")
def harness_inchikey(payload: dict = Body(...)):
    from rdkit import Chem
    from rdkit.Chem import inchi

    mol = Chem.MolFromSmiles(str(payload.get("smiles") or ""))
    if mol is None:
        return JSONResponse(status_code=422, content={"error": "invalid smiles"})
    return {"inchikey": inchi.MolToInchiKey(mol)}


@app.post("/v1/harness/props")
def harness_props(payload: dict = Body(...)):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(str(payload.get("smiles") or ""))
    if mol is None:
        return JSONResponse(status_code=422, content={"error": "invalid smiles"})
    return {"exact_mass": round(Descriptors.ExactMolWt(mol), 4),
            "average_mass": round(Descriptors.MolWt(mol), 4),
            "formula": Descriptors.rdMolDescriptors.CalcMolFormula(mol)}


@app.post("/v1/harness/parse-notation")
def harness_parse_notation(payload: dict = Body(...)):
    from utils.peptide_harness import parse_notation
    notation = str(payload.get("notation") or "")
    if not notation.strip():
        return JSONResponse(status_code=422, content={"error": "notation is empty"})
    return parse_notation(notation)


@app.post("/v1/harness/resolve-row")
def harness_resolve_row(payload: dict = Body(...)):
    from utils.peptide_harness import NotationRow
    ion_mz, ion_charge = _ion_measurement(payload)
    row = NotationRow(
        notation=str(payload.get("notation") or ""),
        seq_id=str(payload.get("seq_id") or ""),
        form=str(payload.get("form") or ""),
        declared_mass=payload.get("declared_mass"),
        ion_mz=ion_mz,
        ion_charge=ion_charge,
        cyclization={},
        smiles_reading=str(payload.get("smiles_reading") or ""),
        source="harness",
    )
    session_id = str(payload.get("session_id") or "__default__")
    return _peptide_harness(session_id).resolve_row(row)


@app.post("/v1/harness/fragment-forms")
def harness_fragment_forms(payload: dict = Body(...)):
    from utils.peptide_fragment_contract import backbone_fragment, cap_fragment
    smiles = str(payload.get("smiles") or "")
    return {"backbone": backbone_fragment(smiles), "cap": cap_fragment(smiles)}


@app.post("/v1/harness/mass-arbitration")
def harness_mass_arbitration(payload: dict = Body(...)):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from utils.peptide_harness import neutral_mass_from_mz

    smiles = str(payload.get("smiles") or "")
    declared = payload.get("declared_mass")
    tolerance = float(payload["tolerance"]) if payload.get("tolerance") is not None else 0.8
    ion_mz, ion_charge = _ion_measurement(payload)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"accepted": False, "reason": "smiles does not parse"}
    exact = Descriptors.ExactMolWt(mol)
    average = Descriptors.MolWt(mol)
    differences = []
    if declared is not None:
        neutral = float(declared)
        differences.extend([(abs(exact - neutral), "exact"), (abs(average - neutral), "average")])
    if ion_mz is not None and ion_charge is not None:
        neutral = neutral_mass_from_mz(ion_mz, ion_charge)
        differences.extend([(abs(exact - neutral), "ion-mono"), (abs(average - neutral), "ion-avg")])
    delta, convention = min(differences, key=lambda pair: pair[0], default=(exact, ""))
    if convention and delta <= tolerance:
        return {"accepted": True,
                "convention": convention,
                "delta": round(delta, 4),
                "exact_mass": round(exact, 4), "average_mass": round(average, 4)}
    return {"accepted": False, "delta": round(delta, 4),
            "exact_mass": round(exact, 4), "average_mass": round(average, 4)}


def _ion_measurement(payload: dict) -> tuple[float | None, int | None]:
    mz, charge = payload.get("ion_mz"), payload.get("ion_charge")
    if mz is None and charge is None:
        return None, None
    if type(mz) not in {int, float} or not math.isfinite(mz) or mz <= 0 or type(charge) is not int or not charge:
        raise HTTPException(422, "Provide a positive ion_mz and a nonzero integer ion_charge together.")
    return float(mz), charge


@app.post("/v1/ocr")
def ocr_page(file: UploadFile = File(...)):
    """Extract Markdown text from a page image.

    sync endpoint: the OCR call can take minutes; FastAPI's worker thread
    pool keeps the event loop (including /healthz) responsive."""
    contents = file.file.read()
    try:
        page = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    try:
        text = _ocr_image(page)
    except Exception as exc:
        return JSONResponse(status_code=502, content={"error": str(exc)[:300]})
    return {"text": text}



@app.post("/v1/sequences/extract")
async def extract_sequences(
    text: str = Form(...),
    page_num: int = Form(default=0),
    to_smiles: bool = Query(True, alias="to_smiles"),
):
    """OCR text -> sequence records (one-/three-letter residues), optionally
    with head-to-tail cyclic SMILES for each record."""
    from utils.sequence_parser import extract_sequences_from_text, sequence_to_smiles

    records = extract_sequences_from_text(text, page_num=page_num)
    out = []
    for record in records:
        item = record.asdict()
        if to_smiles:
            item["smiles"] = sequence_to_smiles(record.sequence, cyclic=record.cyclic)
        out.append(item)
    return {"count": len(out), "sequences": out}


@app.post("/v1/sequences/to-smiles")
async def sequence_smiles(
    sequence: str = Form(...),
    cyclic: bool = Form(default=True),
):
    """One-letter peptide sequence -> canonical SMILES."""
    from utils.sequence_parser import sequence_to_smiles

    smiles = sequence_to_smiles(sequence, cyclic=cyclic)
    return {"sequence": sequence, "cyclic": cyclic, "smiles": smiles}


@app.post("/v1/sequences/build-cyclopeptide")
async def build_cyclopeptide(
    residues: str = Form(..., description="JSON list of residue codes, e.g. "
                                         '["Nle","4Pal","PipOH","W","NMeG"]'),
    n_methyl_positions: str = Form(default="[]",
                                   description="JSON list of 0-based backbone positions"),
):
    """Modified-residue cyclopeptide -> canonical SMILES.

    Deterministic assembly from the patent cyclopeptide vocabulary (Nle,
    4Pal, Trp7Cl/OMe, bMeTrp, aMeS, Hyp, PipOH, ACPC, NMeG, Oxa, ...)."""
    from utils.sequence_parser import build_cyclopeptide_smiles

    try:
        codes = json.loads(residues)
        methyl = json.loads(n_methyl_positions)
        if not isinstance(codes, list) or not isinstance(methyl, list):
            raise ValueError
    except (ValueError, json.JSONDecodeError):
        return JSONResponse(status_code=400,
                            content={"error": "residues/n_methyl_positions must be JSON lists"})
    smiles = build_cyclopeptide_smiles(codes, n_methyl_positions=methyl)
    return {"residues": codes, "n_methyl_positions": methyl,
            "smiles": smiles, "ok": bool(smiles)}



@app.post("/v1/peptides/smiles-to-sequence")
async def smiles_to_sequence_endpoint(
    file: UploadFile = File(...),
):
    """Decode a cyclic-peptide SMILES into its ordered residue list.

    Uses amide-N segmentation + per-unit canonical substructure matching
    against the vocabulary (incl. non-standard: 4Pal, Trp7Cl, aMeS, ACPC,
    Nle, PipOH, Hyp, NMeG, 7azaTrp, Sbridge, Pseudoproline, ...)."""
    contents = await file.read()
    smi = contents.decode('utf-8').strip()
    from utils.residue_typer import smiles_to_sequence
    codes, ok, detail = smiles_to_sequence(smi)
    return {"residues": codes, "ok": ok, "detail": detail,
            "count": len(codes)}


class PeptideNotationRequest(BaseModel):
    notation: str
    format: Literal["sequence", "fasta", "helm", "biln"] = "helm"


class PeptideDecompositionRequest(BaseModel):
    smiles: str


class PeptideDepictionRequest(PeptideNotationRequest):
    width: int = Field(default=1000, gt=0)
    height: int = Field(default=1000, gt=0)


def _assemble_peptide_record(payload: PeptideNotationRequest):
    from peptidecore import PeptideError, from_biln, from_fasta, from_helm, from_sequence

    reader = {
        "sequence": from_sequence,
        "fasta": from_fasta,
        "helm": from_helm,
        "biln": from_biln,
    }[payload.format]
    try:
        return reader(payload.notation)
    except PeptideError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/peptides/assemble")
def assemble_peptide(payload: PeptideNotationRequest):
    from peptidecore import to_helm

    record = _assemble_peptide_record(payload)
    return record.as_dict() | {"helm": to_helm(record.graph)}


@app.post("/v1/peptides/depict")
def depict_peptide(payload: PeptideDepictionRequest):
    from cyclopeptide2d import depict_record, render_svg
    from peptidecore import to_helm

    record = _assemble_peptide_record(payload)
    layout = depict_record(record, time_budget=30, device=PEPTIDE_LAYOUT_DEVICE)
    if not layout.accepted:
        raise HTTPException(status_code=422, detail="layout_failed_geometry_qa")
    return {
        "smiles": record.smiles,
        "helm": to_helm(record.graph),
        "svg": render_svg(layout, width=payload.width, height=payload.height),
        "qa_pass": layout.accepted,
    }


@app.post("/v1/peptides/decompose")
def decompose_peptide(payload: PeptideDecompositionRequest):
    from peptidecore import PeptideError, decompose_smiles, to_helm

    try:
        result = decompose_smiles(payload.smiles)
    except PeptideError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    response = result.as_dict()
    for record, serialized in zip(result.records, response["records"], strict=True):
        serialized["helm"] = to_helm(record.graph)
    return response


@app.post("/v1/peptides/cross-validate")
async def cross_validate_bidirectional(
    file: UploadFile = File(...),
    sequence_text: str = Form(..., description="JSON list of anchor residue codes"),
):
    """Bidirectional validation: decoded SMILES vs sequence-anchor residues.

    Returns per-residue typed comparison after rotation alignment, naming
    which residues differ and whether the backbone atom count matches."""
    contents = await file.read()
    smi = contents.decode('utf-8').strip()
    try:
        anchor = json.loads(sequence_text)
        if not isinstance(anchor, list):
            raise ValueError
    except (ValueError, json.JSONDecodeError):
        return JSONResponse(status_code=400,
                            content={"error": "sequence_text must be a JSON array of residue codes"})
    from utils.residue_typer import compare_with_anchor
    result = compare_with_anchor(smi, anchor)
    result["anchor_count"] = len(anchor)
    return result





@app.get("/v1/skills")
async def skills_listing():
    from skills.registry import listing, load_skills
    load_skills()
    return {"skills": listing()}


@app.post("/v1/skills/{name}/invoke")
def skill_invoke(name: str, payload: dict = Body(default={})):
    """Invoke a registered skill in a worker thread."""
    from skills.registry import get, load_skills
    from utils.model_harness import ModelHarnessError
    load_skills()
    skill = get(name)
    if skill is None:
        return JSONResponse(status_code=404,
                            content={"error": f"unknown skill '{name}'"})
    try:
        return asyncio.run(skill.handler(payload))
    except ModelHarnessError as exc:
        status = {
            'evidence_error': 422,
            'source_ambiguity': 422,
            'timeout': 504,
            'circuit_open': 503,
            'capacity_error': 503,
        }.get(exc.error_type, 502)
        return JSONResponse(status_code=status, content={
            "ok": False, "error_type": exc.error_type,
            "error": str(exc)[:300],
            **({'details': exc.details} if exc.details is not None else {}),
        })
    except Exception as exc:
        return JSONResponse(status_code=500,
                            content={"error": f"{type(exc).__name__}: {exc}"[:300]})




_LEDGERS: dict = {}
_LEDGERS_MAX = 256


def _ledger_for_payload(payload: dict) -> DocumentLedger:
    """Per-document ledger keyed by the payload's document id.

    A missing document_id is a named rejection, never an 'adhoc' bucket
    that mixes unrelated documents into one ledger."""
    doc_id = str(payload.get("document_id") or "").strip()
    if not doc_id:
        raise ValueError("document_id is required")
    existing = _LEDGERS.get(doc_id)
    if existing is None:
        if len(_LEDGERS) >= _LEDGERS_MAX:
            _LEDGERS.pop(next(iter(_LEDGERS)))
        existing = DocumentLedger(doc_id)
        _LEDGERS[doc_id] = existing
    return existing



@app.post("/v1/harness/parse-sequence")
def parse_sequence(payload: dict = Body(default={})):
    """Sequence-aware document entry: routes antibody/enzyme chains to the
    numbering skill, HGVS strings to the variant-site skill, and files the
    results in the document ledger with provenance."""
    from skills.registry import get, load_skills
    load_skills()
    try:
        ledger = _ledger_for_payload(payload)
    except ValueError as exc:
        return JSONResponse(status_code=422, content={"error": str(exc)})
    results = {"chains": [], "variants": [], "gaps": []}

    sequences = payload.get("sequences") or []
    if payload.get("sequence"):
        sequences = [payload["sequence"]]
    if sequences:
        skill = get("antibody_numbering")
        try:
            numbering = asyncio.run(skill.handler({"sequences": sequences}))
            results["chains"] = numbering.get("chains", [])
        except Exception as exc:
            results["gaps"].append({"reason": f"numbering failed: {exc}"[:160]})
        for i, chain in enumerate(results["chains"]):
            ledger.add_sequence(SequenceEntity(
                entity_id=f"chain_{i}_{chain.get('chain_type') or '?'}",
                page=int(payload.get("page") or 0),
                codes=[chain["numbered_sequence"]],
                seq_id=payload.get("seq_id"),
                source="antibody_numbering"))

    activity_markdown = payload.get("activity_markdown")
    if activity_markdown:
        skill = get("activity_tables")
        try:
            parsed = asyncio.run(skill.handler({"markdown": activity_markdown}))
            results["activity_rows"] = parsed.get("rows", [])
        except Exception as exc:
            results["gaps"].append({"reason": f"activity parse failed: {exc}"[:160]})

    hgvs_texts = payload.get("hgvs") or []
    if hgvs_texts:
        skill = get("variant_sites")
        try:
            parsed = asyncio.run(skill.handler({"hgvs": hgvs_texts}))
            results["variants"] = parsed.get("sites", [])
            results["variant_failures"] = parsed.get("failures", [])
        except Exception as exc:
            results["gaps"].append({"reason": f"HGVS parse failed: {exc}"[:160]})

    results["ledger"] = ledger.report()["summary"]
    return results




_ACTIVITY_JOIN_PROMPT = """You are joining a patent bioactivity table to the \
compound structures found on the same patent page.

The table text below was OCR'd from the page. The candidate compound IDs \
were read from the structure-figure labels on that page.

TASK: for every table row, decide which compound ID it belongs to and emit \
that row's activity values. Copy identifiers EXACTLY as they appear in the \
table text. A row whose identifier is not among the candidate IDs must \
still be emitted, with "in_page_structures": false. Do not invent values; \
omit a field rather than guessing it. Columns may include IC50, EC50, Ki, \
percent inhibition, target/assay name, cell line.

Respond with ONLY this JSON object — the output must start with '{':
{"links": [{"compound_id": "<exact id from table>", "in_page_structures": \
true|false, "evidence": "<the table row text this came from>", "values": \
{"<column name>": "<value as written>"}}]}

CANDIDATE COMPOUND IDS (from structure labels on this page):
{ids_json}

TABLE TEXT (OCR):
{table_text}
"""


def _llm_json(prompt: str, timeout: float = 180.0) -> dict:
    """One structured-question call to the visual LLM; strict JSON out."""
    import constants
    from openai import OpenAI

    client = OpenAI(base_url=constants.LLM_OPENAI_COMPATIBLE_MODEL_URL,
                    api_key=constants.LLM_OPENAI_COMPATIBLE_MODEL_KEY)
    resp = client.chat.completions.create(
        model=constants.TEXT_MODEL_NAME if hasattr(constants, "TEXT_MODEL_NAME")
        else constants.VISUAL_MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=4000, timeout=timeout)
    text = resp.choices[0].message.content or ''
    start = text.find('{')
    depth = 0
    for i in range(start, len(text)) if start >= 0 else []:
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    break
    print(f"harness: unparseable LLM response: {text[:200]!r}")
    return {"links": [], "error": "unparseable LLM response", "raw": text[:300]}


@app.post("/v1/harness/link-activity")
def link_activity(
    file: UploadFile = File(...),
    table_bbox: str | None = Form(default=None),
    conf: float = Query(0.25, ge=0.05, le=0.95),
):
    """Compound-ID -> activity linkage for one patent page.

    The join runs where the evidence lives: the page's activity table text
    and the page's structure-label IDs enter one model call together, and
    the model emits the (compound -> values) mapping with evidence spans.
    No alias maps, no order assumptions.

    sync endpoint: page OCR + 2N band OCRs + one LLM call run in a worker
    thread, not on the event loop."""
    contents = file.file.read()
    try:
        page = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    region = page
    if table_bbox:
        try:
            x0, y0, x1, y1 = [int(v) for v in json.loads(table_bbox)]
            region = page[max(0, y0):y1, max(0, x0):x1]
        except (ValueError, json.JSONDecodeError):
            return JSONResponse(status_code=400,
                                content={"error": "table_bbox must be JSON [x0,y0,x1,y1]"})
    try:
        table_text = _ocr_image(region)
    except Exception as exc:
        return JSONResponse(status_code=502, content={"error": f"OCR failed: {exc}"[:300]})

    boxes = [b[:4] for b in _detect_boxes(page, conf)]
    structures = []
    for box in boxes:
        entry = {"bbox": [int(v) for v in box], "ids": []}
        for band in _label_bands(page, [int(v) for v in box]):
            if band["image"] is None:
                continue
            try:
                text = _ocr_image(band["image"])
            except Exception as exc:
                entry.setdefault("band_errors", []).append(
                    {"position": band["position"], "error": str(exc)[:200]})
                continue
            entry["ids"].extend(_extract_id_candidates(text))
        structures.append(entry)
    candidate_ids = sorted({found["span"] for s in structures for found in s["ids"]})

    payload = _llm_json(_ACTIVITY_JOIN_PROMPT
                        .replace("{ids_json}", json.dumps(candidate_ids, ensure_ascii=False))
                        .replace("{table_text}", table_text[:12000]))
    return {"links": payload.get("links", []),
            "linkage_error": payload.get("error"),
            "candidate_ids": candidate_ids,
            "structures": structures,
            "table_text": table_text}



_PAGE_LABELS_PROMPT = """IMAGE 1 is one page of a patent. It contains chemical \
structure figures, each with a printed label nearby (below or beside it): a \
compound number, a "SEQ ID NO: N" reference, and sometimes a compound name.

The structure figures were detected at these pixel bounding boxes \
[x0, y0, x1, y1] on this page:
{boxes_json}

The page's OCR text follows. It may contain the labels, compound names, \
sequence tables, or activity tables.

TASK: for EACH detected box, report the label information printed for that \
specific figure (match by spatial position on the page). Do not invent \
labels; use null for missing fields.

Respond with ONLY this JSON object — the output must start with '{':
{"figures": [{"bbox": [x0, y0, x1, y1], "compound_id": "<id or null>", \
"name": "<compound name or null>", "seq_id": "<SEQ number or null>", \
"label_text": "<the exact printed label>"}]}

BOXES:
{boxes_json}

PAGE OCR TEXT:
{page_text}
"""


@app.post("/v1/harness/parse-page")
def harness_parse_page(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.05, le=0.95),
    include_crops: bool = Query(False, alias="include_crops"),
    max_structures: int = Query(12, ge=1, le=60),
):
    """One patent page in -> the complete structured record out.

    Runs every harness capability in document context: box detection,
    Structure recognition per figure, spatial label assignment (IDs,
    names, SEQ references — one model call for the whole page, not one OCR
    per label band), routing with the arbiter, sequence extraction from the
    page text, and the activity join when the page carries a table.

    sync endpoint: page OCR + per-figure recognition + two LLM calls run
    in a worker thread, not on the event loop."""
    contents = file.file.read()
    try:
        page = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    boxes = [b[:4] for b in _detect_boxes(page, conf)][:max_structures]

    try:
        page_text = _ocr_image(page)
    except Exception as exc:
        page_text = ""
        ocr_error = str(exc)[:200]
    else:
        ocr_error = None

    figures = []
    tmp_paths = []
    try:
        for box in boxes:
            x0, y0, x1, y1 = [int(v) for v in box]
            crop = page[y0:y1, x0:x1]
            item: dict = {"bbox": [x0, y0, x1, y1]}
            if include_crops and crop.size:
                ok, buf = cv2.imencode(".png", crop)
                if ok:
                    item["crop_png_base64"] = base64.b64encode(buf.tobytes()).decode()
            if crop.size:
                tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
                cv2.imwrite(tmp.name, crop)
                tmp_paths.append(tmp.name)
                recognition = _recognize_file(tmp.name)
                item["smiles"] = recognition.get("smiles", "")
                item["recognize_ok"] = recognition.get("ok")
                item["smiles_valid"] = bool(
                    recognition.get("smiles") and _valid_smiles(recognition["smiles"]))
                item["route"] = _route_crop(tmp.name, recognition.get("smiles", ""))
            else:
                item["smiles"] = ""
                item["recognize_ok"] = False
            figures.append(item)
    finally:
        for path in tmp_paths:
            os.unlink(path)

    labels_payload = _llm_json(_PAGE_LABELS_PROMPT
                               .replace("{boxes_json}", json.dumps(boxes))
                               .replace("{page_text}", page_text[:14000]))
    labels_error = labels_payload.get("error")
    by_bbox = {}
    for fig in labels_payload.get("figures", []):
        key = json.dumps(fig.get("bbox"))
        by_bbox[key] = fig
    for item in figures:
        fig = by_bbox.get(json.dumps(item["bbox"]), {})
        item["compound_id"] = fig.get("compound_id")
        item["name"] = fig.get("name")
        item["seq_id"] = fig.get("seq_id")
        item["label_text"] = fig.get("label_text")

    sequences = []
    if page_text:
        from utils.sequence_parser import extract_sequences_from_text, sequence_to_smiles
        for record in extract_sequences_from_text(page_text):
            entry = record.asdict()
            entry["smiles"] = sequence_to_smiles(record.sequence, cyclic=record.cyclic)
            sequences.append(entry)

    activity_links = []
    activity_error = None
    if page_text and any(marker in page_text.lower() for marker in
                         ("ic50", "ec50", "ki ", "inhibition", "activity")):
        candidate_ids = sorted({str(f.get("compound_id")) for f in figures
                                if f.get("compound_id")})
        activity_payload = _llm_json(_ACTIVITY_JOIN_PROMPT
                                     .replace("{ids_json}", json.dumps(candidate_ids))
                                     .replace("{table_text}", page_text[:12000]))
        activity_links = activity_payload.get("links", [])
        activity_error = activity_payload.get("error")

    return {
        "figure_count": len(figures),
        "figures": figures,
        "sequences": sequences,
        "activity_links": activity_links,
        "page_text": page_text,
        "ocr_error": ocr_error,
        "labels_error": labels_error,
        "activity_error": activity_error,
    }


def _valid_smiles(smiles: str) -> bool:
    if not smiles or not smiles.strip():
        return False
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    return Chem.MolFromSmiles(smiles) is not None



def _ink_ring_signature(crop_path: str) -> dict:
    """Deterministic macrocycle indicator from the crop's ink geometry.

    A drawn giant ring has a large hollow interior inside a big convex
    outline — a feature no open-chain drawing imitates and no VLM needs to
    read. convex_deficit = 1 - (ink bbox fill of the convex hull); a ring
    with a hollow centre leaves a large deficit."""
    image = cv2.imread(crop_path)
    if image is None:
        return {"macrocycle_like": None}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = (gray < 200).astype(np.uint8)
    ys, xs = np.where(ink)
    if len(ys) < 50:
        return {"macrocycle_like": None}
    points = np.column_stack([xs, ys]).astype(np.int32)
    hull = cv2.convexHull(points)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return {"macrocycle_like": None}
    interior = cv2.pointPolygonTest(hull, (float(xs.mean()), float(ys.mean())), True)
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    hull_pixels = int(mask.sum())
    white_inside = int(((mask == 1) & (ink == 0)).sum())
    hollow_ratio = white_inside / max(1, hull_pixels)
    macrocycle_like = hollow_ratio >= 0.55 and hull_area > 40000
    return {"macrocycle_like": bool(macrocycle_like),
            "hollow_ratio": round(float(hollow_ratio), 3)}


def _verify_structure_impl(crop_path: str | None, smiles: str,
                           declared_formula: str | None,
                           declared_mw: float | None,
                           sequence_text: str | None,
                           visual_review: str | None = None) -> dict:
    """Independent-signal verification of a decoded structure.

    Every signal answers a different question and none trusts another:
      graph      — is the candidate chemically parseable
      formula    — does the atom inventory match the declared formula
      MW         — does the molecular weight match the declared value
      sequence   — does a deterministic rebuild from the sequence text
                   agree with the decode (Tanimoto)
      ink geometry — does the crop drawing show a hollow-centre giant ring
                     that the decode must preserve (deterministic CV)
      arbiter    — does the VLM see the same macrocycle in crop and render
    The verdict is verified only when every available signal agrees."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import DataStructs, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    signals: dict = {}
    contradictions: list[str] = []

    if not smiles or not smiles.strip():
        return {"verdict": "rejected", "signals": {"smiles_valid": False},
                "contradictions": ["empty SMILES"], "confidence": "high"}
    mol = Chem.MolFromSmiles(smiles)
    signals["smiles_valid"] = mol is not None
    if mol is None:
        return {"verdict": "rejected", "signals": signals,
                "contradictions": ["decode does not parse"],
                "confidence": "high"}

    computed_formula = rdMolDescriptors.CalcMolFormula(mol)
    computed_mw = rdMolDescriptors._CalcMolWt(mol)
    macro_rings = sorted({len(r) for r in mol.GetRingInfo().AtomRings()
                          if len(r) >= 12}, reverse=True)
    signals["rings"] = {"macro_ring_sizes": macro_rings}

    if crop_path and os.path.exists(crop_path):
        geom = _ink_ring_signature(crop_path)
        signals["ink_geometry"] = geom
        if geom.get("macrocycle_like") and not macro_rings:
            contradictions.append(
                "decode opened the macrocycle (crop ink shows a hollow-centre "
                "giant ring, decode has none)")

    if declared_formula:
        match = computed_formula == str(declared_formula).strip()
        signals["formula"] = {"computed": computed_formula,
                              "declared": declared_formula, "match": match}
        if not match:
            contradictions.append(
                f"formula mismatch: decode {computed_formula} vs declared {declared_formula}")
    if declared_mw:
        match = abs(computed_mw - float(declared_mw)) <= 1.0
        signals["mw"] = {"computed": round(computed_mw, 2),
                         "declared": float(declared_mw), "match": match}
        if not match:
            contradictions.append(
                f"MW mismatch: decode {computed_mw:.2f} vs declared {declared_mw}")

    if sequence_text:
        from utils.sequence_parser import rebuild_from_anchor
        built = rebuild_from_anchor(sequence_text)
        if built:
            bm = Chem.MolFromSmiles(built)
            fa = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2)
            fb = rdMolDescriptors.GetMorganFingerprintAsBitVect(bm, 2)
            sim = DataStructs.TanimotoSimilarity(fa, fb)
            agree = sim >= 0.85
            signals["sequence_agreement"] = {
                "tanimoto": round(sim, 3), "built_formula":
                    rdMolDescriptors.CalcMolFormula(bm), "agree": agree}
            if not agree:
                contradictions.append(
                    f"sequence rebuild disagrees with decode (Tanimoto {sim:.2f})")
        else:
            signals["sequence_agreement"] = {"built": None,
                                             "note": "grammar could not build"}

    if visual_review is not None:
        signals["visual_review"] = visual_review
        if visual_review == "differs":
            contradictions.append("source drawing and candidate graph differ")
    elif crop_path and os.path.exists(crop_path) and smiles:
        try:
            from utils.model_arbiter import model_arbiter

            verdict = model_arbiter().macrocycle_check(crop_path, smiles)
            broke = verdict.get("candidate_broke_ring")
            signals["arbiter"] = verdict
            if broke is True:
                contradictions.append("arbiter: decode broke the macrocycle")
        except Exception as exc:
            signals["arbiter"] = {"verdict": "unavailable", "error": str(exc)[:150]}

    answered = (
        (signals.get("formula", {}).get("match") is not None)
        + (signals.get("mw", {}).get("match") is not None)
        + (signals.get("sequence_agreement", {}).get("agree") is not None)
        + (signals.get("arbiter", {}).get("candidate_broke_ring") is not None)
        + (visual_review == "matches")
        + (visual_review is None and signals.get("ink_geometry", {}).get("macrocycle_like") is not None)
    )
    if contradictions:
        return {"verdict": "contradiction", "signals": signals,
                "contradictions": contradictions, "confidence": "high"}
    if not answered:
        return {"verdict": "unverified", "signals": signals,
                "contradictions": [], "confidence": "low"}
    return {"verdict": "verified", "signals": signals,
            "contradictions": [], "confidence": "high"}


@app.post("/v1/harness/verify-structure")
async def verify_structure(
    file: UploadFile = File(...),
    smiles: str = Form(...),
    formula: str | None = Form(default=None),
    mw: float | None = Form(default=None),
    sequence_text: str | None = Form(default=None),
    visual_review: Literal["matches", "differs", "uncertain"] | None = Form(default=None),
):
    """Multi-signal verification: does this decode deserve trust?

    SMILES validity, formula and mass agreement, sequence-text
    rebuild agreement, and visual review provide independent evidence.
    A supplied visual review is used directly."""
    contents = await file.read()
    crop_path = None
    try:
        image = _decode_upload(contents)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            cv2.imwrite(tmp.name, image)
            crop_path = tmp.name
        return _verify_structure_impl(crop_path, smiles, formula, mw, sequence_text, visual_review)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    finally:
        if crop_path:
            os.unlink(crop_path)



def _figure_fsm_goal(crop_path: str, sequence_text: str | None,
                     formula: str | None, mw: float | None):
    """Run the FSM for one figure crop. Synchronous on purpose — the
    endpoint calls it via asyncio.to_thread so the model calls inside
    cannot stall the event loop."""
    fsm = FigureFSM(page_num=0, bbox=[0, 0, 0, 0], crop_path=crop_path,
                    sequence_text=sequence_text, formula=formula, mw=mw)
    return fsm.run()


def _file_figure_in_ledger(ledger: DocumentLedger, goal, crop_path: str) -> FigureEntity:
    """File the resolved figure — its evidence, contradictions and gaps —
    in the per-document ledger. Nothing is silently dropped."""
    reason_code = goal.reason_code
    reason_code = reason_code.value if isinstance(reason_code, ReasonCode) \
        else reason_code
    entity = FigureEntity(
        entity_id=f"fig_p{goal.page}_{Path(crop_path).stem}",
        page=goal.page, bbox=goal.bbox,
        smiles=goal.smiles, smiles_valid=goal.smiles_valid,
        verification=goal.verification,
        resolution=Resolution(goal.state),
        reason_code=reason_code)
    for a in goal.attempts:
        entity.evidence.append(EvidenceRecord(
            skill=a.skill, input_ref=a.input_ref,
            output_digest=a.output_digest,
            confidence=0.9 if a.success else 0.2, detail=a.detail[:160]))
    contradictions = (goal.verification or {}).get("contradictions") or []
    if contradictions:
        ledger.add_contradiction(Contradiction(
            kind="verify-contradiction", entity_id=entity.entity_id,
            source_a=goal.source or "decode", source_b="verify",
            detail_a="; ".join(str(c) for c in contradictions)[:200],
            detail_b=(goal.smiles or "")[:120]))
    if goal.state != TerminalState.RESOLVED.value:
        ledger.add_gap(Gap(entity_id=entity.entity_id, field="smiles",
                           reason_code=reason_code
                           or GapReason.DECODE_FAILED.value,
                           attempted=[a.skill for a in goal.attempts]))
    ledger.add_figure(entity)
    return entity


@app.post("/v1/harness/resolve-figure")
async def resolve_figure(
    file: UploadFile = File(...),
    sequence_text: str | None = Form(default=None),
    formula: str | None = Form(default=None),
    mw: float | None = Form(default=None),
    document_id: str = Form(...),
):
    """Goal: the most trustworthy SMILES for this figure, with an evidence
    trail — or an explicit capability-boundary report.

    FigureFSM is the single orchestrator: ensemble decode -> shared
    multi-signal verification -> deterministic rebuild from the sequence
    anchor; the best-verified candidate is selected and the figure — with
    its gaps and contradictions — is filed in the per-document ledger."""
    contents = await file.read()
    try:
        image = _decode_upload(contents)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    crop_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            cv2.imwrite(tmp.name, image)
            crop_path = tmp.name
        goal = await asyncio.to_thread(
            _figure_fsm_goal, crop_path, sequence_text, formula, mw)

        try:
            ledger = _ledger_for_payload({"document_id": document_id})
        except ValueError as exc:
            return JSONResponse(status_code=422, content={"error": str(exc)})
        _file_figure_in_ledger(ledger, goal, crop_path)

        attempts = [{"method": a.skill, "smiles": a.smiles, "verify": a.verify}
                    for a in goal.attempts if a.smiles is not None]
        selected = None
        if goal.smiles:
            selected = {"method": goal.source or "structure_recognition",
                        "smiles": goal.smiles,
                        "verdict": (goal.verification or {}).get("verdict"),
                        "confidence": (goal.verification or {}).get("confidence")}
        boundary = None
        if goal.state != TerminalState.RESOLVED.value:
            if attempts:
                reasons = []
                for a in attempts:
                    v = a.get("verify") or {}
                    reasons.extend(v.get("contradictions") or
                                   [f"{a['method']}: {v.get('verdict')}"])
                reason = "; ".join(reasons)
            else:
                reason = ("decode produced no SMILES and no sequence "
                          "anchor was given")
            boundary = {"reason": reason[:500]}
        return {"goal": "trustworthy structure", "state": goal.state,
                "attempts": attempts, "selected": selected,
                "capability_boundary": boundary,
                "ledger": ledger.report()["summary"]}
    finally:
        if crop_path:
            os.unlink(crop_path)


def _route_decision(decision) -> dict:
    """RouteDecision -> response dict; the single mapping for both callers
    (the /v1/structures/route endpoint and parse-page)."""
    action = {
        "keeper": "retain_candidate",
        "glyph": "resolve_variable_structure",
        "molsight": "recognize_complete_structure",
    }[decision.backend]
    return {"kind": decision.kind, "action": action,
            "reason": decision.reason, "signals": decision.signals}


def _route_crop(crop_path: str, smiles: str) -> dict:
    """Route one decoded figure. Failures raise — parse-page then fails
    loudly instead of passing an {"error": ...} fake success downstream."""
    if not smiles:
        return {"kind": None, "reason": "no SMILES to route"}
    from utils.structure_router import judge

    return _route_decision(judge("complete", smiles, crop_path))
