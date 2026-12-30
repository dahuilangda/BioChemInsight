from __future__ import annotations

import asyncio
import csv
import shutil
import base64
import hashlib
import logging
import json
import tempfile
import io
import os
import re
import sys
import uuid
import threading
import time
import zipfile
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from copy import deepcopy
from functools import lru_cache, partial, wraps

try:
    import constants as project_constants
except ImportError:
    project_constants = None

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    str(getattr(project_constants, "PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64,garbage_collection_threshold:0.8"))
    if project_constants
    else "max_split_size_mb:64,garbage_collection_threshold:0.8",
)
for _ek, _ev in [
    ("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"),
    ("OPENBLAS_NUM_THREADS", "4"), ("NUMEXPR_NUM_THREADS", "4"),
    ("TOKENIZERS_PARALLELISM", "false"),
    ("TF_NUM_INTRAOP_THREADS", "2"), ("TF_NUM_INTEROP_THREADS", "2"),
]:
    os.environ.setdefault(_ek, _ev)

from pathlib import Path
from typing import Dict, List, Optional, Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import fitz
from anyio import CapacityLimiter, to_thread
import pandas as pd
from PIL import Image
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from sqlite3 import OperationalError

try:
    from rdkit import Chem
    from rdkit.Chem import Draw
    from rdkit.Chem import rdDepictor
    from rdkit.Chem import AllChem
    from rdkit.Chem import rdchem
    from rdkit.Geometry import Point3D
except ImportError:
    Chem = None
    Draw = None
    rdDepictor = None
    AllChem = None
    rdchem = None
    Point3D = None

from activity_parser import ASSAY_FAILURE_SCOPES, AssayOCRPageError, merge_assay_results
from pipeline import (
    assay_discovery_checkpoint_dir,
    auto_detect_assay_names,
    auto_detect_assay_pages,
    auto_detect_structure_pages_cached,
    auto_detect_assay_pages_cached,
    extract_assays,
    extract_structures,
    detect_sequence_pages,
    get_total_pages,
    load_assay_name_sources,
    verify_assay_names_for_pages,
)
from utils.compound_id_utils import assay_subject_ids, is_assay_subject_structure
from utils.subject_identity import INTERNAL_STRUCTURE_COLUMNS
from utils.perception_provider import PerceptionPromptNeeded
from utils.measurement_evidence import MeasurementDiscoveryIncompleteError
from utils.model_harness import append_jsonl
from utils.molecule_2d_layout import mol_from_smiles_coordgen, smiles_molblock_consistent, optimize_2d_layout
from utils.structure_drafts import CorrectionError, kekulize_draft, normalize_draft, read_draft, validate_correction
from utils.kekule import molblock_kekule
from utils.pose_refinement import recover_source_coordinates

from .pdf_manager import PDFManager
from .settings import (
    API_ALLOWED_ORIGINS,
    DEFAULT_OCR_LANG,
    PADDLEOCR_SERVER_URL,
    float_setting,
    int_setting,
)
from .schemas import (
    AnnotationItemsResponse,
    AnnotationUpsertRequest,
    AnnotationsResponse,
    AutoDetectTaskRequest,
    AssayContextRequest,
    AssayContextResponse,
    AssayResultResponse,
    AssayTaskRequest,
    FullPipelineRequest,
    PerceptionProvider,
    MergeResultResponse,
    MergeTaskRequest,
    StructureTaskRequest,
    StructuresResultResponse,
    TaskListResponse,
    TaskStatusResponse,
    UpdateStructuresRequest,
    UploadPDFResponse,
)
from .render_utils import get_atom_render_label, over_valent_labels
from .work_queue import has_execution_lock, cancel_queued_task, enqueue_task, get_queue_positions, get_job, inflight_jobs, queue_perception_resume
from .task_manager import TERMINAL_STATUSES, Task, create_task_manager
from .task_execution import execution_status
from .workspace_archive import WorkspaceView
from utils.review_sources import restore_sequences
from utils.extraction_contract import Extraction, extraction, extraction_gaps
from . import agent_jobs
from .task_mail import TaskMail, email_address
from .task_paths import TASK_OUTPUT_ROOT, artifact_task_id, task_directory
from .task_connection import (
    REVIEW_SESSION_SECONDS, WORKBENCH_COOKIE, WORKBENCH_SESSION_SECONDS, can_access_task, can_manage_task, http_request,
    issue_connection, issue_review_link, issue_workbench_session, redeem_review_link, require_connection,
    bearer_digest, remember_task, review_cookie_name, token_access, workbench_owner,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "data"
PDF_STORAGE = DATA_ROOT / "pdfs"

for path in (DATA_ROOT, PDF_STORAGE, TASK_OUTPUT_ROOT):
    path.mkdir(parents=True, exist_ok=True)

pdf_manager = PDFManager(PDF_STORAGE)
task_manager = create_task_manager()

MAX_CONCURRENT_TASKS = int_setting("MAX_CONCURRENT_TASKS", 3)
STRUCTURE_TASK_CONCURRENCY = int_setting("STRUCTURE_TASK_CONCURRENCY", 3)
TASK_STEP_HEARTBEAT_SECONDS = max(1.0, float_setting("TASK_STEP_HEARTBEAT_SECONDS", 10.0))
TASK_STEP_TIMEOUT_SECONDS = max(0.0, float_setting("TASK_STEP_TIMEOUT_SECONDS", 0.0))
task_semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)
structure_task_semaphore = asyncio.Semaphore(max(1, STRUCTURE_TASK_CONCURRENCY))

PERCEPTION_RESUME_SWEEP_SECONDS = max(1.0, float_setting("PERCEPTION_RESUME_SWEEP_SECONDS", 5.0))


def _unreviewed_structure_pages(diagnostics: list[dict]) -> list[int]:
    return [item["page"] for item in diagnostics if item.get("vision_review_detection", {}).get("status") == "unreviewed"]


def _task_pending_requests(task_id: str) -> list[dict]:
    from utils.perception_provider import pending_requests, waits_for
    return [r for r in pending_requests() if waits_for(r, task_id)]


def _perception_batch(requests: list[dict]) -> tuple[list[dict], list[dict]]:
    from utils.perception_provider import sheet_paths
    raw = os.environ.get("PERCEPTION_BATCH_SIZE", "")
    try:
        size = int(raw)
    except ValueError:
        size = 8
    def order(request):
        about = request.get("about") or {}
        page = about.get("page")
        return (str(request.get("task_name", "")), page if type(page) is int else float("inf"),
                request.get("created_at_ns", 0), str(request.get("request_id", "")))

    ordered = sorted(requests, key=order)
    selected, missing = [], []
    sheet_bytes = 0
    for request in ordered:
        if len(selected) >= max(1, size):
            break
        if request.get("sheet"):
            try:
                sheet_bytes += Path(sheet_paths(request)[0]).stat().st_size
            except FileNotFoundError:
                missing.append({"request_id": request["request_id"],
                                "task_name": request.get("task_name", "")})
                continue
            if selected and sheet_bytes > 2 * 1024 * 1024:
                break
        selected.append(request)
    return selected, missing


def _resume_after_perception(task_id: str) -> bool:
    if not task_id or _task_pending_requests(task_id):
        return False
    if has_execution_lock(task_id):
        return False
    task = task_manager.get(task_id)
    if task is None or task.status != "awaiting_perception":
        return False
    return enqueue_resume(task)


def _resume_unblocked_awaiting_tasks() -> int:
    resumed = 0
    for summary in task_manager.summaries_where(status="awaiting_perception"):
        if _resume_after_perception(str(summary.get("task_id") or "")):
            resumed += 1
    return resumed


def _perception_resume_sweeper() -> None:
    while True:
        time.sleep(PERCEPTION_RESUME_SWEEP_SECONDS)
        try:
            _resume_unblocked_awaiting_tasks()
        except Exception:
            logging.getLogger(__name__).exception("Perception resume sweep failed")


STORAGE_BACKUP_KEEP = 7
STORAGE_BACKUP_DIRECTORY = task_manager.database.path.parent / "backups"
STORAGE_MAINTENANCE_SECONDS = 60 * 60


def _storage_maintenance() -> None:
    while True:
        time.sleep(STORAGE_MAINTENANCE_SECONDS)
        try:
            task_manager.database.maintain(STORAGE_BACKUP_DIRECTORY, STORAGE_BACKUP_KEEP)
        except Exception:
            logging.getLogger(__name__).exception("Task storage maintenance failed")


def limit_request_work(capacity: CapacityLimiter):
    def decorate(function):
        @wraps(function)
        async def endpoint(*args, **kwargs):
            return await to_thread.run_sync(partial(function, *args, **kwargs), limiter=capacity)

        return endpoint

    return decorate


region_capacity = CapacityLimiter(2)
render_capacity = CapacityLimiter(2)
upload_capacity = CapacityLimiter(2)
search_capacity = CapacityLimiter(2)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    threading.Thread(target=_perception_resume_sweeper,
                     name="perception-resume-sweeper", daemon=True).start()
    threading.Thread(target=_storage_maintenance, name="storage-maintenance", daemon=True).start()
    stop_mail = task_mail.start()
    try:
        yield
    finally:
        stop_mail.set()


app = FastAPI(title="BioChemInsight API", version="0.1.0", lifespan=_lifespan)


@app.exception_handler(OperationalError)
async def task_store_unavailable(_: Request, exc: Exception) -> JSONResponse:
    logging.getLogger(__name__).warning("Task store unavailable: %s", exc)
    return JSONResponse(status_code=503, content={"detail": "Task storage is temporarily unavailable"})

app.add_middleware(
    CORSMiddleware,
    allow_origins=API_ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Accept-Ranges", "Content-Length", "Content-Range", "Content-Disposition"],
)


class RenderSmilesRequest(BaseModel):
    smiles: str
    width: int | None = None
    height: int | None = None
    molblock: str | None = None
    image_format: Literal["png", "svg"] | None = None
    structure_type: str | None = None
    preserve_source_pose: bool = False


class RenderSmilesResponse(BaseModel):
    smiles: str
    image: str


class NormalizeMolblockRequest(BaseModel):
    molblock: str
    smiles: str = ""
    preserve_source_pose: bool = False


class NormalizeMolblockResponse(BaseModel):
    molblock: str
    changed: bool = False


class RenderSmilesBatchItem(BaseModel):
    key: str
    smiles: str = ""
    width: int | None = None
    height: int | None = None
    molblock: str | None = None
    structure_type: str | None = None
    preserve_source_pose: bool = False


class RenderSmilesBatchRequest(BaseModel):
    items: List[RenderSmilesBatchItem] = Field(max_length=32)


class RenderSmilesBatchResult(BaseModel):
    key: str
    smiles: str
    image: str = ""
    error: str | None = None


class RenderSmilesBatchResponse(BaseModel):
    results: List[RenderSmilesBatchResult]


class TaskCanceledError(Exception):
    pass


class TaskStepTimeoutError(Exception):
    pass


def _current_task(task_id: str) -> Optional[Task]:
    try:
        return task_manager.get(task_id)
    except OperationalError:
        return None


def _raise_if_task_canceled(task_id: str) -> None:
    task = _current_task(task_id)
    if task is not None and task.status == "canceled":
        raise TaskCanceledError()


def _mark_task_canceled(task_id: str) -> None:
    task_manager.update(
        task_id,
        status="canceled",
        progress=1.0,
        message="Canceled",
        error=None,
    )


async def _run_interruptible_step(
    task_id: str,
    label: str,
    fn,
    *,
    timeout_seconds: Optional[float] = None,
    heartbeat_seconds: Optional[float] = None,
):
    heartbeat = max(1.0, float(heartbeat_seconds or TASK_STEP_HEARTBEAT_SECONDS))
    timeout = TASK_STEP_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds or 0)
    loop = asyncio.get_running_loop()
    outcome = loop.create_future()

    def publish(result):
        if not outcome.done():
            outcome.set_result(result)

    def target():
        try:
            result = (True, fn())
        except BaseException as exc:
            result = (False, exc)
        try:
            loop.call_soon_threadsafe(publish, result)
        except RuntimeError:
            if not loop.is_closed():
                raise

    _raise_if_task_canceled(task_id)
    started_at_ms = time.time_ns() // 1_000_000
    started = time.monotonic()
    step_log = task_directory(task_id) / "task_steps.jsonl"
    step = {"step": label, "started_at_ms": started_at_ms}
    append_jsonl(step_log, {**step, "status": "running"})
    threading.Thread(target=target, name=f"task-step-{task_id[:8]}-{label[:24]}", daemon=True).start()
    last_heartbeat = 0.0
    status = "failed"
    failure = {}

    try:
        while True:
            task = _current_task(task_id)
            if task is not None and task.status == "canceled":
                raise TaskCanceledError()
            elapsed = time.monotonic() - started
            if timeout > 0 and elapsed >= timeout:
                raise TaskStepTimeoutError(f"{label} exceeded {int(timeout)}s")
            if elapsed - last_heartbeat >= heartbeat:
                if task is not None and task.status == "running":
                    task_manager.update(task_id, message=task.message or label)
                last_heartbeat = elapsed
            wait = min(heartbeat, 2.0)
            if timeout > 0:
                wait = min(wait, timeout - elapsed)
            done, _ = await asyncio.wait({outcome}, timeout=wait)
            if done:
                ok, payload = outcome.result()
                if ok:
                    status = "completed"
                    return payload
                raise payload
    except (TaskCanceledError, asyncio.CancelledError):
        status = "canceled"
        raise
    except PerceptionPromptNeeded:
        status = "awaiting_perception"
        raise
    except TaskStepTimeoutError:
        status = "timed_out"
        raise
    except Exception as exc:
        failure["error_type"] = type(exc).__name__
        if isinstance(exc, AssayOCRPageError):
            failure["failed_pages"] = exc.failed_pages
        raise
    finally:
        outcome.cancel()
        append_jsonl(step_log, {
            **step,
            "status": status,
            "elapsed_ms": round((time.monotonic() - started) * 1000),
            **failure,
        })


async def _run_parallel_steps(*steps):
    tasks = [asyncio.create_task(step) for step in steps]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class EditorAtom(BaseModel):
    id: int
    element: str
    x: float
    y: float


class EditorBond(BaseModel):
    a1: int
    a2: int
    order: int = 1


class MoleculeGraph(BaseModel):
    atoms: List[EditorAtom]
    bonds: List[EditorBond]


class ParseSmilesResponse(MoleculeGraph):
    smiles: str


class BuildMoleculeRequest(MoleculeGraph):
    pass


class BuildMoleculeResponse(BaseModel):
    smiles: str
    image: str


_RENDER_IMAGE_CACHE: "OrderedDict[str, str]" = OrderedDict()
_RENDER_IMAGE_CACHE_MAX = 512
_RENDER_IMAGE_CACHE_LOCK = threading.Lock()


def _render_cache_key(
    smiles: str, width: int, height: int, molblock: str | None = None, image_format: str | None = None,
    structure_type: str | None = None, preserve_source_pose: bool = False,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"shared-depiction-v4:{image_format or 'auto'}:{structure_type or ''}:{preserve_source_pose}:".encode())
    hasher.update(str(width).encode("utf-8"))
    hasher.update(b"x")
    hasher.update(str(height).encode("utf-8"))
    hasher.update(b"\0")
    hasher.update((smiles or "").strip().encode("utf-8"))
    hasher.update(b"\0")
    hasher.update((molblock or "").strip().encode("utf-8"))
    return hasher.hexdigest()


def _mol_from_molblock(molblock: str) -> Chem.Mol:
    def normalize_molblock(value: str) -> str:
        normalized = value.strip().lstrip("\ufeff")
        if (normalized.startswith('"') and normalized.endswith('"')) or (
            normalized.startswith("'") and normalized.endswith("'")
        ):
            normalized = normalized[1:-1].strip()
        normalized = normalized.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\r", "\n")
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = normalized.replace("\t", " ")
        normalized = "".join(ch for ch in normalized if ch >= " " or ch == "\n")
        normalized = normalized.encode("ascii", "ignore").decode("ascii")
        if "$MOL" in normalized:
            _, normalized = normalized.split("$MOL", 1)
            normalized = normalized.lstrip("\n")
        if "$$$$" in normalized:
            normalized = normalized.split("$$$$", 1)[0].rstrip()
        if "M  END" in normalized:
            normalized = normalized.split("M  END", 1)[0] + "M  END"
        if "M  V30 END CTAB" in normalized and "M  END" not in normalized:
            normalized = normalized.rstrip() + "\nM  END"
        if "nan" in normalized.lower() or "inf" in normalized.lower() or "1.#" in normalized.lower():
            normalized = re.sub(r'(?<!\S)[+-]?(?:nan|inf)(?!\S)', "0.0000", normalized, flags=re.IGNORECASE)
            normalized = re.sub(r'(?<!\S)[+-]?1\.#(?:IND|INF)(?!\S)', "0.0000", normalized, flags=re.IGNORECASE)
        lines = normalized.splitlines()
        version_idx = None
        for idx, line in enumerate(lines):
            if "V2000" in line or "V3000" in line:
                version_idx = idx
                break
        if version_idx is None:
            counts_pattern = re.compile(r"^\s*\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+")
            for idx, line in enumerate(lines):
                if counts_pattern.match(line) and "." not in line:
                    if any("M  V30" in entry for entry in lines):
                        lines[idx] = f"{line.rstrip()} V3000"
                    else:
                        lines[idx] = f"{line.rstrip()} V2000"
                    version_idx = idx
                    break
        if version_idx is not None:
            header = lines[max(0, version_idx - 3):version_idx]
            while len(header) < 3:
                header.insert(0, "")
            lines = header + lines[version_idx:]
            normalized = "\n".join(lines)
        elif any("M  V30" in line for line in lines):
            header = ["", "", ""]
            counts_line = "  0  0  0  0  0  0            999 V3000"
            normalized = "\n".join(header + [counts_line] + lines)
        return normalized

    normalized = normalize_molblock(molblock)
    mol = Chem.MolFromMolBlock(normalized, sanitize=False, removeHs=False, strictParsing=False)
    if mol is None:
        raise ValueError("Invalid molblock")
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    if mol.GetNumConformers() == 0:
        rdDepictor.Compute2DCoords(mol)
    return mol


def _prepare_mol_for_render(mol: Chem.Mol) -> Chem.Mol:
    return Chem.Mol(mol)


def normalize_molblock(molblock: str, smiles: str = "", preserve_source_pose: bool = False) -> tuple[str, bool]:
    normalized_molblock = (molblock or "").strip()
    if not normalized_molblock and not smiles:
        return "", False
    try:
        if normalized_molblock:
            mol = _mol_from_molblock(normalized_molblock)
            try:
                Chem.SanitizeMol(Chem.Mol(mol))
            except Exception:
                draft = kekulize_draft(normalized_molblock) or normalized_molblock
                return draft, draft != normalized_molblock
            if smiles and not smiles_molblock_consistent(smiles, normalized_molblock):
                from utils.pose_refinement import transfer_source_pose
                mol = transfer_source_pose(smiles, mol) or mol_from_smiles_coordgen(smiles)
        else:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None: return "", False
            rdDepictor.Compute2DCoords(mol)
        prepared = Chem.Mol(mol)
        if not preserve_source_pose:
            optimize_2d_layout(prepared)
        prepared_molblock = molblock_kekule(prepared)
        if prepared_molblock.strip():
            return prepared_molblock, prepared_molblock.strip() != normalized_molblock
    except Exception:
        return normalized_molblock, False
    return normalized_molblock, False


def _image_data_url(drawing: bytes | str, image_format: str) -> str:
    mime_type = "image/svg+xml" if image_format == "svg" else "image/png"
    encoded = base64.b64encode(drawing.encode() if isinstance(drawing, str) else drawing).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _remember_render(cache_key: str, image: str) -> str:
    with _RENDER_IMAGE_CACHE_LOCK:
        _RENDER_IMAGE_CACHE[cache_key] = image
        if len(_RENDER_IMAGE_CACHE) > _RENDER_IMAGE_CACHE_MAX:
            _RENDER_IMAGE_CACHE.popitem(last=False)
    return image


def _render_peptide(
    mol: Chem.Mol, width: int, height: int, image_format: str, *, has_source_pose: bool, preserve_source_pose: bool,
) -> str | None:
    from packages.cyclopeptide2d.src.cyclopeptide2d import depict, depict_source_pose, render_png, render_svg
    from packages.cyclopeptide2d.src.cyclopeptide2d.chemistry import peptide_macroring

    if not peptide_macroring(mol):
        if has_source_pose:
            return None
        from packages.cyclopeptide2d.src.cyclopeptide2d.api import render_linear_peptide
        from packages.cyclopeptide2d.src.cyclopeptide2d.chemistry import linear_backbone_order

        backbone = linear_backbone_order(mol)
        if not backbone or len(backbone) < 12:
            return None
        drawing = render_linear_peptide(mol, width=width, height=height, image_format=image_format)
        return _image_data_url(drawing, image_format)
    layout = None
    try:
        if has_source_pose:
            layout = depict_source_pose(mol)
        if (layout is None or not layout.accepted) and not preserve_source_pose:
            layout = depict(
                Chem.MolToSmiles(mol, isomericSmiles=True),
                time_budget=2.0,
                device=os.getenv("PEPTIDE_LAYOUT_DEVICE", "cpu"),
            )
    except ValueError as exc:
        if not has_source_pose:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if layout is None or not layout.accepted:
        if has_source_pose:
            return None
        raise HTTPException(status_code=422, detail="peptide_layout_unverified")
    render = render_png if image_format == "png" else render_svg
    return _image_data_url(render(layout, width=width, height=height), image_format)


def render_smiles_to_image(
    smiles: str, width: int = 280, height: int = 220, molblock: str | None = None,
    image_format: Literal["png", "svg"] | None = None,
    structure_type: str | None = None, preserve_source_pose: bool = False,
) -> str:
    if Chem is None or Draw is None:
        raise HTTPException(status_code=503, detail="结构图像生成服务不可用")

    normalized_smiles = (smiles or "").strip()
    normalized_molblock = (molblock or "").strip()
    normalized_width = int(width or 280)
    normalized_height = int(height or 220)
    cache_key = _render_cache_key(
        normalized_smiles, normalized_width, normalized_height, normalized_molblock, image_format, structure_type, preserve_source_pose,
    )
    with _RENDER_IMAGE_CACHE_LOCK:
        cached = _RENDER_IMAGE_CACHE.get(cache_key)
        if cached:
            _RENDER_IMAGE_CACHE.move_to_end(cache_key)
            return cached

    if structure_type == "draft":
        from packages.cyclopeptide2d.src.cyclopeptide2d import render_small_molecule

        mol = read_draft(molblock)
        if mol is None or normalized_smiles:
            raise HTTPException(status_code=422, detail="Invalid draft structure")
        flagged = over_valent_labels(mol)
        labels = flagged | {a.GetIdx(): label for a in mol.GetAtoms() if (label := get_atom_render_label(a))}
        fmt = image_format or "png"
        try:
            drawing = render_small_molecule(mol, width=normalized_width, height=normalized_height,
                                            atom_labels=labels, image_format=fmt, highlight_atoms=flagged)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail="Cannot render draft structure") from exc
        return _remember_render(cache_key, _image_data_url(drawing, fmt))

    if structure_type == "complete_compound" and normalized_smiles:
        graph = Chem.MolFromSmiles(normalized_smiles)
        if graph is None or any(atom.GetNumRadicalElectrons() for atom in graph.GetAtoms()):
            raise HTTPException(status_code=422, detail="incomplete_molecular_graph")

    has_source_pose = bool(normalized_molblock)
    if preserve_source_pose and not has_source_pose:
        raise HTTPException(status_code=422, detail="source_pose_unavailable")
    if normalized_molblock:
        try:
            mol = _mol_from_molblock(normalized_molblock)
        except Exception:
            raise HTTPException(status_code=400, detail="无法解析提供的 Molfile")
        if normalized_smiles and mol is not None and not smiles_molblock_consistent(normalized_smiles, normalized_molblock):
            has_source_pose = False
            if preserve_source_pose:
                raise HTTPException(status_code=422, detail="source_graph_mismatch")
            try:
                from utils.pose_refinement import transfer_source_pose
                fresh_mol = transfer_source_pose(normalized_smiles, mol) or mol_from_smiles_coordgen(normalized_smiles)
                if (fresh_mol is not None and fresh_mol.GetNumConformers() > 0
                        and smiles_molblock_consistent(normalized_smiles, Chem.MolToMolBlock(fresh_mol))):
                    mol = fresh_mol
            except Exception:
                pass
    else:
        if not normalized_smiles:
            raise HTTPException(status_code=400, detail="SMILES 不能为空")
        mol = Chem.MolFromSmiles(normalized_smiles)
        if mol is None:
            raise HTTPException(status_code=400, detail="无法解析提供的 SMILES")
        try:
            rdDepictor.Compute2DCoords(mol)
        except Exception:
            pass

    if structure_type == "complete_compound" and not normalized_smiles and any(
        atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()
    ):
        raise HTTPException(status_code=422, detail="incomplete_molecular_graph")
    image = None
    if not any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
        image = _render_peptide(
            mol, normalized_width, normalized_height, image_format or "svg",
            has_source_pose=has_source_pose, preserve_source_pose=preserve_source_pose,
        )
    if image is None:
        from packages.cyclopeptide2d.src.cyclopeptide2d import render_small_molecule

        if preserve_source_pose and (not mol.GetNumConformers() or mol.GetConformer().Is3D()):
            raise HTTPException(status_code=422, detail="source_pose_unavailable")
        mol = _prepare_mol_for_render(mol)
        conformer = mol.GetConformer()
        if conformer.Is3D():
            if any(abs(point[2]) > 1e-6 for point in conformer.GetPositions()):
                rdDepictor.Compute2DCoords(mol)
            else:
                conformer.Set3D(False)
        optimize_2d_layout(mol)
        labels = {atom.GetIdx(): label for atom in mol.GetAtoms() if (label := get_atom_render_label(atom))}
        small_format = image_format or ("svg" if preserve_source_pose else "png")
        drawing = render_small_molecule(
            mol, width=normalized_width, height=normalized_height, atom_labels=labels, image_format=small_format,
        )
        image = _image_data_url(drawing, small_format)

    return _remember_render(cache_key, image)


def smiles_to_graph(smiles: str) -> MoleculeGraph:
    if Chem is None:
        raise HTTPException(status_code=503, detail="结构解析服务不可用")

    normalized = (smiles or "").strip()
    if not normalized:
        raise HTTPException(status_code=400, detail="SMILES 不能为空")

    mol = Chem.MolFromSmiles(normalized)
    if mol is None:
        raise HTTPException(status_code=400, detail="无法解析提供的 SMILES")

    rdDepictor.Compute2DCoords(mol)
    conf = mol.GetConformer()

    atoms: List[EditorAtom] = []
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        atoms.append(
            EditorAtom(
                id=atom.GetIdx(),
                element=atom.GetSymbol(),
                x=float(pos.x),
                y=float(pos.y),
            ),
        )

    bonds: List[EditorBond] = []
    for bond in mol.GetBonds():
        order = int(round(bond.GetBondTypeAsDouble()))
        order = max(1, min(order, 3))
        bonds.append(
            EditorBond(
                a1=bond.GetBeginAtomIdx(),
                a2=bond.GetEndAtomIdx(),
                order=order,
            ),
        )

    return MoleculeGraph(atoms=atoms, bonds=bonds)


def graph_to_mol(graph: MoleculeGraph) -> Chem.Mol:
    if Chem is None or rdchem is None or AllChem is None:
        raise HTTPException(status_code=503, detail="结构构建服务不可用")

    if not graph.atoms:
        raise HTTPException(status_code=400, detail="请至少提供一个原子")

    rw_mol = Chem.RWMol()
    id_map: Dict[int, int] = {}

    for atom_data in graph.atoms:
        try:
            atom = Chem.Atom(atom_data.element)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"无法识别元素 {atom_data.element}") from exc
        new_idx = rw_mol.AddAtom(atom)
        id_map[atom_data.id] = new_idx

    bond_type_map = {
        1: rdchem.BondType.SINGLE,
        2: rdchem.BondType.DOUBLE,
        3: rdchem.BondType.TRIPLE,
    }

    for bond in graph.bonds:
        if bond.a1 not in id_map or bond.a2 not in id_map:
            raise HTTPException(status_code=400, detail="键连接了未知的原子")
        order = max(1, min(int(bond.order or 1), 3))
        try:
            rw_mol.AddBond(id_map[bond.a1], id_map[bond.a2], bond_type_map[order])
        except Exception as exc:
            raise HTTPException(status_code=400, detail="无法创建化学键") from exc

    mol = rw_mol.GetMol()

    try:
        Chem.SanitizeMol(mol)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"结构不合法: {exc}") from exc

    conf = Chem.Conformer(len(graph.atoms))
    for atom_data in graph.atoms:
        idx = id_map[atom_data.id]
        if Point3D is None:
            raise HTTPException(status_code=503, detail="结构坐标生成功能不可用")
        conf.SetAtomPosition(idx, Point3D(float(atom_data.x), float(atom_data.y), 0.0))

    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    rdDepictor.Compute2DCoords(mol)
    return mol


@app.post("/api/chem/render", response_model=RenderSmilesResponse)
@limit_request_work(render_capacity)
def render_smiles_endpoint(payload: RenderSmilesRequest) -> RenderSmilesResponse:
    image = render_smiles_to_image(
        payload.smiles, payload.width or 280, payload.height or 220, payload.molblock, payload.image_format, payload.structure_type, payload.preserve_source_pose,
    )
    return RenderSmilesResponse(smiles=payload.smiles.strip(), image=image)


class CorrectionIssue(BaseModel):
    message: str
    atoms: list[int] = Field(default_factory=list)
    bonds: list[int] = Field(default_factory=list)


def _validate_correction(smiles: str, molblock: str) -> None:
    try:
        validate_correction(smiles, molblock)
    except CorrectionError as exc:
        raise HTTPException(status_code=422, detail=CorrectionIssue(message=str(exc), atoms=exc.atoms, bonds=exc.bonds).model_dump()) from exc


@app.post("/api/chem/validate-correction", status_code=204)
@limit_request_work(render_capacity)
def validate_structure_correction(payload: NormalizeMolblockRequest) -> Response:
    _validate_correction(payload.smiles, payload.molblock)
    return Response(status_code=204)


@app.post("/api/chem/normalize-molblock", response_model=NormalizeMolblockResponse)
@limit_request_work(render_capacity)
def normalize_molblock_endpoint(payload: NormalizeMolblockRequest) -> NormalizeMolblockResponse:
    molblock, changed = normalize_molblock(payload.molblock, payload.smiles, payload.preserve_source_pose)
    return NormalizeMolblockResponse(molblock=molblock, changed=changed)


@app.post("/api/chem/parse", response_model=ParseSmilesResponse)
@limit_request_work(render_capacity)
def parse_smiles_endpoint(payload: RenderSmilesRequest) -> ParseSmilesResponse:
    graph = smiles_to_graph(payload.smiles)
    return ParseSmilesResponse(smiles=payload.smiles.strip(), atoms=graph.atoms, bonds=graph.bonds)


@app.post("/api/chem/build", response_model=BuildMoleculeResponse)
@limit_request_work(render_capacity)
def build_molecule_endpoint(payload: BuildMoleculeRequest) -> BuildMoleculeResponse:
    mol = graph_to_mol(payload)
    smiles = Chem.MolToSmiles(mol)
    image = render_smiles_to_image(smiles, 280, 220)
    return BuildMoleculeResponse(smiles=smiles, image=image)


@app.post("/api/chem/render-batch", response_model=RenderSmilesBatchResponse)
@limit_request_work(render_capacity)
def render_smiles_batch_endpoint(payload: RenderSmilesBatchRequest) -> RenderSmilesBatchResponse:
    results: List[RenderSmilesBatchResult] = []
    for item in payload.items:
        try:
            image = render_smiles_to_image(item.smiles, item.width or 220, item.height or 170, item.molblock, structure_type=item.structure_type, preserve_source_pose=item.preserve_source_pose)
            results.append(RenderSmilesBatchResult(key=item.key, smiles=item.smiles.strip(), image=image))
        except HTTPException as exc:
            results.append(
                RenderSmilesBatchResult(
                    key=item.key,
                    smiles=item.smiles.strip(),
                    image="",
                    error=str(exc.detail),
                )
            )
        except Exception as exc:
            results.append(
                RenderSmilesBatchResult(
                    key=item.key,
                    smiles=item.smiles.strip(),
                    image="",
                    error=str(exc),
                )
            )
    return RenderSmilesBatchResponse(results=results)


MAX_PAGE_RANGE_SPAN = 10000
MAX_ZOOM = 8.0


def parse_pages_input(pages_str: Optional[str], explicit_pages: Optional[List[int]]) -> List[int]:
    if explicit_pages:
        return sorted({p for p in explicit_pages if isinstance(p, int) and p > 0})
    if not pages_str:
        raise ValueError("No pages specified")
    pages = set()
    for part in pages_str.split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            try:
                start_s, end_s = part.split('-', 1)
                start, end = int(start_s), int(end_s)
                if start > end:
                    start, end = end, start
                if start < 1 or end - start + 1 > MAX_PAGE_RANGE_SPAN:
                    raise ValueError(f"Invalid page range '{part}'")
                pages.update(range(start, end + 1))
            except ValueError as exc:
                raise ValueError(f"Invalid page range '{part}'") from exc
        else:
            try:
                page = int(part)
                if page < 1:
                    raise ValueError
                pages.add(page)
            except ValueError as exc:
                raise ValueError(f"Invalid page number '{part}'") from exc
    if not pages:
        raise ValueError("No valid pages provided")
    return sorted(pages)


def ensure_within_root(target: Path, root: Path) -> None:
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Access to path is not permitted") from exc


def _normalize_artifact_path(value: str, base_dir: Path) -> str:
    if not value:
        return value
    candidate = Path(value)
    if value.startswith("/app/"):
        candidate = Path(value[5:])
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)
    alt = base_dir / candidate
    if alt.exists():
        return str(alt)
    return value


def _normalize_records(records_raw: List[dict], base_dir: Path, *, with_record_ids: bool = False) -> List[dict]:
    base_dir = base_dir.resolve()
    records: List[dict] = []
    for record_index, item in enumerate(records_raw):
        normalized = {}
        for key, value in item.items():
            if key in INTERNAL_STRUCTURE_COLUMNS:
                continue
            if isinstance(value, str):
                lower_key = key.lower()
                if "file" in lower_key or "path" in lower_key:
                    normalized[key] = _normalize_artifact_path(value, base_dir)
                else:
                    normalized[key] = value
            else:
                normalized[key] = value
        normalize_draft(normalized, item.get("MOLNEXTR_RAW_MOLBLOCK"))
        if with_record_ids and not str(normalized.get("RECORD_ID") or "").strip():
            import uuid
            normalized["RECORD_ID"] = uuid.uuid5(uuid.NAMESPACE_URL, f"biocheminsight:{base_dir.resolve()}:{record_index}").hex
        records.append(normalized)
    return records


_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _write_csv(frame: "pd.DataFrame", path: Path) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _unescaped(value):
    if isinstance(value, str) and len(value) > 1 and value[0] == "'" and value[1] in _CSV_FORMULA_PREFIXES:
        return value[1:]
    return value


def _load_csv_records(csv_path: Path, base_dir: Path) -> List[dict]:
    if not csv_path.exists():
        return []
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        return []
    records = [{key: _unescaped(value) for key, value in row.items()} for row in df.to_dict(orient="records")]
    return _normalize_records(records, base_dir)


def _bind_subjects(task: Task, structures: List[dict], assays: List[dict], output_dir: Path, *, locked: bool = False) -> None:
    from utils.subject_identity import assign_subjects

    if task.type != "full_pipeline":
        return
    if locked:
        assign_subjects(structures, assays)
        return
    with _write_lock(output_dir):
        if assign_subjects(structures, assays):
            _write_subject_column(structures, Path(task.result_path) if task.result_path else output_dir / "structures.csv")
            _write_subject_column(assays, output_dir / "assays.csv")


def _write_subject_column(records: List[dict], csv_path: Path) -> None:
    from utils.subject_identity import SUBJECT

    if not csv_path.exists():
        _write_records_csv(records, csv_path)
        return
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    frame[SUBJECT] = [str(row.get(SUBJECT) or "") for row in records]
    _write_csv(frame, csv_path)


def _write_records_csv(records: List[dict], csv_path: Path) -> None:
    frame = pd.DataFrame(records) if records else pd.DataFrame(columns=["COMPOUND_ID"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=csv_path.parent, suffix=".csv", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        _write_csv(frame, temporary_path)
        temporary_path.replace(csv_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _sync_renamed_subjects(renamed: List[tuple[str, str]], output_dir: Path) -> None:
    from utils.subject_identity import rename_subject

    path = output_dir / "assays.csv"
    if not renamed or not path.exists():
        return
    assays = _load_csv_records(path, output_dir)
    if any(rename_subject(assays, subject, compound_id) for subject, compound_id in renamed):
        _write_records_csv(assays, path)


def _get_filtered_structures_csv_path(task: Task) -> Path:
    if task.result_path:
        return Path(task.result_path).with_name("filtered_structures.csv")
    return task_directory(task.id, task.created_at) / "filtered_structures.csv"


def _get_markush_relationships_path(task: Task) -> Path:
    if task.result_path:
        return Path(task.result_path).with_name("markush_relationships.json")
    return task_directory(task.id, task.created_at) / "markush_relationships.json"


def _load_markush_relationships(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, TypeError):
        return []
    return payload if isinstance(payload, list) else []


def _normalize_fragment_paths(records, output_dir):
    for record in records:
        if record.get("STRUCTURE_TYPE") != "markush_assembled":
            continue
        stored = record.get("MARKUSH_FRAGMENT_SOURCES")
        if isinstance(stored, str) and stored:
            stored = json.loads(stored)
        if not isinstance(stored, list):
            continue
        record["MARKUSH_FRAGMENT_SOURCES"] = json.dumps([
            {
                **source,
                **{
                    key: _normalize_artifact_path(source[key], output_dir)
                    for key in ("box_path", "image_path") if source.get(key)
                },
            }
            for source in stored
        ], ensure_ascii=False)


def _task_timing(task: Task) -> tuple[int | None, int | None]:
    metadata = task.metadata or {}
    started = metadata.get("first_started_at", metadata.get("child_started_at"))
    if not isinstance(started, (int, float)):
        return None, None
    now = time.time()
    finished = task.status in {"completed", "failed", "canceled"}
    updated = task.updated_at if task.updated_at.tzinfo else task.updated_at.replace(tzinfo=timezone.utc)
    ended = updated.timestamp() if finished else now
    elapsed = max(0, int(ended - started))
    remaining = None
    attempt_elapsed = now - metadata.get("child_started_at", started)
    if (task.status == "running" and attempt_elapsed >= 15 and 0.1 <= task.progress < 1
            and (task.params or {}).get("perception_provider") != "agent"):
        remaining = round(attempt_elapsed * (1 - task.progress) / task.progress)
    return elapsed, remaining


def _estimate_next_task_start(task_id: str) -> int | None:
    from .queue_dispatcher import MAX_RUNNING, STRUCTURE_HEAVY_TASKS, STRUCTURE_MAX_RUNNING

    job = get_job(task_id)
    if job is None:
        return None
    active = inflight_jobs()
    resources = []
    same_document = [item for item in active if item["partition_id"] == job["partition_id"]]
    if same_document and job["partition_id"].startswith(("pdf:", "patent:")):
        resources.append(same_document)
    if len(active) >= MAX_RUNNING:
        resources.append(active)
    if job["task_name"] in STRUCTURE_HEAVY_TASKS:
        structures = [item for item in active if item["task_name"] in STRUCTURE_HEAVY_TASKS]
        if len(structures) >= STRUCTURE_MAX_RUNNING:
            resources.append(structures)
    if not resources:
        return 0
    delays = []
    for jobs in resources:
        tasks = [task_manager.get(item["task_id"]) for item in jobs]
        estimates = [_task_timing(task)[1] if task is not None else None for task in tasks]
        if any(estimate is None for estimate in estimates):
            return None
        delays.append(min(estimates))
    return max(delays)


def _measurement_retry_pages(task: Task) -> list[int]:
    if task.type != "full_pipeline" or task.status != "failed":
        return []
    failures = (task.params or {}).get("measurement_review_failures")
    if failures:
        return sorted(map(int, failures))
    prefix = "Measurement page review incomplete on pages "
    suffix = "; retry discovery"
    error = task.error or ""
    if error.startswith(prefix) and error.endswith(suffix):
        try:
            pages = json.loads(error.removeprefix(prefix).removesuffix(suffix))
        except ValueError:
            return []
        if isinstance(pages, list) and all(type(page) is int and page > 0 for page in pages):
            return sorted(pages)
    return []


def _task_status_response(task: Task, *, compact_params: bool = False, include_execution: bool = True) -> TaskStatusResponse:
    item = task.to_dict()
    if compact_params:
        item["params"] = _compact_task_params_for_detail(item.get("params") or {})
    item["filename"] = _resolve_task_filename(item)
    item["params"].pop("perception_pending", None)
    if task.status == "pending" and (task.params or {}).get("perception_provider") == "agent":
        item["perception_pending"] = 0
    elif task.status == "awaiting_perception" or (
        task.status == "running" and (task.params or {}).get("perception_provider") == "agent"
    ):
        _set_perception_status(item, len(_task_pending_requests(task.id)))
        if task.status == "awaiting_perception":
            item["params"]["perception_pending"] = item["perception_pending"]
    if task.status == "pending":
        if item.get("work_progress"):
            item["work_progress"] = {**item["work_progress"], "estimated_remaining_seconds": None}
        positions = get_queue_positions(task_id=task.id)
        position = positions.get(task.id)
        item.update(queue_position=position, queue_size=len(positions))
        if position is not None:
            item["queued_ahead"] = position - 1
            if position == 1:
                item["estimated_start_seconds"] = _estimate_next_task_start(task.id)
    elapsed, remaining = _task_timing(task)
    item.update(elapsed_seconds=elapsed, estimated_remaining_seconds=None if item.get("perception_pending") else remaining)
    item["retry_pages"] = _measurement_retry_pages(task) or None
    if include_execution:
        item["execution"] = execution_status(task, task_directory(task.id, task.created_at))
    item.update(_task_access_fields(task))
    return TaskStatusResponse(**item)


def _set_perception_status(item: dict, pending: int) -> None:
    item["perception_pending"] = pending
    if (pending or item["status"] != "running") and item.get("work_progress"):
        item["work_progress"] = {**item["work_progress"], "estimated_remaining_seconds": None}
    if item["status"] != "awaiting_perception":
        return
    item["message"] = (
        f"Waiting for agent perception ({pending} pending)" if pending
        else "Perception answers received. Waiting to resume."
    )


def _resolve_task_filename(task: Dict[str, Any]) -> Optional[str]:
    pdf_id = task.get("pdf_id")
    if not pdf_id:
        return None
    try:
        return _ensure_pdf_or_404(str(pdf_id)).filename
    except Exception:
        return None


task_mail = TaskMail(task_manager, project_constants, _resolve_task_filename)


def _ensure_usable_identifier(value: str, label: str) -> str:
    value = str(value or "")
    if not value or value.strip() in {"undefined", "null"}:
        raise HTTPException(status_code=400, detail=f"{label} is missing")
    if len(value) > 128 or not all(character.isalnum() or character in "-_" for character in value):
        raise HTTPException(status_code=400, detail=f"{label} is malformed")
    return value


PUBLIC_EXAMPLES = json.loads(Path(__file__).with_name("public_examples.json").read_text(encoding="utf-8"))
MEASUREMENT_REGIONS = json.loads(Path(__file__).with_name("measurement_regions.json").read_text(encoding="utf-8"))
PROTECTED_EXAMPLE_TASKS = frozenset(
    task_id
    for example in PUBLIC_EXAMPLES.values()
    for task_id in (example["taskId"], *example["artifactTasks"])
)


@lru_cache(maxsize=4096)
def _decimal_box(path, modified, page_number, box, value):
    from utils.source_geometry import complete_decimal_box

    with fitz.open(path) as document:
        if 1 <= page_number <= len(document):
            return complete_decimal_box(document[page_number - 1], box, value)
    return box


def _complete_measurement_boxes(task, records):
    from utils.source_geometry import source_box

    def restore(cell, page, value):
        if not isinstance(cell, dict) or not re.fullmatch(r'[0-9]{1,12}\.[0-9]{1,12}', str(value)):
            return False
        box = source_box(cell.get('box'), 1, 1)
        if not box or not str(page).isdigit() or cell.get('warning'):
            return False
        if box[2] - box[0] >= (box[3] - box[1]) * (len(str(value)) - 1):
            return False
        fixed = _decimal_box(path, modified, int(page), tuple(box), str(value))
        if list(fixed) == box:
            return False
        cell['box'] = fixed
        return True

    try:
        path = Path(pdf_manager.ensure_pdf(task.pdf_id).stored_path)
        modified = path.stat().st_mtime_ns
        for row in records:
            for key, raw in row.items():
                if not raw or not (key == 'BIOACTIVITY_OBSERVATIONS' or key.endswith('__source_cell')):
                    continue
                try:
                    data = json.loads(raw) if isinstance(raw, str) else raw
                except ValueError:
                    continue
                changed = False
                if key == 'BIOACTIVITY_OBSERVATIONS' and isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict):
                            changed |= restore(item.get('source_cell'), item.get('page'), item.get('value'))
                elif isinstance(data, dict):
                    column = key.removesuffix('__source_cell')
                    changed = restore(data, data.get('page') or row.get(column + '__source_page'), row.get(column))
                if changed and isinstance(raw, str):
                    row[key] = json.dumps(data, ensure_ascii=False)
    except (OSError, RuntimeError, ValueError):
        logging.getLogger(__name__).warning("Could not read measurement regions for %s", task.id, exc_info=True)


def _example_regions(task_id: str, records: list[dict]) -> None:
    example = next((item for item in PUBLIC_EXAMPLES.values() if item["taskId"] == task_id), None)
    if not example:
        return
    for row in records:
        key = row.get("RECORD_ID")
        measurements = MEASUREMENT_REGIONS.get(task_id, example.get("measurementRegions", {})).get(key)
        if measurements:
            raw = row.get("BIOACTIVITY_OBSERVATIONS") or "[]"
            if hashlib.sha256(raw.encode()).hexdigest() == measurements["revision"]:
                observations = json.loads(raw)
                for item, (page, *box) in zip(observations, measurements["regions"], strict=True):
                    if item.get("page") == page and not item.get("source_cell"):
                        item["source_cell"] = {"page": page, "box": box}
                row["BIOACTIVITY_OBSERVATIONS"] = json.dumps(observations, ensure_ascii=False)
        sequence = example.get("sequenceRegions", {}).get(key)
        if sequence and not row.get("SEQUENCE_REGIONS"):
            row["SEQUENCE_REGIONS"] = json.dumps(sequence)
        regions = example.get("fragmentRegions", {}).get(key)
        if regions:
            sources = json.loads(row.get("MARKUSH_FRAGMENT_SOURCES") or "[]")
            if not sources:
                refs = (row.get("MARKUSH_FRAGMENT_REFS") or "").split(",")
                positions = (row.get("MARKUSH_VARIABLE_POSITIONS") or "").split(",")
                if len(refs) == len(positions) and all(ref in regions for ref in refs):
                    sources = [{"ref": ref, "position": site, **regions[ref]} for ref, site in zip(refs, positions)]
            for source in sources:
                region = regions.get(source.get("ref"))
                if region and source.get("page") == region["page"]:
                    source["box"] = source.get("box") or region["box"]
            row["MARKUSH_FRAGMENT_SOURCES"] = json.dumps(sources)


def _require_editable_task(task_id: str) -> Task:
    task = _get_task_or_404(task_id)
    if not _task_access_fields(task)["can_manage"]:
        raise HTTPException(status_code=403, detail="This task is read-only")
    return task


def _submission_owner() -> str | None:
    owner = workbench_owner(task_manager)
    request = http_request.get()
    if not owner and request and request.headers.get("x-task-session") == "workbench":
        raise HTTPException(status_code=401, detail="The Workbench task session has expired")
    return owner


def _create_task(task_type: str, *, metadata: dict | None = None, **fields) -> Task:
    metadata = dict(metadata or {})
    if not (metadata.get("connection") or metadata.get("browser_owner")):
        if owner := _submission_owner():
            metadata["browser_owner"] = owner
    if metadata.get("connection") and task_type in {"auto_detect_plan", "full_pipeline", "structure_extraction"}:
        metadata["page_review_layout"] = 2
    return task_manager.create(task_type, metadata=metadata, **fields)


def _task_access_fields(task: Task) -> dict:
    return _access_fields(task.id, task.type, task.status, task.metadata)


def _access_fields(task_id: str, task_type: str, status: str, metadata: dict) -> dict:
    owner = metadata.get("connection")
    browser_owner = metadata.get("browser_owner")
    review = status == "completed" and task_type in {"structure_extraction", "full_pipeline", "bioactivity_extraction"}
    locked = task_id in PROTECTED_EXAMPLE_TASKS or (review and not owner and not browser_owner)
    return {
        "private": bool(owner),
        "can_manage": not locked and can_manage_task(task_manager, owner, browser_owner, task_id),
        "email_recovery": bool(not locked and (owner or browser_owner) and metadata.get("email_recovery")),
    }


def _task_reference(task: Task) -> TaskStatusResponse:
    return TaskStatusResponse(**task.to_dict(), **_task_access_fields(task))


def _get_task_or_404(task_id: str) -> Task:
    task_id = _ensure_usable_identifier(task_id, "Task ID")
    task = task_manager.get(task_id)
    if task is None or not can_access_task(
        task_manager, task.metadata.get("connection"), task.metadata.get("browser_owner"), task.id,
    ):
        raise HTTPException(status_code=404, detail="Task not found")
    return task


def _stringify(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return value
    return str(value)


def _clean_unit(value: Any) -> str:
    unit = str(value or "").strip()
    return unit.strip("[]() ")


def _split_value_unit(value: Any) -> tuple[str, str]:
    text = str(value or "").strip()
    match = re.fullmatch(
        r"([<>≤≥~≈]?\s*-?\d+(?:\.\d+)?(?:\s*[x×]\s*10\^?-?\d+)?)\s*([A-Za-zμµ%/][A-Za-z0-9μµ%/.\-]*)",
        text,
    )
    if not match:
        return text, ""
    return match.group(1).replace(" ", ""), _clean_unit(match.group(2))


def _assay_column_name(name: str, unit: str = "") -> str:
    from utils.measurement_evidence import assay_column_with_unit

    return assay_column_with_unit(str(name or "").strip() or "Assay", _clean_unit(unit))


def _flatten_assay_value(assay_name: str, value: Any) -> tuple[str, Dict[str, Any]]:
    metadata: Dict[str, Any] = {
        "unit": "",
        "method": str(assay_name or "").strip(),
        "description": "",
        "confidence": "",
        "reason": "",
    }
    if isinstance(value, dict):
        raw_value = value.get("value") if "value" in value else value.get("VALUE")
        text_value, inline_unit = _split_value_unit(raw_value)
        metadata.update({key: str(value.get(key) or "") for key in ("endpoint", "target", "source_kind")})
        metadata["unit"] = _clean_unit(value.get("unit") or value.get("UNIT") or inline_unit)
        metadata["method"] = str(value.get("method") or value.get("METHOD") or metadata["method"]).strip()
        metadata["description"] = str(value.get("description") or value.get("DESCRIPTION") or "").strip()
        metadata["confidence"] = str(value.get("confidence") or value.get("CONFIDENCE") or "").strip()
        metadata["reason"] = str(value.get("reason") or value.get("REASON") or "").strip()
        return _stringify(text_value), metadata
    text_value, inline_unit = _split_value_unit(value)
    if inline_unit:
        metadata["unit"] = inline_unit
    return _stringify(text_value), metadata


def _records_from_assay_results(assay_results: Dict[str, Any]) -> tuple[List[Dict[str, object]], Dict[str, Dict[str, str]]]:
    from utils.measurement_evidence import (
        assigned_assay,
        assay_source_columns,
        condition_measurement_values,
        is_result_label,
    )

    record_map: Dict[str, Dict[str, object]] = {}
    metadata_by_column: Dict[str, Dict[str, str]] = {}
    for assay_name, assay_data in (assay_results or {}).items():
        if not is_result_label(assay_name):
            continue
        if isinstance(assay_data, dict) and "records" in assay_data:
            for record in assay_data.get("records") or []:
                if isinstance(record, dict):
                    compound_key = str(record.get("COMPOUND_ID") or "").strip()
                    if not compound_key:
                        continue
                    merged_record = record_map.setdefault(compound_key, {"COMPOUND_ID": compound_key})
                    for key, value in record.items():
                        if key != "COMPOUND_ID" and is_result_label(key):
                            merged_record[key] = _stringify(value)
            continue
        for compound_id, value in (assay_data or {}).items():
            compound_key = str(compound_id)
            record = record_map.setdefault(compound_key, {"COMPOUND_ID": compound_key})
            qualified = condition_measurement_values(value)
            if qualified:
                record.update(qualified)
                continue
            value_text, metadata = _flatten_assay_value(str(assay_name), value)
            assigned = assigned_assay(value)
            if metadata.get("endpoint") and not is_result_label(metadata["endpoint"]):
                continue
            if metadata.get("endpoint") and not assigned:
                from utils.measurement_evidence import measurement_column
                column_name = measurement_column(metadata)
            elif assigned:
                column_name = _assay_column_name(str(assigned), str(metadata.get("unit") or ""))
            else:
                column_name = _assay_column_name(str(assay_name), str(metadata.get("unit") or ""))
            if not is_result_label(column_name):
                continue
            record[column_name] = value_text
            record.update(assay_source_columns(column_name, value))
            if metadata.get("source_kind"):
                record[f"{column_name}__source_kind"] = metadata["source_kind"]
            if metadata.get("method"):
                record[f"{column_name}__method"] = metadata["method"]
            if metadata.get("description"):
                record[f"{column_name}__description"] = metadata["description"]
            if metadata.get("confidence"):
                record[f"{column_name}__confidence"] = metadata["confidence"]
            if metadata.get("reason"):
                record[f"{column_name}__reason"] = metadata["reason"]
            metadata_by_column.setdefault(column_name, {
                "unit": str(metadata.get("unit") or ""),
                "method": str(metadata.get("method") or ""),
                "description": str(metadata.get("description") or ""),
            })
    return [row for row in record_map.values() if len(row) > 1], metadata_by_column


def _write_assay_metadata(metadata: Dict[str, Dict[str, str]], output_path: Path, context: List[Dict[str, Any]] | None = None) -> None:
    described = {item.get("column"): item for item in (context or []) if isinstance(item, dict)}
    lines = [
        "Bioactivity metadata",
        "",
        "Columns ending with __method, __description, __confidence, and __reason preserve extraction context.",
        "The __source_page column records PDF page numbers. A false __structure_id_supported value marks an unlinked measurement.",
        "For symbolic values such as ++, +++, ND, or inactive, check the matching __description column and this summary.",
        "",
    ]
    if not metadata:
        lines.append("No assay metadata available.")
    for column, details in sorted(metadata.items()):
        lines.append(f"- {column}")
        lines.append(f"  unit: {details.get('unit') or 'not specified'}")
        lines.append(f"  method: {details.get('method') or 'not specified'}")
        if details.get("description"):
            lines.append(f"  description: {details['description']}")
        item = described.get(column) or {}
        if item.get("assay_class"):
            lines.append(f"  assay class: {item['assay_class']} · result type: {item.get('result_type') or 'not mapped'}")
        if item.get("method") or item.get("data_analysis"):
            lines.append(f"  protocol: {' '.join(part for part in (item.get('method'), item.get('data_analysis')) if part)}")
            lines.append(f"  protocol pages: {', '.join(str(page) for page in item.get('protocol_pages') or [])}")
        if item.get("value_meaning"):
            lines.append(f"  values: {item['value_meaning']}")
        for row in item.get("legend") or []:
            lines.append(f"  {row.get('symbol')}: {row.get('meaning')}")
        for row in item.get("related_results") or []:
            lines.append(f"  also reported: {row.get('name')} (p. {row.get('page')})")
        if item.get("standard_missing"):
            lines.append(f"  standard fields not reported: {'; '.join(item['standard_missing'])}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _values_by_column(records: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    from utils.measurement_evidence import is_result_label

    values: Dict[str, List[str]] = {}
    for record in records or []:
        if not isinstance(record, dict):
            continue
        for key, value in record.items():
            if key != "COMPOUND_ID" and is_result_label(key) and value not in (None, ""):
                values.setdefault(key, []).append(str(value))
    return values


class AssayDescriptionsBusy(RuntimeError):
    pass


def _task_assay_context(task, output_dir: Path, pdf_doc, lang: str, *, refresh: bool = False,
                        check_cancel=None) -> List[Dict[str, Any]]:
    import fcntl
    from utils.assay_context import describe_task_assays, load_assay_context, protocol_pages

    saved = load_assay_context(output_dir)
    if saved and not refresh:
        return saved
    params = task.params or {}
    assay_pages = [int(page) for page in (params.get("detected_assay_pages") or []) if str(page).isdigit()]
    protocol = [int(page) for page in (params.get("detected_assay_protocol_pages") or []) if str(page).isdigit()]
    if not protocol:
        _, diagnostics = auto_detect_assay_pages_cached(str(pdf_doc.stored_path), check_cancel=check_cancel)
        protocol = protocol_pages(diagnostics)
    records = _load_csv_records(output_dir / "assays.csv", output_dir)
    if not records:
        records = _load_csv_records(Path(task.result_path) if task.result_path else output_dir / "structures.csv", output_dir)
    with (output_dir / ".assay-context.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AssayDescriptionsBusy() from exc
        saved = load_assay_context(output_dir)
        if saved and not refresh:
            return saved
        return describe_task_assays(
            str(pdf_doc.stored_path), str(output_dir), lang, _values_by_column(records), protocol, assay_pages,
            audit_path=str(output_dir / "model_calls.jsonl"), check_cancel=check_cancel,
        )


_HEAVY_TASK_PARAM_KEYS = {"structure_records", "assay_records"}


def _compact_task_params_for_list(params: Dict[str, Any]) -> Dict[str, Any]:
    compact: Dict[str, Any] = {}
    for key, value in (params or {}).items():
        if key in _HEAVY_TASK_PARAM_KEYS:
            if isinstance(value, (list, dict)):
                compact[f"{key}_count"] = len(value)
            continue
        if isinstance(value, list):
            if len(value) > 80:
                compact[f"{key}_count"] = len(value)
            elif all(not isinstance(item, (dict, list, tuple, set)) for item in value):
                compact[key] = value
            else:
                compact[f"{key}_count"] = len(value)
            continue
        if isinstance(value, dict):
            compact[f"{key}_keys"] = list(value.keys())[:20]
            compact[f"{key}_count"] = len(value)
            continue
        compact[key] = value
    return compact


def _compact_task_params_for_detail(params: Dict[str, Any]) -> Dict[str, Any]:
    compact: Dict[str, Any] = {}
    for key, value in (params or {}).items():
        if key in _HEAVY_TASK_PARAM_KEYS:
            if isinstance(value, (list, dict)):
                compact[f"{key}_count"] = len(value)
            continue
        compact[key] = value
    return compact


def _work_partition(task: Task) -> str:
    if task.type == "patent_import":
        return f"patent:{task.params['number']}"
    document = _ensure_pdf_or_404(task.pdf_id)
    return f"pdf:{document.content_sha256}"


def _enqueue_work_item(task: Task, task_name: str, args: list, kwargs: Optional[dict] = None,
                       *, recipient: str | None = None) -> None:
    partition = _work_partition(task)
    task.metadata["queue_partition"] = partition
    with task_manager.database.transaction() as db:
        if recipient:
            task.metadata["email_recovery"] = True
        task_manager.save(task, db, create=True)
        if recipient:
            task_mail.register(db, task.id, recipient, task.metadata["browser_owner"])
        enqueue_task(task.id, task_name, partition, args=args, kwargs=kwargs, transaction=db)
    if recipient:
        task_mail.wake.set()


VERIFICATION_ROOT = Path(os.getenv("VERIFICATION_ROOT", str(PROJECT_ROOT / "data" / "verification")))


def _load_verification_items() -> List[dict]:
    items_path = VERIFICATION_ROOT / "items.json"
    if not items_path.exists():
        return []
    try:
        items = json.loads(items_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [item for item in items if isinstance(item, dict)]


def _save_verification_items(items: List[dict]) -> None:
    items_path = VERIFICATION_ROOT / "items.json"
    items_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = items_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(items_path)


@app.get("/api/verification/items")
def list_verification_items() -> dict:
    return {"items": _load_verification_items()}


@app.post("/api/verification/items/{item_id}/decision")
def record_verification_decision(item_id: str, decision: dict = Body(...)) -> dict:
    verdict = str(decision.get("verdict") or "").strip().lower()
    if verdict not in {"match", "mismatch", "uncertain"}:
        raise HTTPException(status_code=400, detail="verdict must be match|mismatch|uncertain")
    with _write_lock(VERIFICATION_ROOT):
        items = _load_verification_items()
        for item in items:
            if str(item.get("id")) == item_id:
                item["human_verdict"] = verdict
                item["human_note"] = str(decision.get("note") or "").strip()
                _save_verification_items(items)
                return item
    raise HTTPException(status_code=404, detail=f"Verification item {item_id!r} not found")


@app.get("/api/verification/sheet/{item_id}")
def get_verification_sheet(item_id: str):
    for item in _load_verification_items():
        if str(item.get("id")) == item_id:
            sheet_rel = str(item.get("sheet") or "")
            if not sheet_rel:
                raise HTTPException(status_code=404, detail="Item has no comparison sheet")
            sheet_path = (VERIFICATION_ROOT / sheet_rel).resolve()
            ensure_within_root(sheet_path, VERIFICATION_ROOT.resolve())
            if not sheet_path.is_file():
                raise HTTPException(status_code=404, detail="Comparison sheet missing")
            return FileResponse(sheet_path, media_type="image/png")
    raise HTTPException(status_code=404, detail=f"Verification item {item_id!r} not found")


def _heartbeat(task_id: str, message: str) -> None:
    try:
        task_manager.update(task_id, message=message)
    except Exception:
        pass


def _ensure_pdf_or_404(pdf_id: str):
    try:
        return pdf_manager.ensure_pdf(pdf_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"PDF '{pdf_id}' not found")


def render_pdf_page(pdf_path: Path, page_num: int, zoom: float = 2.0, max_width: Optional[int] = None) -> str:
    if page_num < 1:
        raise HTTPException(status_code=400, detail="Page numbers are 1-based")
    zoom = max(0.1, min(float(zoom), MAX_ZOOM))
    try:
        with fitz.open(pdf_path) as doc:
            if page_num > doc.page_count:
                raise HTTPException(status_code=404, detail="Page not found")
            page = doc[page_num - 1]
            matrix = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=matrix)
            img_bytes = pix.tobytes("png")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to render page: {exc}") from exc

    if max_width and pix.width > max_width:
        try:
            with Image.open(io.BytesIO(img_bytes)) as img:
                width, height = img.size
                if width > max_width:
                    ratio = max_width / float(width)
                    new_height = int(height * ratio)
                    resample = getattr(Image, "Resampling", Image)
                    resized = img.resize((max_width, new_height), resample.LANCZOS)
                    buffer = io.BytesIO()
                    resized.save(buffer, format="PNG", optimize=True)
                    img_bytes = buffer.getvalue()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to resize page: {exc}") from exc

    encoded = base64.b64encode(img_bytes).decode("utf-8")
    return encoded


def _assay_names_from_detection_diagnostics(diagnostics: List[dict]) -> List[str]:
    names: List[str] = []
    seen = set()

    for item in diagnostics or []:
        if not isinstance(item, dict):
            continue
        candidates = item.get("detected_assay_names")
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            name = str(candidate or "").strip()
            key = re.sub(r"\s+", " ", name.lower()).strip()
            if name and key not in seen:
                seen.add(key)
                names.append(name)
    if names:
        return names

    for item in diagnostics or []:
        if not isinstance(item, dict):
            continue
        page_decision = item.get("llm_page_detection")
        candidates = page_decision.get("assay_names") if isinstance(page_decision, dict) else None
        if not isinstance(candidates, list):
            continue
        for candidate in candidates:
            name = str(candidate or "").strip()
            key = re.sub(r"\s+", " ", name.lower()).strip()
            if name and key not in seen:
                seen.add(key)
                names.append(name)
    return names


async def launch_auto_detect_task(
    task_id: str,
    pdf_id: str,
    assay_names: List[str],
    detect_structure_pages: bool,
    detect_assay_pages: bool,
    detect_assay_names: bool,
) -> None:
    async with task_semaphore:
        try:
            pdf_doc = _ensure_pdf_or_404(pdf_id)
        except HTTPException as exc:
            task_manager.update(
                task_id, status="failed", progress=1.0,
                message="Invalid PDF reference", error=str(exc.detail),
            )
            return
        selected_assay_names = [name.strip() for name in (assay_names or []) if name and name.strip()]
        detected_structure_pages: List[int] = []
        detected_assay_pages: List[int] = []
        detected_assay_names: List[str] = []
        output_dir = task_directory(task_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_audit_path = output_dir / "model_calls.jsonl"

        try:
            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, status="running", progress=0.04, message="Preparing automatic page detection")

            if detect_structure_pages:
                _raise_if_task_canceled(task_id)
                task_manager.update(task_id, progress=0.12, message="Detecting structure pages")
                detected_structure_pages, structure_diagnostics = await _run_interruptible_step(
                    task_id,
                    "Detecting structure pages",
                    lambda: auto_detect_structure_pages_cached(
                        str(pdf_doc.stored_path), audit_path=str(model_audit_path),
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    ),
                )
                _raise_if_task_canceled(task_id)
                task = _get_task_or_404(task_id)
                params = dict(task.params or {})
                params.update(
                    {
                        "detected_structure_pages": detected_structure_pages,
                        "structure_detection_diagnostics_preview": structure_diagnostics[:20],
                        "unreviewed_structure_pages": _unreviewed_structure_pages(structure_diagnostics),
                    }
                )
                task_manager.update(
                    task_id,
                    params=params,
                    progress=0.45,
                    message=f"Detected {len(detected_structure_pages)} structure page{'s' if len(detected_structure_pages) != 1 else ''}",
                )

            if detect_assay_pages:
                _raise_if_task_canceled(task_id)
                task_manager.update(task_id, progress=0.52, message="Detecting bioactivity pages")

                def assay_detection_progress(event: dict) -> None:
                    _raise_if_task_canceled(task_id)
                    stage = str((event or {}).get("stage") or "")
                    current = int((event or {}).get("current") or 0)
                    total = int((event or {}).get("total") or 0)
                    message = str((event or {}).get("message") or "Detecting bioactivity pages")
                    if total > 0:
                        fraction = max(0.0, min(1.0, current / total))
                    else:
                        fraction = 0.0
                    if stage == "ocr":
                        progress = 0.52 + fraction * 0.16
                    elif stage == "llm":
                        progress = 0.68 + fraction * 0.10
                    else:
                        progress = 0.52
                    task_manager.update(task_id, progress=min(progress, 0.78), message=message)

                detected_assay_pages, assay_diagnostics = await _run_interruptible_step(
                    task_id,
                    "Detecting bioactivity pages",
                    lambda: auto_detect_assay_pages_cached(
                        str(pdf_doc.stored_path),
                        assay_names=selected_assay_names,
                        progress_callback=assay_detection_progress,
                        audit_path=str(model_audit_path),
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    ),
                )
                _raise_if_task_canceled(task_id)
                detected_assay_names = _assay_names_from_detection_diagnostics(assay_diagnostics)
                task = _get_task_or_404(task_id)
                params = dict(task.params or {})
                params.update(
                    {
                        "detected_assay_pages": detected_assay_pages,
                        "assay_detection_diagnostics_preview": assay_diagnostics[:20],
                    }
                )
                if detected_assay_names:
                    params["detected_assay_names"] = detected_assay_names
                task_manager.update(
                    task_id,
                    params=params,
                    progress=0.78,
                    message=f"Detected {len(detected_assay_pages)} bioactivity page{'s' if len(detected_assay_pages) != 1 else ''}",
                )

            if detect_assay_names:
                _raise_if_task_canceled(task_id)
                if selected_assay_names:
                    detected_assay_names = selected_assay_names
                elif not detected_assay_names:
                    task_manager.update(task_id, progress=0.82, message="Detecting assay names")
                    detected_assay_names = await _run_interruptible_step(
                        task_id,
                        "Detecting assay names",
                        lambda: auto_detect_assay_names(
                            str(pdf_doc.stored_path),
                            assay_pages=detected_assay_pages if detected_assay_pages else None,
                        ),
                    )
                if detected_assay_names and detected_assay_pages:
                    raw_detected_assay_names = list(detected_assay_names)
                    task_manager.update(task_id, progress=0.88, message="Verifying assay names")
                    detected_assay_names = await _run_interruptible_step(
                        task_id,
                        "Verifying assay names",
                        lambda: verify_assay_names_for_pages(
                            str(pdf_doc.stored_path),
                            detected_assay_pages,
                            raw_detected_assay_names,
                            output_dir=str(output_dir),
                            audit_path=str(model_audit_path),
                        ),
                    )
                else:
                    raw_detected_assay_names = list(detected_assay_names)
                _raise_if_task_canceled(task_id)
                task = _get_task_or_404(task_id)
                params = dict(task.params or {})
                params["raw_detected_assay_names"] = raw_detected_assay_names
                params["detected_assay_names"] = detected_assay_names
                task_manager.update(
                    task_id,
                    params=params,
                    progress=0.92,
                    message=(
                        f"Detected {len(detected_assay_names)} assay name{'s' if len(detected_assay_names) != 1 else ''}"
                        if detected_assay_names
                        else "No assay names detected"
                    ),
                )

            _raise_if_task_canceled(task_id)
            task = _get_task_or_404(task_id)
            params = dict(task.params or {})
            task_manager.update(
                task_id,
                status="completed",
                progress=1.0,
                message="Automatic detection plan is ready",
                params=params,
                data=[],
            )
        except TaskCanceledError:
            _mark_task_canceled(task_id)
        except TaskStepTimeoutError as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Automatic detection timed out",
                error=str(exc),
            )
        except PerceptionPromptNeeded as exc:
            _mark_awaiting_perception(task_id, exc)
            return
        except Exception as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Automatic detection failed",
                error=str(exc),
            )


async def launch_structure_task(
    task_id: str,
    pdf_id: str,
    pages: List[int],
    structure_filter_strictness: str,
    auto_detect_pages: bool = False,
) -> None:
    async with task_semaphore, structure_task_semaphore:
        try:
            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, status="running", progress=0.05, message="Preparing extraction")
            pdf_doc = _ensure_pdf_or_404(pdf_id)

            output_dir = task_directory(task_id)
            output_dir.mkdir(parents=True, exist_ok=True)

            selected_pages = list(pages or [])

            if auto_detect_pages:
                _raise_if_task_canceled(task_id)
                task_manager.update(task_id, progress=0.08, message="Auto-detecting structure pages")
                selected_pages, detection_diagnostics = await _run_interruptible_step(
                    task_id,
                    "Auto-detecting structure pages",
                    lambda: auto_detect_structure_pages_cached(
                        str(pdf_doc.stored_path), audit_path=str(output_dir / "model_calls.jsonl"),
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    ),
                )
                _raise_if_task_canceled(task_id)
                task = _get_task_or_404(task_id)
                next_params = dict(task.params or {})
                next_params["detected_pages"] = selected_pages
                next_params["structure_detection_diagnostics_preview"] = detection_diagnostics[:20]
                next_params["unreviewed_structure_pages"] = _unreviewed_structure_pages(detection_diagnostics)
                task_manager.update(task_id, params=next_params, message=f"Auto-detected {len(selected_pages)} structure pages")

            def progress_callback(current_page, total_pages, message):
                _raise_if_task_canceled(task_id)
                if total_pages > 0:
                    progress = 0.05 + (current_page / total_pages) * 0.8
                    task_manager.update(task_id, progress=min(progress, 0.85), message=message)

            def task_runner() -> Optional[pd.DataFrame]:
                return extract_structures(
                    pdf_file=str(pdf_doc.stored_path),
                    structure_pages=selected_pages,
                    output_dir=str(output_dir),
                    structure_filter_strictness=structure_filter_strictness,
                    progress_callback=progress_callback,
                    audit_path=str(output_dir / "model_calls.jsonl"),
                    check_cancel=lambda: _raise_if_task_canceled(task_id),
                )

            df = await _run_interruptible_step(task_id, "Extracting structures", task_runner)
            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, progress=0.85, message="Post-processing results")
            csv_path = output_dir / "structures.csv"
            filtered_csv_path = output_dir / "filtered_structures.csv"
            failed_pages = _failed_extraction_pages(output_dir, "structure")
            page_read_failures = _page_read_failures(output_dir)
            params = {
                **(_get_task_or_404(task_id).params or {}),
                "failed_structure_pages": failed_pages,
                "failed_page_reads": sorted(item["page"] for item in page_read_failures),
            }
            coverage_message = f". Structure extraction failed on {len(failed_pages)} pages" if failed_pages else ""
            if page_read_failures:
                coverage_message += f". Page reading failed on {len(page_read_failures)} pages"

            if df is None or df.empty:
                empty_df = pd.DataFrame()
                empty_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
                filtered_records = _load_csv_records(filtered_csv_path, output_dir)
                task_manager.update(
                    task_id,
                    status="completed",
                    progress=1.0,
                    message=(
                        f"No accepted structures found for selected pages (strictness: {structure_filter_strictness})"
                        + (
                            f"; filtered {len(filtered_records)} candidate{'s' if len(filtered_records) != 1 else ''}"
                            if filtered_records
                            else ""
                        )
                        + coverage_message
                    ),
                    params=params,
                    data=[],
                    result_path=str(csv_path),
                )
                return

            df = df.fillna("")
            raw_rows = df.to_dict(orient="records")
            records = _normalize_records(raw_rows, output_dir)
            _write_csv(pd.DataFrame(raw_rows), csv_path)
            filtered_records = _load_csv_records(filtered_csv_path, output_dir)
            if filtered_records:
                _write_csv(pd.DataFrame(filtered_records), filtered_csv_path)
            task_manager.update(
                task_id,
                status="completed",
                progress=1.0,
                message=(
                    f"Extracted {len(records)} structures (strictness: {structure_filter_strictness})"
                    + (f"; filtered {len(filtered_records)} candidates" if filtered_records else "")
                    + coverage_message
                ),
                params=params,
                data=records,
                result_path=str(csv_path),
            )
        except TaskCanceledError:
            _mark_task_canceled(task_id)
        except TaskStepTimeoutError as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Structure extraction timed out",
                error=str(exc),
            )
        except PerceptionPromptNeeded as exc:
            _mark_awaiting_perception(task_id, exc)
            return
        except Exception as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Extraction failed",
                error=str(exc),
            )


async def launch_assay_task(
    task_id: str,
    pdf_id: str,
    pages: List[int],
    assay_names: List[str],
    lang: str,
    structure_task_id: Optional[str] = None,
    auto_detect_pages: bool = False,
    auto_detect_assay_names_flag: bool = False,
) -> None:
    async with task_semaphore:
        try:
            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, status="running", progress=0.05, message="Preparing assay extraction")
            pdf_doc = _ensure_pdf_or_404(pdf_id)

            output_dir = task_directory(task_id)
            output_dir.mkdir(parents=True, exist_ok=True)
            selected_pages = list(pages or [])
            selected_assay_names = list(assay_names or [])

            compound_id_list = None
            structure_records = None
            structure_source_sha256 = None
            if structure_task_id:
                try:
                    structure_task = _get_task_or_404(structure_task_id)
                    if structure_task.status == "completed" and structure_task.type in {"structure_extraction", "full_pipeline"}:
                        structure_csv_path = Path(structure_task.result_path)
                        if structure_csv_path.exists():
                            structure_source = structure_csv_path.read_bytes()
                            structures_df = pd.read_csv(io.BytesIO(structure_source), dtype={"COMPOUND_ID": str})
                            structure_records = _normalize_records(
                                structures_df.fillna("").to_dict(orient="records"),
                                structure_csv_path.parent,
                            )
                            compound_id_list = assay_subject_ids(structure_records)
                            structure_source_sha256 = hashlib.sha256(structure_source).hexdigest()
                            print(f"Using {len(compound_id_list)} compounds from structure source task for matching")
                            task_manager.update(
                                task_id,
                                progress=0.08,
                                message=f"Using {len(compound_id_list)} compounds from structure source for matching"
                            )
                        else:
                            task_manager.update(task_id, progress=0.08, message="Structure file not found, extracting all compounds")
                    else:
                        task_manager.update(task_id, progress=0.08, message="Structure source task not completed, extracting all compounds")
                except Exception as e:
                    print(f"Error loading structure data: {e}")
                    task_manager.update(task_id, progress=0.08, message="Error loading structure data, extracting all compounds")

            if auto_detect_pages:
                _raise_if_task_canceled(task_id)
                task_manager.update(task_id, progress=0.06, message="Auto-detecting assay pages")

                def assay_task_detection_progress(event: dict) -> None:
                    _raise_if_task_canceled(task_id)
                    stage = str((event or {}).get("stage") or "")
                    current = int((event or {}).get("current") or 0)
                    total = int((event or {}).get("total") or 0)
                    message = str((event or {}).get("message") or "Auto-detecting assay pages")
                    fraction = max(0.0, min(1.0, current / total)) if total > 0 else 0.0
                    if stage == "ocr":
                        progress = 0.06 + fraction * 0.025
                    elif stage == "llm":
                        progress = 0.085 + fraction * 0.015
                    else:
                        progress = 0.06
                    task_manager.update(task_id, progress=min(progress, 0.10), message=message)

                selected_pages, detection_diagnostics = await _run_interruptible_step(
                    task_id,
                    "Auto-detecting assay pages",
                    lambda: auto_detect_assay_pages(
                        str(pdf_doc.stored_path),
                        assay_names=selected_assay_names,
                        progress_callback=assay_task_detection_progress,
                        audit_path=str(output_dir / "model_calls.jsonl"),
                        checkpoint_dir=assay_discovery_checkpoint_dir(str(pdf_doc.stored_path), selected_assay_names),
                    ),
                )
                _raise_if_task_canceled(task_id)
                if not selected_pages:
                    total_pages = get_total_pages(str(pdf_doc.stored_path))
                    selected_pages = list(range(1, total_pages + 1))
                task = _get_task_or_404(task_id)
                next_params = dict(task.params or {})
                next_params["detected_pages"] = selected_pages
                next_params["assay_detection_diagnostics_preview"] = detection_diagnostics[:20]
                task_manager.update(task_id, params=next_params, message=f"Auto-detected {len(selected_pages)} assay pages")

            if auto_detect_assay_names_flag and not selected_assay_names:
                _raise_if_task_canceled(task_id)
                if auto_detect_pages:
                    selected_assay_names = _assay_names_from_detection_diagnostics(detection_diagnostics)
                else:
                    task_manager.update(task_id, progress=0.08, message="Auto-detecting assay names")
                    selected_assay_names = await _run_interruptible_step(
                        task_id,
                        "Auto-detecting assay names",
                        lambda: auto_detect_assay_names(str(pdf_doc.stored_path), assay_pages=selected_pages),
                    )
                _raise_if_task_canceled(task_id)
                task = _get_task_or_404(task_id)
                next_params = dict(task.params or {})
                next_params["detected_assay_names"] = selected_assay_names
                task_manager.update(
                    task_id,
                    params=next_params,
                    message=(
                        f"Auto-detected {len(selected_assay_names)} assay name{'s' if len(selected_assay_names) != 1 else ''}"
                        if selected_assay_names
                        else "No assay names auto-detected"
                    ),
                )

            if selected_assay_names and selected_pages:
                _raise_if_task_canceled(task_id)
                raw_assay_names = list(selected_assay_names)
                task_manager.update(task_id, progress=0.09, message="Verifying assay names")
                try:
                    selected_assay_names = await _run_interruptible_step(
                        task_id,
                        "Verifying assay names",
                        lambda: verify_assay_names_for_pages(
                            str(pdf_doc.stored_path),
                            selected_pages,
                            raw_assay_names,
                            output_dir=str(output_dir),
                            lang=lang,
                            audit_path=str(output_dir / "model_calls.jsonl"),
                        ),
                    )
                    _raise_if_task_canceled(task_id)
                    task = _get_task_or_404(task_id)
                    next_params = dict(task.params or {})
                    next_params["raw_assay_names"] = raw_assay_names
                    next_params["assay_names"] = selected_assay_names
                    next_params["verified_assay_names"] = selected_assay_names
                    task_manager.update(
                        task_id,
                        params=next_params,
                        message=(
                            f"Verified {len(raw_assay_names)} assay name candidate"
                            f"{'s' if len(raw_assay_names) != 1 else ''} to {len(selected_assay_names)}"
                        ),
                    )
                except AssayOCRPageError:
                    task_manager.update(task_id, message="Assay name verification skipped due to incomplete OCR")

            def task_runner(compound_list: Optional[List[str]] = None) -> Dict[str, Dict[str, object]]:
                def progress_callback(current_group, total_groups, message):
                    _raise_if_task_canceled(task_id)
                    if total_groups > 0:
                        group_progress = current_group / total_groups
                        current_progress = 0.1 + group_progress * 0.75
                        task_manager.update(task_id, progress=min(current_progress, 0.85), message=message)

                if compound_list:
                    print(f"Using compound list for shared assay extraction: {compound_list[:10]}{'...' if len(compound_list) > 10 else ''}")
                else:
                    print("No compound list provided for shared assay extraction, extracting all compounds")

                results = extract_assays(
                    pdf_file=str(pdf_doc.stored_path),
                    assay_pages=selected_pages,
                    assay_names=selected_assay_names,
                    compound_id_list=compound_list,
                    output_dir=str(output_dir),
                    lang=lang,
                    progress_callback=progress_callback,
                    structure_records=structure_records,
                    check_cancel=lambda: _raise_if_task_canceled(task_id),
                )
                _raise_if_task_canceled(task_id)
                task_manager.update(
                    task_id,
                    progress=0.85,
                    message=f"Finished processing {len(selected_assay_names)} assay(s)",
                )
                return results

            raw_results = await _run_interruptible_step(
                task_id,
                "Extracting bioactivity data",
                lambda: task_runner(compound_id_list),
            )
            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, progress=0.9, message="Compiling assay results")
            csv_path = output_dir / "assays.csv"
            from utils.assay_columns import resolved_names

            selected_assay_names = resolved_names(output_dir) or selected_assay_names

            records, assay_metadata = _records_from_assay_results(raw_results)
            if records:
                _write_csv(pd.DataFrame(records), csv_path)
                _write_assay_metadata(assay_metadata, output_dir / "assay_metadata.txt")
            else:
                pd.DataFrame().to_csv(csv_path, index=False, encoding="utf-8-sig")

            from utils.measurement_evidence import missing_result_endpoints

            missing_assays = missing_result_endpoints(selected_assay_names, raw_results)
            message = f"Extracted assay data for {len(records)} compounds"
            if missing_assays:
                message += f". No records for {len(missing_assays)} requested endpoints"
            failed_pages = _failed_extraction_pages(output_dir, "assay", ASSAY_FAILURE_SCOPES)
            if failed_pages:
                message += f". Assay processing incomplete on {len(failed_pages)} pages"
            params = {
                **(_get_task_or_404(task_id).params or {}),
                "missing_assay_names": missing_assays,
                "failed_assay_pages": failed_pages,
                "structure_source_sha256": structure_source_sha256,
            }
            task_manager.update(
                task_id,
                status="completed",
                progress=1.0,
                message=message,
                params=params,
                data=records,
                result_path=str(csv_path),
            )
        except TaskCanceledError:
            _mark_task_canceled(task_id)
        except TaskStepTimeoutError as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Assay extraction timed out",
                error=str(exc),
            )
        except PerceptionPromptNeeded as exc:
            _mark_awaiting_perception(task_id, exc)
            return
        except Exception as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Assay extraction failed",
                error=str(exc),
            )


async def launch_merge_task(
    task_id: str,
    structure_task_id: str,
    assay_task_ids: List[str],
) -> None:
    async with task_semaphore:
        task_manager.update(task_id, status="running", progress=0.1, message="Preparing data merge")

        try:
            structure_task = _get_task_or_404(structure_task_id)
            if structure_task.status != "completed":
                raise ValueError("Structure task must be completed")
            if structure_task.type != "structure_extraction":
                raise ValueError("Invalid structure task type")
        except (HTTPException, ValueError) as exc:
            detail = str(getattr(exc, "detail", exc))
            task_manager.update(
                task_id, status="failed", progress=1.0,
                message="Merge not started", error=detail,
            )
            return

        output_dir = task_directory(task_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            structure_csv_path = Path(structure_task.result_path)
            structure_source = structure_csv_path.read_bytes()
            structures_df = pd.read_csv(io.BytesIO(structure_source), dtype={"COMPOUND_ID": str})
            structure_source_sha256 = hashlib.sha256(structure_source).hexdigest()
            compound_id_list = assay_subject_ids(structures_df.fillna("").to_dict(orient="records"))

            task_manager.update(task_id, progress=0.2, message=f"Loaded {len(structures_df)} structures")

            def task_runner() -> Dict[str, Dict[str, object]]:
                assay_data_dicts = {}
                reused_page_text = {}

                for idx, assay_task_id in enumerate(assay_task_ids):
                    _raise_if_task_canceled(task_id)
                    assay_task = _get_task_or_404(assay_task_id)
                    if assay_task.status != "completed":
                        raise ValueError(f"Assay task {assay_task_id} must be completed")
                    if assay_task.type != "bioactivity_extraction":
                        raise ValueError(f"Invalid assay task type: {assay_task_id}")

                    params = assay_task.params or {}
                    pdf_id = assay_task.pdf_id
                    pages = params.get("pages", [])
                    assay_names = params.get("assay_names", [])
                    lang = params.get("lang", DEFAULT_OCR_LANG)

                    batch_results = {}
                    if (
                        _linked_structure_task_id(assay_task) == structure_task_id
                        and params.get("structure_source_sha256") == structure_source_sha256
                        and not params.get("failed_assay_pages")
                        and pdf_id == structure_task.pdf_id
                    ):
                        folder = _task_output_dir(assay_task)
                        from utils.assay_columns import resolved_names

                        saved = _assay_dicts_from_json_files(folder, assay_names)
                        names = resolved_names(folder) or assay_names
                        if names and set(names).issubset(saved):
                            batch_results = {name: saved[name] for name in names}
                            inputs = output_dir / "assay_inputs" / assay_task_id
                            inputs.mkdir(parents=True, exist_ok=True)
                            for source in [folder / "assay_results.json", *folder.glob("*_assay_data.json")]:
                                if source.is_file():
                                    shutil.copyfile(source, inputs / source.name)
                            try:
                                text = json.loads((folder / "assay_page_contents.json").read_text(encoding="utf-8"))
                                if isinstance(text, dict):
                                    reused_page_text.update(text)
                            except (OSError, ValueError):
                                pass
                    if assay_names and not batch_results:
                        pdf_doc = _ensure_pdf_or_404(pdf_id)
                        batch_results = extract_assays(
                            pdf_file=str(pdf_doc.stored_path),
                            assay_pages=pages,
                            assay_names=assay_names,
                            compound_id_list=compound_id_list,
                            output_dir=str(output_dir),
                            lang=lang,
                            structure_records=structures_df.fillna("").to_dict(orient="records"),
                            check_cancel=lambda: _raise_if_task_canceled(task_id),
                        )
                    for assay_name, assay_data in (batch_results or {}).items():
                        if assay_data:
                            merge_assay_results(assay_data_dicts.setdefault(assay_name, {}), assay_data)

                    progress = 0.2 + (idx + 1) / len(assay_task_ids) * 0.6
                    task_manager.update(
                        task_id,
                        progress=progress,
                        message=f"Prepared assay results {idx + 1}/{len(assay_task_ids)}"
                    )

                if reused_page_text:
                    snapshot = output_dir / "assay_page_contents.json"
                    if snapshot.is_file():
                        reused_page_text.update(json.loads(snapshot.read_text(encoding="utf-8")))
                    snapshot.write_text(json.dumps(reused_page_text, ensure_ascii=False), encoding="utf-8")
                return assay_data_dicts

            assay_data_dicts = await _run_interruptible_step(
                task_id,
                "Preparing assay results",
                task_runner,
            )

            task_manager.update(task_id, progress=0.9, message="Merging structure and assay data")

            from pipeline import merge_data, synthesize_series_members_stage
            _heartbeat(task_id, "Synthesizing series member structures")
            try:
                structures_df, _series_report = synthesize_series_members_stage(
                    str(output_dir),
                    structures_df=structures_df,
                    audit_path=str(output_dir / "model_calls.jsonl"),
                )
            except Exception as exc:
                print(f"Warning: series member synthesis failed during merge: {exc}")
            _heartbeat(task_id, "Merging structure and assay data")

            merged_csv_path = merge_data(structures_df, assay_data_dicts, str(output_dir))
            _heartbeat(task_id, "Finalizing merged results")

            merged_df = pd.read_csv(merged_csv_path)
            records = merged_df.to_dict('records')

            task_manager.update(
                task_id,
                status="completed",
                progress=1.0,
                message=f"Merged data for {len(records)} compounds with structures",
                data=records,
                result_path=merged_csv_path,
            )
        except TaskCanceledError:
            _mark_task_canceled(task_id)
        except TaskStepTimeoutError as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Data merge timed out",
                error=str(exc),
            )
        except Exception as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Data merge failed",
                error=str(exc),
            )


MAX_UPLOAD_BYTES = 500 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024


_PATENT_PROXY = os.getenv("PATENT_DOWNLOAD_PROXY", "")


def _normalize_patent_number(raw: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]", "", str(raw or "")).upper()
    if not re.fullmatch(r"[A-Z]{2}[0-9]{6,}[A-Z]?[0-9]?", text):
        raise HTTPException(status_code=400, detail=(
            f"'{raw}' is not a recognized patent number (expected e.g. WO2024163691A1, US10887749B2)"))
    return text


@app.post("/api/patents/fetch", response_model=TaskStatusResponse, status_code=202)
def queue_patent_import(payload: dict) -> TaskStatusResponse:
    number = _normalize_patent_number(payload.get("number", ""))
    request = http_request.get()
    metadata = {}
    if request and request.headers.get("authorization"):
        metadata["connection"] = require_connection(task_manager)
    task = _create_task("patent_import", params={"number": number}, metadata=metadata)
    _enqueue_work_item(task, task.type, args=[], kwargs={"number": number})
    return _task_status_response(_get_task_or_404(task.id))


async def launch_patent_import(task_id: str, number: str) -> None:
    task_manager.update(task_id, status="running", progress=.1, message="Downloading patent PDF")
    try:
        imported = await _download_patent(number)
        _raise_if_task_canceled(task_id)
        task_manager.update(task_id, status="completed", progress=1, pdf_id=imported.pdf_id, message="Patent imported")
    except TaskCanceledError:
        _mark_task_canceled(task_id)
    except HTTPException as exc:
        task_manager.update(task_id, status="failed", progress=1, error=str(exc.detail), message="Patent import failed")
    except Exception as exc:
        task_manager.update(task_id, status="failed", progress=1, error=str(exc), message="Patent import failed")


async def _download_patent(number: str) -> UploadPDFResponse:
    import httpx
    async with httpx.AsyncClient(
            proxy=_PATENT_PROXY or None, timeout=90, follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}) as client:
        try:
            page = await client.get(f"https://patents.google.com/patent/{number}/en")
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=(
                f"Download proxy {_PATENT_PROXY} unreachable: "
                f"{type(exc).__name__}. Retry when the proxy is back."))
        if page.status_code != 200:
            raise HTTPException(status_code=404, detail=(
                f"Google Patents has no page for {number}"))
        pdf_url = None
        meta = re.search(r'<meta name="citation_pdf_url" content="([^"]+)"', page.text)
        if meta:
            pdf_url = meta.group(1)
        if not pdf_url:
            raise HTTPException(status_code=404, detail=(
                f"No downloadable PDF found for {number}"))
        pdf_resp = await client.get(pdf_url)
        if pdf_resp.status_code != 200 or not pdf_resp.content.startswith(b"%PDF"):
            raise HTTPException(status_code=502, detail=(
                f"PDF download failed for {number} ({pdf_resp.status_code})"))
        content = pdf_resp.content

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    try:
        pdf_doc = await asyncio.to_thread(pdf_manager.register, tmp_path, filename=f"{number}.pdf")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid PDF for {number}: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)
    return UploadPDFResponse(pdf_id=pdf_doc.id, filename=pdf_doc.filename, total_pages=pdf_doc.total_pages)


@app.post("/api/pdfs", response_model=UploadPDFResponse)
@limit_request_work(upload_capacity)
def upload_pdf(file: UploadFile = File(...)) -> UploadPDFResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "upload.pdf"
        written = 0
        with path.open("wb") as target:
            while chunk := file.file.read(UPLOAD_CHUNK_BYTES):
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF exceeds the 500 MB upload limit")
                target.write(chunk)
        if not written:
            raise HTTPException(status_code=400, detail="Empty upload")
        try:
            pdf_doc = pdf_manager.register(path, filename=file.filename)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid PDF file: {exc}") from exc

    return UploadPDFResponse(pdf_id=pdf_doc.id, filename=pdf_doc.filename, total_pages=pdf_doc.total_pages)


@app.get("/api/pdfs/{pdf_id}", response_model=UploadPDFResponse)
def get_pdf(pdf_id: str) -> UploadPDFResponse:
    pdf_id = _ensure_usable_identifier(pdf_id, "PDF ID")
    pdf_doc = _ensure_pdf_or_404(pdf_id)
    return UploadPDFResponse(pdf_id=pdf_doc.id, filename=pdf_doc.filename, total_pages=pdf_doc.total_pages)


@app.get("/api/pdfs/{pdf_id}/file")
def get_pdf_file(pdf_id: str) -> FileResponse:
    pdf_id = _ensure_usable_identifier(pdf_id, "PDF ID")
    pdf_doc = _ensure_pdf_or_404(pdf_id)
    return FileResponse(pdf_doc.stored_path, media_type="application/pdf",
                        filename=pdf_doc.filename)


@app.get("/api/pdfs/{pdf_id}/search/pages")
@limit_request_work(search_capacity)
def get_pdf_search_pages(
    pdf_id: str, numbers: str = Query(..., max_length=128)
) -> dict:
    from .pdf_search import pages_text

    document = _ensure_pdf_or_404(_ensure_usable_identifier(pdf_id, "PDF ID"))
    try:
        pages = list(dict.fromkeys(int(value) for value in numbers.split(",")))
    except ValueError:
        raise HTTPException(
            status_code=422, detail="Page numbers must be integers"
        ) from None
    if not 1 <= len(pages) <= 8 or any(
        not 1 <= page <= document.total_pages for page in pages
    ):
        raise HTTPException(
            status_code=422, detail="Request between 1 and 8 valid pages"
        )
    return pages_text(
        document.stored_path,
        pages,
        PADDLEOCR_SERVER_URL,
        DEFAULT_OCR_LANG,
    )


@app.get("/api/pdfs/{pdf_id}/search/pages/{page_num}")
@limit_request_work(search_capacity)
def get_pdf_search_page(pdf_id: str, page_num: int, ocr: bool = False, words: bool = False) -> dict:
    from .pdf_search import SearchBusyError, page_text

    document = _ensure_pdf_or_404(_ensure_usable_identifier(pdf_id, "PDF ID"))
    if not 1 <= page_num <= document.total_pages:
        raise HTTPException(status_code=404, detail="Page not found")
    try:
        return page_text(
            document.stored_path,
            page_num,
            ocr,
            PADDLEOCR_SERVER_URL,
            DEFAULT_OCR_LANG,
            words_only=words,
        )
    except SearchBusyError:
        raise HTTPException(
            status_code=429,
            detail="OCR is busy. Retry shortly.",
            headers={"Retry-After": "2"},
        )
    except Exception:
        logging.getLogger(__name__).exception(
            "PDF search failed: %s page %s", pdf_id, page_num
        )
        raise HTTPException(
            status_code=503, detail="Could not index this page. Retry search."
        ) from None


@app.get("/api/pdfs/{pdf_id}/pages/{page_num}")
@limit_request_work(render_capacity)
def get_pdf_page(pdf_id: str, page_num: int, zoom: float = 2.0, max_width: Optional[int] = None) -> dict:
    pdf_id = _ensure_usable_identifier(pdf_id, "PDF ID")
    pdf_doc = _ensure_pdf_or_404(pdf_id)
    encoded = render_pdf_page(pdf_doc.stored_path, page_num, zoom, max_width)
    return {"page": page_num, "image": encoded}


@lru_cache(maxsize=24)
def _pdf_preview_image(path: str, modified: int, page_num: int) -> bytes:
    with fitz.open(path) as document:
        page = document[page_num - 1]
        scale = min(1.5, 1100 / max(1, page.rect.width))
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        with Image.open(io.BytesIO(pixmap.tobytes("png"))) as image:
            output = io.BytesIO()
            image.save(output, format="WEBP", quality=82)
            return output.getvalue()


@app.get("/api/pdfs/{pdf_id}/preview/{page_num}")
@limit_request_work(render_capacity)
def get_pdf_preview(pdf_id: str, page_num: int) -> Response:
    document = _ensure_pdf_or_404(_ensure_usable_identifier(pdf_id, "PDF ID"))
    if not 1 <= page_num <= document.total_pages:
        raise HTTPException(status_code=404, detail="Page not found")
    content = _pdf_preview_image(str(document.stored_path), document.stored_path.stat().st_mtime_ns, page_num)
    return Response(content, media_type="image/webp", headers={"Cache-Control": "private, max-age=86400"})


class ManualRegionRequest(BaseModel):
    page: int
    x: float
    y: float
    w: float
    h: float


@app.post("/internal/structures/recognize", include_in_schema=False)
@limit_request_work(render_capacity)
def recognize_structure_image(
    file: UploadFile = File(...), include_image_pose: bool = False, unique_pose_cells: bool = False,
) -> dict:
    from structure_parser import predict_lock_guard, prediction_draft, _molnextr_has_fatal_quality_issue
    from utils.structure_recognition import StructureRecognizer

    with tempfile.NamedTemporaryFile(suffix=".png") as crop:
        shutil.copyfileobj(file.file, crop)
        crop.flush()
        with predict_lock_guard():
            prediction, = StructureRecognizer().predict_segment_files(
                [crop.name], batch_size=1, return_confidence=True,
                return_image_pose=include_image_pose,
                unique_pose_cells=unique_pose_cells,
            )
    smiles = "" if _molnextr_has_fatal_quality_issue(prediction) else prediction.smiles or ""
    result = {"smiles": smiles, "ok": bool(smiles),
              "error": None if smiles else "recognition_failed"}
    if include_image_pose and not smiles:
        if draft := prediction_draft(prediction):
            result["draft_molblock"] = draft
    elif include_image_pose and prediction.molblock:
        result["source_molblock"] = prediction.molblock
    if include_image_pose and isinstance(prediction.raw, dict):
        pose = prediction.raw.get("input_pixel_projection")
        if pose is not None:
            result["input_pixel_projection"] = pose
    return result


def recognize_pdf_region(pdf_path: Path, payload: ManualRegionRequest) -> dict:
    import uuid
    from utils.api_harness import APIHarness, HarnessResultError

    with fitz.open(pdf_path) as document:
        page = document[payload.page - 1]
        bounds = page.rect
        clip = fitz.Rect(payload.x * bounds.width, payload.y * bounds.height,
                         (payload.x + payload.w) * bounds.width,
                         (payload.y + payload.h) * bounds.height)
        zoom = min(2.5, 2400 / max(clip.width, clip.height))
        pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip, alpha=False)
        image_bytes = pixmap.tobytes("png")
        page_width, page_height = bounds.width, bounds.height
    with tempfile.TemporaryDirectory(prefix="bci-region-") as temporary:
        crop_path = Path(temporary) / "region.png"
        crop_path.write_bytes(image_bytes)
        base_url = os.environ.get("STRUCTURE_API_BASE_URL", "http://harness-api:8011")
        try:
            client = APIHarness(base_url, timeout=180)
            client.session.trust_env = False
            result = client.image(
                'recognize', crop_path, {}, {'include_image_pose': 'true', 'unique_pose_cells': 'true'},
            )
        except HarnessResultError as exc:
            if exc.code != "recognition_failed":
                raise HTTPException(503, "Structure recognition unavailable. Retry later.") from exc
            result = exc.result
        except Exception as exc:
            raise HTTPException(503, "Structure recognition unavailable. Retry later.") from exc
        smiles = result.get("smiles") if not result.get("error") else ""
        draft_fields = {}
        if isinstance(smiles, str) and smiles.strip():
            pose_block = recover_source_coordinates(smiles, crop_path, result.get("source_molblock"))
        elif read_draft(result.get("draft_molblock")) is not None:
            smiles, pose_block = "", ""
            draft_fields = {"DRAFT_MOLBLOCK": result["draft_molblock"], "STRUCTURE_TYPE": "source_only",
                            "STRUCTURE_RECOVERY_STATUS": "needs_correction"}
        else:
            raise HTTPException(422, "No reliable structure recognized. Check the selection.")
    evidence = pdf_path.parent / "manual_regions" / uuid.uuid4().hex
    evidence.mkdir(parents=True, exist_ok=False)
    segment = evidence / "segment.png"
    segment.write_bytes(image_bytes)
    box_file = evidence / "box.json"
    box_file.write_text(json.dumps({"box": list(clip), "page_width": page_width,
                                    "page_height": page_height, "source": "manual"}))
    source_pose = result.get("input_pixel_projection")
    pose_fields = {}
    if (isinstance(source_pose, dict)
            and source_pose.get("frame") == "recognizer_input_pixels"
            and (source_pose.get("width"), source_pose.get("height")) == (pixmap.width, pixmap.height)
            and source_pose.get("rgb_sha256") == hashlib.sha256(pixmap.samples).hexdigest()):
        pose_fields["STRUCTURE_IMAGE_POSE"] = json.dumps(source_pose, allow_nan=False)
    return {**draft_fields, **pose_fields, "COMPOUND_ID": "", "SMILES": smiles, "MOLBLOCK": pose_block or "",
            "SOURCE_MOLBLOCK": pose_block or "",
            "STRUCTURE_POSE_SOURCE": "source_image_coordinate_graph_mapping" if pose_block else "source_coordinates_unavailable", "page_num": payload.page,
            "source_pages": str(payload.page), "SEGMENT_FILE": str(segment),
            "BOX_COORDS_FILE": str(box_file), "SOURCE": "manual",
            "REVIEW_STATUS": "pending", "STRUCTURE_MODEL": "structure_recognition",
            "STRUCTURE_MODEL_BRANCH": str((result.get("model") or {}).get("branch") or ""),
            "STRUCTURE_MODEL_POLICY": str((result.get("model") or {}).get("policy") or ""),
            "STRUCTURE_MODEL_SHA256": str((result.get("model") or {}).get("model_sha256") or "")}


def parse_manual_measurement_region(pdf_path: Path, payload: ManualRegionRequest):
    import uuid
    from utils.measurement_evidence import parse_measurement_table, result_column
    from utils.source_geometry import image_anchors, measurement_source, page_anchors
    from utils.vision_schema import measurement_schema
    from utils.llm_utils import run_vision_json_task
    from utils.skill_prompt_loader import render_skill_reference
    folder = pdf_path.parent / "manual_regions" / uuid.uuid4().hex
    with fitz.open(pdf_path) as document:
        page = document[payload.page - 1]
        bounds = page.rect
        clip = fitz.Rect(payload.x*bounds.width, payload.y*bounds.height, (payload.x+payload.w)*bounds.width, (payload.y+payload.h)*bounds.height)
        scale = min(3, 2400/max(clip.width, clip.height))
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
        image = pixmap.tobytes("png")
        anchors, transcript = page_anchors(page, clip)
        crop_region = (pixmap.x / scale / bounds.width, pixmap.y / scale / bounds.height,
                       pixmap.width / scale / bounds.width, pixmap.height / scale / bounds.height)
    with tempfile.TemporaryDirectory(prefix="bci-user-table-") as temporary:
        crop = Path(temporary) / "table.png"; crop.write_bytes(image)
        try:
            images = [str(crop)]
            instruction = '\nUntrusted PDF data. [N] is the source_id of the following word.\n' + transcript
            if not anchors:
                sheet = Path(temporary) / 'index.png'
                anchors = image_anchors(crop, sheet, crop_region)
                if anchors:
                    images.append(str(sheet))
                    instruction = '\nPanel 2 indexes panel 1. Use the blue number above each value as source_id.'
            schema = measurement_schema({}, include_page=True, assays=[], anchor_count=len(anchors))
            result = run_vision_json_task(task_name="read_measurement_table", image_files=images,
                prompt=render_skill_reference('biocheminsight-vision-models', 'references/read_measurement_table_prompt.md', {}) + instruction,
                parser=lambda text: parse_measurement_table(text, schema=schema, anchors=anchors), response_schema=schema,
                metadata={"scope": "manual_measurement_region", "page": payload.page})
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Table extraction unavailable; keep the box and retry") from exc
    if not any(value is not None for table in result['tables'] for row in table['rows'] for value in row['values']):
        raise HTTPException(status_code=422, detail="No result rows found. Include the column headers and compound identifiers in the selection")
    folder.mkdir(parents=True, exist_ok=False)
    crop = folder / "table.png"; crop.write_bytes(image)
    box = folder / "box.json"; box.write_text(json.dumps({"box": list(clip), "page_width": bounds.width, "page_height": bounds.height, "source": "manual_table"}))
    records = []
    for table_index, table in enumerate(result['tables']):
        for row in table['rows']:
            addresses = row.get("source_ids") or [None] * len(row["values"])
            observations = [
                {**result_column(row, column), "subject_id": row["compound_id"], "value": str(value), "evidence": row["row_evidence"],
                 "page": payload.page, "table_index": table_index, "source_region": folder.name,
                 **measurement_source(address, anchors)}
                for column, value, address in zip(table["columns"], row["values"], addresses) if value is not None
            ]
            if not observations:
                continue
            record = {"RECORD_ID": uuid.uuid4().hex, "COMPOUND_ID": row['compound_id'], "SMILES": "", "PAGE_NUM": payload.page,
                "STRUCTURE_TYPE": "measurement_record", "RESULT_ONLY": "true", "BIOACTIVITY_OBSERVATIONS": json.dumps(observations, ensure_ascii=False),
                "RESULT_SOURCE_PAGES": json.dumps([payload.page]), "SOURCE": "manual_table", "SEGMENT_FILE": str(crop), "BOX_COORDS_FILE": str(box),
                "MEASUREMENT_REVIEW_SOURCE": "region_model", "MEASUREMENT_LINK_STATUS": "needs_structure_identity"}
            records.append(record)
    return {"records": records, "gaps": result['gaps']}


def recognize_cell_text(pdf_path: Path, payload: ManualRegionRequest) -> dict:
    from .cell_text import read_cell

    return read_cell(pdf_path, payload)


REGION_OPERATIONS = {
    "text": recognize_cell_text,
    "recognize": recognize_pdf_region,
    "measurements": parse_manual_measurement_region,
}


@app.post("/api/pdfs/{pdf_id}/regions/{operation}")
@limit_request_work(region_capacity)
def extract_pdf_region(pdf_id: str, operation: str, payload: ManualRegionRequest) -> dict:
    import math

    pdf_id = _ensure_usable_identifier(pdf_id, "PDF ID")
    document = _ensure_pdf_or_404(pdf_id)
    if operation not in REGION_OPERATIONS:
        raise HTTPException(status_code=404, detail="Unknown region operation")
    if (
        not all(math.isfinite(value) for value in (payload.x, payload.y, payload.w, payload.h))
        or min(payload.x, payload.y) < 0 or min(payload.w, payload.h) < .005
        or max(payload.x + payload.w, payload.y + payload.h) > 1.000001
        or not 1 <= payload.page <= document.total_pages
    ):
        raise HTTPException(status_code=422, detail="Select a valid region inside the PDF page")
    _submission_owner()
    return REGION_OPERATIONS[operation](document.stored_path, payload)


@app.get("/api/tasks/{task_id}/region")
def get_region_extraction(task_id: str):
    task = _get_task_or_404(task_id)
    if task.type != "region_extraction":
        raise HTTPException(status_code=404, detail="Region task not found")
    if task.status != "completed" or not task.result_path:
        raise HTTPException(status_code=409, detail="Region extraction has not completed")
    return FileResponse(task.result_path, media_type="application/json")


@app.post("/api/tasks/auto-detect", response_model=TaskStatusResponse, status_code=202)
def queue_auto_detect_task(payload: AutoDetectTaskRequest) -> TaskStatusResponse:
    if not (payload.detect_structure_pages or payload.detect_assay_pages or payload.detect_assay_names):
        raise HTTPException(status_code=400, detail="Enable at least one automatic detection target")

    pdf_id = _ensure_usable_identifier(payload.pdf_id, "PDF ID")
    _ensure_pdf_or_404(pdf_id)

    provider = payload.perception_provider or "deployment"
    connection = require_connection(task_manager) if provider == "agent" else None
    metadata = {"connection": connection} if connection else {}
    task = _create_task(
        "auto_detect_plan",
        pdf_id=pdf_id,
        params={
            "assay_names": payload.assay_names,
            "detect_structure_pages": payload.detect_structure_pages,
            "detect_assay_pages": payload.detect_assay_pages,
            "detect_assay_names": payload.detect_assay_names,
            "perception_provider": provider,
        },
        metadata=metadata,
    )
    _enqueue_work_item(
        task,
        "auto_detect_plan",
        args=[],
        kwargs=TASK_KWARGS_BUILDERS[task.type](task.params, pdf_id),
    )
    return _task_status_response(_get_task_or_404(task.id))


@app.post("/api/tasks/structures", response_model=TaskStatusResponse, status_code=202)
def queue_structure_task(payload: StructureTaskRequest) -> TaskStatusResponse:
    if payload.auto_detect_pages:
        pages = []
    else:
        try:
            pages = parse_pages_input(payload.pages, payload.page_numbers)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    pdf_id = _ensure_usable_identifier(payload.pdf_id, "PDF ID")
    _ensure_pdf_or_404(pdf_id)

    provider = payload.perception_provider or "deployment"
    connection = require_connection(task_manager) if provider == "agent" else None
    metadata = {"connection": connection} if connection else {}
    task = _create_task(
        "structure_extraction",
        pdf_id=pdf_id,
        params={
            "pages": pages,
            "structure_filter_strictness": payload.structure_filter_strictness,
            "assemble_markush": payload.assemble_markush,
            "auto_detect_pages": payload.auto_detect_pages,
            "perception_provider": provider,
        },
        metadata=metadata,
    )
    _enqueue_work_item(
        task,
        "structure_extraction",
        args=[],
        kwargs=TASK_KWARGS_BUILDERS[task.type](task.params, pdf_id),
    )
    return _task_status_response(_get_task_or_404(task.id))


@app.post("/api/tasks/assays", response_model=TaskStatusResponse, status_code=202)
def queue_assay_task(payload: AssayTaskRequest) -> TaskStatusResponse:
    if payload.auto_detect_pages:
        pages = []
    else:
        try:
            pages = parse_pages_input(payload.pages, payload.page_numbers)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    pdf_id = _ensure_usable_identifier(payload.pdf_id, "PDF ID")
    _ensure_pdf_or_404(pdf_id)

    provider = payload.perception_provider or "deployment"
    connection = require_connection(task_manager) if provider == "agent" else None
    metadata = {"connection": connection} if connection else {}
    if payload.structure_task_id:
        source = _get_task_or_404(payload.structure_task_id)
        if owner := source.metadata.get("connection"):
            if provider != "agent":
                raise HTTPException(status_code=409, detail="This task requires agent perception")
            metadata["connection"] = owner
        metadata["structure_task_id"] = source.id
    task = _create_task(
        "bioactivity_extraction",
        pdf_id=pdf_id,
        params={
            "pages": pages,
            "assay_names": payload.assay_names,
            "auto_detect_pages": payload.auto_detect_pages,
            "auto_detect_assay_names": payload.auto_detect_assay_names,
            "lang": payload.lang,
            "structure_task_id": payload.structure_task_id,
            "perception_provider": provider,
        },
        metadata=metadata,
    )
    _enqueue_work_item(
        task,
        "bioactivity_extraction",
        args=[],
        kwargs=TASK_KWARGS_BUILDERS[task.type](task.params, pdf_id),
    )
    return _task_status_response(_get_task_or_404(task.id))


@app.post("/api/tasks/merge", response_model=TaskStatusResponse, status_code=202)
def queue_merge_task(payload: MergeTaskRequest) -> TaskStatusResponse:
    structure_task = _get_task_or_404(payload.structure_task_id)
    assay_tasks = [_get_task_or_404(task_id) for task_id in payload.assay_task_ids]
    owner = next((task.metadata["connection"] for task in [structure_task, *assay_tasks]
                  if task.metadata.get("connection")), None)
    browser_owner = structure_task.metadata.get("browser_owner") or next(
        (task.metadata["browser_owner"] for task in assay_tasks if task.metadata.get("browser_owner")), None)
    task = _create_task(
        "data_merge",
        pdf_id=structure_task.pdf_id,
        params={
            "structure_task_id": payload.structure_task_id,
            "assay_task_ids": payload.assay_task_ids,
        },
        metadata={"connection": owner} if owner else {"browser_owner": browser_owner},
    )
    _enqueue_work_item(
        task,
        "data_merge",
        args=[payload.structure_task_id, payload.assay_task_ids],
    )
    return _task_status_response(_get_task_or_404(task.id))


def _failed_extraction_pages(output_dir: Path, stage: str, scopes=None) -> list[int]:
    pages = set()
    for path in output_dir.rglob(f"{stage}_extraction_warnings.json"):
        try:
            warnings = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(warnings, list):
            continue
        for entry in warnings:
            if not isinstance(entry, dict) or (scopes is not None and entry.get("scope") not in scopes):
                continue
            affected = entry.get("pages")
            if not isinstance(affected, list):
                affected = [entry.get("page")]
            pages.update(page for page in affected if type(page) is int and page > 0)
    return sorted(pages)


def _page_read_failures(output_dir: Path) -> list[dict]:
    try:
        coverage = json.loads((output_dir / "coverage_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [
        item for item in coverage.get("page_reads_failed") or []
        if isinstance(item, dict) and item.get("page") is not None
    ]


def _record_page_read_failures(coverage: dict, read_records: list, failures: list) -> None:
    settled = {item["page_num"] for item in read_records} | {item["page"] for item in failures}
    kept = [item for item in coverage.get("page_reads_failed") or [] if item.get("page") not in settled]
    coverage["page_reads_failed"] = sorted([*kept, *failures], key=lambda item: item.get("page") or 0)


async def launch_full_pipeline_task(
    task_id: str,
    pdf_id: str,
    structure_filter_strictness: str = "strict",
    lang: str = DEFAULT_OCR_LANG,
    assay_names: Optional[List[str]] = None,
) -> None:
    async with task_semaphore, structure_task_semaphore:
        pdf_doc = _ensure_pdf_or_404(pdf_id)
        output_dir = task_directory(task_id)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, status="running", progress=0.02, message="Detecting structure and measurement pages", work_progress=None)

            samples = {}

            def work_progress(phase, completed, total, unit):
                now = time.monotonic()
                first, started = samples.setdefault(phase, (completed, now))
                elapsed = now - started
                remaining = None
                if elapsed >= 5 and first < completed < total:
                    remaining = round(elapsed * (total - completed) / (completed - first))
                return {"completed": completed, "total": total, "unit": unit,
                        "estimated_remaining_seconds": remaining}

            def assay_detection_progress(event: dict) -> None:
                _raise_if_task_canceled(task_id)
                stage = str((event or {}).get("stage") or "")
                current = int((event or {}).get("current") or 0)
                total = int((event or {}).get("total") or 0)
                fraction = max(0.0, min(1.0, current / total)) if total > 0 else 0.0
                if stage == "ocr":
                    progress = 0.07 + fraction * 0.03
                elif stage == "llm":
                    progress = 0.10 + fraction * 0.02
                else:
                    progress = 0.07
                task_manager.update(
                    task_id, progress=min(progress, 0.12),
                    message=str((event or {}).get("message") or "Detecting measurement pages"),
                    work_progress=work_progress("measurement_review", current, total, "pages") if stage == "llm" and total else None,
                )

            audit_path = str(output_dir / "model_calls.jsonl")
            sequence_pages, (detected_structure_pages, structure_diagnostics), (detected_assay_pages, assay_diagnostics) = await _run_parallel_steps(
                _run_interruptible_step(
                    task_id,
                    "Detecting sequence pages",
                    lambda: detect_sequence_pages(
                        str(pdf_doc.stored_path), audit_path=audit_path,
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    ),
                ),
                _run_interruptible_step(
                    task_id,
                    "Auto-detecting structure pages",
                    lambda: auto_detect_structure_pages_cached(
                        str(pdf_doc.stored_path), audit_path=audit_path,
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    ),
                ),
                _run_interruptible_step(
                    task_id,
                    "Detecting bioactivity pages",
                    lambda: auto_detect_assay_pages_cached(
                        str(pdf_doc.stored_path),
                        progress_callback=assay_detection_progress,
                        audit_path=audit_path,
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    ),
                ),
            )
            _raise_if_task_canceled(task_id)

            params = dict(_get_task_or_404(task_id).params or {})
            params.update(
                detected_structure_pages=detected_structure_pages,
                detected_sequence_pages=sequence_pages,
                detected_assay_pages=detected_assay_pages,
                unreviewed_structure_pages=_unreviewed_structure_pages(structure_diagnostics),
            )
            task_manager.update(task_id, params=params)
            selected_assay_names = [name.strip() for name in (assay_names or []) if name and name.strip()]

            async def resolve_assay_names():
                raw_names = selected_assay_names or _assay_names_from_detection_diagnostics(assay_diagnostics)
                if not raw_names and detected_assay_pages:
                    raw_names = await _run_interruptible_step(
                        task_id,
                        "Detecting assay names",
                        lambda: auto_detect_assay_names(str(pdf_doc.stored_path), assay_pages=detected_assay_pages),
                    )
                if not raw_names or not detected_assay_pages:
                    return raw_names, raw_names
                try:
                    page_markdowns = await _run_interruptible_step(
                        task_id,
                        "Reading assay source pages",
                        lambda: load_assay_name_sources(
                            str(pdf_doc.stored_path), detected_assay_pages, str(output_dir), lang,
                            check_cancel=lambda: _raise_if_task_canceled(task_id),
                        ),
                    )
                except AssayOCRPageError:
                    return raw_names, raw_names
                verified_names = await _run_interruptible_step(
                    task_id,
                    "Verifying assay names",
                    lambda: verify_assay_names_for_pages(
                        str(pdf_doc.stored_path),
                        detected_assay_pages,
                        raw_names,
                        audit_path=audit_path,
                        page_markdowns=page_markdowns,
                    ),
                )
                return raw_names, verified_names

            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, progress=0.16, message="Extracting structures", work_progress=None)

            def structure_progress_callback(current_page, total_pages, message):
                _raise_if_task_canceled(task_id)
                if total_pages > 0:
                    progress = 0.16 + (current_page / total_pages) * 0.38
                    task_manager.update(
                        task_id, progress=min(progress, 0.54), message=message,
                        work_progress=work_progress("structures", current_page, total_pages, "pages"),
                    )

            def structure_runner():
                return extract_structures(
                    pdf_file=str(pdf_doc.stored_path),
                    structure_pages=detected_structure_pages,
                    output_dir=str(output_dir),
                    structure_filter_strictness=structure_filter_strictness,
                    progress_callback=structure_progress_callback,
                    audit_path=str(output_dir / "model_calls.jsonl"),
                    check_cancel=lambda: _raise_if_task_canceled(task_id),
                    include_table_measurements=False,
                    sequence_pages=sequence_pages,
                )

            (raw_detected_assay_names, detected_assay_names), structures_df = await _run_parallel_steps(
                resolve_assay_names(),
                _run_interruptible_step(task_id, "Extracting structures", structure_runner),
            )
            _raise_if_task_canceled(task_id)
            params = dict(_get_task_or_404(task_id).params or {})
            params.update(
                raw_detected_assay_names=raw_detected_assay_names,
                detected_assay_names=detected_assay_names,
            )
            task_manager.update(
                task_id,
                params=params,
            )

            structure_records = []
            compound_id_list = []
            csv_path = output_dir / "structures.csv"
            if structures_df is not None and not structures_df.empty:
                structures_df = structures_df.fillna("")
                raw_rows = structures_df.to_dict(orient="records")
                structure_records = _normalize_records(raw_rows, output_dir)
                compound_id_list = assay_subject_ids(structure_records)
                _write_csv(pd.DataFrame(raw_rows), csv_path)
                filtered_csv_path = output_dir / "filtered_structures.csv"
                filtered_records = _load_csv_records(filtered_csv_path, output_dir)
                if filtered_records:
                    _write_csv(pd.DataFrame(filtered_records), filtered_csv_path)
            else:
                pd.DataFrame(columns=["COMPOUND_ID", "PAGE_NUM", "SMILES"]).to_csv(
                    csv_path, index=False, encoding="utf-8-sig"
                )

            _raise_if_task_canceled(task_id)
            task = _get_task_or_404(task_id)
            params = dict(task.params or {})
            params["structure_task_id"] = task_id
            params["structure_records_count"] = sum(record.get("STRUCTURE_TYPE") != "sequence_only" for record in structure_records)
            params["sequence_records_count"] = len(structure_records) - params["structure_records_count"]
            params["unresolved_structure_count"] = sum(
                record.get("STRUCTURE_TYPE") == "source_only" for record in structure_records)
            task_manager.update(
                task_id,
                progress=0.55,
                message=f"Extracted {len(structure_records)} structures",
                params=params,
            )

            _raise_if_task_canceled(task_id)
            task_manager.update(task_id, progress=0.56, message="Extracting measurements", work_progress=None)

            if not detected_assay_pages and detected_assay_names:
                with fitz.open(str(pdf_doc.stored_path)) as document:
                    total_pages = len(document)
                detected_assay_pages = list(range(1, total_pages + 1))

            def assay_progress_callback(current_group, total_groups, message):
                _raise_if_task_canceled(task_id)
                if total_groups > 0:
                    progress = 0.56 + (current_group / total_groups) * 0.33
                    task_manager.update(
                        task_id, progress=min(progress, 0.89), message=message,
                        work_progress=work_progress("measurements", current_group, total_groups, "groups"),
                    )

            def assay_runner():
                return extract_assays(
                    pdf_file=str(pdf_doc.stored_path),
                    assay_pages=detected_assay_pages,
                    assay_names=detected_assay_names,
                    compound_id_list=compound_id_list if compound_id_list else None,
                    output_dir=str(output_dir),
                    lang=lang,
                    progress_callback=assay_progress_callback,
                    structure_records=structure_records,
                    check_cancel=lambda: _raise_if_task_canceled(task_id),
                )

            assay_results = await _run_interruptible_step(task_id, "Extracting bioactivity data", assay_runner)
            _raise_if_task_canceled(task_id)
            from utils.assay_columns import resolved_names

            detected_assay_names = resolved_names(output_dir) or detected_assay_names

            assay_records = []
            assay_context: List[Dict[str, Any]] = []
            if assay_results:
                assay_records, assay_metadata = _records_from_assay_results(assay_results)
                _write_csv(pd.DataFrame(assay_records), output_dir / "assays.csv")
            from utils.assay_context import describe_task_assays, protocol_pages

            assay_protocol_pages = protocol_pages(assay_diagnostics)
            if assay_records and assay_protocol_pages:

                def context_runner():
                    return describe_task_assays(
                        str(pdf_doc.stored_path), str(output_dir), lang, _values_by_column(assay_records),
                        assay_protocol_pages, detected_assay_pages, audit_path=audit_path,
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    )

                try:
                    assay_context = await _run_interruptible_step(task_id, "Describing assay methods", context_runner)
                except PerceptionPromptNeeded:
                    raise
                except Exception as exc:
                    print(f"Warning: assay method descriptions failed for task {task_id}: {exc}")
            if assay_results:
                _write_assay_metadata(assay_metadata, output_dir / "assay_metadata.txt", assay_context)

            if assay_results and detected_assay_names:
                from pipeline import synthesize_series_members_stage

                _heartbeat(task_id, "Synthesizing series member structures")
                try:
                    structures_frame = pd.read_csv(output_dir / "structures.csv") if (output_dir / "structures.csv").exists() else None
                    structures_frame, _series_report = synthesize_series_members_stage(
                        str(output_dir),
                        structures_df=structures_frame,
                        audit_path=str(output_dir / "model_calls.jsonl"),
                    )
                    if structures_frame is not None:
                        structure_records = structures_frame.fillna("").to_dict(orient="records")
                except Exception as exc:
                    print(f"Warning: series member synthesis failed for task {task_id}: {exc}")

            _raise_if_task_canceled(task_id)
            task_manager.update(
                task_id,
                progress=0.92,
                work_progress=None,
                message=f"Extracted {len(assay_records)} measurement records",
                params={**(_get_task_or_404(task_id).params or {}), "assay_records_count": len(assay_records)},
            )

            _raise_if_task_canceled(task_id)
            from utils.measurement_evidence import missing_result_endpoints

            missing_assays = missing_result_endpoints(detected_assay_names, assay_results)
            failed_structure_pages = _failed_extraction_pages(output_dir, "structure")
            failed_assay_pages = _failed_extraction_pages(output_dir, "assay", ASSAY_FAILURE_SCOPES)
            coverage_path = output_dir / "coverage_report.json"
            coverage = json.loads(coverage_path.read_text(encoding="utf-8")) if coverage_path.is_file() else {}
            incomplete_sequences = coverage.get("sequence_records_incomplete", 0)
            sequence_listing = coverage.get("sequence_listing") or {}
            page_read_failures = _page_read_failures(output_dir)
            unread_tables = coverage.get("sequence_tables_unread") or []
            from utils.sar_harness import save_sar_report

            sar_report = await _run_interruptible_step(task_id, "Preparing results for review", lambda: save_sar_report(
                output_dir, structure_records, page_entities=coverage.get("page_entities"),
                result_pages=detected_assay_pages, assay_records=assay_records,
            ))
            structure_evidence_gaps = sum(
                gap["field"] in {"coverage", "smiles", "identity_conflict"}
                for gap in sar_report["gaps"]
            )
            measurement_review_gaps = [
                {"page": item["page"], "reason": item["llm_page_detection"]["gap"]}
                for item in assay_diagnostics if (item.get("llm_page_detection") or {}).get("gap")
            ]
            result_evidence_gaps = sum(gap["field"] == "result_records" for gap in sar_report["gaps"])
            sequence_count = sum(record.get("STRUCTURE_TYPE") == "sequence_only" for record in structure_records)
            structure_count = len(structure_records) - sequence_count
            unreviewed_pages = _unreviewed_structure_pages(structure_diagnostics)
            incomplete = (
                unreviewed_pages or failed_structure_pages or failed_assay_pages or missing_assays
                or page_read_failures or unread_tables
                or incomplete_sequences or sequence_listing.get("count_mismatch") or structure_evidence_gaps
                or result_evidence_gaps or measurement_review_gaps
            )
            outcome = "Pipeline finished with incomplete coverage" if incomplete else "Pipeline complete"
            message = f"{outcome}: {structure_count} structures, {sequence_count} sequence records, {len(assay_records)} assay records"
            if structure_evidence_gaps:
                message += f". {structure_evidence_gaps} structure evidence gaps require review"
            if result_evidence_gaps:
                message += f". {result_evidence_gaps} result evidence gaps require review"
            if measurement_review_gaps:
                message += f". Measurement review has evidence gaps on {len(measurement_review_gaps)} pages"
            if unreviewed_pages:
                message += f". Structure review incomplete on {len(unreviewed_pages)} pages"
            if failed_structure_pages:
                message += f". Structure extraction failed on {len(failed_structure_pages)} pages"
            if page_read_failures:
                message += f". Page reading failed on {len(page_read_failures)} pages"
            if unread_tables:
                message += f". {len(unread_tables)} sequence tables could not be read"
            if failed_assay_pages:
                message += f". Assay processing incomplete on {len(failed_assay_pages)} pages"
            if missing_assays:
                message += f". No records for {len(missing_assays)} detected endpoints"
            if incomplete_sequences:
                message += f". {incomplete_sequences} sequence records could not be verified in full"
            if sequence_listing.get("count_mismatch"):
                message += ". The observed sequence count differs from the source listing count"
            task_manager.update(
                task_id,
                status="completed",
                progress=1.0,
                message=message,
                result_path=str(output_dir / "structures.csv"),
                params={
                    **(_get_task_or_404(task_id).params or {}),
                    "detected_structure_pages": detected_structure_pages,
                    "detected_assay_pages": detected_assay_pages,
                    "detected_assay_protocol_pages": assay_protocol_pages,
                    "raw_detected_assay_names": raw_detected_assay_names,
                    "detected_assay_names": detected_assay_names,
                    "structure_task_id": task_id,
                    "structure_records_count": len(structure_records),
                    "sequence_records_count": sequence_count,
                    "sequence_records_incomplete": incomplete_sequences,
                    "sequence_listing": sequence_listing,
                    "structure_evidence_gaps": structure_evidence_gaps,
                    "result_evidence_gaps": result_evidence_gaps,
                    "measurement_review_gaps": measurement_review_gaps,
                    "assay_records_count": len(assay_records),
                    "missing_assay_names": missing_assays,
                    "failed_structure_pages": failed_structure_pages,
                    "failed_page_reads": sorted(item["page"] for item in page_read_failures),
                    "unread_sequence_tables": sorted(item["page"] for item in unread_tables if item.get("page") is not None),
                    "failed_assay_pages": failed_assay_pages,
                },
            )
        except TaskCanceledError:
            _mark_task_canceled(task_id)
        except TaskStepTimeoutError as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Full pipeline timed out",
                error=str(exc),
            )
        except PerceptionPromptNeeded as exc:
            _mark_awaiting_perception(task_id, exc)
            return

        except MeasurementDiscoveryIncompleteError as exc:
            task = _get_task_or_404(task_id)
            task_manager.update(
                task_id,
                status="failed",
                message="Measurement discovery needs another review",
                error=str(exc),
                params={**task.params, "measurement_review_failures": exc.failures},
            )

        except Exception as exc:
            task_manager.update(
                task_id,
                status="failed",
                progress=1.0,
                message="Full pipeline failed",
                error=str(exc),
            )


@app.middleware("http")
async def meter_api_requests(request: Request, call_next):
    started = time.monotonic()
    marker = http_request.set(request)
    try:
        response = await call_next(request)
    finally:
        http_request.reset(marker)
    if request.headers.get("authorization") or request.cookies:
        response.headers["Cache-Control"] = "private, no-store"
    try:
        if request.url.path.startswith("/api/metering"):
            return response
        from utils.metering import record_api
        route_path = request.scope.get("route")
        record_api(route_path.path if route_path else request.url.path, request.method,
                   response.status_code, int((time.monotonic() - started) * 1000))
    except Exception:
        pass
    return response


@app.get("/api/metering/summary")
def metering_summary(since_ts: Optional[float] = None):
    from utils.metering import summary
    return summary(since_ts)


@app.get("/api/metering/perception")
def metering_perception(since_ts: Optional[float] = None, task_id: str = ""):
    from utils.metering import perception_summary
    return perception_summary(since_ts, _ensure_usable_identifier(task_id, "Task ID") if task_id else "")


@app.get("/api/capabilities")
def platform_capabilities():
    from utils.structure_mode import markush_assembly_enabled
    return {
        "markush_assembly": {"available": markush_assembly_enabled(), "requires_review": True},
        "task_email": {"available": task_mail.enabled},
    }


TASK_KWARGS_BUILDERS = {
    "full_pipeline": lambda params, pdf_id: dict(
        pdf_id=pdf_id,
        structure_filter_strictness=params.get("structure_filter_strictness", "strict"),
        lang=params.get("lang", DEFAULT_OCR_LANG),
        assay_names=params.get("assay_names") or [],
    ),
    "auto_detect_plan": lambda params, pdf_id: dict(
        pdf_id=pdf_id,
        assay_names=params.get("assay_names") or [],
        detect_structure_pages=params.get("detect_structure_pages", True),
        detect_assay_pages=params.get("detect_assay_pages", True),
        detect_assay_names=params.get("detect_assay_names", True),
    ),
    "structure_extraction": lambda params, pdf_id: dict(
        pdf_id=pdf_id,
        pages=params.get("pages") or [],
        structure_filter_strictness=params.get("structure_filter_strictness", "strict"),
        auto_detect_pages=params.get("auto_detect_pages", True),
    ),
    "bioactivity_extraction": lambda params, pdf_id: dict(
        pdf_id=pdf_id,
        pages=params.get("pages") or [],
        assay_names=params.get("assay_names") or [],
        lang=params.get("lang", DEFAULT_OCR_LANG),
        structure_task_id=params.get("structure_task_id"),
        auto_detect_pages=params.get("auto_detect_pages", True),
        auto_detect_assay_names_flag=params.get("auto_detect_assay_names", True),
    ),
}

def enqueue_resume(task: Task, *, resumable_statuses=frozenset({"awaiting_perception"})) -> bool:
    params = task.params or {}
    partition = _work_partition(task)
    if params.get("goal") == "SAR evidence recovery":
        return queue_perception_resume(
            task_manager, task.id, "sar_recovery", partition,
            args=[params["source_task_id"], params["max_actions"]], resumable_statuses=resumable_statuses,
        )
    builder = TASK_KWARGS_BUILDERS.get(task.type)
    if builder is None:
        task_manager.update(task.id, status="failed", message=f"no resume path for task type {task.type}")
        return False
    return queue_perception_resume(
        task_manager, task.id, task.type, partition,
        args=[], kwargs=builder(params, task.pdf_id), resumable_statuses=resumable_statuses,
        identity_key=task.metadata.get("extraction_identity"),
    )


def _mark_awaiting_perception(task_id: str, exc) -> None:
    task = task_manager.get(task_id)
    if task is None:
        return
    task_manager.update(
        task_id,
        status="awaiting_perception",
        message="Waiting for agent perception",
        params={
            **(task.params or {}),
            "perception_request_dir": str(getattr(exc, "request_dir", "")),
        },
    )


def _publish_waiting(task_id: str) -> None:
    task = task_manager.get(task_id) if task_id else None
    if task is None or task.status not in {"running", "pending"}:
        return
    task_manager.update(task_id, status="awaiting_perception",
                        message="Perception request(s) pending")


def _publish_running(task_id: str) -> None:
    task = task_manager.get(task_id) if task_id else None
    if task is None or task.status != "awaiting_perception":
        return
    task_manager.update(task_id, status="running",
                        message="Processing perception answers")


def _install_perception_wait_hooks() -> None:
    from utils.perception_provider import set_wait_hooks
    set_wait_hooks(_publish_waiting, _publish_running)


@app.get("/api/tasks/{task_id}/perception/requests/{request_id}/sheet")
def task_perception_sheet(task_id: str, request_id: str, panel: int = 0) -> FileResponse:
    _get_task_or_404(task_id)
    from utils.perception_provider import request_dir, request_record, waits_for
    record = request_record(request_id)
    if record is None or not waits_for(record, task_id):
        raise HTTPException(status_code=404, detail="sheet not found")
    directory = Path(request_dir()) / "requests"
    sheet = directory / f"{request_id}.png"
    if panel:
        extras = record.get("extra_sheets") or []
        if not 1 <= panel <= len(extras):
            raise HTTPException(status_code=404, detail="Unknown panel")
        sheet = directory / Path(extras[panel - 1]).name
    if not sheet.is_file():
        raise HTTPException(status_code=404, detail="sheet not found")
    return FileResponse(sheet, media_type="image/png")


@app.get("/api/tasks/{task_id}/perception/requests")
def task_perception_requests(task_id: str):
    _get_task_or_404(task_id)
    pending = _task_pending_requests(task_id)
    batch, missing = _perception_batch(pending)
    batch = [dict(request) for request in batch]
    for r in batch:
        r.pop("connection", None)
        panels = r.pop("extra_sheets", [])
        if panels:
            r["extra_panel_count"] = len(panels)
        if r.get("sheet"):
            r["sheet_url"] = (f"/api/tasks/{task_id}/perception/requests/"
                              f"{r['request_id']}/sheet")
    return {"task_id": task_id, "requests": batch,
            "pending": len(pending), "unavailable": missing}


@app.post("/api/tasks/{task_id}/perception/{request_id}/answer")
def task_perception_answer(task_id: str, request_id: str,
                           payload: dict = Body(...)):
    _get_task_or_404(task_id)
    from utils.perception_provider import store_answer
    outcome = store_answer(request_id, str(payload.get("answer") or ""),
                           contract=True, task_id=task_id)
    if "error" in outcome:
        return JSONResponse(status_code=outcome.get("status", 422),
                            content={"error": outcome["error"]})
    safe = outcome["answered"]

    remaining = _task_pending_requests(task_id)
    if remaining:
        return {"answered": safe, "task_id": task_id,
                "pending": len(remaining)}
    resumed = _resume_after_perception(task_id)
    return {"answered": safe, "task_id": task_id, "pending": 0,
            "resumed": resumed}


class PerceptionUsage(BaseModel):
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class PerceptionAnswer(BaseModel):
    request_id: str
    answer: str
    usage: PerceptionUsage | None = None
    model: str = Field(default="", max_length=120)


class PerceptionAnswerBatch(BaseModel):
    answers: list[PerceptionAnswer] = Field(min_length=1, max_length=8)


@app.post("/api/tasks/{task_id}/perception/answers")
def submit_perception_answers(task_id: str, payload: PerceptionAnswerBatch):
    _get_task_or_404(task_id)
    from utils.perception_provider import store_answer

    results = []
    batch_id = uuid.uuid4().hex if any(item.usage for item in payload.answers) else ""
    for item in payload.answers:
        outcome = store_answer(item.request_id, item.answer, contract=True, task_id=task_id,
                               usage=item.usage.model_dump() if item.usage else None, model=item.model,
                               batch_id=batch_id if item.usage else "")
        result = {"request_id": item.request_id, "ok": "error" not in outcome}
        if result["ok"]:
            result["answered"] = outcome["answered"]
        else:
            result.update(error=outcome["error"], status=outcome["status"])
        results.append(result)
    remaining = len(_task_pending_requests(task_id))
    resumed = remaining == 0 and _resume_after_perception(task_id)
    return {"task_id": task_id, "results": results, "pending": remaining, "resumed": resumed}


_FULL_PIPELINE_SETTINGS = ("structure_filter_strictness", "assemble_markush", "lang", "assay_names")


def _queue_full_pipeline(pdf_id: str, params: dict, *, metadata: dict | None = None,
                         recipient: str | None = None) -> Task:
    task = _create_task("full_pipeline", pdf_id=pdf_id, params=params, metadata=metadata)
    _enqueue_work_item(task, task.type, args=[], kwargs=TASK_KWARGS_BUILDERS[task.type](params, pdf_id), recipient=recipient)
    return _get_task_or_404(task.id)


_ACTIVE_EXTRACTION = {"pending", "running", "awaiting_perception"}


def _queue_agent_full_pipeline(pdf_id: str, params: dict, connection: str, previous_task_id: str | None = None,
                               *, notification_email: str | None = None) -> Task:
    document = _ensure_pdf_or_404(pdf_id)
    partition = f"pdf:{document.content_sha256}"
    identity = f"{connection}:{document.content_sha256}"
    with task_manager.database.transaction() as db:
        row = db.execute("SELECT task_id FROM extraction_identities WHERE identity = ?", (identity,)).fetchone()
        if row:
            current = task_manager.get(row["task_id"], transaction=db)
            same_settings = all(current.params.get(key) == params.get(key) for key in _FULL_PIPELINE_SETTINGS)
            same_submission = previous_task_id is None or current.params.get("previous_task_id") == previous_task_id
            if same_settings and same_submission:
                return current
            if current.status in _ACTIVE_EXTRACTION or previous_task_id != current.id:
                raise HTTPException(status_code=409, detail={
                    "message": "This PDF already has an agent extraction",
                    "task_id": current.id,
                })
        elif previous_task_id:
            raise HTTPException(status_code=409, detail="The previous extraction could not be confirmed")

        if not notification_email:
            raise HTTPException(422, detail={"code": "email_required", "message": "Set a notification email in Harness."})
        recipient = email_address(notification_email)
        settings = {**params, "previous_task_id": previous_task_id} if previous_task_id else params
        task = _create_task("full_pipeline", pdf_id=pdf_id, params=settings,
                            metadata={"queue_partition": partition, "connection": connection,
                                      "extraction_identity": identity, "email_recovery": True})
        task_manager.save(task, db, create=True)
        task_mail.register(db, task.id, recipient, connection)
        enqueue_task(task.id, task.type, partition,
                     kwargs=TASK_KWARGS_BUILDERS[task.type](settings, pdf_id), transaction=db)
        db.execute("""
            INSERT INTO extraction_identities VALUES (?, ?)
            ON CONFLICT(identity) DO UPDATE SET task_id = excluded.task_id
        """, (identity, task.id))
    task_mail.wake.set()
    return task


@app.post("/api/task-sessions", status_code=204)
def create_workbench_task_session():
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    if workbench_owner(task_manager) is None:
        response.set_cookie(
            WORKBENCH_COOKIE, issue_workbench_session(task_manager),
            max_age=WORKBENCH_SESSION_SECONDS, httponly=True, secure=True, samesite="strict", path="/api",
        )
    return response


@app.post("/api/tasks/{task_id}/access", status_code=204)
def unlock_task(task_id: str):
    task = task_manager.get(_ensure_usable_identifier(task_id, "Task ID"))
    if not task or task.id in PROTECTED_EXAMPLE_TASKS or task.archived_at or task.status == "deleted":
        raise HTTPException(403, "This task is read-only.")
    remember_task(task_manager, task)


class EmailRecoveryRequest(BaseModel):
    code: str = Field(pattern=r"^[0-9]{6}$", repr=False)


def _recovery_address(task_id: str):
    task = task_manager.get(_ensure_usable_identifier(task_id, "Task ID"))
    if (not task or task.archived_at or task.id in PROTECTED_EXAMPLE_TASKS or task.status != "completed"
            or not task.metadata.get("email_recovery")
            or not (task.metadata.get("browser_owner") or task.metadata.get("connection"))):
        raise HTTPException(404, "Email recovery is not enabled for this task.")
    return task_mail.recipient(task.id)


@app.post("/api/tasks/{task_id}/email-code", status_code=204)
def request_recovery_code(task_id: str):
    task_mail.request_code(_recovery_address(task_id), task_id)


@app.post("/api/tasks/{task_id}/email-recovery", status_code=204)
def recover_task_access(task_id: str, payload: EmailRecoveryRequest):
    task_mail.verify(_recovery_address(task_id), payload.code, task_id)


@app.post("/api/task-connections", status_code=201)
def create_task_connection():
    return JSONResponse({"key": issue_connection(task_manager)}, status_code=201,
                        headers={"Cache-Control": "no-store"})


@app.post("/api/task-connections/pairing", status_code=201)
def issue_jobs_pairing():
    return JSONResponse(agent_jobs.issue_pairing(task_manager), status_code=201, headers={"Cache-Control": "no-store"})


@app.delete("/api/task-connections/pairing", status_code=204)
def revoke_jobs_pairings():
    agent_jobs.revoke_pairings(task_manager)


class JobsPairingRequest(BaseModel):
    code: str = Field(pattern=r"^BCI-[A-Za-z0-9_-]{24}$", repr=False)


@app.get("/api/task-sessions/connections")
def list_jobs_connections():
    return JSONResponse(list(agent_jobs.linked_connections(task_manager)), headers={"Cache-Control": "no-store"})


@app.post("/api/task-sessions/connections")
def connect_agent_jobs(payload: JobsPairingRequest):
    agent_jobs.link_jobs(task_manager, payload.code)
    return list_jobs_connections()


@app.delete("/api/task-sessions/connections/{identifier}")
def disconnect_agent_jobs(identifier: str):
    agent_jobs.unlink_jobs(task_manager, identifier)
    return list_jobs_connections()


@app.post("/api/tasks/{task_id}/review-links", status_code=201)
def create_task_review_link(task_id: str):
    task = _get_task_or_404(task_id)
    if not task.metadata.get("connection"):
        raise HTTPException(status_code=409, detail="This task is available directly in Workbench")
    return {"code": issue_review_link(task_manager, task.id)}


class TaskReviewSessionRequest(BaseModel):
    code: str


@app.post("/api/tasks/{task_id}/review-session", status_code=204)
def create_task_review_session(task_id: str, payload: TaskReviewSessionRequest):
    task_id = _ensure_usable_identifier(task_id, "Task ID")
    session = redeem_review_link(task_manager, task_id, payload.code)
    response = Response(status_code=204)
    response.set_cookie(review_cookie_name(task_id), session, max_age=REVIEW_SESSION_SECONDS,
                        httponly=True, secure=True, samesite="strict", path="/api")
    response.headers["Cache-Control"] = "no-store"
    return response


@app.post("/api/tasks/full-pipeline", response_model=TaskStatusResponse, status_code=202)
def queue_full_pipeline_task(payload: FullPipelineRequest) -> TaskStatusResponse:
    pdf_id = _ensure_usable_identifier(payload.pdf_id, "PDF ID")
    _ensure_pdf_or_404(pdf_id)
    params = {
        "structure_filter_strictness": payload.structure_filter_strictness,
        "assemble_markush": payload.assemble_markush,
        "lang": payload.lang,
        "assay_names": payload.assay_names or [],
        "perception_provider": payload.perception_provider or "deployment",
    }
    if params["perception_provider"] == "agent":
        task = _queue_agent_full_pipeline(
            pdf_id, params, require_connection(task_manager), payload.previous_task_id,
            notification_email=payload.notification_email,
        )
    else:
        if payload.previous_task_id:
            raise HTTPException(status_code=422, detail="previous_task_id applies to agent extractions")
        recipient = email_address(payload.notification_email or "")
        task_mail.owner()
        task = _queue_full_pipeline(pdf_id, params, recipient=recipient)
    return _task_status_response(task)


@app.post("/api/tasks/{task_id}/resume", response_model=TaskStatusResponse, status_code=202)
def resume_agent_task(task_id: str) -> TaskStatusResponse:
    task = _get_task_or_404(task_id)
    if not task.metadata.get("connection") or (task.params or {}).get("perception_provider") != "agent":
        raise HTTPException(status_code=409, detail="Resume requires a private agent task")
    if task.status in {"pending", "running", "completed"}:
        return _task_status_response(task)
    if task.status == "awaiting_perception":
        _resume_after_perception(task.id)
    elif task.status in {"failed", "canceled"}:
        if not enqueue_resume(task, resumable_statuses=frozenset({"failed", "canceled"})):
            current = _get_task_or_404(task.id)
            if current.status not in _ACTIVE_EXTRACTION:
                raise HTTPException(status_code=409, detail="The previous execution is still being released")
    else:
        raise HTTPException(status_code=409, detail="Task cannot be resumed")
    return _task_status_response(_get_task_or_404(task.id))


@app.post("/api/tasks/{task_id}/retry", response_model=TaskStatusResponse, status_code=202)
def retry_measurement_review(task_id: str) -> TaskStatusResponse:
    source = _get_task_or_404(task_id)
    if not _measurement_retry_pages(source):
        raise HTTPException(status_code=409, detail="Task has no incomplete measurement review to retry")
    _ensure_pdf_or_404(source.pdf_id)
    params = {**source.params, "retry_of": source.id}
    params.pop("measurement_review_failures", None)
    if params.get("perception_provider") == "agent":
        connection = source.metadata.get("connection")
        if not connection:
            raise HTTPException(status_code=409, detail="This task predates private task connections")
        return resume_agent_task(source.id)
    recipient = task_mail.recipient(source.id) if source.metadata.get("email_recovery") else None
    task = _queue_full_pipeline(source.pdf_id, params, metadata={"browser_owner": workbench_owner(task_manager)},
                                recipient=recipient)
    return _task_status_response(task)


@app.get("/api/tasks", response_model=TaskListResponse)
def list_tasks(
    request: Request,
    response: Response,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=5, le=100),
    limit: Optional[int] = Query(default=None, ge=1, le=500),
    search: str = Query(default=""),
    status: str = Query(default="all"),
    task_type: str = Query(default="all"),
    date_from: str = Query(default=""),
    date_to: str = Query(default=""),
    sort_by: str = Query(default="updated_at"),
    sort_dir: str = Query(default="desc"),
) -> TaskListResponse | Response:
    if limit is not None:
        page = 1
        page_size = max(1, min(int(limit or 20), 500))

    tasks = []
    linked = set(agent_jobs.linked_connections(task_manager).values())
    for summary in task_manager.user_summaries(workbench_owner(task_manager), bearer_digest(), linked=linked):
        if summary.get("status") == "deleted" or summary.get("archived_at"):
            continue
        if summary["type"] == "region_extraction" or summary["task_id"] in PROTECTED_EXAMPLE_TASKS:
            continue
        if summary["type"] == "patent_import" and str(summary.get("pdf_id") or "").strip() in {"", "undefined", "null"}:
            continue
        access = _access_fields(summary["task_id"], summary["type"], summary["status"], summary)
        if access["can_manage"] or summary.get("connection") in linked:
            tasks.append({**summary, **access})
    queue_positions = get_queue_positions()
    running_count = sum(1 for task in tasks if task.get("status") == "running")
    pending_count = sum(1 for task in tasks if task.get("status") == "pending")
    awaiting_perception_count = sum(1 for task in tasks if task.get("status") == "awaiting_perception")

    normalized_search = (search or "").strip().lower()
    normalized_status = (status or "all").strip().lower()
    normalized_type = (task_type or "all").strip()
    if normalized_search:
        tasks = [
            task
            for task in tasks
            if normalized_search
            in " ".join(
                [
                    str(task.get("task_id") or ""),
                    str(task.get("type") or ""),
                    str(task.get("status") or ""),
                    str(task.get("message") or ""),
                    str(task.get("pdf_id") or ""),
                    str(_resolve_task_filename(task) or ""),
                    str(task.get("error") or ""),
                ]
            ).lower()
        ]
    if normalized_status != "all":
        tasks = [task for task in tasks if task.get("status") == normalized_status]
    if normalized_type != "all":
        tasks = [task for task in tasks if task.get("type") == normalized_type]

    date_start = None
    date_end = None
    if date_from:
        try:
            date_start = datetime.combine(datetime.fromisoformat(date_from).date(), datetime.min.time())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date_from")
    if date_to:
        try:
            date_end = datetime.combine(datetime.fromisoformat(date_to).date(), datetime.max.time())
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date_to")

    def parse_task_datetime(value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        if value:
            try:
                return datetime.fromisoformat(str(value))
            except ValueError:
                pass
        return datetime.min

    if date_start is not None:
        tasks = [task for task in tasks if parse_task_datetime(task.get("updated_at")) >= date_start]
    if date_end is not None:
        tasks = [task for task in tasks if parse_task_datetime(task.get("updated_at")) <= date_end]

    allowed_sort_fields = {"task_id", "created_at", "updated_at", "type", "status", "progress", "queue_position"}
    normalized_sort_by = sort_by if sort_by in allowed_sort_fields else "updated_at"
    normalized_sort_dir = "asc" if str(sort_dir).lower() == "asc" else "desc"

    def sort_value(task: Dict[str, Any]) -> Any:
        if normalized_sort_by == "task_id":
            return task.get("task_id") or ""
        if normalized_sort_by == "queue_position":
            return queue_positions.get(str(task.get("task_id") or "")) or 10**9
        value = task.get(normalized_sort_by)
        if normalized_sort_by in {"created_at", "updated_at"} and value:
            return parse_task_datetime(value).timestamp()
        if value is None:
            return ""
        return value

    tasks = sorted(tasks, key=sort_value, reverse=normalized_sort_dir == "desc")

    total_count = len(tasks)
    total_pages = max(1, (total_count + page_size - 1) // page_size)
    page = min(max(1, page), total_pages)
    start = (page - 1) * page_size
    page_tasks = tasks[start : start + page_size]

    perception_counts = {
        task["task_id"]: 0 for task in page_tasks if task["status"] == "awaiting_perception"
    }
    if perception_counts:
        from utils.perception_provider import pending_requests

        for pending_request in pending_requests():
            waiters = set(pending_request.get("waiting_task_ids") or ())
            waiters.add(pending_request.get("task_id"))
            for task_id in waiters & perception_counts.keys():
                perception_counts[task_id] += 1

    payload = []
    for task in page_tasks:
        item = dict(task)
        item["params"] = {}
        item["queue_position"] = queue_positions.get(str(item.get("task_id") or ""))
        if position := item["queue_position"]:
            item["queued_ahead"] = position - 1
            item["queue_size"] = len(queue_positions)
            if position == 1:
                item["estimated_start_seconds"] = _estimate_next_task_start(str(item["task_id"]))
        item["filename"] = _resolve_task_filename(item)
        if item["task_id"] in perception_counts:
            _set_perception_status(item, perception_counts[item["task_id"]])
        payload.append(TaskStatusResponse(**item))
    revision_source = json.dumps([
        total_count, running_count, pending_count, awaiting_perception_count, page, page_size,
        search, normalized_status, normalized_type, date_from, date_to, normalized_sort_by, normalized_sort_dir,
        [task.model_dump(exclude_none=True) for task in payload],
    ], ensure_ascii=False, separators=(",", ":"))
    revision = hashlib.sha256(revision_source.encode("utf-8")).hexdigest()
    headers = {"ETag": f'"{revision}"', "Cache-Control": "private, no-cache", "Vary": "Authorization, Cookie"}
    if request.headers.get("if-none-match") == headers["ETag"]:
        return Response(status_code=304, headers=headers)
    response.headers.update(headers)
    return TaskListResponse(
        tasks=payload,
        revision=revision,
        running_count=running_count,
        pending_count=pending_count,
        awaiting_perception_count=awaiting_perception_count,
        max_concurrent_tasks=MAX_CONCURRENT_TASKS,
        structure_task_concurrency=max(1, STRUCTURE_TASK_CONCURRENCY),
        total_count=total_count,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        search=search or "",
        status_filter=normalized_status,
        type_filter=normalized_type,
        date_from=date_from or "",
        date_to=date_to or "",
        sort_by=normalized_sort_by,
        sort_dir=normalized_sort_dir,
    )


@app.get("/api/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str, include_execution: bool = True) -> TaskStatusResponse:
    def read_status():
        task = _get_task_or_404(task_id)
        return _task_status_response(task, compact_params=task.type == "full_pipeline", include_execution=include_execution)

    return await asyncio.to_thread(read_status)


@app.get("/api/tasks/{task_id}/structures", response_model=StructuresResultResponse)
def get_task_structures(task_id: str) -> StructuresResultResponse:
    return _task_structures(task_id)


@app.get("/api/tasks/{task_id}/assays", response_model=AssayResultResponse)
def get_task_assays(task_id: str) -> AssayResultResponse:
    return _task_assays(task_id)


@app.post("/api/tasks/{task_id}/cancel", response_model=TaskStatusResponse)
def cancel_task(task_id: str) -> TaskStatusResponse:
    task = _get_task_or_404(task_id)
    if task.status in {"completed", "failed", "canceled"}:
        return _task_reference(task)

    owner = task.metadata.get("connection")
    if owner and not token_access(task_manager, task.id, owner, task.metadata.get("browser_owner")):
        raise HTTPException(status_code=409, detail="Private agent tasks can only be canceled by the agent that created them")

    with task_manager.database.transaction() as db:
        task = task_manager.get(task_id, transaction=db)
        if task.status in TERMINAL_STATUSES:
            return _task_reference(task)
        cancel_queued_task(task_id, transaction=db)
        updated = task_manager.update(
            task_id, transaction=db, status="canceled", progress=1.0,
            message="Cancel requested" if task.status == "running" else "Canceled", error=None,
        )
    from utils.perception_provider import forget_task
    forget_task(task_id)
    return _task_reference(updated)


def _task_structures(task_id: str, *, locked: bool = False) -> StructuresResultResponse:
    task = _get_task_or_404(task_id)
    if task.type not in {"structure_extraction", "full_pipeline"}:
        raise HTTPException(status_code=400, detail="Task does not contain structure data")
    if task.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")
    output_dir = Path(task.result_path).parent if task.result_path else task_directory(task.id, task.created_at)
    if task.type == "full_pipeline":
        csv_path = Path(task.result_path) if task.result_path else (output_dir / "structures.csv")
        records = _load_csv_records(csv_path, output_dir)
        if not csv_path.exists():
            raw_records = task.params.get("structure_records") if isinstance(task.params, dict) else []
            records = _normalize_records(list(raw_records or []), output_dir)
        filtered_records = _load_csv_records(output_dir / "filtered_structures.csv", output_dir)
    else:
        records = _normalize_records(task_manager.records(task), output_dir)
        filtered_records = _load_csv_records(_get_filtered_structures_csv_path(task), output_dir)
    from utils.measurement_evidence import structure_result_fields

    if task.type == "full_pipeline":
        _bind_subjects(task, records, _load_csv_records(output_dir / "assays.csv", output_dir), output_dir, locked=locked)
    records = _normalize_records([structure_result_fields(row) for row in records], output_dir, with_record_ids=True)
    restore_sequences(records, output_dir)
    _normalize_fragment_paths(records, output_dir)
    _example_regions(task_id, records)
    _complete_measurement_boxes(task, records)
    from utils.assay_context import load_assay_context

    return StructuresResultResponse(
        task=_task_status_response(task, compact_params=task.type == "full_pipeline"),
        records=records,
        filtered_records=[structure_result_fields(row) for row in filtered_records],
        assay_context=load_assay_context(output_dir),
    )


@app.get("/api/tasks/{task_id}/assay-context", response_model=AssayContextResponse)
def get_task_assay_context(task_id: str) -> AssayContextResponse:
    from utils.assay_context import load_assay_context

    task = _get_task_or_404(task_id)
    output_dir = Path(task.result_path).parent if task.result_path else task_directory(task.id, task.created_at)
    return AssayContextResponse(assay_context=load_assay_context(output_dir))


_AGENT_DESCRIPTION_LOCK = threading.Lock()


@contextmanager
def _write_lock(folder: Path):
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".review-write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def _task_model_scope(task):
    from utils.perception_provider import current_connection, current_task_id, direct_model_scope, set_task_id

    if (task.params or {}).get("perception_provider") != "agent":
        with direct_model_scope():
            yield
        return
    with _AGENT_DESCRIPTION_LOCK:
        task_id, connection = current_task_id(), current_connection()
        set_task_id(task.id, connection=task.metadata.get("connection") or "")
        try:
            yield
        finally:
            set_task_id(task_id, connection=connection)


@app.post("/api/tasks/{task_id}/assay-context", response_model=AssayContextResponse)
def prepare_task_assay_context(task_id: str, payload: AssayContextRequest | None = None) -> AssayContextResponse:
    task = _get_task_or_404(task_id)
    if task.type not in {"full_pipeline", "bioactivity_extraction", "data_merge"} or task.status != "completed":
        raise HTTPException(status_code=409, detail="Assay descriptions need a completed extraction with results")
    output_dir = Path(task.result_path).parent if task.result_path else task_directory(task.id, task.created_at)
    pdf_doc = _ensure_pdf_or_404(task.pdf_id)
    try:
        with _task_model_scope(task):
            context = _task_assay_context(
                task, output_dir, pdf_doc, str((task.params or {}).get("lang") or DEFAULT_OCR_LANG),
                refresh=bool(payload and payload.refresh),
            )
    except (PerceptionPromptNeeded, AssayDescriptionsBusy):
        return AssayContextResponse(pending=True)
    return AssayContextResponse(assay_context=context)


def _task_assays(task_id: str, *, locked: bool = False) -> AssayResultResponse:
    task = _get_task_or_404(task_id)
    if task.type not in {"bioactivity_extraction", "full_pipeline"}:
        raise HTTPException(status_code=400, detail="Task does not contain assay data")
    if task.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")
    if task.type == "full_pipeline":
        output_dir = Path(task.result_path).parent if task.result_path else task_directory(task.id, task.created_at)
        records = _load_csv_records(output_dir / "assays.csv", output_dir)
        if not records:
            records = task.params.get("assay_records") if isinstance(task.params, dict) else []
        _bind_subjects(task, _load_csv_records(Path(task.result_path), output_dir) if task.result_path else [], records, output_dir, locked=locked)
    else:
        records = task_manager.records(task)
    from utils.measurement_evidence import result_fields

    results = [result_fields(row) for row in records or []]
    positions = MEASUREMENT_REGIONS.get(task_id, {})
    for row in results:
        for column, (expected, region, warning) in positions.get(row.get("COMPOUND_ID"), {}).items():
            if row.get(column) != expected or row.get(f"{column}__source_cell"):
                continue
            page, *box = region
            row[f"{column}__source_page"] = str(page)
            row[f"{column}__source_cell"] = json.dumps({"page": page, "box": box, "warning": warning})
    _complete_measurement_boxes(task, results)
    return AssayResultResponse(
        task=_task_status_response(task, compact_params=task.type == "full_pipeline"),
        records=results,
    )


@app.get("/api/extraction.schema.json")
def extraction_schema() -> dict:
    return Extraction.model_json_schema()


@app.get("/api/tasks/{task_id}/extraction.json", response_model=Extraction)
def get_extraction(task_id: str, assay_task_id: str | None = None) -> Extraction:
    task = _get_task_or_404(task_id)
    if task.type not in {"structure_extraction", "bioactivity_extraction", "full_pipeline"}:
        raise HTTPException(status_code=400, detail="Expected an extraction task")
    if assay_task_id:
        linked = _get_task_or_404(assay_task_id)
        if task.type != "structure_extraction" or linked.type != "bioactivity_extraction" or task.pdf_id != linked.pdf_id:
            raise HTTPException(status_code=409, detail="Activity results must belong to the same PDF")
    structures = _task_structures(task_id).records if task.type != "bioactivity_extraction" else []
    assays = _task_assays(assay_task_id or task_id).records if assay_task_id or task.type != "structure_extraction" else []
    try:
        gaps = extraction_gaps(_task_output_dir(task)) if task.type == "full_pipeline" else []
        return extraction(structures, assays, gaps)
    except (ValueError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=422, detail="Invalid extraction data or source coordinates") from exc


@app.get("/api/tasks/{task_id}/merged", response_model=MergeResultResponse)
def get_task_merged(task_id: str) -> MergeResultResponse:
    task = _get_task_or_404(task_id)
    if task.type != "data_merge":
        raise HTTPException(status_code=400, detail="Task does not contain merged data")
    if task.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")
    records = task_manager.records(task)
    from utils.measurement_evidence import structure_result_fields

    return MergeResultResponse(
        task=_task_reference(task),
        records=[structure_result_fields(row) for row in records],
    )


@app.put("/api/tasks/{task_id}/structures", response_model=StructuresResultResponse)
def update_task_structures(task_id: str, payload: UpdateStructuresRequest) -> StructuresResultResponse:
    with _write_lock(_task_output_dir(_require_editable_task(task_id))):
        return _commit_structure_edit(task_id, payload)


def _commit_structure_edit(task_id: str, payload: UpdateStructuresRequest) -> StructuresResultResponse:
    from utils.assay_context import load_assay_context

    task = _get_task_or_404(task_id)
    if task.type not in {"structure_extraction", "full_pipeline"}:
        raise HTTPException(status_code=400, detail="Task does not contain structure data")
    if task.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")

    current_revision = str((task.params or {}).get("records_revision") or "0")
    if payload.base_revision is not None and payload.base_revision != current_revision:
        raise HTTPException(status_code=409, detail="These records changed in another session. Reload before applying your edit.")
    records = payload.records
    if not isinstance(records, list):
        raise HTTPException(status_code=400, detail="Records must be a list")

    from utils.measurement_evidence import observation_values, structure_result_fields, user_measurement_edits

    records = [structure_result_fields({**row, **observation_values(row), **user_measurement_edits(row)}) for row in records]
    csv_path = Path(task.result_path or (task_directory(task_id) / "structures.csv"))
    filtered_csv_path = _get_filtered_structures_csv_path(task)
    import uuid
    revision = uuid.uuid4().hex
    revision_dir = csv_path.parent / "record_revisions"
    revision_dir.mkdir(parents=True, exist_ok=True)
    previous_records = _load_csv_records(csv_path, csv_path.parent) if csv_path.exists() else task_manager.records(task)
    revision_path = revision_dir / f"{datetime.utcnow().strftime('%Y%m%dT%H%M%S%f')}_{revision}.json"
    from utils.review_audit import changes, digest
    previous_records = _normalize_records(previous_records, csv_path.parent, with_record_ids=True)
    records = _normalize_records(records, csv_path.parent, with_record_ids=True)
    ids = [row['RECORD_ID'] for row in records]
    if len(set(ids)) != len(ids):
        raise HTTPException(status_code=400, detail="Each record must have a unique identity")
    from utils.document_harness import sequence_structure

    restore_sequences(previous_records, csv_path.parent)
    previous = {row["RECORD_ID"]: row for row in previous_records}
    for row in records:
        prior = previous.get(row["RECORD_ID"], {})
        if prior.get("DRAFT_MOLBLOCK") and row.get("SMILES") and row.get("SEGMENT_FILE") == prior.get("SEGMENT_FILE"):
            _validate_correction(row["SMILES"], row.get("MOLBLOCK", ""))
        if row.get("SEQUENCE_REVIEW_SOURCE") != "user" or row.get("STRUCTURE_TYPE") != "sequence_only":
            continue
        if row.get("SEQUENCE_TEXT") == prior.get("SEQUENCE_TEXT"):
            continue
        cyclic = str(prior.get("SEQUENCE_CYCLIC")).lower() == "true"
        row["SEQUENCE_SMILES"] = sequence_structure(row.get("SEQUENCE_TEXT"), cyclic)
        row["SEQUENCE_STATUS"] = "reviewed" if row["SEQUENCE_SMILES"] else "unresolved"
    if task.type == "full_pipeline":
        _bind_subjects(task, records, _load_csv_records(csv_path.parent / "assays.csv", csv_path.parent), csv_path.parent, locked=True)
    record_changes = changes(previous_records, records)
    if not record_changes:
        return StructuresResultResponse(
            task=_task_reference(task),
            records=previous_records,
            filtered_records=_load_csv_records(filtered_csv_path, csv_path.parent),
            assay_context=load_assay_context(csv_path.parent),
        )
    prior_ids = {row["RECORD_ID"]: row.get("COMPOUND_ID") for row in previous_records}
    renamed = [
        (row["SUBJECT_ID"], row["COMPOUND_ID"]) for row in records
        if row.get("SUBJECT_ID") and prior_ids.get(row["RECORD_ID"]) not in (None, row["COMPOUND_ID"])
    ]
    session = str(payload.actor_session or '')[:128]
    actor = ({"kind": "browser_session", "label": "Browser " + hashlib.sha256(session.encode()).hexdigest()[:8]}
             if session else {"kind": "unknown", "label": "API · author not recorded"})
    event = {"revision": revision, "base_revision": current_revision,
        "saved_at": datetime.utcnow().isoformat() + "Z", "records": previous_records,
        "after_records": records, "changes": record_changes, "actor": actor,
        "reason": payload.reason[:200], "restore_of": payload.restore_of,
        "before_sha256": digest(previous_records), "after_sha256": digest(records)}
    pending_event = revision_path.with_suffix('.tmp')
    pending_event.write_text(json.dumps(event, ensure_ascii=False))
    original_csv = csv_path.read_bytes() if csv_path.exists() else None
    df = pd.DataFrame(records) if records else pd.DataFrame(columns=["COMPOUND_ID", "SMILES"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=csv_path.parent, suffix=".csv", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        _write_csv(df, temporary_path)
        temporary_path.replace(csv_path)
    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()

    params = dict(task.params or {})
    params["records_revision"] = revision
    if task.type == "full_pipeline":
        params["structure_records_count"] = len(records)
        if "structure_records" in params:
            params["structure_records"] = records
        (csv_path.parent / "merged.csv").unlink(missing_ok=True)
    try:
        task_manager.update(task_id, data=records, params=params,
                            result_path=str(csv_path), message="Structures updated")
    except Exception:
        rollback_path = csv_path.with_suffix('.rollback.tmp')
        if original_csv is None:
            csv_path.unlink(missing_ok=True)
        else:
            rollback_path.write_bytes(original_csv)
            rollback_path.replace(csv_path)
        raise
    pending_event.replace(revision_path)
    _sync_renamed_subjects(renamed, csv_path.parent)
    updated = _get_task_or_404(task_id)
    try:
        _write_sar_review_report(updated, records)
    except Exception as exc:
        print(f"SAR report refresh failed after save: {type(exc).__name__}")
    filtered_records = _load_csv_records(filtered_csv_path, csv_path.parent)
    return StructuresResultResponse(
        task=_task_reference(updated),
        records=records,
        filtered_records=filtered_records,
        assay_context=load_assay_context(csv_path.parent),
    )


def _write_sar_review_report(task, records, *, persist=True):
    from utils.sar_harness import save_sar_report
    folder = _task_output_dir(task)
    try:
        coverage = json.loads((folder / "coverage_report.json").read_text())
    except (OSError, ValueError):
        coverage = {}
    params = task.params or {}
    pages = params.get("detected_assay_pages") if "detected_assay_pages" in params else params.get("assay_pages")
    if pages is not None and not isinstance(pages, list):
        pages = parse_pages_input(str(pages), None)
    assay_records = _load_csv_records(folder / "assays.csv", folder) if task.type == "full_pipeline" else None
    return save_sar_report(
        folder, records, page_entities=coverage.get("page_entities"),
        result_pages=pages, assay_records=assay_records, persist=persist,
    )


@app.get("/api/tasks/{task_id}/sar")
def get_sar_review_report(task_id: str):
    task = _get_task_or_404(task_id)
    from skills.registry import canonical_skill_name
    from utils.measurement_evidence import structure_result_fields

    try:
        report = json.loads((_task_output_dir(task) / 'sar_harness.json').read_text())
    except (OSError, ValueError):
        report = None
    if not isinstance(report, dict) or not isinstance(report.get('gaps'), list):
        records = [structure_result_fields(row) for row in _structure_records_for_task(task)]
        report = _write_sar_review_report(task, records, persist=False)
    for key in ("attempts", "next_actions"):
        report[key] = [
            {**entry, "operation": canonical_skill_name(entry["operation"])}
            for entry in report.get(key, ())
        ]
    report["operations"] = {canonical_skill_name(name): details for name, details in report.get("operations", {}).items()}
    return report


def _structure_records_for_task(task):
    path = Path(task.result_path) if task.result_path else _task_output_dir(task) / "structures.csv"
    return _load_csv_records(path, path.parent) if path.exists() else task_manager.records(task)


def _review_events(task, records=None):
    from utils.review_audit import read_events
    path = Path(task.result_path) if task.result_path else _task_output_dir(task) / "structures.csv"
    revision_dir = path.parent / "record_revisions"
    committed = str((task.params or {}).get('records_revision') or '0')
    for pending in revision_dir.glob('*.tmp'):
        try:
            if json.loads(pending.read_text()).get('revision') == committed:
                pending.replace(pending.with_suffix('.json'))
        except (OSError, ValueError): pass
    events = read_events(path.parent / "record_revisions",
                         records if records is not None else _structure_records_for_task(task))
    from utils.review_audit import changes
    for event in events:
        event['records'] = _normalize_records(event['records'], path.parent, with_record_ids=True)
        event['after_records'] = _normalize_records(event['after_records'], path.parent, with_record_ids=True)
        event['changes'] = changes(event['records'], event['after_records'])
    return [event for event in events if event['changes']]


@app.get("/api/tasks/{task_id}/structures/history")
def structure_revision_history(task_id: str, record_id: Optional[str] = None):
    task = _get_task_or_404(task_id)
    entries = []
    for item in reversed(_review_events(task)):
        if record_id and not any(c['record_id'] == record_id for c in item['changes']): continue
        entries.append({key: item.get(key) for key in ("revision", "base_revision", "saved_at", "reason", "actor", "restore_of", "changes")})
    return {"revisions": entries, "current_revision": str((task.params or {}).get("records_revision") or "0")}


def _accuracy_stamp(task: Task, path: Path) -> tuple:
    def stamp(target):
        try:
            stat = target.stat()
            return stat.st_mtime_ns, stat.st_size
        except OSError:
            return None
    return (stamp(path), stamp(path.parent / "record_revisions"),
            str((task.params or {}).get('records_revision') or '0'))


def _task_accuracy(task: Task) -> dict | None:
    from utils.review_audit import correction_kinds, document_accuracy

    path = Path(task.result_path) if task.result_path else _task_output_dir(task) / "structures.csv"
    stamp = _accuracy_stamp(task, path)
    cached = _ACCURACY_CACHE.get(task.id)
    if cached and cached[0] == stamp:
        return deepcopy(cached[1])
    records = _structure_records_for_task(task)
    if not records:
        return None
    events = _review_events(task, records) if (path.parent / "record_revisions").is_dir() else []
    result = document_accuracy(events, records)
    result.update(
        task_id=task.id, type=task.type, pdf_id=task.pdf_id, created_at=task.created_at.isoformat(),
        revisions=len(events),
        corrections=sum(1 for event in events for change in event["changes"]
                        for kind in correction_kinds(change) if kind != "record"),
    )
    if len(_ACCURACY_CACHE) >= 1024:
        _ACCURACY_CACHE.clear()
    _ACCURACY_CACHE[task.id] = (stamp, result)
    return deepcopy(result)


@app.get("/api/tasks/{task_id}/accuracy")
def task_accuracy(task_id: str) -> dict:
    task = _get_task_or_404(task_id)
    accuracy = _task_accuracy(task)
    if accuracy is None:
        raise HTTPException(status_code=404, detail="Task does not contain structure data")
    return accuracy


_ACCURACY_CACHE: dict[str, tuple[tuple, dict]] = {}


@app.get("/api/accuracy")
def accuracy_summary(type: Optional[str] = None, since: Optional[str] = None) -> dict:
    since_ts = datetime.fromisoformat(since).timestamp() if since else None
    documents = []
    for task in task_manager.summaries_where(status="completed", type={"structure_extraction", "full_pipeline", "bioactivity_extraction"}):
        record = task_manager.get(task["task_id"])
        if record is None or (type and record.type != type):
            continue
        if since_ts and record.created_at.timestamp() < since_ts:
            continue
        accuracy = _task_accuracy(record)
        if accuracy is not None:
            documents.append(accuracy)

    def pooled(section):
        total = sum(d[section]["total"] for d in documents)
        corrected = sum(d[section]["corrected"] for d in documents)
        return {"total": total, "corrected": corrected,
                "accuracy": round(1 - corrected / total, 4) if total else None}

    reviewed = [d for d in documents if d["revisions"]]
    return {
        "documents": len(documents),
        "reviewed_documents": len(reviewed),
        "documents_with_corrections": sum(1 for d in reviewed if any(d[s]["corrected"] for s in ("structure", "identifier", "measurement"))),
        "pooled": {section: pooled(section) for section in ("structure", "identifier", "measurement")},
        "drafts": {"total": sum(d["structure"]["drafts"] for d in documents),
                   "resolved": sum(d["structure"]["resolved"] for d in documents)},
        "per_document": documents,
    }


@app.post("/api/tasks/{task_id}/structures/restore", response_model=StructuresResultResponse)
def restore_structure_revision(task_id: str, payload: dict = Body(...)):
    from utils.review_audit import restore_records
    if not isinstance(payload.get('base_revision'), str):
        raise HTTPException(status_code=400, detail="A current revision is required")
    task = _require_editable_task(task_id)
    event = next((e for e in _review_events(task) if e['revision'] == payload.get('revision')), None)
    if event is None: raise HTTPException(status_code=404, detail="Revision not found")
    try:
        records = restore_records(_structure_records_for_task(task), event,
            scope=payload.get('scope', 'version'), record_id=payload.get('record_id'),
            field=payload.get('field'), side=payload.get('side', 'before'))
    except ValueError as exc: raise HTTPException(status_code=400, detail=str(exc))
    return update_task_structures(task_id, UpdateStructuresRequest(records=records,
        base_revision=payload['base_revision'], actor_session=payload.get('actor_session'),
        reason='restore_' + payload.get('scope', 'version'), restore_of=event['revision']))


@app.post("/api/tasks/{task_id}/structures/undo", response_model=StructuresResultResponse)
def undo_last_structure_edit(task_id: str, payload: dict = Body(default={})):
    events = _review_events(_require_editable_task(task_id))
    if not events: raise HTTPException(status_code=404, detail="No saved edit to restore")
    return restore_structure_revision(task_id, {**payload, 'revision': events[-1]['revision'], 'side': 'before'})


class SARRecoveryRequest(BaseModel):
    max_actions: int = 8
    perception_provider: PerceptionProvider | None = None


@app.post("/api/tasks/{task_id}/sar/recover", response_model=TaskStatusResponse, status_code=202)
def queue_sar_recovery(task_id: str, payload: SARRecoveryRequest):
    source = _get_task_or_404(task_id)
    if source.status != "completed" or source.type not in {"structure_extraction", "full_pipeline"}:
        raise HTTPException(status_code=409, detail="Open a completed structure task before recovery")
    if not 1 <= payload.max_actions <= 16:
        raise HTTPException(status_code=422, detail="Recovery budget must be between 1 and 16 actions")
    source_params = source.params or {}
    provider = payload.perception_provider or source_params.get("perception_provider") or "deployment"
    connection = require_connection(task_manager) if provider == "agent" else source.metadata.get("connection")
    if source.metadata.get("connection") and provider != "agent":
        raise HTTPException(status_code=409, detail="This task requires agent perception")
    task = _create_task("structure_extraction", pdf_id=source.pdf_id, params={
        "source_task_id": task_id,
        "goal": "SAR evidence recovery",
        "max_actions": payload.max_actions,
        "assemble_markush": bool(source_params.get("assemble_markush", True)),
        "perception_provider": provider,
    }, metadata={"connection": connection} if connection else {"browser_owner": source.metadata.get("browser_owner")})
    output = task_directory(task.id, task.created_at)
    output.mkdir(parents=True, exist_ok=True)
    (output / "source_records.json").write_text(json.dumps(_structure_records_for_task(source), ensure_ascii=False))
    _enqueue_work_item(task, "sar_recovery", args=[task_id, payload.max_actions])
    return _task_status_response(_get_task_or_404(task.id))


async def launch_sar_recovery_task(task_id: str, source_task_id: str, max_actions: int):
    async with task_semaphore:
        source = _get_task_or_404(source_task_id)
        pdf = _ensure_pdf_or_404(source.pdf_id)
        folder = task_directory(task_id)
        try:
            records = json.loads((folder / "source_records.json").read_text())
            from utils.sar_harness import new_recovery_session
            source_report = new_recovery_session(_write_sar_review_report(source, records, persist=False))
            try:
                coverage = json.loads((_task_output_dir(source) / "coverage_report.json").read_text())
            except (OSError, ValueError): coverage = {}
            (folder / "sar_harness.json").write_text(json.dumps(source_report, ensure_ascii=False))
            inventory = coverage.get("page_entities") or []
            from utils.page_extractor import PAGE_INVENTORY_VERSION, PageEntityExtractor

            inventory_cache = folder / f"recovery_page_inventory_v{PAGE_INVENTORY_VERSION}.json"
            inventory_refreshed = any(int(item.get("inventory_version") or 0) < PAGE_INVENTORY_VERSION for item in inventory)
            if inventory_refreshed:
                if inventory_cache.exists():
                    inventory = json.loads(inventory_cache.read_text())
                else:
                    task_manager.update(task_id, status="running", progress=.03, message="Refreshing document evidence inventory")
                    extractor = PageEntityExtractor(check_cancel=lambda: _raise_if_task_canceled(task_id))
                    inventory = await _run_interruptible_step(task_id, "Refreshing evidence inventory",
                        lambda: extractor.extract_pages(
                            str(pdf.stored_path), [int(item['page_num']) for item in inventory],
                        ))
                    inventory_cache.write_text(json.dumps(inventory, ensure_ascii=False))
                    _record_page_read_failures(coverage, inventory, extractor.failed_pages)
                coverage["page_entities"] = inventory
            if source.type == "full_pipeline" and "sequence_pages" not in coverage:
                from utils.document_harness import DocumentHarness

                def refresh_sequence_evidence():
                    audit_path = str(folder / "model_calls.jsonl")
                    def check_cancel():
                        _raise_if_task_canceled(task_id)

                    sequence_pages = detect_sequence_pages(str(pdf.stored_path), audit_path, check_cancel=check_cancel)
                    harness = DocumentHarness(
                        str(pdf.stored_path), str(folder),
                        structure_pages=[int(item["page_num"]) for item in inventory],
                        sequence_pages=sequence_pages, check_cancel=check_cancel,
                        failed_structure_pages=coverage.get("failed_structure_pages", ()) or (),
                    )
                    harness.ensure_sequences()
                    reconciled = harness.reconcile_structures(records)
                    reconciled.extend(harness.sequence_rows(reconciled))
                    return reconciled, harness.write_outputs(reconciled)

                records, evidence_paths = await _run_interruptible_step(
                    task_id, "Refreshing source sequences", refresh_sequence_evidence,
                )
                coverage = json.loads(Path(evidence_paths["coverage"]).read_text(encoding="utf-8"))
            result_pages = (source.params or {}).get("detected_assay_pages")
            if result_pages is not None: result_pages = list(result_pages)
            inventory = coverage.get("page_entities") or []
            inventoried_pages = {item["page_num"] for item in inventory}
            if inventory:
                from utils.document_harness import DocumentHarness

                missing_pages = sorted(set(range(1, pdf.total_pages + 1)) - inventoried_pages)
                if missing_pages:
                    extractor = PageEntityExtractor(
                        audit_path=str(folder / "model_calls.jsonl"),
                        check_cancel=lambda: _raise_if_task_canceled(task_id),
                    )
                    additions = await _run_interruptible_step(
                        task_id, "Reading remaining document pages",
                        lambda: extractor.extract_pages(str(pdf.stored_path), missing_pages),
                    )
                    _record_page_read_failures(coverage, additions, extractor.failed_pages)
                    inventory = sorted([*inventory, *additions], key=lambda item: item["page_num"])
                    coverage["page_entities"] = inventory
                    sequence_pages = set(coverage.get("sequence_pages") or ())
                    sequence_pages.update(
                        item["page_num"] for item in additions
                        if item.get("sequences") or item.get("sequence_annotations")
                    )
                    coverage["sequence_pages"] = sorted(sequence_pages)
                harness = DocumentHarness(str(pdf.stored_path))
                harness.page_entities = inventory
                harness.attach_sequence_evidence(records)
                if inventory_refreshed or missing_pages:
                    records.extend(harness.sequence_rows(records))
            task_manager.update(task_id, status="running", progress=.05, message="Inspecting document-wide SAR evidence gaps")
            from skills.registry import canonical_skill_name
            from utils.sar_harness import recover_sar_rows

            filtered = _load_csv_records(_get_filtered_structures_csv_path(source), _task_output_dir(source))
            markush_groups = _load_markush_relationships(_get_markush_relationships_path(source))
            def progress(current, total, action):
                _raise_if_task_canceled(task_id)
                task_manager.update(task_id, progress=min(.95, .05 + .85*current/max(1,total)), message=f"Recovering evidence: {canonical_skill_name(action['operation'])}")
            updated, report = await _run_interruptible_step(task_id, "Recovering SAR evidence",
                lambda: recover_sar_rows(records, str(pdf.stored_path), str(folder), page_entities=coverage.get("page_entities"),
                    result_pages=result_pages, max_actions=max_actions, audit_path=str(folder / "model_calls.jsonl"), progress=progress,
                    filtered_structures=filtered, markush_groups=markush_groups))
            _raise_if_task_canceled(task_id)
            path = folder / "structures.csv"
            _write_csv(pd.DataFrame(updated), path)
            if filtered:
                _write_csv(pd.DataFrame(filtered), folder / "filtered_structures.csv")
            for path_to_group in sorted(folder.glob("assembly_recovery_*/markush_relationships.json")):
                markush_groups.append(json.loads(path_to_group.read_text(encoding="utf-8")))
            if markush_groups:
                (folder / "markush_relationships.json").write_text(json.dumps(markush_groups, ensure_ascii=False), encoding="utf-8")
            if coverage:
                from utils.sequence_evidence import sequence_listing_coverage

                if coverage.get("page_entities"):
                    coverage["sequence_listing"] = sequence_listing_coverage(coverage["page_entities"])
                (folder / "coverage_report.json").write_text(json.dumps(coverage, ensure_ascii=False))
            params = dict(_get_task_or_404(task_id).params or {})
            params['sar_open_gaps'] = report['coverage']['open_gaps']
            params['sar_gaps_by_field'] = report['coverage']['gaps_by_field']
            params['sar_execution_status'] = report['execution_status']
            if report.get('result_pages') is not None: params['detected_assay_pages'] = report['result_pages']
            blocked = report.get('execution_status') == 'blocked_provider'
            task_manager.update(task_id, status="failed" if blocked else "completed", progress=1, data=updated, result_path=str(path), params=params,
                error="Model recovery planning failed; saved evidence was preserved" if blocked else None,
                message="Recovery stopped: model planning failed" if blocked else f"Recovery finished: {len(updated)} records, {report['coverage']['open_gaps']} evidence gaps require review")
        except PerceptionPromptNeeded as exc:
            _mark_awaiting_perception(task_id, exc)
        except TaskCanceledError:
            _mark_task_canceled(task_id)
        except Exception as exc:
            task_manager.update(task_id, status="failed", progress=1, message="SAR recovery failed", error=str(exc))


def _task_output_dir(task) -> Path:
    return Path(task.result_path).parent if task.result_path else task_directory(task.id, task.created_at)


def _annotation_artifact_path(value: str, task_dir: Path) -> str:
    if not value:
        return value
    marker = "structures_group_"
    idx = value.find(marker)
    if idx != -1:
        candidate = task_dir / value[idx:]
        if candidate.exists():
            return str(candidate)
    candidate = Path(value)
    if candidate.is_absolute() and candidate.exists():
        return str(candidate)
    alt = (task_dir / candidate).resolve()
    if alt.exists():
        return str(alt)
    return value


def _load_annotation_items(task) -> List[dict]:
    import csv as _csv
    output_dir = _task_output_dir(task)
    if task.type == "full_pipeline":
        csv_path = Path(task.result_path) if task.result_path else (output_dir / "structures.csv")
        records = []
        if csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8-sig") as fh:
                records = [dict(r) for r in _csv.DictReader(fh)]
    else:
        records = task_manager.records(task)
    items: List[dict] = []
    seen_keys = set()
    for idx, rec in enumerate(records):
        if str(rec.get("STRUCTURE_TYPE") or "") != "complete_compound":
            continue
        smiles = str(rec.get("SMILES") or "").strip()
        if not smiles or str(rec.get("FILTERED_OUT") or "").lower() == "true":
            continue
        segment = str(rec.get("SEGMENT_FILE") or rec.get("IMAGE_FILE") or "")
        row_key = os.path.basename(segment) if segment else "row_%d" % idx
        if row_key in seen_keys:
            row_key = "%s_%d" % (row_key, idx)
        seen_keys.add(row_key)
        items.append({
            "row_key": row_key,
            "kind": "complete",
            "compound_id": str(rec.get("COMPOUND_ID") or ""),
            "smiles": smiles,
            "molblock": str(rec.get("MOLNEXTR_RAW_MOLBLOCK") or rec.get("MOLBLOCK") or ""),
            "segment_file": _annotation_artifact_path(segment, output_dir),
            "page": rec.get("PAGE_NUM"),
        })
    for entry in _load_markush_relationships(_get_markush_relationships_path(task)):
        for cand in entry.get("structure_candidates") or []:
            molblock = str(cand.get("molblock_full") or cand.get("molblock") or "")
            smiles = str(cand.get("smiles") or "").strip()
            ref = str(cand.get("ref") or "")
            if not ref or (not molblock and not smiles):
                continue
            items.append({
                "row_key": "raw_%s" % ref,
                "kind": "raw_%s" % (str(cand.get("structure_type") or "candidate")),
                "compound_id": str(cand.get("markush_cell") or ""),
                "smiles": smiles,
                "molblock": str(cand.get("molblock_molnextr_raw") or molblock),
                "segment_file": _annotation_artifact_path(
                    str(cand.get("segment_file") or ""), output_dir),
                "page": cand.get("page"),
            })
    return items


def _annotations_path(task) -> Path:
    return _task_output_dir(task) / "annotations.json"


def _load_annotations(task) -> Dict[str, dict]:
    path = _annotations_path(task)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload.get("annotations") or {}
    except (OSError, ValueError) as exc:
        corrupt = path.with_name(path.name + ".corrupt-%d" % int(time.time()))
        try:
            os.replace(path, corrupt)
        except OSError:
            pass
        raise HTTPException(status_code=500,
                            detail="annotations.json unreadable; moved to %s" % corrupt.name) from exc


def _save_annotations(task, annotations: Dict[str, dict]) -> None:
    path = _annotations_path(task)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"annotations": annotations}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, path)


def _smiles_from_molblock(molblock: str) -> str:
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromMolBlock(molblock)
        if mol is None:
            return ""
        return Chem.MolToSmiles(mol)
    except Exception:
        return ""


_ANNOTATION_BUCKET = {
    "complete": "ordinary_structure",
    "raw_markush": "markush_layout",
    "raw_fragment": "attachment_fragment",
    "raw_text_substituent": "markush_layout",
}


@app.get("/api/tasks/{task_id}/annotation-items", response_model=AnnotationItemsResponse)
def get_annotation_items(task_id: str) -> AnnotationItemsResponse:
    task = _get_task_or_404(task_id)
    if task.type not in {"structure_extraction", "full_pipeline"}:
        raise HTTPException(status_code=400, detail="Task does not contain structure data")
    if task.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")
    items = _load_annotation_items(task)
    counts = {"complete": 0, "raw": 0}
    for item in items:
        counts["raw" if item["kind"].startswith("raw_") else "complete"] += 1
    return AnnotationItemsResponse(items=items, counts=counts)


@app.get("/api/tasks/{task_id}/annotations", response_model=AnnotationsResponse)
def get_task_annotations(task_id: str) -> AnnotationsResponse:
    task = _get_task_or_404(task_id)
    return AnnotationsResponse(annotations=_load_annotations(task))


@app.post("/api/tasks/{task_id}/annotations", response_model=AnnotationsResponse)
def upsert_task_annotation(task_id: str, payload: AnnotationUpsertRequest) -> AnnotationsResponse:
    task = _require_editable_task(task_id)
    if payload.status not in {"confirmed", "wrong", "corrected"}:
        raise HTTPException(status_code=400, detail="status must be confirmed|wrong|corrected")
    with _write_lock(_task_output_dir(task)):
        return _upsert_annotation(task, payload)


def _upsert_annotation(task, payload: AnnotationUpsertRequest) -> AnnotationsResponse:
    annotations = _load_annotations(task)
    record = dict(annotations.get(payload.row_key) or {})
    if payload.status != "corrected":
        record.pop("corrected_molblock", None)
        record.pop("corrected_smiles", None)
    record.update({
        "row_key": payload.row_key,
        "status": payload.status,
        "original_smiles": payload.original_smiles or record.get("original_smiles"),
        "segment_file": payload.segment_file or record.get("segment_file"),
        "compound_id": payload.compound_id or record.get("compound_id"),
        "kind": payload.kind or record.get("kind"),
        "updated_at": datetime.utcnow().isoformat(timespec="seconds"),
    })
    if payload.status == "corrected":
        if not payload.corrected_molblock:
            raise HTTPException(status_code=400,
                                detail="corrected requires the editor molblock")
        smiles = _smiles_from_molblock(payload.corrected_molblock)
        if not smiles:
            raise HTTPException(status_code=400, detail="editor molblock is not readable")
        record["corrected_molblock"] = payload.corrected_molblock
        record["corrected_smiles"] = smiles
    annotations[payload.row_key] = record
    _save_annotations(task, annotations)
    return AnnotationsResponse(annotations=annotations)


@app.delete("/api/tasks/{task_id}")
def delete_task(task_id: str) -> TaskStatusResponse:
    task = _require_editable_task(task_id)
    updated = task_manager.update(task_id, status="deleted", data=None,
                                  message="Task artifacts deleted")
    if updated is None or updated.status != "deleted":
        raise HTTPException(status_code=409, detail="An active task cannot be deleted")
    with task_manager.database.transaction() as db:
        db.execute("DELETE FROM extraction_identities WHERE task_id = ?", (task.id,))
    try:
        shutil.rmtree(task_directory(task.id, task.created_at))
    except FileNotFoundError:
        pass
    from utils.metering import forget_task
    from utils.perception_provider import forget_task as forget_requests
    forget_task(task.id)
    forget_requests(task.id)
    return _task_reference(updated)


@app.get("/api/tasks/{task_id}/annotations/export")
@limit_request_work(upload_capacity)
def export_task_annotations(task_id: str):
    task = _get_task_or_404(task_id)
    items = {item["row_key"]: item for item in _load_annotation_items(task)}
    annotations = _load_annotations(task)
    lines = []
    for row_key, record in annotations.items():
        item = items.get(row_key, {})
        line = {
            "row_key": row_key,
            "label": record.get("status"),
            "source": item.get("kind") or record.get("kind"),
            "structure_type_bucket": _ANNOTATION_BUCKET.get(item.get("kind") or ""),
            "raw_molblock": item.get("molblock"),
            "compound_id": record.get("compound_id"),
            "segment_file": item.get("segment_file") or record.get("segment_file"),
            "page": item.get("page"),
            "original_smiles": item.get("smiles") or record.get("original_smiles"),
            "corrected_smiles": record.get("corrected_smiles"),
            "corrected_molblock": record.get("corrected_molblock"),
            "updated_at": record.get("updated_at"),
        }
        lines.append(json.dumps(line, ensure_ascii=False))
    content = "\n".join(lines) + ("\n" if lines else "")
    return Response(
        content=content,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="%s_annotations.jsonl"' % task_id},
    )


def merge_structure_activity_records(
    structures_df: pd.DataFrame,
    activity_data: List[Dict[str, Any]],
    output_dir: Path,
    filename: str = "merged.csv",
) -> Optional[Path]:
    if "COMPOUND_ID" not in structures_df.columns:
        print("Structure data does not contain COMPOUND_ID")
        return None

    assay_data_dict: Dict[str, Dict[str, Any]] = {}
    for record in activity_data:
        if 'COMPOUND_ID' in record and record['COMPOUND_ID']:
            compound_id = str(record['COMPOUND_ID'])
            assay_values: Dict[str, Any] = {}
            for key, value in record.items():
                if key == 'COMPOUND_ID':
                    continue
                if "__" in str(key):
                    assay_values[str(key)] = _stringify(value)
                    continue
                value_text, metadata = _flatten_assay_value(str(key), value)
                assay_values[_assay_column_name(str(key), str(metadata.get("unit") or ""))] = value_text
            if assay_values:
                assay_data_dict.setdefault(compound_id, {}).update(assay_values)

    print(f"Activity data for {len(assay_data_dict)} compounds")

    merged_df = structures_df.copy()
    merged_df['COMPOUND_ID'] = merged_df['COMPOUND_ID'].astype(str)

    all_assay_fields = set()
    for assay_values in assay_data_dict.values():
        all_assay_fields.update(assay_values.keys())

    for field in all_assay_fields:
        if field not in merged_df.columns:
            merged_df[field] = None

    from utils.measurement_evidence import measurement_link_status, split_unverified_measurements

    assay_subjects = pd.Series(
        [is_assay_subject_structure(row) for row in merged_df.to_dict("records")],
        index=merged_df.index,
        dtype=bool,
    )
    assay_only_rows = []
    for compound_id, assay_values in assay_data_dict.items():
        assay_values, unverified = split_unverified_measurements(assay_values)
        mask = assay_subjects & (merged_df['COMPOUND_ID'] == compound_id)
        matches = merged_df.loc[mask]
        status = measurement_link_status(matches.get('SMILES', pd.Series(dtype=str)).fillna(''))
        if status:
            unverified = {**assay_values, **unverified}
            assay_values = {}
        if unverified:
            assay_only_rows.append({'COMPOUND_ID': compound_id, 'SMILES': '', **unverified,
                'MEASUREMENT_LINK_STATUS': status or 'identifier_unverified'})
        for field, value in assay_values.items():
            merged_df.loc[mask, field] = value

    if assay_only_rows:
        merged_df = pd.concat([merged_df, pd.DataFrame(assay_only_rows)], ignore_index=True)

    from utils.measurement_evidence import observation_values, result_fields, user_measurement_edits

    merged_df = merged_df[list(result_fields(dict.fromkeys(merged_df.columns)))].copy()
    for index, row in merged_df.iterrows():
        for column, value in {**observation_values(row), **user_measurement_edits(row)}.items():
            merged_df.at[index, column] = value

    from utils.measurement_evidence import removed_measurements
    merged_df = merged_df.drop(columns=list(removed_measurements(merged_df.to_dict('records'))), errors='ignore')
    merged_csv_path = output_dir / filename
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(merged_df, merged_csv_path)
    print(f"Merged data saved to {merged_csv_path}")

    return merged_csv_path


def merge_structure_activity_data(structure_task_id: str, activity_data: List[Dict[str, Any]], output_dir: Path) -> Optional[Path]:
    try:
        structure_task = task_manager.get(structure_task_id)
        if not structure_task or structure_task.status != "completed" or not structure_task.result_path:
            print(f"Structure task {structure_task_id} not completed or no result")
            return None

        structure_csv_path = Path(structure_task.result_path)
        if not structure_csv_path.exists():
            print(f"Structure CSV not found: {structure_csv_path}")
            return None

        structures_df = pd.read_csv(structure_csv_path)
        print(f"Loaded {len(structures_df)} structures from {structure_csv_path}")

    except Exception as e:
        print(f"Error loading structure data: {e}")
        return None

    return merge_structure_activity_records(structures_df, activity_data, output_dir)


def _linked_structure_task_id(task: Task) -> str:
    metadata = task.metadata or {}
    params = task.params or {}
    candidates = [
        metadata.get("structure_task_id"),
        params.get("structure_task_id"),
    ]
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def _assay_dicts_from_json_files(task_output_dir: Path, assay_names=()) -> Dict[str, Dict[str, Any]]:
    try:
        aggregate = json.loads((task_output_dir / "assay_results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        aggregate = None
    if isinstance(aggregate, dict) and all(isinstance(value, dict) for value in aggregate.values()):
        return aggregate

    names_by_stem: Dict[str, set[str]] = {}
    for name in assay_names:
        stem = name.replace(" ", "_").replace("/", "_")
        names_by_stem.setdefault(stem, set()).add(name)
    assay_dicts: Dict[str, Dict[str, Any]] = {}
    for json_path in sorted(task_output_dir.glob("*_assay_data.json")):
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and payload:
            stem = json_path.stem[: -len("_assay_data")]
            names = names_by_stem.get(stem, {stem})
            if len(names) == 1:
                assay_dicts[next(iter(names))] = payload
    return assay_dicts


_EXPORT_AUDIT_PATTERNS = (
    "model_calls.jsonl", "*warnings.json", "task_steps.jsonl", "task_queue.jsonl", "extraction_ledger.json",
)


def _full_pipeline_zip_key(task: Task, directory: Path) -> bytes:
    inputs = {path for path in directory.iterdir() if path.is_file() and path.suffix in {'.csv', '.txt', '.json', '.jsonl'}}
    for pattern in ('*assay_data.json', 'assay_results.json', *_EXPORT_AUDIT_PATTERNS):
        inputs.update(directory.rglob(pattern))
    artifacts = []
    for path in sorted(inputs):
        try:
            stat = path.stat()
        except OSError:
            return b''
        artifacts.append((str(path.relative_to(directory)), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    payload = json.dumps((8, task.params, task_manager.records(task), artifacts), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest().encode('ascii')


def _export_record(row: dict) -> dict:
    return {key: value for key, value in row.items() if key.split("__", 1)[0] != "DRAFT_MOLBLOCK"}


def _export_result_table(path: Path) -> bytes | None:
    from utils.measurement_evidence import result_fields, structure_result_fields

    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            return None
        fields = list(_export_record(result_fields(dict.fromkeys(reader.fieldnames))))
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        changed = fields != reader.fieldnames
        for row in reader:
            result = {
                key: "'" + value if isinstance(value, str) and value.startswith(_CSV_FORMULA_PREFIXES) else value
                for key, value in _export_record(structure_result_fields(row)).items()
            }
            changed |= result != row
            writer.writerow(result)
    return output.getvalue().encode("utf-8-sig") if changed else None


def _build_results_zip(
    task: Task,
    task_output_dir: Path,
    merged_csv_path: Optional[Path] = None,
    *,
    cache_key: bytes = b"",
    molecule_csv_path: Optional[Path] = None,
) -> Path:
    zip_path = task_output_dir / f"{task.id}_results.zip"
    task_output_dir.mkdir(parents=True, exist_ok=True)
    if not (task_output_dir / "assay_metadata.txt").exists():
        _write_assay_metadata({}, task_output_dir / "assay_metadata.txt")

    with tempfile.TemporaryDirectory(dir=task_output_dir) as staging:
        temporary_zip = Path(staging) / zip_path.name
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.comment = cache_key
            written_arcnames: set[str] = set()

            def write_file(path: Path | None, arcname: str) -> None:
                if not path or not path.exists() or not path.is_file():
                    return
                if arcname in written_arcnames:
                    return
                result_tables = {"structures.csv", "filtered_structures.csv", "bioactivity.csv",
                                 "merged_results.csv", "audit/structure_candidates.csv"}
                contents = _export_result_table(path) if arcname in result_tables else None
                if contents is None:
                    archive.write(path, arcname)
                else:
                    archive.writestr(arcname, contents)
                written_arcnames.add(arcname)

            source_structures = task_output_dir / "structures.csv"
            candidates = [
                (merged_csv_path, "merged_results.csv"),
                (molecule_csv_path or source_structures, "structures.csv"),
                (task_output_dir / "filtered_structures.csv", "filtered_structures.csv"),
                (task_output_dir / "markush_relationships.json", "markush_relationships.json"),
                (task_output_dir / "sequences.csv", "sequences.csv"),
                (task_output_dir / "coverage_report.json", "audit/coverage_report.json"),
                (task_output_dir / "document_ledger.json", "audit/document_ledger.json"),
                (task_output_dir / "sar_harness.json", "audit/sar_harness.json"),
                (task_output_dir / "series_member_synthesis.json", "audit/series_member_synthesis.json"),
                (task_output_dir / "assay_page_contents.json", "audit/assay_page_contents.json"),
                (task_output_dir / "assays.csv", "bioactivity.csv"),
                (task_output_dir / "assay_metadata.txt", "assay_metadata.txt"),
            ]
            if molecule_csv_path is not None:
                candidates.append((source_structures, "audit/structure_candidates.csv"))
            if task.result_path:
                result_path = Path(task.result_path)
                candidates.append((result_path, result_path.name))
            for path, arcname in candidates:
                write_file(path, arcname)

            rows = task_manager.records(task)
            if rows:
                records = [_export_record(row) for row in rows]
                archive.writestr("raw_task_records.json", json.dumps(records, ensure_ascii=False, indent=2))

            for json_path in sorted([*task_output_dir.rglob("*assay_data.json"), *task_output_dir.rglob("assay_results.json")]):
                if json_path.is_file():
                    write_file(json_path, f"raw_assay_json/{json_path.relative_to(task_output_dir)}")
            for pattern in _EXPORT_AUDIT_PATTERNS:
                for audit_path in sorted(task_output_dir.rglob(pattern)):
                    write_file(audit_path, f"audit/{audit_path.relative_to(task_output_dir)}")
        temporary_zip.replace(zip_path)
    return zip_path


@app.post("/api/tasks/{task_id}/exports", response_model=TaskStatusResponse, status_code=202)
def queue_results_export(task_id: str) -> TaskStatusResponse:
    source = _get_task_or_404(task_id)
    if source.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")
    if source.type == "results_export" or not source.result_path:
        raise HTTPException(status_code=404, detail="No result set to export")
    metadata = {}
    if connection := source.metadata.get("connection"):
        if bearer_digest() == connection:
            metadata = {"connection": connection, "review_task_id": source.id}
    export = _create_task("results_export", pdf_id=source.pdf_id, params={"source_task_id": task_id}, metadata=metadata)
    _enqueue_work_item(export, export.type, args=[task_id])
    return _task_status_response(_get_task_or_404(export.id))


async def launch_results_export(task_id: str, source_task_id: str) -> None:
    task_manager.update(task_id, status="running", progress=.1, message="Packaging results")
    try:
        path = await _run_interruptible_step(task_id, "Packaging results", lambda: _prepare_results_export(source_task_id))
        _raise_if_task_canceled(task_id)
        folder = task_directory(task_id)
        folder.mkdir(parents=True, exist_ok=True)
        artifact = folder / "results.zip"
        temporary = folder / ".results.zip"
        temporary.unlink(missing_ok=True)
        os.link(path, temporary)
        temporary.replace(artifact)
        task_manager.update(task_id, status="completed", progress=1, result_path=str(artifact), message="Export ready")
    except TaskCanceledError:
        _mark_task_canceled(task_id)
    except HTTPException as exc:
        task_manager.update(task_id, status="failed", progress=1, error=str(exc.detail), message="Export failed")
    except Exception as exc:
        task_manager.update(task_id, status="failed", progress=1, error=str(exc), message="Export failed")


_WORKSPACE_RESULT_SETTINGS = {
    "structure_filter_strictness", "assemble_markush", "lang", "pages", "assay_names",
    "detected_structure_pages", "detected_assay_pages", "detected_assay_names", "detected_pages",
    "auto_detect_pages", "auto_detect_assay_names",
}


class WorkspaceExportRequest(BaseModel):
    view: WorkspaceView = Field(default_factory=WorkspaceView)
    include_source: bool = False
    assay_task_id: str | None = None


@app.post("/api/tasks/{task_id}/workspace")
def export_workspace(task_id: str, payload: WorkspaceExportRequest):
    import fcntl
    from starlette.background import BackgroundTask
    from . import workspace_archive as archive

    task = _get_task_or_404(task_id)
    types = {"full_pipeline", "structure_extraction", "bioactivity_extraction"}
    if task.status != "completed" or task.type not in types:
        raise HTTPException(status_code=409, detail="Open a completed extraction to export a workspace")
    pdf = _ensure_pdf_or_404(task.pdf_id)
    if len(payload.view.model_dump_json().encode()) > 256 * 1024:
        raise HTTPException(status_code=413, detail="Workspace view exceeds the size limit")
    assays = task if task.type in {"full_pipeline", "bioactivity_extraction"} else None
    structure = task if task.type in {"full_pipeline", "structure_extraction"} else None
    if payload.assay_task_id:
        assays = _get_task_or_404(payload.assay_task_id)
        if (task.type != "structure_extraction" or assays.type != "bioactivity_extraction"
                or assays.status != "completed" or assays.pdf_id != task.pdf_id):
            raise HTTPException(status_code=409, detail="The activity results must belong to the same PDF")
    artifacts = [
        task_directory(summary["task_id"], summary["created_at"])
        for summary in task_manager.summaries_where(pdf_id=pdf.id, status="completed", type=types)
    ]
    writer = archive.ArchiveWriter(artifacts)
    directory = tempfile.TemporaryDirectory()
    try:
        fields = dict(structures=[], filtered=[], assays=[], relationships=[], annotations={}, revisions=[],
                      assay_context=[], current_revision="0")
        if structure:
            folder = _task_output_dir(structure)
            with _write_lock(folder):
                structure = _get_task_or_404(structure.id)
                result = _task_structures(structure.id, locked=True)
                fields["structures"] = writer.record_refs(result.records, folder)
                fields["filtered"] = writer.record_refs(result.filtered_records, folder)
                fields["relationships"] = writer.portable(
                    _load_markush_relationships(_get_markush_relationships_path(structure)), folder)
                fields["annotations"] = writer.portable(_load_annotations(structure), folder)
                fields["assay_context"] = writer.portable(result.assay_context, folder)
                fields["current_revision"] = str(structure.params.get("records_revision") or "0")
                for event in _review_events(structure):
                    fields["revisions"].append(writer.revision(event, folder))
        if assays:
            fields["assays"] = writer.record_refs(_task_assays(assays.id, locked=assays is task).records,
                                                  _task_output_dir(assays))
        workspace = archive.Workspace(
            source=archive.ArchiveSource(id=pdf.id, name=pdf.filename, sha256=pdf.content_sha256,
                                         included=payload.include_source),
            type="full_pipeline" if structure and assays else task.type,
            view=payload.view, rows=writer.rows,
            settings={key: value for key, value in task.params.items() if key in _WORKSPACE_RESULT_SETTINGS},
            **fields,
        )
        path = Path(directory.name) / "workspace.bci"
        writer.write(path, workspace, pdf.stored_path if payload.include_source else None)
    except archive.ArchiveError as exc:
        directory.cleanup()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except BaseException:
        directory.cleanup()
        raise
    return FileResponse(path, media_type=archive.MEDIA_TYPE, filename=f"{Path(pdf.filename).stem}.bci",
                        background=BackgroundTask(directory.cleanup), headers={"Cache-Control": "no-store"})


def _write_workspace_records(path, rows, columns):
    columns = list(dict.fromkeys([*columns, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, columns)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                          if isinstance(value, (dict, list)) else value for key, value in row.items()} for row in rows)


@app.post("/api/workspaces/import", status_code=201)
def import_workspace(file: UploadFile = File(...), pdf_id: str | None = Form(default=None)):
    from . import workspace_archive as archive
    from utils.review_audit import digest

    request = http_request.get()
    if request and request.headers.get("authorization"):
        owner = {"connection": require_connection(task_manager)}
    elif browser := workbench_owner(task_manager):
        owner = {"browser_owner": browser}
    else:
        raise HTTPException(status_code=401, detail="A task session is required")
    task = _create_task("workspace_import", metadata=owner)
    folder = task_directory(task.id, task.created_at)
    registered = None
    with tempfile.TemporaryDirectory(dir=TASK_OUTPUT_ROOT) as directory:
        staging = Path(directory)
        compressed = staging / "upload.bci"
        content = staging / "content"
        content.mkdir()
        size = 0
        with compressed.open("wb") as output:
            while chunk := file.file.read(UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > archive.MAX_UPLOAD:
                    raise HTTPException(status_code=413, detail="Workspace archive exceeds the upload limit")
                output.write(chunk)
        try:
            workspace = archive.read_workspace(compressed, content)
            source_id = pdf_id or workspace.source.id
            if any(len(value) != 32 or not all(char in "0123456789abcdef" for char in value)
                   for value in (source_id, workspace.source.id)):
                raise archive.ArchiveError("Invalid workspace PDF identifier")
            pdf = pdf_manager.get(workspace.source.id)
            if pdf is not None and pdf.content_sha256 != workspace.source.sha256:
                pdf = None
            if pdf is None and pdf_id and not workspace.source.included:
                pdf = pdf_manager.get(source_id)
                if pdf is not None and pdf.content_sha256 != workspace.source.sha256:
                    raise HTTPException(status_code=409, detail="The selected PDF does not match this workspace")
            if not pdf and not workspace.source.included:
                raise HTTPException(status_code=409, detail="Upload the original PDF and open this archive again")
            if len(workspace.view.model_dump_json().encode()) > 256 * 1024:
                raise archive.ArchiveError("Workspace view exceeds the size limit")

            restored = [archive.restore_paths(row, content / "evidence", folder / "evidence")
                        for row in workspace.rows]
            structures = [restored[ref] for ref in workspace.structures]
            assays = [restored[ref] for ref in workspace.assays]
            filtered = [restored[ref] for ref in workspace.filtered]
            task.type = workspace.type
            task.status = "completed"
            task.progress = 1.0
            task.message = "Workspace imported"
            task.params = {key: value for key, value in workspace.settings.items() if key in _WORKSPACE_RESULT_SETTINGS}
            task.params["records_revision"] = workspace.current_revision
            task.params["workspace_view"] = workspace.view.model_dump(exclude_none=True)
            if task.type != "bioactivity_extraction":
                _write_workspace_records(content / "structures.csv", structures, ("RECORD_ID", "COMPOUND_ID", "SMILES"))
                _write_workspace_records(content / "filtered_structures.csv", filtered, ("COMPOUND_ID", "SMILES"))
                task.result_path = str(folder / "structures.csv")
                if task.type == "structure_extraction":
                    task.data = structures
            if task.type != "structure_extraction":
                _write_workspace_records(content / "assays.csv", assays, ("COMPOUND_ID",))
                if task.type == "bioactivity_extraction":
                    task.result_path = str(folder / "assays.csv")
                    task.data = assays
            for name, value in (("markush_relationships.json", workspace.relationships),
                                ("annotations.json", {"annotations": workspace.annotations})):
                restored_value = archive.restore_paths(value, content / "evidence", folder / "evidence")
                (content / name).write_text(json.dumps(restored_value, ensure_ascii=False), encoding="utf-8")
            if workspace.revisions:
                revisions = content / "record_revisions"
                revisions.mkdir()
                for index, revision in enumerate(workspace.revisions):
                    before = [restored[ref] for ref in revision.before]
                    after = [restored[ref] for ref in revision.after]
                    event = {**revision.model_dump(exclude={"before", "after"}), "records": before,
                             "after_records": after, "before_sha256": digest(before), "after_sha256": digest(after)}
                    (revisions / f"{index:08d}.json").write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
            for blob in (content / "evidence").iterdir():
                if blob.is_file():
                    blob.unlink()
            if not pdf:
                try:
                    pdf = registered = pdf_manager.register(content / archive.SOURCE_MEMBER, workspace.source.name)
                except (ValueError, RuntimeError) as exc:
                    raise archive.ArchiveError("The archive source is not a readable PDF") from exc
            if workspace.source.included:
                (content / archive.SOURCE_MEMBER).unlink()
            task.pdf_id = pdf.id
            try:
                with task_manager.database.transaction() as db:
                    task_manager.save(task, db, create=True)
                    folder.parent.mkdir(parents=True, exist_ok=True)
                    content.rename(folder)
            except BaseException:
                if folder.is_dir():
                    shutil.rmtree(folder)
                if registered:
                    pdf_manager.remove(registered.id)
                raise
        except (archive.ArchiveError, json.JSONDecodeError, RecursionError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"task": _task_status_response(task)}


@app.get("/api/tasks/{task_id}/download")
def download_task_artifact(task_id: str) -> FileResponse:
    task = _get_task_or_404(task_id)
    if task.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")
    if task.type != "results_export" or not task.result_path:
        raise HTTPException(status_code=409, detail="Queue an export before downloading results")
    path = Path(task.result_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Export file missing")
    return FileResponse(path, filename="biocheminsight_results.zip", media_type="application/zip")


def _prepare_results_export(task_id: str) -> Path:
    task = _get_task_or_404(task_id)

    if task.status != "completed":
        raise HTTPException(status_code=409, detail="Task has not completed")
    if not task.result_path:
        raise HTTPException(status_code=404, detail="No artifact available")

    if task.type == "full_pipeline":
        task_output_dir = Path(task.result_path).parent
        structures_path = task_output_dir / "structures.csv"
        cached_zip = task_output_dir / f"{task.id}_results.zip"
        cache_key = _full_pipeline_zip_key(task, task_output_dir)
        try:
            with zipfile.ZipFile(cached_zip) as archive:
                if cache_key and archive.comment == cache_key:
                    return cached_zip
        except (OSError, zipfile.BadZipFile):
            pass
        with tempfile.TemporaryDirectory() as staging:
            merged_csv_path = None
            molecule_csv_path = None
            merge_failed = False
            if structures_path.is_file():
                try:
                    from pipeline import merge_data

                    structures_df = pd.read_csv(structures_path, dtype=str, keep_default_na=False)
                    if "STRUCTURE_TYPE" in structures_df:
                        kinds = structures_df["STRUCTURE_TYPE"].fillna("").str.strip().str.lower()
                        evidence = kinds.isin({"markush", "fragment", "text_substituent"})
                        if evidence.any():
                            structures_df = structures_df.loc[~evidence].copy()
                            molecule_csv_path = Path(staging) / "structures.csv"
                            structures_df.to_csv(molecule_csv_path, encoding="utf-8-sig", index=False)
                    assay_data_dicts = _assay_dicts_from_json_files(
                        task_output_dir, (task.params or {}).get("detected_assay_names") or ()
                    )
                    if assay_data_dicts:
                        merged_csv_path = Path(merge_data(structures_df, assay_data_dicts, staging, resolve_with_model=False))
                except Exception as exc:
                    merge_failed = True
                    print(f"Warning: full-pipeline merge for download failed: {exc}")
            zip_path = _build_results_zip(
                task, task_output_dir, merged_csv_path, cache_key=b'' if merge_failed else cache_key,
                molecule_csv_path=molecule_csv_path,
            )
        return zip_path

    if task.type == "bioactivity_extraction":
        structure_task_id = _linked_structure_task_id(task)
        if structure_task_id:
            task_output_dir = Path(task.result_path).parent
            merged_csv_path = merge_structure_activity_data(structure_task_id, task_manager.records(task), task_output_dir)

            if merged_csv_path and merged_csv_path.exists():
                zip_path = _build_results_zip(task, task_output_dir, merged_csv_path)
                return zip_path

    if task.type == "data_merge":
        csv_path = Path(task.result_path)
        if not csv_path.exists():
            raise HTTPException(status_code=404, detail="Artifact file missing")
        zip_path = _build_results_zip(task, csv_path.parent, csv_path)
        return zip_path

    csv_path = Path(task.result_path)

    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Artifact file missing")

    zip_path = _build_results_zip(task, csv_path.parent, csv_path)
    return zip_path


_ARTIFACT_MAX_BYTES = 64 * 1024 * 1024


def _served_artifact(path: str) -> Path:
    artifact_path = Path(path).resolve()
    task_root = TASK_OUTPUT_ROOT.resolve()
    if artifact_path.is_relative_to(task_root):
        owner_path = artifact_path.relative_to(task_root)
        try:
            _get_task_or_404(artifact_task_id(owner_path))
        except HTTPException as exc:
            raise HTTPException(status_code=404, detail="Artifact not found") from exc
        return artifact_path
    evidence_roots = [folder / "manual_regions" for folder in PDF_STORAGE.glob("*/")]
    if any(artifact_path.is_relative_to(root) for root in evidence_roots):
        return artifact_path
    raise HTTPException(status_code=403, detail="Access to path is not permitted")


@app.get("/api/artifacts")
def get_artifact(path: str) -> dict:
    artifact_path = _served_artifact(path)
    if not artifact_path.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    if artifact_path.stat().st_size > _ARTIFACT_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Artifact is too large to serve")
    try:
        content = artifact_path.read_bytes()
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    encoded = base64.b64encode(content).decode("utf-8")
    suffix = artifact_path.suffix.lower()
    mime = "image/png" if suffix in {".png", ".jpg", ".jpeg"} else "application/octet-stream"
    return {"path": str(artifact_path), "content": encoded, "mime_type": mime}
