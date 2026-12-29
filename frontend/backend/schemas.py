from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Literal, Dict, List, Optional

from pydantic import BaseModel, BeforeValidator, Field, field_validator, validator

try:
    import constants as project_constants
except ImportError:
    project_constants = None

DEFAULT_OCR_LANG = str(getattr(project_constants, "PADDLEOCR_LANG", "auto") or "auto")

PerceptionProvider = Annotated[
    Literal["deployment", "agent"],
    BeforeValidator(lambda value: "deployment" if value == "gemma" else value),
]

SUPPORTED_STRUCTURE_FILTER_STRICTNESS = {'strict', 'balanced', 'permissive'}

class UploadPDFResponse(BaseModel):
    pdf_id: str = Field(..., description="Identifier assigned to the uploaded PDF")
    filename: str
    total_pages: int


class TaskStepStatus(BaseModel):
    name: str
    status: str
    elapsed_ms: int | None
    attempts: int


class TaskUsage(BaseModel):
    answered_requests: int | None
    agent_tokens: int | None
    deployment_calls: int
    deployment_tokens: int | None
    deployment_token_calls: int


class TaskExecutionStatus(BaseModel):
    plan: list[str]
    steps: list[TaskStepStatus]
    result_counts: dict[str, int]
    usage: TaskUsage


class TaskWorkProgress(BaseModel):
    completed: int
    total: int
    unit: str
    estimated_remaining_seconds: int | None = None


class TaskStatusResponse(BaseModel):
    task_id: str
    type: str
    status: str
    progress: float
    message: str
    pdf_id: Optional[str]
    filename: Optional[str] = None
    result_path: Optional[str]
    error: Optional[str]
    params: dict
    created_at: str
    updated_at: str
    last_progress_at: Optional[str] = None
    queue_position: Optional[int] = None
    queued_ahead: Optional[int] = None
    queue_size: Optional[int] = None
    elapsed_seconds: Optional[int] = None
    estimated_remaining_seconds: Optional[int] = None
    estimated_start_seconds: Optional[int] = None
    perception_pending: Optional[int] = None
    retry_pages: Optional[List[int]] = None
    execution: TaskExecutionStatus | None = None
    work_progress: TaskWorkProgress | None = None
    private: bool = False
    can_view_details: bool = True
    can_manage: bool = True
    email_recovery: bool = False

    @field_validator("created_at", "updated_at", "last_progress_at")
    @classmethod
    def serialize_task_timestamp(cls, value: str | None) -> str | None:
        if not value:
            return value
        timestamp = datetime.fromisoformat(value)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        return timestamp.astimezone(timezone.utc).isoformat()


class TaskListResponse(BaseModel):
    tasks: List[TaskStatusResponse]
    revision: str = ""
    running_count: int
    pending_count: int
    awaiting_perception_count: int = 0
    max_concurrent_tasks: int
    structure_task_concurrency: int
    total_count: int = 0
    page: int = 1
    page_size: int = 20
    total_pages: int = 1
    search: str = ""
    status_filter: str = "all"
    type_filter: str = "all"
    date_from: str = ""
    date_to: str = ""
    sort_by: str = "updated_at"
    sort_dir: str = "desc"


class StructureTaskRequest(BaseModel):
    perception_provider: Optional[PerceptionProvider] = Field(
        None, description="Who answers perception requests: the deployment or the calling agent")
    pdf_id: str
    assemble_markush: bool = False
    pages: Optional[str] = Field(None, description="Page selection string, e.g. '1,3,5-7'")
    page_numbers: Optional[List[int]] = Field(None, description="Explicit page numbers to process")
    auto_detect_pages: bool = Field(False, description="Automatically detect likely structure pages")
    structure_filter_strictness: str = Field(
        "strict",
        description="Structure filter strictness (strict | balanced | permissive)",
    )

    @validator("auto_detect_pages", always=True)
    def default_structure_auto_detect(cls, auto_detect_pages, values):
        if auto_detect_pages:
            return True
        if values.get("page_numbers") or values.get("pages"):
            return False
        return True

    @validator("structure_filter_strictness")
    def ensure_filter_strictness(cls, value):
        normalized = (value or "strict").strip().lower()
        if normalized not in SUPPORTED_STRUCTURE_FILTER_STRICTNESS:
            supported = ", ".join(sorted(SUPPORTED_STRUCTURE_FILTER_STRICTNESS))
            raise ValueError(f"Unsupported structure_filter_strictness '{value}'. Supported values: {supported}")
        return normalized


class UpdateStructuresRequest(BaseModel):
    records: List[dict]
    base_revision: Optional[str] = None
    actor_session: Optional[str] = None
    reason: str = "user_edit"
    restore_of: Optional[str] = None


class AnnotationUpsertRequest(BaseModel):
    row_key: str
    status: str
    corrected_molblock: Optional[str] = None
    original_smiles: Optional[str] = None
    segment_file: Optional[str] = None
    compound_id: Optional[str] = None
    kind: Optional[str] = None


class AnnotationItemsResponse(BaseModel):
    items: List[dict]
    counts: dict


class AnnotationsResponse(BaseModel):
    annotations: Dict[str, dict]


class StructuresResultResponse(BaseModel):
    task: TaskStatusResponse
    records: List[dict]
    filtered_records: List[dict] = Field(default_factory=list)
    markush_relationships: List[dict] = Field(default_factory=list)
    assay_context: List[dict] = Field(default_factory=list)


class AssayContextRequest(BaseModel):
    refresh: bool = False


class AssayContextResponse(BaseModel):
    assay_context: List[dict] = Field(default_factory=list)
    pending: bool = False


class AssayTaskRequest(BaseModel):
    perception_provider: Optional[PerceptionProvider] = Field(
        None, description="Who answers perception requests: the deployment or the calling agent")
    pdf_id: str
    assay_names: List[str]
    pages: Optional[str] = Field(None, description="Shared page selection string for all assays")
    page_numbers: Optional[List[int]] = Field(None, description="Explicit page numbers to process")
    auto_detect_pages: bool = Field(False, description="Automatically detect likely assay pages")
    auto_detect_assay_names: bool = Field(False, description="Automatically detect assay names when none are provided")
    lang: str = Field(DEFAULT_OCR_LANG, description="Language hint for OCR/LLM pipeline")
    structure_task_id: Optional[str] = Field(None, description="Optional structure task ID to get compound list for matching")

    @validator("assay_names")
    def ensure_names(cls, value):
        cleaned = [name.strip() for name in value if name and name.strip()]
        if not cleaned:
            return []
        return cleaned

    @validator("auto_detect_pages", always=True)
    def default_assay_page_auto_detect(cls, auto_detect_pages, values):
        if auto_detect_pages:
            return True
        if values.get("page_numbers") or values.get("pages"):
            return False
        return True


class AutoDetectTaskRequest(BaseModel):
    perception_provider: Optional[PerceptionProvider] = Field(
        None, description="Who answers perception requests: the deployment or the calling agent")
    pdf_id: str
    assay_names: List[str] = Field(default_factory=list)
    detect_structure_pages: bool = True
    detect_assay_pages: bool = True
    detect_assay_names: bool = True

    @validator("assay_names", pre=True, always=True)
    def clean_assay_names(cls, value):
        return [str(name).strip() for name in (value or []) if str(name).strip()]


class AssayResultResponse(BaseModel):
    task: TaskStatusResponse
    records: List[dict]


class MergeTaskRequest(BaseModel):
    structure_task_id: str = Field(..., description="Task ID containing structure data")
    assay_task_ids: List[str] = Field(..., description="List of task IDs for assay re-extraction with structure matching")


class MergeResultResponse(BaseModel):
    task: TaskStatusResponse
    records: List[dict]


class FullPipelineRequest(BaseModel):
    notification_email: str | None = Field(None, max_length=254, repr=False)
    perception_provider: Optional[PerceptionProvider] = Field(
        None, description="Who answers perception requests: the deployment or the calling agent")
    previous_task_id: str | None = Field(
        None, description="Terminal agent task to supersede when explicitly starting a new extraction",
    )
    pdf_id: str
    assemble_markush: bool = False
    assay_names: Optional[List[str]] = Field(default=None, description="Assay names to extract (overrides auto-detection)")
    structure_filter_strictness: str = Field("strict", description="Structure filter strictness (strict | balanced | permissive)")
    lang: str = Field(DEFAULT_OCR_LANG, description="Language hint for OCR/LLM pipeline")

    @validator("structure_filter_strictness")
    def ensure_filter_strictness(cls, value):
        normalized = (value or "strict").strip().lower()
        if normalized not in SUPPORTED_STRUCTURE_FILTER_STRICTNESS:
            supported = ", ".join(sorted(SUPPORTED_STRUCTURE_FILTER_STRICTNESS))
            raise ValueError(f"Unsupported structure_filter_strictness '{value}'. Supported values: {supported}")
        return normalized
