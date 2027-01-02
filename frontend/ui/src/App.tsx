import { applyText, attachStructure, captureIndex, cellKind, cellSources, editMeasurement, type CaptureSession, type CellRegion, type CellResult, type CellTarget } from './utils/cellCapture';
import ReviewContextMenu, { type MenuAction, type ReviewMenu } from './components/ReviewContextMenu';
import { formatDuration, formatTaskState } from './utils/taskFormat';
import { useVisiblePolling } from './utils/useVisiblePolling';
import { featuredRecordId, isPublicExampleTask } from './publicExamples';
import React from 'react';
import ReviewGridRow from './components/ReviewGridRow';
import ReviewRowHandle from './components/ReviewRowHandle';
import { moveBefore, recordColumns, storeReviewLayout, useReviewLayout, reviewPageSizes as REVIEW_PAGE_SIZE_OPTIONS } from './utils/reviewLayout';
import ErrorNotice from './components/ErrorNotice';
import ExtractionOptions, { type AssemblyAvailability } from './components/ExtractionOptions';
import ReviewAccess from './components/ReviewAccess';
import AgentJobs from './components/AgentJobs';
import DeleteRow from './components/DeleteRow';
import MeasurementHeading from './components/MeasurementHeading';
import ReviewValueInput from './components/ReviewValueInput';
import CompoundIdInput, { RowIdentifierInput } from './components/CompoundIdInput';
import SequenceReadings, { groupSequences } from './components/SequenceReadings';
import ReviewCompoundCard from './components/ReviewCompoundCard';
import { AssemblySources } from './components/MarkushFragmentPreview';
import { formatCellValue } from './utils/format';
import { draftBlock, draftRejectionReason, saveIdentifier, saveStructure, hasExtractedStructure, hasSourceStructure, isMolecularReviewRow, sequenceSourceLabel, structureIdentityIssue, structureReviewIssue } from './utils/reviewEvidence';
import { peptideSequence, peptideSequenceColumn, peptideSequenceLabel } from './utils/peptideSequence';
import { useEventCallback } from './utils/useEventCallback';
import ReviewPopover from './components/ReviewPopover';
import type { EvidenceGapReport } from './components/ReviewEvidenceGaps';
import ReviewToolbar, {type ReviewToolbarHandle} from './components/ReviewToolbar';
import {applyReviewQuery, groupPath, activeFilter} from './utils/reviewQuery';
import WorkbenchShortcuts from './components/WorkbenchShortcuts';
import { measurementSubject, measurementValues, measurementEdits } from './utils/measurements';
import ResizableSplit from './components/ResizableSplit';
import DocumentLoading, { DocumentTransferStatus } from './components/DocumentLoading';
import { registerLocalPdf } from './utils/pdfSession';
import { evidencePages, measurementSources, observationSources, readEvidenceRect, sourceRect } from './utils/pdfEvidence';
import {
  api,
  fetchReviewHistory,
  restoreReviewRevision,
  cancelTask,
  fetchArtifact,
  fetchBoxArtifact,
  fetchPdfInfo,
  extractPdfRegion,
  fetchTask,
  fetchTaskAssays,
  fetchTaskPartial,
  matchUnlinkedCompounds,
  fetchTaskDownload,
  exportExtraction,
  exportWorkspace,
  importWorkspace,
  type WorkspaceView,
  fetchTaskStructures,
  fetchTasks,
  forgetArtifacts,
  queueAssayTask,
  queueFullPipelineTask,
  resumeTask,
  rerunTask,
  queueStructureTask,
  renderSmilesBatch,
  updateTaskStructures,
  uploadPdf,
  fetchPatentPdf,
} from './api/client';
import type {
  AssayRecord,
  AssayTaskRequest,
  StructureTaskRequest,
  FullPipelineRequest,
  StructureRecord,
  StructuresResult,
  TaskListResponse,
  TaskStatus,
  UploadPDFResponse,
} from './types';
import type { PdfTarget } from './components/PdfPane';
const JobExecution = React.lazy(() => import('./components/JobExecution'));
const ReviewAddDialog = React.lazy(() => import('./components/ReviewAddDialog'));
const ReviewHistory = React.lazy(() => import('./components/ReviewHistory'));
const ReviewEvidenceGaps = React.lazy(() => import('./components/ReviewEvidenceGaps'));
const StructureEditorModal = React.lazy(() => import('./components/StructureEditorModal'));
const PdfPreload = React.lazy(() => import('./components/PdfPreload'));
const PdfThumbnail = React.lazy(() => import('./components/PdfThumbnail'));
const PdfPane = React.lazy(() => import('./components/PdfPane'));
const AnnotationWorkspace = React.lazy(() => import('./components/AnnotationWorkspace'));
const VerificationWorkspace = React.lazy(() => import('./components/VerificationWorkspace'));
import StructureEditorInline, { type StructureEditorInlineHandle } from './components/StructureEditorInline';

type StepId = 1 | 2 | 3 | 4;

type StepKey = 'upload' | 'structures' | 'bioactivity' | 'review';
type StructureFilterStrictness = 'strict' | 'balanced' | 'permissive';
type JobSortBy = 'task_id' | 'updated_at' | 'created_at' | 'type' | 'status' | 'progress' | 'queue_position';
type SortDir = 'asc' | 'desc';

const stepDefinitions: Array<{ id: StepId; label: string; icon: StepKey }> = [
  { id: 1, label: 'Upload PDF', icon: 'upload' },
  { id: 2, label: 'Structures', icon: 'structures' },
  { id: 3, label: 'Activity & ADME', icon: 'bioactivity' },
  { id: 4, label: 'Review', icon: 'review' },
];

const preferredColumnOrder = ['COMPOUND_ID', peptideSequenceColumn, 'SMILES', 'source_pages', 'IMAGE_FILE', 'SEGMENT_FILE'];
const markdownImageRegex = /!\[[^\]]*\]\((data:image\/[^)]+)\)/i;
const isDataImage = (value: string) => value.startsWith('data:image');
const ARTIFACT_CACHE_TARGET_ENTRIES = 80;
const STRUCTURE_PREVIEW_BATCH_SIZE = 16;

function getExplicitStructureSourceTaskId(
  structureTask: TaskStatus | null,
  fullPipelineTask: TaskStatus | null,
): string | undefined {
  if (structureTask?.status === 'completed' && isUsableId(structureTask.task_id)) {
    return structureTask.task_id;
  }
  if (fullPipelineTask?.status === 'completed' && isUsableId(fullPipelineTask.task_id)) {
    return fullPipelineTask.task_id;
  }
  return undefined;
}

function hashPreviewInput(value: string): string {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(36);
}

const STRUCTURE_IGNORED_COLUMNS = new Set([
  'USER_CELL_SOURCES', 'USER_ORIGINAL_SAMPLE_ID', 'REVIEW_ASSAY_SOURCE', 'RECORD_ID', 'SUBJECT_ID', 'BIOACTIVITY_OBSERVATIONS', 'RESULT_ONLY', 'MEASUREMENT_NOTES', 'MEASUREMENT_LINK_STATUS', 'NAME_STRUCTURE_CANDIDATE', 'NAME_STRUCTURE_SOURCE', 'NAME_STRUCTURE_CID', 'STRUCTURE_RECOVERY_STATUS', 'PEPTIDE_GRAPH_VALIDATION', 'PEPTIDE_GRAPH_STATUS',
  'PEPTIDE_NOTATION',
  'Structure',
  'Segment',
  'structure',
  'segment',
  'IMAGE_FILE',
  'SEGMENT_FILE',
  'Image File',
  'Segment File',
  'source_pages',
  'PAGE_NUM',
  'group_id',
  'BOX_COORDS_FILE',
  'PAGE_IMAGE_FILE',
  'MOLBLOCK',
  'SOURCE_MOLBLOCK',
  'DRAFT_MOLBLOCK',
  'molblock',
  'Molblock',
  'STRUCTURE_TYPE',
  'STRUCTURE_FILTER_REASON',
  'STRUCTURE_FILTER_BORDER_SIDES',
  'STRUCTURE_FILTER_STRICTNESS',
  'STRUCTURE_FILTER_RAW_RESPONSE',
  'IS_COMPLETE_COMPOUND',
  'FILTERED_OUT',
  'CANDIDATE_SOURCE',
  'BOX_REVIEW_CONFIDENCE',
  'BOX_REVIEW_EVIDENCE',
  'BOX_REVIEW_RAW_RESPONSE',
  'BOX_REVIEW_STATUS',
  'MOLNEXTR_QUALITY_ISSUES',
  'RAW_COMPOUND_ID',
  'CANONICAL_COMPOUND_ID',
  'ALIAS_RESOLUTION_SOURCE',
  'ID_CONFIDENCE',
  'ID_EVIDENCE',
  'ID_RAW_RESPONSE',
  'ID_SOURCE',
  'INITIAL_COMPOUND_ID',
  'INITIAL_ID_CONFIDENCE',
  'INITIAL_ID_EVIDENCE',
  'INITIAL_ID_RAW_RESPONSE',
  'VISUAL_ROLE',
  'SEQUENCE_REGIONS', 'SEQUENCE_CYCLIC', 'SEQUENCE_SOURCE_TEXT', 'SEQUENCE_REVIEW_SOURCE', 'SEQUENCE_ORIGINAL',
  'FRAGMENT_SMILES',
  'MOLNEXTR_EXPECTED_STRUCTURE_TYPE',
  'MOLNEXTR_EXPERT_WEIGHTS',
  'MOLNEXTR_ROUTED_EXPERT',
  'MOLNEXTR_ROUTING_CONFIDENCE',
  'MOLNEXTR_ROUTING_FORCED_COMPLETE',
  'MOLNEXTR_ROUTING_FORCED_DEFAULT',
  'MOLNEXTR_ROUTING_REQUIRED_THRESHOLD',
  'MOLNEXTR_ROUTING_STRATEGY',
  'MOLNEXTR_CONFIDENCE',
  'MARKUSH_ASSEMBLY_STATUS',
  'MARKUSH_SCAFFOLD_REGION',
  'MARKUSH_SCAFFOLD_REF',
  'MARKUSH_FRAGMENT_REFS',
  'MARKUSH_FRAGMENT_SOURCES',
  'MARKUSH_FRAGMENT_PAGE',
  'MARKUSH_SCAFFOLD_PAGE',
  'MARKUSH_SCAFFOLD_IMAGE_FILE',
  'MARKUSH_SCAFFOLD_BOX_COORDS_FILE',
  'MARKUSH_SCAFFOLD_PAGE_IMAGE_FILE',
  'MARKUSH_VARIABLE_POSITIONS',
  'MARKUSH_ASSEMBLY_METHOD',
  'MARKUSH_NORMALIZATION_NOTES',
  'MARKUSH_SCAFFOLD_CONFIDENCE',
  'MARKUSH_FRAGMENT_CONFIDENCES',
  'MARKUSH_ASSEMBLY_VISUAL_REVIEW',
  'STRUCTURE_CONFIDENCE_REVIEW',
  'STRUCTURE_POSE_CLEANUP',
  'STRUCTURE_POSE_SOURCE',
]);
const STRUCTURE_COLUMN_LABELS: Record<string, string> = {
  [peptideSequenceColumn]: peptideSequenceLabel,
  COMPOUND_ID: 'Compound ID',
  COMPOUND_NAME: 'Compound name',
  ANNOTATION_TEXT: 'Source annotation',
};

const StepGlyph: React.FC<{ type: StepKey; className?: string }> = ({ type, className }) => {
  switch (type) {
    case 'upload':
      return (
        <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
          <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
          <path d="M14 3v5h5" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
          <path d="M9 12h6M9 15h6M9 18h4" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
        </svg>
      );
    case 'structures':
      return (
        <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
          <path
            d="M8.5 4.5 4 7v6l4.5 2.5L13 13V7L8.5 4.5Zm9.5 3-4.5 2.5v6L18 18.5 22.5 16v-6L18 7.5Z"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.4"
            strokeLinejoin="round"
          />
        </svg>
      );
    case 'bioactivity':
      return (
        <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
          <path d="M5 20V11" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M11 20V5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M17 20V9" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          <path d="M3 20h18" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
        </svg>
      );
    case 'review':
    default:
      return (
        <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
          <path d="M7 5h10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          <path d="M7 9h6" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
          <path d="m9 17 2 2 4-4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          <rect x="5" y="3" width="14" height="18" rx="2" ry="2" fill="none" stroke="currentColor" strokeWidth="1.3" />
        </svg>
      );
  }
};

const Icon: React.FC<{
  name: 'first' | 'previous' | 'next' | 'last' | 'open' | 'close' | 'cancel' | 'download' | 'play' | 'retry' | 'search' | 'table' | 'cards' | 'filter' | 'check';
  className?: string;
}> = ({ name, className }) => {
  if (name === 'close' || name === 'table' || name === 'cards' || name === 'filter' || name === 'check') {
    const paths = {close: 'M5 5l14 14M19 5 5 19', table: 'M3 3h18v18H3z M3 9h18 M9 9v12 M3 15h18', cards: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z', filter: 'M4 6h16 M7 12h10 M10 18h4', check: 'm5 12 4 4 10-10'};
    return <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]} /></svg>;
  }
  if (name === 'search') {
    return <svg className={className} viewBox="0 0 24 24" aria-hidden="true"><circle cx="10" cy="10" r="6" fill="none" stroke="currentColor" strokeWidth="1.6" /><path d="m15 15 5 5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" /></svg>;
  }
  if (name === 'open') {
    return (
      <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
        <path d="M14 5h5v5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        <path d="m13 11 6-6" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        <path d="M19 14v4a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
      </svg>
    );
  }
  if (name === 'cancel') {
    return (
      <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="8" fill="none" stroke="currentColor" strokeWidth="1.7" />
        <path d="m9 9 6 6M15 9l-6 6" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    );
  }
  if (name === 'download') {
    return (
      <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 4v10" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        <path d="m8 10 4 4 4-4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M5 19h14" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
      </svg>
    );
  }
  if (name === 'play') {
    return (
      <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
        <path d="M8 5.8v12.4L18 12 8 5.8Z" fill="currentColor" />
      </svg>
    );
  }
  if (name === 'retry') {
    return (
      <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
        <path d="M20 12a8 8 0 1 1-2.4-5.7" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
        <path d="M20 4v4.5h-4.5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    );
  }
  if (name === 'first' || name === 'last') {
    const flip = name === 'last' ? 'scale(-1 1) translate(-24 0)' : undefined;
    return (
      <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
        <g transform={flip}>
          <path d="M6 5v14" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
          <path d="m18 6-7 6 7 6" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
        </g>
      </svg>
    );
  }
  const flip = name === 'next' ? 'scale(-1 1) translate(-24 0)' : undefined;
  return (
    <svg className={className} viewBox="0 0 24 24" aria-hidden="true">
      <g transform={flip}>
        <path d="m15 6-7 6 7 6" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
      </g>
    </svg>
  );
};


function parsePagesInput(input: string): number[] {
  if (!input.trim()) {
    return [];
  }
  const pages = new Set<number>();
  for (const rawPart of input.split(',')) {
    const part = rawPart.trim();
    if (!part) continue;
    if (part.includes('-')) {
      const [startStr, endStr] = part.split('-', 2);
      const start = Number(startStr);
      const end = Number(endStr);
      if (Number.isInteger(start) && Number.isInteger(end)) {
        const min = Math.min(start, end);
        const max = Math.max(start, end);
        for (let page = min; page <= max; page += 1) {
          if (page > 0) pages.add(page);
        }
      }
    } else {
      const value = Number(part);
      if (Number.isInteger(value) && value > 0) {
        pages.add(value);
      }
    }
  }
  return Array.from(pages).sort((a, b) => a - b);
}

function pagesToString(pages: number[]): string {
  return pages.join(', ');
}

function sameExtractionRequest(task: TaskStatus, request: object): boolean {
  const params = task.params ?? {};
  const canonical = (key: string, value: unknown) => key === 'pages'
    ? (Array.isArray(value) && value.length ? pagesToString(value.map(Number)) : '')
    : JSON.stringify(value ?? undefined);
  return Object.entries(request).every(([key, value]) => key === 'pdf_id' || canonical(key, params[key]) === canonical(key, value));
}

function parsePageListParam(value: unknown): number[] {
  if (Array.isArray(value)) {
    const pages = value
      .map((item) => Number(item))
      .filter((item) => Number.isInteger(item) && item > 0);
    return Array.from(new Set(pages)).sort((a, b) => a - b);
  }
  if (typeof value === 'string') {
    return parsePagesInput(value);
  }
  return [];
}

function parseStringListParam(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  return value
    .map((item) => (typeof item === 'string' ? item.trim() : String(item ?? '').trim()))
    .filter(Boolean);
}

function isTaskInFlight(task: TaskStatus | null): boolean {
  return Boolean(task && (task.status === 'running' || task.status === 'pending' || task.status === 'awaiting_perception'));
}

function isTaskTerminal(task: TaskStatus | null): boolean {
  return Boolean(task && (task.status === 'completed' || task.status === 'failed' || task.status === 'canceled' || task.status === 'deleted'));
}

const LONG_PERCEPTION_WAIT_MS = 5 * 60_000;

function hasLongPerceptionWait(task: TaskStatus): boolean {
  return task.status === 'awaiting_perception' &&
    task.perception_pending !== 0 &&
    Date.now() - Date.parse(task.updated_at) >= LONG_PERCEPTION_WAIT_MS;
}

function useTaskPolling(options: {
  task: TaskStatus | null;
  trackedRef: React.MutableRefObject<Record<string, string | undefined>>;
  key: string;
  refresh: (taskId: string, signal: AbortSignal) => Promise<unknown>;
  clearTask: () => void;
  onError: (message: string) => void;
  baseInterval?: number;
}): void {
  const { task, trackedRef, key, refresh, clearTask, onError, baseInterval = 1800 } = options;
  const previous = React.useRef({ id: '', signature: '', steady: 0 });
  const taskId = task && !isTaskTerminal(task) ? task.task_id : null;
  useVisiblePolling(taskId, async (signal) => {
    if (!taskId || !task) return;
    const signature = `${task.progress}|${task.message}|${task.status}`;
    const same = previous.current.id === taskId && previous.current.signature === signature;
    previous.current = { id: taskId, signature, steady: same ? Math.min(previous.current.steady + 1, 3) : 0 };
    try {
      await refresh(taskId, signal);
    } catch (err) {
      if (signal.aborted || trackedRef.current[key] !== taskId) return;
      if (isHttpNotFound(err)) clearTask();
      else onError(err instanceof Error ? err.message : 'Unable to refresh task');
    }
  }, () => task && hasLongPerceptionWait(task) && previous.current.steady === 3
    ? 15_000 : baseInterval * (1 + previous.current.steady), false);
}

function isCancelableTask(task: TaskStatus | null): boolean {
  return Boolean(task && task.can_manage !== false && !task.private && !task.task_id.startsWith('pending-') && isTaskInFlight(task));
}

function getTaskDisplayProgress(task: TaskStatus | null): number {
  if (!task) return 0;
  if (task.status === 'completed') return 1;
  const progress = Number(task.progress ?? 0);
  if (!Number.isFinite(progress)) return 0;
  return Math.max(0, Math.min(1, progress));
}

function isHttpNotFound(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const response = (err as { response?: { status?: number } }).response;
  return response?.status === 404;
}

function formatTaskType(type: string): string {
  const labels: Record<string, string> = {
    auto_detect_plan: 'Detection plan',
    structure_extraction: 'Structure extraction',
    bioactivity_extraction: 'Bioactivity extraction',
    full_pipeline: 'Document extraction',
    patent_import: 'Patent import',
    data_merge: 'Merge',
    results_export: 'Results export',
  };
  return labels[type] ?? type.replace(/_/g, ' ');
}

function hasJobResultView({ type, status, pdf_id }: TaskStatus): boolean {
  if (type === 'patent_import') return status === 'completed' && isUsableId(pdf_id);
  return ['structure_extraction', 'bioactivity_extraction', 'full_pipeline', 'auto_detect_plan'].includes(type);
}

function formatTaskTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

function formatTaskDateTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleString([], {
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

const jobTypeOptions = [
  'patent_import',
  'auto_detect_plan',
  'structure_extraction',
  'bioactivity_extraction',
  'full_pipeline',
  'data_merge',
];

function readStoredJson<T>(key: string, fallback: T): T {
  if (typeof window === 'undefined') return fallback;
  try {
    const raw = window.localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : fallback;
  } catch {
    return fallback;
  }
}

function storeJson(key: string, value: unknown): void {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* localStorage can be unavailable; ignore persistence only */
  }
}

const REVIEW_VIEW_STORAGE_KEY = 'bci:review:view';
const REVIEW_COLUMNS_STORAGE_KEY = 'bci:review:columns';
const PEPTIDE_SEQUENCE_DEFAULT_STORAGE_KEY = 'bci:review:peptide-sequence-default';

function buildAddonStorageKey(kind: 'structure' | 'assay', pdfId?: string, taskId?: string): string | null {
  if (!isUsableId(pdfId) || !isUsableId(taskId)) return null;
  return `bci:${kind}:pending-addon:${pdfId}:${taskId}`;
}

function loadStoredPages(key: string | null): number[] {
  if (!key || typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) return [];
    return parsePageListParam(JSON.parse(raw));
  } catch {
    return [];
  }
}

function storePages(key: string | null, pages: number[]): void {
  if (!key || typeof window === 'undefined') return;
  try {
    if (!pages.length) {
      window.localStorage.removeItem(key);
    } else {
      window.localStorage.setItem(key, JSON.stringify(pages));
    }
  } catch {
    /* localStorage can be unavailable; ignore persistence only */
  }
}

function getTaskSelectedPages(task: TaskStatus | null): number[] {
  if (!task) return [];
  const detected = parsePageListParam(task.params?.detected_pages);
  if (detected.length) return detected;
  return parsePageListParam(task.params?.pages);
}

function summarizePageDelta(nextPages: number[], taskPages: number[]): string {
  const nextSet = new Set(nextPages);
  const taskSet = new Set(taskPages);
  const added = nextPages.filter((page) => !taskSet.has(page));
  const removed = taskPages.filter((page) => !nextSet.has(page));
  const parts: string[] = [];
  if (added.length) {
    parts.push(`added ${added.length} page${added.length === 1 ? '' : 's'}`);
  }
  if (removed.length) {
    parts.push(`removed ${removed.length} page${removed.length === 1 ? '' : 's'}`);
  }
  return parts.join(' and ');
}

function parseTaskActivePages(task: TaskStatus | null): number[] {
  if (!isTaskInFlight(task)) return [];
  const text = `${task?.message ?? ''} ${task?.params?.current_page ?? ''}`;
  const pages = new Set<number>();
  const singlePatterns = [
    /\bpage\s+(\d+)\b/gi,
    /\bcurrent[_\s-]*page\s*[:=]?\s*(\d+)\b/gi,
  ];
  singlePatterns.forEach((pattern) => {
    let match: RegExpExecArray | null;
    while ((match = pattern.exec(text))) {
      const page = Number(match[1]);
      if (Number.isInteger(page) && page > 0) pages.add(page);
    }
  });
  const rangePattern = /\bpages\s+(\d+)\s*[-–]\s*(\d+)\b/gi;
  let rangeMatch: RegExpExecArray | null;
  while ((rangeMatch = rangePattern.exec(text))) {
    const start = Number(rangeMatch[1]);
    const end = Number(rangeMatch[2]);
    if (!Number.isInteger(start) || !Number.isInteger(end)) continue;
    const min = Math.max(1, Math.min(start, end));
    const max = Math.max(start, end);
    for (let page = min; page <= max && page < min + 24; page += 1) {
      pages.add(page);
    }
  }
  return Array.from(pages).sort((a, b) => a - b);
}

function getRecordMergeKey(record: Record<string, unknown>): string {
  return [
    record.COMPOUND_ID ?? '',
    record.PAGE_NUM ?? record.page_num ?? record.page ?? '',
    record.SMILES ?? '',
    record.SEGMENT_FILE ?? record.Segment ?? '',
  ].join('|');
}

function mergeStructureRecordLists(base: StructureRecord[], extras: StructureRecord[]): StructureRecord[] {
  const merged = [...base.map((record) => ({ ...record }))];
  const seen = new Set(merged.map((record) => getRecordMergeKey(record as Record<string, unknown>)));
  extras.forEach((record) => {
    const cloned = { ...record };
    const key = getRecordMergeKey(cloned as Record<string, unknown>);
    if (seen.has(key)) return;
    seen.add(key);
    merged.push(cloned);
  });
  return merged;
}

function mergeAssayRecordLists(base: AssayRecord[], extras: AssayRecord[]): AssayRecord[] {
  const byCompound = new Map<string, AssayRecord>();
  base.forEach((record, index) => {
    const key = formatCellValue(record.COMPOUND_ID).trim() || `__base_${index}`;
    byCompound.set(key, { ...record });
  });
  extras.forEach((record, index) => {
    const key = formatCellValue(record.COMPOUND_ID).trim() || `__extra_${index}`;
    byCompound.set(key, { ...(byCompound.get(key) ?? {}), ...record });
  });
  return Array.from(byCompound.values());
}

function parseAssayNames(input: string): string[] {
  if (!input.trim()) return [];
  const seen = new Set<string>();
  const names: string[] = [];
  input
    .split(/[;,\n\r]/)
    .map((name) => name.trim())
    .filter(Boolean)
    .forEach((name) => {
      const key = name.toLowerCase();
      if (seen.has(key)) return;
      seen.add(key);
      names.push(name);
    });
  return names;
}

function mergeAssayNameLists(base: string[], extras: string[]): string[] {
  if (!extras.length) return [...base];
  const existing = new Set(base.map((name) => name.toLowerCase()));
  const combined = [...base];
  extras.forEach((name) => {
    const key = name.toLowerCase();
    if (existing.has(key)) return;
    existing.add(key);
    combined.push(name);
  });
  return combined;
}

const readOnlyColumnPrefixes = ['image', 'segment'];

function isEditableColumn(key: string, value: unknown): boolean {
  if (Array.isArray(value)) return false;
  if (value === null || value === undefined) return true;
  if (typeof value === 'number') return true;
  if (typeof value === 'string') {
    const lowered = key.toLowerCase();
    if (readOnlyColumnPrefixes.some((prefix) => lowered.includes(prefix))) {
      return false;
    }
    return true;
  }
  return false;
}


function isAssayMetadataColumn(key: string): boolean {
  const field = key.toLowerCase();
  return key === 'RECORD_ID' || key === 'SUBJECT_ID' || [
    'method', 'description', 'confidence', 'reason', 'source_kind', 'source_page', 'source_cell', 'structure_id_supported',
  ].some(suffix => field.endsWith(`__${suffix}`));
}

function getRecordPrimaryPageNumber(record: Record<string, unknown>): number | null {
  if (String(record.STRUCTURE_TYPE ?? '').trim() === 'markush_assembled') {
    const fragmentPage = Number(record.MARKUSH_FRAGMENT_PAGE);
    if (Number.isSafeInteger(fragmentPage) && fragmentPage > 0) return fragmentPage;
  }
  const direct = record.PAGE_NUM ?? record.page_num ?? record.page;
  const directNumber = Number(formatCellValue(direct).trim());
  if (Number.isInteger(directNumber) && directNumber > 0) {
    return directNumber;
  }
  const sourcePages = parsePageListParam(record.source_pages);
  return sourcePages[0] ?? null;
}

function withBoundedArtifactCache(
  previous: Record<string, string>, key: string, value: string,
  visiblePaths: ReadonlySet<string>,
): Record<string, string> {
  if (previous[key]) return previous;
  const entries = [...Object.entries(previous), [key, value]];
  const visible = entries.filter(([path]) => path === key || visiblePaths.has(path));
  const inactive = entries.filter(([path]) => path !== key && !visiblePaths.has(path));
  const remaining = Math.max(0, ARTIFACT_CACHE_TARGET_ENTRIES - visible.length);
  return Object.fromEntries([...(remaining ? inactive.slice(-remaining) : []), ...visible]);
}

function isUsableId(value: unknown): value is string {
  return typeof value === 'string' && value.trim() !== '' && value !== 'undefined' && value !== 'null';
}

function isPendingAssayTaskId(value: unknown): value is string {
  return isUsableId(value) && value.startsWith('pending-') && isUsableId(value.slice('pending-'.length));
}

type SelectionMode = 'structure' | 'assay';

interface ArtifactPreview {
  path: string;
  mime: string;
  data: string;
  rowIndex: number | null;
  kind?: 'image' | 'extracted-structure';
}

function getSelectionModeForStep(step: StepId): SelectionMode {
  return step === 3 ? 'assay' : 'structure';
}

const App: React.FC = () => {
  const [pdfInfo, setPdfInfo] = React.useState<UploadPDFResponse | null>(null);
  const [isPdfRestoring, setIsPdfRestoring] = React.useState(() => isUsableId(new URLSearchParams(window.location.search).get('pdf')));
  const [pendingResultRestores, setPendingResultRestores] = React.useState(() => {
    const params = new URLSearchParams(window.location.search);
    return new Set(['structureTask', 'assayTask', 'fullPipelineTask'].filter(key => isUsableId(params.get(key)) && !params.get(key)!.startsWith('pending-')));
  });
  const finishResultRestore = (kind: string) => setPendingResultRestores(previous => { const next = new Set(previous); next.delete(kind); return next; });

  const [structurePagesInput, setStructurePagesInput] = React.useState('');
  const [assayPagesInput, setAssayPagesInput] = React.useState('');
  const [structureSelection, setStructureSelection] = React.useState<Set<number>>(new Set());
  const [assaySelection, setAssaySelection] = React.useState<Set<number>>(new Set());
  const [autoDetectStructurePages, setAutoDetectStructurePages] = React.useState(true);
  const [autoDetectAssayPages, setAutoDetectAssayPages] = React.useState(true);
  const [autoDetectAssayNames, setAutoDetectAssayNames] = React.useState(true);

  const [structureTask, setStructureTask] = React.useState<TaskStatus | null>(null);
  const [assayTask, setAssayTask] = React.useState<TaskStatus | null>(null);
  const [structureAddonTask, setStructureAddonTask] = React.useState<TaskStatus | null>(null);
  const [assayAddonTask, setAssayAddonTask] = React.useState<TaskStatus | null>(null);
  const [autoDetectTask, setAutoDetectTask] = React.useState<TaskStatus | null>(null);
  const [mailAvailable, setMailAvailable] = React.useState(false);
  const [email, setEmail] = React.useState('');
  const [recoverId] = React.useState(() => window.location.hash === '#recover'
    ? new URLSearchParams(window.location.search).get('fullPipelineTask') : null);
  React.useEffect(() => {
    setEmail('');
  }, [pdfInfo?.pdf_id]);
  const [fullPipelineTask, setFullPipelineTask] = React.useState<TaskStatus | null>(null);
  const [isFullPipelineSubmitting, setIsFullPipelineSubmitting] = React.useState(false);
  const [structureFilterStrictness, setStructureFilterStrictness] = React.useState<StructureFilterStrictness>('strict');
  const [structureSelectionFeedback, setStructureSelectionFeedback] = React.useState<string | null>(null);
  const [assaySelectionFeedback, setAssaySelectionFeedback] = React.useState<string | null>(null);
  const [pendingStructureAddonPages, setPendingStructureAddonPages] = React.useState<number[]>([]);
  const [pendingAssayAddonPages, setPendingAssayAddonPages] = React.useState<number[]>([]);

  const [structures, setStructures] = React.useState<StructureRecord[]>([]);
  const [editedStructures, setEditedStructures] = React.useState<StructureRecord[]>([]);
  const [filteredStructures, setFilteredStructures] = React.useState<StructureRecord[]>([]);
  const [saveStatus, setSaveStatus] = React.useState<'idle' | 'pending' | 'saving' | 'saved' | 'error'>('idle');
  const [structurePreviewCache, setStructurePreviewCache] = React.useState<Record<string, string>>({});
  const structurePreviewCacheRef = React.useRef(structurePreviewCache);
  const [loadingStructurePreviews, setLoadingStructurePreviews] = React.useState<Set<string>>(new Set());
  const loadingStructurePreviewsRef = React.useRef(loadingStructurePreviews);

  const trackedTasksRef = React.useRef<Record<string, string | undefined>>({});
  trackedTasksRef.current = {
    structure: structureTask?.task_id, structureAddon: structureAddonTask?.task_id,
    assay: assayTask?.task_id, assayAddon: assayAddonTask?.task_id,
    autoDetect: autoDetectTask?.task_id, fullPipeline: fullPipelineTask?.task_id,
  };
  const [loadedStructureTaskId, setLoadedStructureTaskId] = React.useState<string>();
  const [liveResults, setLiveResults] = React.useState<{ taskId: string; structures: boolean; assays: boolean } | null>(null);
  const liveResultsRef = React.useRef(liveResults);
  const liveRevisionRef = React.useRef<{ taskId: string; revision: number } | null>(null);
  const liveTask = [structureTask, fullPipelineTask, assayTask].find((task) => task?.task_id === liveResults?.taskId);
  const reviewTask = [structureTask, fullPipelineTask].find(
    task => task?.status === 'completed' && task.task_id === loadedStructureTaskId,
  );
  const reviewTaskId = reviewTask?.task_id;
  const publicExample = isPublicExampleTask(loadedStructureTaskId);
  const featuredId = featuredRecordId(loadedStructureTaskId);
  const readOnlyReview = publicExample || Boolean(liveResults) || reviewTask?.can_manage !== true;
  const editableTaskId = readOnlyReview ? undefined : reviewTask?.task_id;
  const activeSaveTaskRef = React.useRef(editableTaskId);
  activeSaveTaskRef.current = editableTaskId;
  const persistedRowsRef = React.useRef<{ taskId: string; submitted: StructureRecord[]; returned: StructureRecord[] } | null>(null);
  const saveErrorRef = React.useRef<string | null>(null);
  const saveConflictRef = React.useRef(false);
  const structureSaveQueueRef = React.useRef<Promise<boolean>>(Promise.resolve(true));
  const [isDownloading, setIsDownloading] = React.useState(false);
  const [isCanceling, setIsCanceling] = React.useState(false);
  const autoSaveTimerRef = React.useRef<number | null>(null);
  const editedStructuresRef = React.useRef<StructureRecord[]>([]);

  const [assayRecords, setAssayRecords] = React.useState<AssayRecord[]>([]);
  const [assayNames, setAssayNames] = React.useState<string[]>([]);
  const [assayNameDraft, setAssayNameDraft] = React.useState('');

  const [isUploading, setIsUploading] = React.useState(false);
  const sourceImportRef = React.useRef(false);
  const [uploadProgress, setUploadProgress] = React.useState<number | null>(null);
  const [imageCache, setImageCache] = React.useState<Record<string, string>>({});
  const [loadingArtifacts, setLoadingArtifacts] = React.useState<Set<string>>(new Set());
  const [artifactErrors, setArtifactErrors] = React.useState<Record<string, string>>({});
  const activeArtifactPathsRef = React.useRef<Set<string>>(new Set());
  const artifactEpochRef = React.useRef(0);
  const previewRequestRef = React.useRef(0);
  const [pdfTarget, setPdfTarget] = React.useState<PdfTarget | null>(null);
  const [reviewView, setReviewView] = React.useState<'table' | 'cards'>(() => {
    const stored = readStoredJson<string>(REVIEW_VIEW_STORAGE_KEY, 'cards');
    return stored === 'table' || stored === 'pdf' ? 'table' : 'cards';
  });
  const [activeMetadataColumns, setActiveMetadataColumns] = React.useState<Set<string>>(() => {
    const stored = readStoredJson<string[]>(REVIEW_COLUMNS_STORAGE_KEY, []);
    if (Array.isArray(stored) && !readStoredJson(PEPTIDE_SEQUENCE_DEFAULT_STORAGE_KEY, false)) {
      return new Set([...stored, peptideSequenceColumn]);
    }
    return new Set(Array.isArray(stored) ? stored : []);
  });
  const reviewToolbarRef = React.useRef<ReviewToolbarHandle>(null);
  const [collapsedGroups,setCollapsedGroups] = React.useState<Set<string>>(new Set());
  const [columnSearch, setColumnSearch] = React.useState('');
  const [reviewFocusMode, setReviewFocusMode] = React.useState(false);
  const [reviewRestoring,setReviewRestoring]=React.useState(false);
  const undoneEdits = React.useRef<Set<string>>(new Set());
  const derivedEdits = React.useRef<Set<string>>(new Set());
  const redoEdits = React.useRef<string[]>([]);
  const reviewRestoreEpoch=React.useRef(0);
  const setReviewRestoreBusy=(busy:boolean)=>{if(busy)reviewRestoreEpoch.current+=1;setReviewRestoring(busy);};
  const [reviewHistoryOpen, setReviewHistoryOpen] = React.useState(false);
  React.useEffect(()=>{setReviewHistoryOpen(false);setSarOpen(false);undoneEdits.current=new Set();derivedEdits.current=new Set();redoEdits.current=[];},[reviewTaskId]);
  const [reviewAddKind, setReviewAddKind] = React.useState<'compound' | 'measurement' | null>(null);
  const [sarOpen, setSarOpen] = React.useState(false);
  const [sarReport, setSarReport] = React.useState<EvidenceGapReport | null>(null);
  const [assembleMarkush, setAssembleMarkush] = React.useState(false);
  const [showAssemblyEvidence, setShowAssemblyEvidence] = React.useState(false);
  const [assemblyAvailability, setAssemblyAvailability] = React.useState<AssemblyAvailability>('checking');
  const [assemblyCheckAttempt, setAssemblyCheckAttempt] = React.useState(0);
  const assemblyAvailable = assemblyAvailability === 'available';
  React.useEffect(() => {
    let active = true;
    setAssemblyAvailability('checking');
    void api.get('/capabilities').then(({ data }) => {
      if (!active) return;
      setMailAvailable(data?.task_email?.available === true);
      const available = data?.markush_assembly?.available;
      setAssemblyAvailability(available === true ? 'available' : available === false ? 'unavailable' : 'error');
    }).catch(() => { if (active) setAssemblyAvailability('error'); });
    return () => { active = false; };
  }, [assemblyCheckAttempt]);
  const [stageOptionsOpen, setStageOptionsOpen] = React.useState(false);
  const [currentStep, setCurrentStep] = React.useState<StepId>(1);
  const [documentPage, setDocumentPage] = React.useState<number>(1);
  const pdfPriorityPages = React.useMemo(() => {
    const featured = featuredId ? editedStructures.filter(row => row.RECORD_ID === featuredId) : [];
    const structures = evidencePages(editedStructures);
    const activity = evidencePages(assayRecords);
    const activityFirst = Boolean(assayTask);
    const records = activityFirst ? [...activity, ...structures] : [...structures, ...activity];
    const planned = [...getTaskSelectedPages(structureTask), ...getTaskSelectedPages(assayTask),
      ...parsePageListParam(fullPipelineTask?.params?.detected_structure_pages), ...parsePageListParam(fullPipelineTask?.params?.detected_assay_pages)];
    return [...new Set([...evidencePages(featured), ...records, ...planned])].filter(page => !pdfInfo || page <= pdfInfo.total_pages);
  }, [featuredId, editedStructures, assayRecords, structureTask, assayTask, fullPipelineTask, pdfInfo?.total_pages]);
  const documentSessionRef = React.useRef(0);
  const landingRef = React.useRef({ key: '', evidence: false, navigated: false });
  React.useEffect(() => {
    if (!pdfInfo) return;
    const key = `${pdfInfo.pdf_id}|${documentSessionRef.current}`;
    if (landingRef.current.key !== key) {
      landingRef.current = { key, evidence: false, navigated: false };
      setDocumentPage(currentStep === 4 ? pdfPriorityPages[0] ?? 1 : 1);
    }
    if (currentStep === 4 && pendingResultRestores.size === 0 && pdfPriorityPages.length && !landingRef.current.evidence && !landingRef.current.navigated) {
      landingRef.current.evidence = true; setDocumentPage(pdfPriorityPages[0]);
    }
  }, [pdfInfo?.pdf_id, loadedStructureTaskId, assayTask?.task_id, fullPipelineTask?.task_id, currentStep, pdfPriorityPages, pendingResultRestores.size]);
  React.useEffect(() => {
    if (!stageOptionsOpen) return;
    const close = (event: KeyboardEvent) => { if (event.key === 'Escape') { setStageOptionsOpen(false); (document.querySelector('.stage-options-toggle') as HTMLButtonElement | null)?.focus(); } };
    const outside = (event: PointerEvent) => { if (!(event.target as Element)?.closest('.selector-toolbar,.stage-options-toggle')) setStageOptionsOpen(false); };
    window.addEventListener('keydown', close); window.addEventListener('pointerdown', outside);
    return () => { window.removeEventListener('keydown', close); window.removeEventListener('pointerdown', outside); };
  }, [stageOptionsOpen]);
  const [reviewDensity, setReviewDensity] = React.useState<'compact' | 'roomy'>(() => readStoredJson<string>('bci:review:density', 'compact') === 'roomy' ? 'roomy' : 'compact');
  const [showReviewSmiles, setShowReviewSmiles] = React.useState(false);
  const [showPageThumbnails, setShowPageThumbnails] = React.useState(false);
  const sourcePaneVisible = Boolean(pdfInfo?.pdf_id);
  const pdfLocateSequenceRef = React.useRef(0);
  const [activeReviewRowIndex, setActiveReviewRowIndex] = React.useState<number | null>(null);
  const revealReviewRowRef = React.useRef<number | null>(null);
  const previousReviewViewRef = React.useRef(reviewView);
  const [editorState, setEditorState] = React.useState<{
    open: boolean;
    rowIndex: number | null;
    smiles: string;
    molblock: string;
    replacement?: StructureRecord;
  }>({ open: false, rowIndex: null, smiles: '', molblock: '' });
  const autoAdvanceRef = React.useRef(false);
  const suppressAutoStepUntilNextJobRef = React.useRef(false);
  const pdfInitializedRef = React.useRef(false);
  const activeSelectionMode = React.useMemo<SelectionMode>(() => getSelectionModeForStep(currentStep), [currentStep]);
  const pdfReadyForDetection = Boolean(
    pdfInfo &&
      !isUploading && pdfInfo.total_pages > 0,
  );
  const activeStructurePages = React.useMemo(
    () =>
      new Set([
        ...parseTaskActivePages(structureTask),
        ...parseTaskActivePages(structureAddonTask),
        ...(fullPipelineTask && fullPipelineTask.progress < 0.55
          ? parseTaskActivePages(fullPipelineTask)
          : []),
      ]),
    [structureTask, structureAddonTask, fullPipelineTask],
  );
  const activeAssayPages = React.useMemo(
    () =>
      new Set([
        ...parseTaskActivePages(assayTask),
        ...parseTaskActivePages(assayAddonTask),
        ...(fullPipelineTask && fullPipelineTask.progress >= 0.55
          ? parseTaskActivePages(fullPipelineTask)
          : []),
      ]),
    [assayTask, assayAddonTask, fullPipelineTask],
  );

  const [error, setError] = React.useState<string | null>(null);
  const [toast, setToast] = React.useState<string | null>(null);
  const [toastAction, setToastAction] = React.useState<{ label: string; run: () => void } | null>(null);
  const showToast = (message: string | null, action?: { label: string; run: () => void }) => { setToast(message); setToastAction(message ? action ?? null : null); };
  const [documentCollapsed, setDocumentCollapsed] = React.useState(false);
  const [jobsOpen, setJobsOpen] = React.useState(false);
  const [jobsInfo, setJobsInfo] = React.useState<TaskListResponse | null>(null);
  const [jobsLoading, setJobsLoading] = React.useState(false);
  const [jobsError, setJobsError] = React.useState<string | null>(null);
  const [jobsRefreshedAt, setJobsRefreshedAt] = React.useState<string | null>(null);
  const [verificationMode, setVerificationMode] = React.useState(false);
  const [jobsPage, setJobsPage] = React.useState(1);
  const [jobsPageSize, setJobsPageSize] = React.useState(20);
  const [jobsSearchInput, setJobsSearchInput] = React.useState('');
  const [jobsSearch, setJobsSearch] = React.useState('');
  const [jobsStatusFilter, setJobsStatusFilter] = React.useState('all');
  const [jobsTypeFilter, setJobsTypeFilter] = React.useState('all');
  const [jobsDateFrom, setJobsDateFrom] = React.useState('');
  const [jobsDateTo, setJobsDateTo] = React.useState('');
  const [jobsSortBy, setJobsSortBy] = React.useState<JobSortBy>('created_at');
  const [jobsSortDir, setJobsSortDir] = React.useState<SortDir>('desc');
  const jobsRequestRef = React.useRef<{ signature: string; controller: AbortController } | null>(null);
  const jobsRevisionRef = React.useRef<{ signature: string; revision: string } | null>(null);
  const jobsDisplayedRefreshRef = React.useRef(0);
  const openJobRequestSeqRef = React.useRef(0);
  const [openingJobId, setOpeningJobId] = React.useState<string | null>(null);
  const [preparingPdfId, setPreparingPdfId] = React.useState<string | null>(null);
  const [selectedJobId, setSelectedJobId] = React.useState<string | null>(null);
  const [modalArtifact, setModalArtifact] = React.useState<ArtifactPreview | null>(null);
  const [modalBox, setModalBox] = React.useState<number[] | null>(null);
  const [originalImageSize, setOriginalImageSize] = React.useState<{ width: number; height: number } | null>(null);
  const [boxStyle, setBoxStyle] = React.useState<React.CSSProperties>({});
  const imageDialogRef = React.useRef<HTMLDivElement | null>(null);
  const modalImageRef = React.useRef<HTMLImageElement>(null);
  const [isStructureSubmitting, setIsStructureSubmitting] = React.useState(false);
  const [isAssaySubmitting, setIsAssaySubmitting] = React.useState(false);
  const [showScrollTop, setShowScrollTop] = React.useState(false);
  const [modalDragState, setModalDragState] = React.useState<{
    isDragging: boolean;
    startX: number;
    startY: number;
    startLeft: number;
    startTop: number;
    element: HTMLElement | null;
  } | null>(null);
  const [rowHeight, setRowHeight] = React.useState(() => readStoredJson<number>('bci:review:row-height', 104));
  const [modalEditorPosition, setModalEditorPosition] = React.useState<{ x: number; y: number }>({ x: 32, y: 32 });
  const modalEditorPanelRef = React.useRef<HTMLDivElement | null>(null);
  const modalInlineEditorRef = React.useRef<StructureEditorInlineHandle | null>(null);
  const modalEditorDragRef = React.useRef<{ offsetX: number; offsetY: number } | null>(null);
  const tableWrapperRef = React.useRef<HTMLDivElement | null>(null);
  const columnRenameRef=React.useRef<HTMLFormElement>(null);
  const reviewCardsRef = React.useRef<HTMLDivElement | null>(null);
  const tableBodyRef = React.useRef<HTMLTableSectionElement | null>(null);
  const [visibleRowIndices, setVisibleRowIndices] = React.useState<Set<number>>(() => new Set());
  const [reviewSearch, setReviewSearch] = React.useState('');
  const [debouncedReviewSearch, setDebouncedReviewSearch] = React.useState('');
  React.useEffect(() => {
    const timer = window.setTimeout(() => setDebouncedReviewSearch(reviewSearch), 250);
    return () => window.clearTimeout(timer);
  }, [reviewSearch]);
  const reviewLayoutScope = reviewTaskId || selectedJobId || (assayTask?.status === 'completed' ? assayTask.task_id : 'workspace');
  const gridLayout = useReviewLayout(reviewLayoutScope);
  const reviewRowKey = (row: { index: number; record: StructureRecord }) => String(row.record.REVIEW_ASSAY_SOURCE || row.record.RECORD_ID || row.record.BOX_COORDS_FILE || `row:${row.index}`);
  const reviewQuery = gridLayout.query;
  const activeQuery = { ...reviewQuery, filters:reviewQuery.filters.filter(activeFilter),sorts:reviewQuery.sorts.filter(rule=>rule.column),groups:reviewQuery.groups.filter(rule=>rule.column) };
  const queryKey = JSON.stringify(activeQuery);
  const groupKey=JSON.stringify(activeQuery.groups);
  const importedGroupsRef = React.useRef(false);
  React.useEffect(() => {
    if (!importedGroupsRef.current) setCollapsedGroups(new Set());
    importedGroupsRef.current = false;
  }, [editableTaskId, groupKey, reviewLayoutScope]);
  const hiddenMeasurements = React.useMemo(() => new Set(gridLayout.hidden), [gridLayout.hidden]);
  const setHiddenMeasurements = (next: Set<string> | ((previous: Set<string>) => Set<string>)) => gridLayout.update({ hidden: [...(typeof next === 'function' ? next(hiddenMeasurements) : next)] });
  const [renamingMeasurement, setRenamingMeasurement] = React.useState<string | null>(null);
  const [measurementNameDraft, setMeasurementNameDraft] = React.useState('');
  React.useLayoutEffect(()=>{if(columnRenameRef.current)columnRenameRef.current.inert=reviewRestoring;if(tableWrapperRef.current)tableWrapperRef.current.inert=reviewRestoring;if(reviewCardsRef.current)reviewCardsRef.current.inert=reviewRestoring;},[reviewRestoring,reviewView,renamingMeasurement]);
  const importedPageRef = React.useRef<number | null>(null);
  const [reviewPage, setReviewPage] = React.useState(1);
  const reviewPageSize=gridLayout.pageSize;
  const setReviewPageSize=(pageSize:number)=>gridLayout.update({pageSize});
  const [debugAnnotationMode, setDebugAnnotationMode] = React.useState(
    () => new URLSearchParams(window.location.search).get('debug') === '1',
  );
  const navigateReviewRowRef = React.useRef<(row: { index: number; record: Record<string, unknown> }) => void>(() => undefined);
  const pendingAssayRequestRef = React.useRef<AssayTaskRequest | null>(null);
  const [isAssayWaitingForStructures, setIsAssayWaitingForStructures] = React.useState(false);
  const lastStructurePageRef = React.useRef<number | null>(null);
  const lastAssayPageRef = React.useRef<number | null>(null);
  const appliedStructureDetectedPagesRef = React.useRef('');
  const appliedAssayDetectedPagesRef = React.useRef('');
  const appliedAssayNamesRef = React.useRef('');
  const automaticExtractionRunRef = React.useRef(0);
  const fullPipelineSubmissionRef = React.useRef<{ cancelRequested: boolean } | null>(null);
  const structureAddonSubmittedPagesRef = React.useRef<number[]>([]);
  const assayAddonSubmittedPagesRef = React.useRef<number[]>([]);
  const loadedStructureAddonStorageKeyRef = React.useRef<string | null>(null);
  const loadedAssayAddonStorageKeyRef = React.useRef<string | null>(null);
  const skipNextStructureAddonStoreRef = React.useRef(false);
  const skipNextAssayAddonStoreRef = React.useRef(false);
  const pdfInfoRef = React.useRef<UploadPDFResponse | null>(pdfInfo);
  const loadingArtifactsRef = React.useRef(loadingArtifacts);

  const structureDisplayColumns = React.useMemo(() => {
    const keys = new Set<string>();
    editedStructures.forEach((record) => {
      Object.keys(record).forEach((key) => {
        if (!STRUCTURE_IGNORED_COLUMNS.has(key) && !/^(USER_|PREVIOUS_|LOCAL_EVIDENCE_|MEASUREMENT_REVIEW_)/.test(key) && !key.includes('__')) {
          keys.add(key);
        }
      });
    });
    editedStructures.forEach((record) => Object.keys(measurementValues(record)).forEach((column) => keys.delete(column)));
    assayRecords.forEach((record) => Object.keys(record).filter((key) => key !== 'COMPOUND_ID').forEach((column) => keys.delete(column)));
    keys.delete('SMILES');
    if (editedStructures.some(peptideSequence)) keys.add(peptideSequenceColumn);
    else keys.delete(peptideSequenceColumn);
    const baseOrder = ['COMPOUND_ID'];
    const preferred = preferredColumnOrder.filter((col) => keys.has(col));
    const rest = Array.from(keys).filter((col) => !baseOrder.includes(col) && !preferred.includes(col));
    rest.sort();
    return Array.from(new Set([...baseOrder, ...preferred, ...rest]));
  }, [editedStructures, assayRecords]);
  const structureColumnsToRender = React.useMemo(
    () => structureDisplayColumns.filter((column) => column !== 'SMILES' && column !== 'COMPOUND_ID'),
    [structureDisplayColumns],
  );
  const activeStructureColumns = React.useMemo(
    () => structureColumnsToRender.filter((column) => activeMetadataColumns.has(column)),
    [structureColumnsToRender, activeMetadataColumns],
  );
  const extractImageSource = React.useCallback(
    (value: unknown): string | null => {
      if (typeof value !== 'string' || !value) return null;
      if (isDataImage(value)) return value;
      const match = value.match(markdownImageRegex);
      if (match) {
        return match[1];
      }
      if (imageCache[value]) {
        return imageCache[value];
      }
      return null;
    },
    [imageCache],
  );
  const applyStructureResults = React.useCallback((taskId: string | undefined, results: StructuresResult, status?: 'saved' | 'idle') => {
    const nextRecords = results.records.map((record) => ({ ...record }));
    setStructures(results.records);
    editedStructuresRef.current = nextRecords;
    setEditedStructures(nextRecords);
    if (taskId !== undefined) setLoadedStructureTaskId(taskId);
    setFilteredStructures((results.filtered_records ?? []).map((record) => ({ ...record })));
    if (status) setSaveStatus(status);
  }, []);

  const performAutoSave = React.useCallback((): Promise<boolean> => {
    if (!editableTaskId) return Promise.resolve(false);
    const taskId = editableTaskId;
    const payload = editedStructuresRef.current;
    const save = async (): Promise<boolean> => {
      if (activeSaveTaskRef.current !== taskId) return false;
      const persisted = persistedRowsRef.current;
      if (persisted?.taskId === taskId && (payload === persisted.submitted || payload === persisted.returned)) return true;
      setSaveStatus('saving');
      saveConflictRef.current = false;
      try {
        const response = await updateTaskStructures(taskId, payload);
        if (activeSaveTaskRef.current !== taskId) return true;
        const nextRecords = response.records.map((row) => ({ ...row }));
        persistedRowsRef.current = { taskId, submitted: payload, returned: nextRecords };
        if (editedStructuresRef.current !== payload) {
          setSaveStatus('pending');
          return true;
        }
        setStructures(response.records);
        editedStructuresRef.current = nextRecords;
        setEditedStructures(nextRecords);
        setFilteredStructures((response.filtered_records ?? []).map((row) => ({ ...row })));
        setSaveStatus('saved');
        const previousSaveError = saveErrorRef.current;
        if (previousSaveError) setError((current) => current === previousSaveError ? null : current);
        saveErrorRef.current = null;
        return true;
      } catch (err) {
        if (activeSaveTaskRef.current === taskId) {
          setSaveStatus('error');
          saveConflictRef.current = (err as { response?: { status?: number } } | null)?.response?.status === 409;
          const message = saveConflictRef.current
            ? 'These records changed in another session. Retry to reload the latest version; unsaved edits are discarded.'
            : err instanceof Error ? err.message : 'Failed to save structures';
          saveErrorRef.current = message;
          setError(message);
        }
        return false;
      }
    };
    const pending = structureSaveQueueRef.current.then(save, save);
    structureSaveQueueRef.current = pending;
    return pending;
  }, [editableTaskId]);

  const retrySave = React.useCallback(async () => {
    const taskId = editableTaskId;
    if (!saveConflictRef.current || !taskId) return performAutoSave();
    try {
      const results = await fetchTaskStructures(taskId);
      if (activeSaveTaskRef.current !== taskId) return true;
      const previousError = saveErrorRef.current;
      saveConflictRef.current = false;
      saveErrorRef.current = null;
      setError((current) => (current === previousError ? null : current));
      applyStructureResults(taskId, results, results.records.length ? 'saved' : 'idle');
      showToast('Reloaded the latest records. Unsaved edits were discarded.');
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not reload the records.');
      return false;
    }
  }, [editableTaskId, performAutoSave, applyStructureResults]);

  const unsavedEdits = Boolean(editableTaskId) && (saveStatus === 'pending' || saveStatus === 'error');
  const unsavedEditsRef = React.useRef(unsavedEdits);
  unsavedEditsRef.current = unsavedEdits;
  React.useEffect(() => {
    const warnBeforeLeaving = (event: BeforeUnloadEvent) => {
      if (!unsavedEditsRef.current) return;
      event.preventDefault();
      event.returnValue = '';
    };
    window.addEventListener('beforeunload', warnBeforeLeaving);
    return () => window.removeEventListener('beforeunload', warnBeforeLeaving);
  }, []);

  const flushPendingEdits = React.useCallback(async () => {
    const scheduled = Boolean(autoSaveTimerRef.current);
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }
    if (editableTaskId && (scheduled || saveStatus === 'pending' || saveStatus === 'saving' || saveStatus === 'error')) {
      return performAutoSave();
    }
    return true;
  }, [editableTaskId, performAutoSave, saveStatus]);

  const [rejectedPoses, setRejectedPoses] = React.useState(() => new Set<string>());
  const getStructurePreviewKey = React.useCallback((smilesValue: string, molblockValue: string, type?: unknown, preservePose = false) => {
    const prefix = preservePose ? 'source:' : type === 'complete_compound' ? 'complete:' : '';
    if (molblockValue) {
      return `${prefix}molblock:${molblockValue.length}:${hashPreviewInput(JSON.stringify([molblockValue, smilesValue, type]))}`;
    }
    return smilesValue ? `${prefix}smiles:${smilesValue.length}:${hashPreviewInput(smilesValue)}` : '';
  }, []);
  const getMolblockValue = React.useCallback((record: StructureRecord, preferSource = false) => {
    const draft = draftBlock(record);
    if (draft) return draft;
    if (preferSource && record.STRUCTURE_REVIEW_SOURCE !== 'user' && record.STRUCTURE_RECOVERY_STATUS !== 'source_graph_verified' && typeof record.SOURCE_MOLBLOCK === 'string') {
      const source = record.SOURCE_MOLBLOCK.trimEnd();
      const smiles = String(record.SMILES || record.SEQUENCE_SMILES || '').trim();
      if (source && !rejectedPoses.has(getStructurePreviewKey(smiles, source, record.STRUCTURE_TYPE, true))) return source;
    }
    const raw =
      (record.MOLBLOCK as string | null | undefined) ??
      (record.molblock as string | null | undefined) ??
      (record.Molblock as string | null | undefined);
    return typeof raw === 'string' ? raw.trimEnd() : '';
  }, [getStructurePreviewKey, rejectedPoses]);
  const requiresSourcePose = (record: StructureRecord) => Boolean(
    !draftBlock(record) && (record.STRUCTURE_REVIEW_SOURCE === 'user' ? record.MOLBLOCK : record.BOX_COORDS_FILE) &&
    (['complete_compound', 'markush', 'fragment'].includes(String(record.STRUCTURE_TYPE)) ||
      !record.STRUCTURE_TYPE)
  );
  const structureRows = React.useMemo(
    () =>
      editedStructures
        .map((record, index) => ({ record, index }))
        .filter(({ record }) => {
          const filteredOut = String(record.FILTERED_OUT ?? '').toLowerCase();
          return filteredOut !== 'true';
        })
        .map(({ record, index }) => {
          const smilesValue = [record.SMILES, record.SEQUENCE_SMILES]
            .map((value) => (typeof value === 'string' ? value.trim() : ''))
            .find(Boolean) ?? '';
        const preservePose = requiresSourcePose(record);
        const molblockValue = getMolblockValue(record, preservePose);
        const previewKey = structureReviewIssue(record)
          ? '' : getStructurePreviewKey(smilesValue, molblockValue, record.STRUCTURE_TYPE, preservePose);
        const rawPreview = previewKey ? structurePreviewCache[previewKey] : undefined;
        const structurePreview = rawPreview && rawPreview.length > 0 ? rawPreview : null;
        const structureImage =
          extractImageSource(record.Structure) ??
          extractImageSource(record.PAGE_IMAGE_FILE) ??
          extractImageSource(record.IMAGE_FILE) ??
          extractImageSource(record.SEGMENT_FILE) ??
          structurePreview;
        const primaryPageNumber = getRecordPrimaryPageNumber(record as Record<string, unknown>);
        const pagePreviewImage = extractImageSource(record.PAGE_IMAGE_FILE) ?? extractImageSource(record.IMAGE_FILE);
        const pagePreviewSource =
          (typeof record.PAGE_IMAGE_FILE === 'string'
            ? record.PAGE_IMAGE_FILE
            : typeof record.IMAGE_FILE === 'string'
            ? record.IMAGE_FILE
            : '');
        const boxCoordsPath = typeof record.BOX_COORDS_FILE === 'string' ? record.BOX_COORDS_FILE : '';
        const segmentImage = extractImageSource(record.Segment) || extractImageSource(record.SEGMENT_FILE) || null;
        const isMarkushAssembled =
          (record.STRUCTURE_TYPE as string | undefined)?.trim() === 'markush_assembled';
        const scaffoldBoxCoordsPath =
          typeof record.MARKUSH_SCAFFOLD_BOX_COORDS_FILE === 'string'
            ? record.MARKUSH_SCAFFOLD_BOX_COORDS_FILE
            : '';
        const scaffoldPageRaw = record.MARKUSH_SCAFFOLD_PAGE;
        const scaffoldPageParsed =
          typeof scaffoldPageRaw === 'number' ? scaffoldPageRaw : Number(scaffoldPageRaw);
        const scaffoldPageNumber =
          (Number.isSafeInteger(scaffoldPageParsed) && scaffoldPageParsed > 0 ? scaffoldPageParsed : null);
        const scaffoldImageFilePath =
          isMarkushAssembled && typeof record.MARKUSH_SCAFFOLD_IMAGE_FILE === 'string'
            ? record.MARKUSH_SCAFFOLD_IMAGE_FILE
            : '';
        const scaffoldImageFromFile = scaffoldImageFilePath && imageCache[scaffoldImageFilePath]
          ? imageCache[scaffoldImageFilePath]
          : null;
        const displayedScaffoldImage = scaffoldImageFromFile;
        const scaffoldPagePreviewImage = extractImageSource(record.MARKUSH_SCAFFOLD_PAGE_IMAGE_FILE);
        const scaffoldPagePreviewSource =
          isMarkushAssembled && typeof record.MARKUSH_SCAFFOLD_PAGE_IMAGE_FILE === 'string'
            ? record.MARKUSH_SCAFFOLD_PAGE_IMAGE_FILE
            : '';
        const fragmentPagePreviewImage = pagePreviewImage;
          return {
          id: (record.COMPOUND_ID ?? '').toString(),
          record,
          index,
          structureImage,
          pagePreviewImage: isMarkushAssembled ? scaffoldPagePreviewImage : pagePreviewImage,
          pagePreviewSource: isMarkushAssembled ? scaffoldPagePreviewSource : pagePreviewSource,
          fragmentPagePreviewImage: isMarkushAssembled ? fragmentPagePreviewImage : null,
          fragmentPagePreviewSource: isMarkushAssembled ? pagePreviewSource : '',
          primaryPageNumber,

          boxCoordsPath,
          segmentImage,
          isMarkushAssembled,

          scaffoldBoxCoordsPath,
          scaffoldPageNumber,

          displayedScaffoldImage,
          structurePreviewKey: previewKey,
          structurePreview,
          structureSource:
            structureImage ||
            (typeof record.Structure === 'string'
              ? record.Structure
              : typeof record.PAGE_IMAGE_FILE === 'string'
              ? record.PAGE_IMAGE_FILE
              : typeof record.IMAGE_FILE === 'string'
              ? record.IMAGE_FILE
              : typeof record.SEGMENT_FILE === 'string'
              ? record.SEGMENT_FILE
              : structurePreview ?? ''),
          segmentSource:
            extractImageSource(record.Segment) && typeof record.Segment === 'string'
              ? record.Segment : typeof record.SEGMENT_FILE === 'string' ? record.SEGMENT_FILE : pagePreviewSource,
        };
      }),
    [editedStructures, extractImageSource, getMolblockValue, getStructurePreviewKey, structurePreviewCache],
  );
  const assayColumnNames = React.useMemo(() => {
    const columns = new Set<string>();
    editedStructures.forEach((record) => Object.keys(measurementValues(record)).forEach((column) => columns.add(column)));
    assayRecords.forEach((record) => {
      Object.keys(record).forEach((key) => {
        if (
          key !== 'COMPOUND_ID' &&
          !isAssayMetadataColumn(key) &&
          record[key] !== undefined &&
          record[key] !== null
        ) {
          columns.add(key);
        }
      });
    });
    const removed = new Set<string>();
    editedStructures.forEach((record) => { try { JSON.parse(String(record.USER_REMOVED_MEASUREMENTS || '[]')).forEach((column: string) => removed.add(column)); } catch { /* older rows */ } });
    const coverage = new Map<string, number>();
    const priority = new Map<string, number>();
    editedStructures.forEach((record) => {
      Object.entries(measurementValues(record)).forEach(([column, value]) => { if (value) coverage.set(column, (coverage.get(column) || 0) + 1); });
      try { for (const item of JSON.parse(String(record.BIOACTIVITY_OBSERVATIONS || '[]'))) { const rank = item.source_kind === 'experimental' ? 0 : item.source_kind === 'predicted' ? 2 : item.source_kind === 'calculated' ? 3 : 1; priority.set(item.column, Math.min(priority.get(item.column) ?? 4, rank)); } } catch {}
    });
    return Array.from(columns).filter((column) => !removed.has(column)).sort((a, b) => (priority.get(a) ?? 1) - (priority.get(b) ?? 1) || (coverage.get(b) || 0) - (coverage.get(a) || 0) || a.localeCompare(b));
  }, [assayRecords, editedStructures]);
  const visibleMeasurementColumns = React.useMemo(() => {
    const ranks = new Map(gridLayout.columns.map((key, index) => [key, index]));
    const fallbackRanks = new Map(assayColumnNames.map((column, index) => [column, gridLayout.columns.length + index]));
    const rank = (column: string) => ranks.get(`assay:${column}`) ?? fallbackRanks.get(column)!;
    return assayColumnNames.filter(column => !hiddenMeasurements.has(column)).sort((a, b) => rank(a) - rank(b));
  }, [assayColumnNames, hiddenMeasurements, gridLayout.columns]);

  const { assayDataMap, unverifiedAssayDataMap } = React.useMemo(() => {
    const linked = new Map<string, { compoundId: string; values: Record<string, unknown> }>();
    const unverified = new Map<string, { compoundId: string; values: Record<string, unknown> }>();
    for (const record of assayRecords) {
      const id = measurementSubject(record);
      for (const column of assayColumnNames) {
        if (record[column] === undefined) continue;
        const target = String(record[`${column}__structure_id_supported`]).toLowerCase() === 'false'
          ? unverified : linked;
        const entry = target.get(id) ?? { compoundId: String(record.COMPOUND_ID ?? ''), values: {} };
        target.set(id, entry);
        const values = entry.values;
        if (!formatCellValue(record[column]).trim()) continue;
        values[column] = record[column];
        for (const field of [`${column}__source_page`, `${column}__source_cell`]) {
          values[field] = record[field];
        }
      }
    }
    return { assayDataMap: linked, unverifiedAssayDataMap: unverified };
  }, [assayRecords, assayColumnNames]);

  const [expandedSequences, setExpandedSequences] = React.useState(new Set<number>());
  React.useEffect(() => setExpandedSequences(new Set()), [loadedStructureTaskId]);
  const toggleSequence = React.useCallback((index: number) => setExpandedSequences(previous => {
    const next = new Set(previous);
    if (next.has(index)) next.delete(index);
    else next.add(index);
    return next;
  }), []);

  const processedStructureRows = React.useMemo(() => {
    const moleculeRows = showAssemblyEvidence ? structureRows : structureRows.filter(({ record }) =>
      !['markush', 'fragment', 'text_substituent'].includes(String(record.STRUCTURE_TYPE || '').trim().toLowerCase()),
    );
    const graphsById = new Map<string, Set<string>>();
    moleculeRows.forEach(({ id, record }) => {
      const canonicalId = String(record.CANONICAL_COMPOUND_ID || id).trim();
      const graph=String(record.SMILES || '').trim();
      if (!canonicalId || !graph || graph.includes('*')) return;
      const graphs=graphsById.get(canonicalId) ?? new Set<string>();graphs.add(graph);graphsById.set(canonicalId,graphs);
    });
    const ambiguousIds=new Set([...graphsById].filter(([,graphs]) => graphs.size>1).map(([id]) => id));
    const legacyLinkedIds=new Set<string>();
    const assaySources = new Map<string, Record<string, unknown>>();
    for (const [id, { values }] of assayDataMap) assaySources.set(JSON.stringify(['ambiguous_identity', id]), values);
    for (const [id, { values }] of unverifiedAssayDataMap) assaySources.set(JSON.stringify(['identifier_unverified', id]), values);
    const captured = new Set(moleculeRows.map(row => row.record.REVIEW_ASSAY_SOURCE).filter(Boolean));
    const structureIds = new Set(moleculeRows.map(row => String(row.record.CANONICAL_COMPOUND_ID || row.id).trim()));
    const withAssay = assayDataMap.size + unverifiedAssayDataMap.size > 0;
    const rows = moleculeRows.map((row) => {
      const status=String(row.record.MEASUREMENT_LINK_STATUS || '');
      const canonicalId = String(row.record.CANONICAL_COMPOUND_ID || row.id).trim();
      const mayLink=!ambiguousIds.has(canonicalId) && !['identifier_unverified','ambiguous_identity'].includes(status) && !['needs_review','failed'].includes(String(row.record.LOCAL_EVIDENCE_STATUS || '')) && !['markush','fragment','text_substituent'].includes(String(row.record.STRUCTURE_TYPE || ''));
      const linked = assaySources.get(String(row.record.REVIEW_ASSAY_SOURCE || ''));
      const subject = measurementSubject(row.record);
      if (mayLink && !linked && status !== 'manual') legacyLinkedIds.add(subject);
      const assay = linked ?? (mayLink && status !== 'manual' ? assayDataMap.get(subject)?.values : undefined);
      const assayData = { ...assay, ...measurementValues(row.record) } as Record<string, unknown>;
      const linkFlag = withAssay && mayLink && status !== 'manual' && !Object.values(assayData).some(value => String(value ?? '').trim()) ? 'assay_missing' : '';
      return { ...row, assayData, linkFlag };
    });
    const usedIds = new Set(rows.filter(row => row.record.MEASUREMENT_LINK_STATUS !== 'manual')
      .map(row => measurementSubject(row.record)));
    const addAssayOnlyRow = (id: string, { compoundId, values: assayData }: { compoundId: string; values: Record<string, unknown> }, status: string) => {
      const source = JSON.stringify([status, id]);
      if (captured.has(source)) return;
      const pages = evidencePages([assayData]).sort((a, b) => a - b);
      rows.push({
        id,
        linkFlag: status === 'ambiguous_identity' ? 'ambiguous' : 'structure_missing',
        record: {
          COMPOUND_ID: compoundId, SUBJECT_ID: id, RESULT_ONLY: 'true', MEASUREMENT_LINK_STATUS: status, REVIEW_ASSAY_SOURCE: source,
          PAGE_NUM: pages[0], source_pages: pages.join(', '),
        } as StructureRecord,
        index: editedStructures.length + rows.length,
        structureImage: null,
        pagePreviewImage: null,
        pagePreviewSource: '',
        fragmentPagePreviewImage: null,
        fragmentPagePreviewSource: '',
        primaryPageNumber: pages[0] ?? null,

        boxCoordsPath: '',
        segmentImage: null,
        isMarkushAssembled: false,

        scaffoldBoxCoordsPath: '',
        scaffoldPageNumber: null,

        displayedScaffoldImage: null,
        structurePreviewKey: '',
        structurePreview: null,
        structureSource: '',
        segmentSource: '',
        assayData,
      });
    };
    assayDataMap.forEach((entry, id) => {
      if (id && (!usedIds.has(id) || !legacyLinkedIds.has(id) && !rows.some((row) => measurementSubject(row.record) === id && String(row.record.RESULT_ONLY).toLowerCase() === 'true'))) {
        addAssayOnlyRow(id, entry, structureIds.has(entry.compoundId.trim()) ? 'ambiguous_identity' : 'structure_missing');
      }
    });
    unverifiedAssayDataMap.forEach((entry, id) => {
      if (id) addAssayOnlyRow(id, entry, 'identifier_unverified');
    });
    const pageDetails = groupSequences(rows, expandedSequences).map((row) => {
      const record = row.record;
      const primaryPageValue =
        record.PAGE_NUM ?? (record as Record<string, unknown>).page_num ?? (record as Record<string, unknown>).page;
      const normalizedPrimaryPage = formatCellValue(primaryPageValue).trim();
      const rawSourcePages = formatCellValue((record as Record<string, unknown>).source_pages).trim();
      const hasSourcePages = Boolean(rawSourcePages);
      const pageHeading = normalizedPrimaryPage
        ? `Page ${normalizedPrimaryPage}`
        : hasSourcePages
        ? `Pages ${rawSourcePages}`
        : 'Page —';
      const secondaryPageInfo = '';
      const artifactLabel = normalizedPrimaryPage
        ? `PDF page ${normalizedPrimaryPage}`
        : `PDF page ${formatCellValue(record.COMPOUND_ID ?? '')}`;
      return {
        ...row,
        normalizedPrimaryPage,
        rawSourcePages,
        pageHeading,
        secondaryPageInfo,
        artifactLabel,
      };
    });
    return pageDetails.map((row) => {
      return {
        ...row,
        rowSpan: 1,
        showPageCell: true,
      };
    });
  }, [expandedSequences, structureRows, showAssemblyEvidence, editedStructures.length, assayDataMap, unverifiedAssayDataMap]);

  const sequenceGridKey = `meta:${peptideSequenceColumn}`;
  const showSequenceId = processedStructureRows.some(({ record }) => formatCellValue(record.SEQUENCE_REF));
  const showSequenceLabel = processedStructureRows.some(({ record }) => sequenceSourceLabel(record));
  const showChain = processedStructureRows.some(({ record }) => formatCellValue(record.CHAIN_ROLE));
  const showCompoundId = processedStructureRows.some(({ record }) => isMolecularReviewRow(record));
  const canLinkStructure = Boolean(editableTaskId && processedStructureRows.some(row => String(row.record.RESULT_ONLY).toLowerCase() === 'true'));
  const showSourceStructure = canLinkStructure || processedStructureRows.some(hasSourceStructure);
  const showExtractedStructure = canLinkStructure || processedStructureRows.some(hasExtractedStructure);
  const hasSmiles = processedStructureRows.some(({ record }) =>
    isMolecularReviewRow(record) && formatCellValue(record.SMILES).trim(),
  );
  const showSampleColumn = processedStructureRows.some(({ record }) => String(record.RESULT_ONLY).toLowerCase() === 'true');
  const showPeptideSequence = activeStructureColumns.includes(peptideSequenceColumn);
  const otherStructureColumns = activeStructureColumns.filter((column) => column !== peptideSequenceColumn && column !== 'CHAIN_ROLE' && column !== 'SEQUENCE_REF');
  const gridColumnKeys = ['page', 'preview', ...(showCompoundId ? ['id'] : []), ...(showSequenceId ? ['seq-id'] : []),
    ...(showSequenceLabel ? ['sequence-label'] : []), ...(showSampleColumn ? ['sample'] : []), ...(showChain ? ['chain'] : []),
    ...(structureColumnsToRender.includes(peptideSequenceColumn) ? [sequenceGridKey] : []),
    ...(showSourceStructure ? ['source'] : []), ...(showExtractedStructure ? ['structure'] : []),
    ...(hasSmiles ? ['smiles'] : []),
    ...structureColumnsToRender.filter((column) => column !== peptideSequenceColumn && column !== 'CHAIN_ROLE' && column !== 'SEQUENCE_REF').map((column) => `meta:${column}`),
    ...assayColumnNames.map((column) => `assay:${column}`)];
  const [insertion, setInsertion] = React.useState<{ anchor: string; after: boolean; column: string }>();
  const displayedGridColumns = gridColumnKeys.filter(key => {
    if (gridLayout.hiddenColumns.includes(key)) return insertion?.column === key;
    return key === 'preview' ? showPageThumbnails : key === 'smiles' ? showReviewSmiles : key.startsWith('meta:') ? activeMetadataColumns.has(key.slice(5)) : key.startsWith('assay:') ? !hiddenMeasurements.has(key.slice(6)) : true;
  });
  const arrangedGridColumns = [...gridLayout.columns.filter((key) => displayedGridColumns.includes(key)), ...displayedGridColumns.filter((key) => !gridLayout.columns.includes(key))];
  const gridColumnLabel = (key: string) => ({ page: 'Page', preview: 'PDF preview', id: 'Compound ID', 'seq-id': 'Seq ID', 'sequence-label': 'Source label', sample: 'Sample', chain: 'Chain', source: 'Source structure', structure: 'Extracted structure', smiles: 'SMILES', [sequenceGridKey]: peptideSequenceLabel }[key] || (key.startsWith('meta:') ? STRUCTURE_COLUMN_LABELS[key.slice(5)] || key.slice(5) : key.slice(6)));
  const moveGridColumn = (from: string, to: string, after = false) => {
    const sequence = [...gridLayout.columns.filter((key) => gridColumnKeys.includes(key)), ...gridColumnKeys.filter((key) => !gridLayout.columns.includes(key))];
    gridLayout.update({ columns: moveBefore(sequence, from, to, after) });
  };
  const orderedRowKeys = () => {
    const keys = processedStructureRows.map(reviewRowKey);
    const available = new Set(keys);
    return [...gridLayout.rows.filter(key => available.has(key)), ...keys.filter(key => !gridLayout.rows.includes(key))];
  };
  const moveGridRow = (from: string, to: string, after = false) => {
    if (activeQuery.sorts.length || activeQuery.groups.length) { showToast('Clear sorting and grouping before moving rows.'); return; }
    gridLayout.update({ rows: moveBefore(orderedRowKeys(), from, to, after) });
  };

  const saveStatusMeta = React.useMemo(() => {
    if(reviewRestoring)return {label:'Restoring…',modifier:'table-actions__status--pending'};
    switch (saveStatus) {
      case 'pending':
        return { label: 'Unsaved', modifier: 'table-actions__status--pending' };
      case 'saving':
        return { label: 'Saving…', modifier: 'table-actions__status--saving' };
      case 'saved':
        return { label: 'Saved', modifier: 'table-actions__status--saved' };
      case 'error':
        return { label: 'Not saved', modifier: 'table-actions__status--error' };
      default:
        return null;
    }
  }, [saveStatus,reviewRestoring]);
  const tableStyle = React.useMemo(() => ({
    '--review-row-height': `${rowHeight}px`,
  }), [rowHeight]);
  const reviewColumnFilterOptions = React.useMemo(() => {
    const options: Array<{ value: string; label: string }> = [
      { value: 'page', label: 'Page' },
      ...(showSequenceId ? [{ value: 'structure:SEQUENCE_REF', label: 'Seq ID' }] : []),
      ...(showChain ? [{ value: 'structure:CHAIN_ROLE', label: 'Chain' }] : []),
      ...(showCompoundId ? [{ value: 'COMPOUND_ID', label: 'Compound ID' }] : []),
      ...(hasSmiles ? [{ value: 'SMILES', label: 'SMILES' }] : []),
      ...(!showCompoundId && showSampleColumn ? [{ value: 'COMPOUND_ID', label: 'Sample' }] : []),
      ...structureColumnsToRender.map((column) => ({
        value: `structure:${column}`,
        label: STRUCTURE_COLUMN_LABELS[column] ?? column,
      })),
      ...assayColumnNames.map((column) => ({
        value: `assay:${column}`,
        label: column,
      })),
    ];
    const seen = new Set<string>();
    return options.filter((option) => {
      if (seen.has(option.value)) return false;
      seen.add(option.value);
      return true;
    });
  }, [assayColumnNames, structureColumnsToRender, showSequenceId, showChain, showCompoundId, hasSmiles, showSampleColumn]);
  const availableFieldKey=reviewColumnFilterOptions.map(field=>field.value).join('\n');
  React.useEffect(()=>{
    if(!editedStructures.length||pendingResultRestores.size)return;
    const fields=new Set(reviewColumnFilterOptions.map(field=>field.value));
    const valid=(rule:{column:string})=>!rule.column||fields.has(rule.column);
    if([...reviewQuery.filters,...reviewQuery.sorts,...reviewQuery.groups].some(rule=>!valid(rule))) gridLayout.update({query:{...reviewQuery,filters:reviewQuery.filters.filter(valid),sorts:reviewQuery.sorts.filter(valid),groups:reviewQuery.groups.filter(valid)}});
  },[availableFieldKey,queryKey,pendingResultRestores.size,editedStructures.length]);
  const getReviewColumnValue = React.useCallback((row: (typeof processedStructureRows)[number], columnKey: string): unknown => {
    const record = row.record as Record<string, unknown>;
    if (columnKey === 'page') {
      return row.primaryPageNumber ?? row.rawSourcePages;
    }
    if (columnKey.startsWith('assay:')) {
      return row.assayData[columnKey.slice('assay:'.length)];
    }
    if (columnKey.startsWith('structure:')) {
      const column = columnKey.slice('structure:'.length);
      return column === peptideSequenceColumn ? peptideSequence(row.record) : record[column];
    }
    return record[columnKey];
  }, []);
  const normalizedReviewSearch = debouncedReviewSearch.trim().toLowerCase();
  const filteredReviewRows = React.useMemo(() => {
    const matching = processedStructureRows.filter(row=>!normalizedReviewSearch || [row.id,row.pageHeading,row.rawSourcePages,row.record.COMPOUND_ID,row.record.SEQUENCE_REF,row.record.CHAIN_ROLE,row.record.SMILES,peptideSequence(row.record),...(row.group?.readings.map(item => item.text) ?? []),...activeStructureColumns.map(column=>row.record[column]),...assayColumnNames.map(column=>row.assayData[column])].some(value=>formatCellValue(value).toLowerCase().includes(normalizedReviewSearch)));
    return applyReviewQuery(matching,activeQuery,getReviewColumnValue,(a,b)=>{
      if (featuredId && !gridLayout.rows.length) {
        const priority = Number(b.record.RECORD_ID === featuredId) - Number(a.record.RECORD_ID === featuredId);
        if (priority) return priority;
      }
      const keys=gridLayout.rows;const ai=keys.indexOf(reviewRowKey(a)),bi=keys.indexOf(reviewRowKey(b));
      return (ai<0?keys.length+a.index:ai)-(bi<0?keys.length+b.index:bi);
    });
  }, [processedStructureRows,normalizedReviewSearch,activeStructureColumns,assayColumnNames,queryKey,getReviewColumnValue,gridLayout.rows,featuredId]);
  const reviewGroups = React.useMemo(()=>{
    const counts=new Map<string,number>();
    for(const row of filteredReviewRows) for(const key of groupPath(row,activeQuery.groups,getReviewColumnValue)) counts.set(key,(counts.get(key)||0)+1);
    return counts;
  },[filteredReviewRows,queryKey,getReviewColumnValue]);
  const rowGroups=(row:(typeof processedStructureRows)[number])=>groupPath(row,activeQuery.groups,getReviewColumnValue);
  const rowExpanded=(row:(typeof processedStructureRows)[number])=>rowGroups(row).every(key=>!collapsedGroups.has(key));
  const reviewTotalRows = filteredReviewRows.length;
  const reviewTotalPages = Math.max(1, Math.ceil(reviewTotalRows / reviewPageSize));
  const boundedReviewPage = Math.min(Math.max(1, reviewPage), reviewTotalPages);
  const reviewStartIndex = (boundedReviewPage - 1) * reviewPageSize;
  const reviewEndIndex = Math.min(reviewStartIndex + reviewPageSize, reviewTotalRows);
  const paginatedStructureRows = React.useMemo(
    () => filteredReviewRows.slice(reviewStartIndex, reviewEndIndex),
    [filteredReviewRows, reviewEndIndex, reviewStartIndex],
  );

  const pageGroupHeaders = new Map<number, Array<{key:string;level:number;label:string;value:string;count:number}>>();
  let previousGroupKeys:string[]=[];
  for(const row of paginatedStructureRows){
    const keys=rowGroups(row);
    pageGroupHeaders.set(row.index,keys.flatMap((key,level)=>{
      if(previousGroupKeys[level]===key || keys.slice(0,level).some(parent=>collapsedGroups.has(parent)))return [];
      const column=activeQuery.groups[level].column;
      return [{key,level,label:reviewColumnFilterOptions.find(field=>field.value===column)?.label||column,value:formatCellValue(getReviewColumnValue(row,column))||'Empty',count:reviewGroups.get(key)||0}];
    }));
    previousGroupKeys=keys;
  }
  const renderGroupHeaders=(row:(typeof processedStructureRows)[number],table:boolean)=>pageGroupHeaders.get(row.index)?.map(group=>{
    const content=<button type="button" aria-label={`Group ${group.label}: ${group.value}`} aria-expanded={!collapsedGroups.has(group.key)} style={{paddingLeft:12+group.level*18}} onClick={()=>setCollapsedGroups(previous=>{const next=new Set(previous);if(next.has(group.key))next.delete(group.key);else next.add(group.key);return next;})}><span aria-hidden="true">{collapsedGroups.has(group.key)?'›':'⌄'}</span><span className="review-group-label">{group.label}</span><strong>{group.value}</strong><small>{group.count} records</small></button>;
    return table?<tr key={group.key} className="review-group-row"><td colSpan={arrangedGridColumns.length}>{content}</td></tr>:<div key={group.key} className="review-group-row review-group-card">{content}</div>;
  });

  const paginatedRowIndexKey = paginatedStructureRows.map((row) => row.index).join(',');

  React.useEffect(() => {
    if (reviewPage !== boundedReviewPage) {
      setReviewPage(boundedReviewPage);
    }
  }, [boundedReviewPage, reviewPage]);

  React.useEffect(() => {
    setReviewPage(importedPageRef.current ?? 1);
    importedPageRef.current = null;
    setActiveReviewRowIndex(null);
  }, [reviewPageSize, queryKey, debouncedReviewSearch, reviewLayoutScope]);

  React.useEffect(() => {
    if (currentStep !== 4) return;
    tableWrapperRef.current?.scrollTo({ top: 0, left: 0 });
  }, [boundedReviewPage, currentStep, reviewPageSize]);

  React.useEffect(() => {
    if (processedStructureRows.length === 0) {
      setVisibleRowIndices(new Set());
      return;
    }
    setVisibleRowIndices((prev) => {
      const next = new Set(prev);
      let changed = false;
      const initialCount = Math.min(12, paginatedStructureRows.length);
      for (let idx = 0; idx < initialCount; idx += 1) {
        const rowIndex = paginatedStructureRows[idx]?.index;
        if (typeof rowIndex === 'number' && !next.has(rowIndex)) {
          next.add(rowIndex);
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  }, [paginatedRowIndexKey, processedStructureRows.length, loadedStructureTaskId]);

  React.useEffect(() => {
    const body = tableBodyRef.current;
    const cards = reviewCardsRef.current;
    if (!body && !cards) return undefined;

    const intersecting = new Map<Element, number>();
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          const index = Number(entry.target.getAttribute('data-row-index'));
          if (!Number.isFinite(index)) return;
          if (entry.isIntersecting) intersecting.set(entry.target, index);
          else intersecting.delete(entry.target);
        });
        const next = new Set(intersecting.values());
        setVisibleRowIndices((previous) => previous.size === next.size && [...next].every((index) => previous.has(index)) ? previous : next);
      },
      { root: null, rootMargin: '200px 0px' },
    );

    const rows = [
      ...Array.from(body?.querySelectorAll('[data-row-index]') ?? []),
      ...Array.from(cards?.querySelectorAll('[data-row-index]') ?? []),
    ];
    rows.forEach((row) => observer.observe(row));

    return () => observer.disconnect();
  }, [currentStep, paginatedRowIndexKey, reviewView, loadedStructureTaskId, collapsedGroups]);

  React.useEffect(() => {
    storeJson(REVIEW_VIEW_STORAGE_KEY, reviewView);
  }, [reviewView]);
  React.useEffect(() => {
    storeJson(REVIEW_COLUMNS_STORAGE_KEY, Array.from(activeMetadataColumns));
    storeJson(PEPTIDE_SEQUENCE_DEFAULT_STORAGE_KEY, true);
  }, [activeMetadataColumns]);

  React.useEffect(() => { storeJson('bci:review:density', reviewDensity); }, [reviewDensity]);
  React.useEffect(() => { storeJson('bci:review:row-height', rowHeight); }, [rowHeight]);

  React.useEffect(() => {
    if (!toast) return undefined;
    const timer = window.setTimeout(() => showToast(null), 9000);
    return () => window.clearTimeout(timer);
  }, [toast]);

  React.useEffect(() => {
    if (!jobsOpen) return;
    const previous = document.activeElement as HTMLElement | null;
    const panel = document.querySelector<HTMLElement>('.jobs-panel');
    panel?.querySelector<HTMLInputElement>('input[type="search"]')?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !event.defaultPrevented && !(event.target as HTMLElement)?.closest('[aria-modal="true"]')) {
        event.preventDefault(); setJobsOpen(false);
      }
    };
    const onPointer = (event: PointerEvent) => {
      if (!(event.target as HTMLElement)?.closest('.jobs-panel,.jobs-button,.agent-jobs,[aria-modal="true"]')) setJobsOpen(false);
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('pointerdown', onPointer);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('pointerdown', onPointer);
      if (panel?.contains(document.activeElement) || document.activeElement === document.body) previous?.focus();
    };
  }, [jobsOpen]);

  React.useEffect(() => {
    if (currentStep !== 4) return;
    const handler = (event: KeyboardEvent) => {
      if(event.defaultPrevented || event.isComposing) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest('[aria-modal="true"]')) return;
      if (event.key === 'Escape') {
        if (jobsOpen) { setJobsOpen(false); return; }
        if (reviewFocusMode) { setReviewFocusMode(false); return; }
      }
      if (target?.closest('input,textarea,select,button,a,.pdf-pane,[contenteditable="true"]')) return;
      if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return;
      if (!filteredReviewRows.length) return;
      event.preventDefault();
      const last = filteredReviewRows.length - 1;
      const position = filteredReviewRows.findIndex((row) => row.index === activeReviewRowIndex);
      const selectionVisible = position >= reviewStartIndex && position < reviewEndIndex;
      const next = !selectionVisible ? (event.key === 'ArrowDown' ? reviewStartIndex : reviewEndIndex - 1)
        : Math.min(last, Math.max(0, position + (event.key === 'ArrowDown' ? 1 : -1)));
      navigateReviewRowRef.current(filteredReviewRows[next]);
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [currentStep, filteredReviewRows, activeReviewRowIndex, jobsOpen, reviewFocusMode, reviewStartIndex, reviewEndIndex]);

  React.useEffect(() => {
    const viewChanged = previousReviewViewRef.current !== reviewView;
    previousReviewViewRef.current = reviewView;
    if (activeReviewRowIndex === null) return;
    const position = filteredReviewRows.findIndex((row) => row.index === activeReviewRowIndex);
    const row = filteredReviewRows[position];
    if (!row) {
      setActiveReviewRowIndex(null);
      return;
    }
    const targetPage = Math.floor(position / reviewPageSize) + 1;
    if (targetPage !== boundedReviewPage) {
      if (revealReviewRowRef.current === activeReviewRowIndex) setReviewPage(targetPage);
      return;
    }
    if (!viewChanged && revealReviewRowRef.current !== activeReviewRowIndex) return;
    revealReviewRowRef.current = null;
    const container = reviewView === 'cards' ? reviewCardsRef.current : tableWrapperRef.current;
    const rowEl = container?.querySelector<HTMLElement>(`[data-row-index="${row.index}"]`);
    if (container && rowEl && rowEl.getClientRects().length) {
      const rowBox = rowEl.getBoundingClientRect(), paneBox = container.getBoundingClientRect();
      if (rowBox.top < paneBox.top + 36) container.scrollTop += rowBox.top - paneBox.top - 36;
      else if (rowBox.bottom > paneBox.bottom) container.scrollTop += rowBox.bottom - paneBox.bottom;
    }
  }, [activeReviewRowIndex, filteredReviewRows, reviewPageSize, boundedReviewPage, reviewView]);

  React.useEffect(() => {
    if (modalArtifact && modalBox && originalImageSize && modalImageRef.current) {
      const renderedImage = modalImageRef.current;
      const scaleX = renderedImage.clientWidth / originalImageSize.width;
      const scaleY = renderedImage.clientHeight / originalImageSize.height;

      const [x1, y1, x2, y2] = modalBox;

      setBoxStyle({
        position: 'absolute',
        border: '2px dashed red',
        top: `${y1 * scaleY}px`,
        left: `${x1 * scaleX}px`,
        width: `${(x2 - x1) * scaleX}px`,
        height: `${(y2 - y1) * scaleY}px`,
      });
    } else {
      setBoxStyle({});
    }
  }, [modalArtifact, modalBox, originalImageSize]);
  const modalRowIndex = modalArtifact?.rowIndex ?? null;
  const modalRowCanEdit =
    !readOnlyReview && modalRowIndex !== null && modalRowIndex >= 0 && modalRowIndex < editedStructures.length;
  const modalCompoundIdValue = modalRowCanEdit
    ? formatCellValue(editedStructures[modalRowIndex].COMPOUND_ID ?? '')
    : '';
  const showModalQuickEdit = Boolean(
    modalArtifact && modalRowCanEdit && modalArtifact.mime !== 'loading',
  );

  React.useEffect(() => {
    if (modalArtifact) {
      setModalEditorPosition({ x: 32, y: 32 });
    } else {
      modalEditorDragRef.current = null;
      setModalEditorPosition({ x: 32, y: 32 });
    }
  }, [modalArtifact]);

  const handleModalEditorPointerDown = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    const panel = modalEditorPanelRef.current;
    if (!panel) return;
    event.preventDefault();
    event.stopPropagation();
    const rect = panel.getBoundingClientRect();
    modalEditorDragRef.current = { offsetX: event.clientX - rect.left, offsetY: event.clientY - rect.top };
    panel.setPointerCapture(event.pointerId);
  }, []);

  const handleModalEditorPointerMove = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    if (!modalEditorDragRef.current) return;
    event.preventDefault();
    const panel = modalEditorPanelRef.current;
    const { offsetX, offsetY } = modalEditorDragRef.current;
    const width = panel?.offsetWidth ?? 0;
    const height = panel?.offsetHeight ?? 0;
    const viewportWidth = window.innerWidth;
    const viewportHeight = window.innerHeight;
    const rawX = event.clientX - offsetX;
    const rawY = event.clientY - offsetY;
    const maxX = Math.max(12, viewportWidth - width - 12);
    const maxY = Math.max(12, viewportHeight - height - 12);
    const clampedX = Math.min(Math.max(12, rawX), maxX);
    const clampedY = Math.min(Math.max(12, rawY), maxY);
    setModalEditorPosition((prev) => (prev.x === clampedX && prev.y === clampedY ? prev : { x: clampedX, y: clampedY }));
  }, []);

  const handleModalEditorPointerUp = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    const panel = modalEditorPanelRef.current;
    if (panel && panel.hasPointerCapture(event.pointerId)) {
      panel.releasePointerCapture(event.pointerId);
    }
    modalEditorDragRef.current = null;
  }, []);


  const handleModalImagePointerDown = React.useCallback((event: React.PointerEvent<HTMLElement>, element: HTMLElement) => {
    event.preventDefault();
    event.stopPropagation();

    const rect = element.getBoundingClientRect();
    const startX = event.clientX;
    const startY = event.clientY;
    const startLeft = rect.left;
    const startTop = rect.top;

    setModalDragState({
      isDragging: true,
      startX,
      startY,
      startLeft,
      startTop,
      element
    });

    if (element.setPointerCapture) {
      element.setPointerCapture(event.pointerId);
    }
  }, []);

  const handleModalImagePointerMove = React.useCallback((event: React.PointerEvent<HTMLElement>) => {
    if (!modalDragState || !modalDragState.isDragging || !modalDragState.element) return;

    event.preventDefault();

    const { startX, startY, startLeft, startTop, element } = modalDragState;
    const deltaX = event.clientX - startX;
    const deltaY = event.clientY - startY;

    const newLeft = startLeft + deltaX;
    const newTop = startTop + deltaY;

    element.style.position = 'absolute';
    element.style.left = `${newLeft}px`;
    element.style.top = `${newTop}px`;
  }, [modalDragState]);

  const handleModalImagePointerUp = React.useCallback((event: React.PointerEvent<HTMLElement>) => {
    if (!modalDragState || !modalDragState.element) return;

    const element = modalDragState.element;
    if (element.hasPointerCapture && element.hasPointerCapture(event.pointerId)) {
      element.releasePointerCapture(event.pointerId);
    }

    setModalDragState(null);
  }, [modalDragState]);

  React.useEffect(() => {
    if (currentStep !== 4) return () => undefined;
    if (liveResults?.structures) return () => undefined;
    const cacheSnapshot = structurePreviewCacheRef.current;
    if (loadingStructurePreviewsRef.current.size > 0) return () => undefined;
    const pending = new Map<string, { smiles: string; molblock: string; previewKey: string; structureType: string; preserveSourcePose: boolean }>();
    editedStructures.forEach((record, index) => {
      if (!visibleRowIndices.has(index)) return;
      if (structureReviewIssue(record)) return;
      const smilesValue = String(record.SMILES || record.SEQUENCE_SMILES || '').trim();
      const preservePose = requiresSourcePose(record);
      const molblockValue = getMolblockValue(record, preservePose);
      const previewKey = getStructurePreviewKey(smilesValue, molblockValue, record.STRUCTURE_TYPE, preservePose);
      if (!previewKey) return;
      if (Object.prototype.hasOwnProperty.call(cacheSnapshot, previewKey)) return;
      if (loadingStructurePreviewsRef.current.has(previewKey)) return;
      if (!pending.has(previewKey)) {
        pending.set(previewKey, {
          smiles: smilesValue,
          molblock: molblockValue,
          previewKey,
          structureType: draftBlock(record) ? 'draft' : String(record.STRUCTURE_TYPE || ''),
          preserveSourcePose: preservePose,
        });
      }
    });
    if (!pending.size) return () => undefined;

    const batch = Array.from(pending.values()).slice(0, STRUCTURE_PREVIEW_BATCH_SIZE);
    const batchKeys = batch.map((payload) => payload.previewKey);
    const nextLoading = new Set(loadingStructurePreviewsRef.current);
    batchKeys.forEach((key) => nextLoading.add(key));
    loadingStructurePreviewsRef.current = nextLoading;
    setLoadingStructurePreviews(nextLoading);

    renderSmilesBatch(
      batch.map((payload) => ({
        key: payload.previewKey,
        smiles: payload.smiles,
        width: payload.structureType === 'sequence_only' ? 1440 : 220,
        height: payload.structureType === 'sequence_only' ? 520 : 170,
        molblock: payload.molblock,
        structure_type: payload.structureType,
        preserve_source_pose: payload.preserveSourcePose,
      })),
    )
      .then((results) => {
        const mismatches = results.filter(result => result.error === 'source_graph_mismatch').map(result => result.key);
        if (mismatches.length) setRejectedPoses(previous => new Set([...previous, ...mismatches]));
        const resultMap = new Map(results.map((result) => [result.key, result]));
        setStructurePreviewCache((prev) => {
          const next = { ...prev };
          batch.forEach((payload) => {
            if (!Object.prototype.hasOwnProperty.call(next, payload.previewKey)) {
              next[payload.previewKey] = resultMap.get(payload.previewKey)?.image || '';
            }
          });
          const bounded = Object.fromEntries(Object.entries(next).slice(-128));
          structurePreviewCacheRef.current = bounded;
          return bounded;
        });
      })
      .catch((error) => {
        console.warn('Failed to generate structure previews', error);
        setStructurePreviewCache((prev) => {
          const next = { ...prev };
          batch.forEach((payload) => {
            if (!Object.prototype.hasOwnProperty.call(next, payload.previewKey)) {
              next[payload.previewKey] = '';
            }
          });
          const bounded = Object.fromEntries(Object.entries(next).slice(-128));
          structurePreviewCacheRef.current = bounded;
          return bounded;
        });
      })
      .finally(() => {
        const remaining = new Set(loadingStructurePreviewsRef.current);
        batchKeys.forEach((key) => remaining.delete(key));
        loadingStructurePreviewsRef.current = remaining;
        setLoadingStructurePreviews(remaining);
      });

    return () => undefined;
  }, [currentStep, editedStructures, getMolblockValue, getStructurePreviewKey, liveResults, loadingStructurePreviews, structurePreviewCache, visibleRowIndices]);
  const canViewResults = React.useMemo(
    () =>
      Boolean(
        structures.length > 0 ||
          assayRecords.length > 0 ||
          fullPipelineTask !== null ||
          autoDetectTask !== null ||
          structureTask !== null ||
          structureAddonTask !== null ||
          assayAddonTask !== null ||
          assayTask !== null,
      ),
    [
      structures.length,
      assayRecords.length,
      fullPipelineTask,
      autoDetectTask,
      structureTask,
      structureAddonTask,
      assayAddonTask,
      assayTask,
    ],
  );
  const maxStep = React.useMemo<StepId>(() => {
    if (canViewResults) return 4;
    if (pdfInfo) return 3;
    return 1;
  }, [pdfInfo, canViewResults]);
  const handleStepNavigation = React.useCallback(
    (stepId: StepId) => {
      if (stepId <= maxStep) {
        suppressAutoStepUntilNextJobRef.current = true;
        setCurrentStep(stepId);
      }
    },
    [maxStep],
  );

  const initializedFromUrl = React.useRef(false);
  const lastUrlRef = React.useRef<string>('');
  const requestedStepRef = React.useRef<StepId | null>(null);

  const resetNotifications = () => {
    setError(null);
    showToast(null);
  };

  const jobsQueryParams = React.useMemo(
    () => ({
      page: jobsPage,
      page_size: jobsPageSize,
      search: jobsSearch,
      status: jobsStatusFilter,
      task_type: jobsTypeFilter,
      date_from: jobsDateFrom,
      date_to: jobsDateTo,
      sort_by: jobsSortBy,
      sort_dir: jobsSortDir,
    }),
    [jobsDateFrom, jobsDateTo, jobsPage, jobsPageSize, jobsSearch, jobsSortBy, jobsSortDir, jobsStatusFilter, jobsTypeFilter],
  );

  const jobsQueryKey = JSON.stringify(jobsQueryParams);
  const loadJobs = React.useCallback(async (options?: { force?: boolean; silent?: boolean; signal?: AbortSignal }) => {
    const current = jobsRequestRef.current;
    if (!options?.force && current?.signature === jobsQueryKey && !current.controller.signal.aborted) return;
    current?.controller.abort();
    const controller = new AbortController();
    const request = { signature: jobsQueryKey, controller };
    const abort = () => controller.abort();
    options?.signal?.addEventListener('abort', abort, { once: true });
    if (options?.signal?.aborted) controller.abort();
    jobsRequestRef.current = request;
    const cached = jobsRevisionRef.current;
    const showLoading = !options?.silent || cached?.signature !== jobsQueryKey;
    try {
      if (showLoading) setJobsLoading(true);
      const next = await fetchTasks(jobsQueryParams, {
        signal: controller.signal,
        revision: !options?.force && cached?.signature === jobsQueryKey ? cached.revision : undefined,
      });
      if (controller.signal.aborted || jobsRequestRef.current !== request) return;
      setJobsError(null);
      if (next && (cached?.signature !== jobsQueryKey || cached.revision !== next.revision)) {
        jobsRevisionRef.current = { signature: jobsQueryKey, revision: next.revision };
        setJobsInfo(next);
      }
      const now = Date.now();
      if (!options?.silent || now - jobsDisplayedRefreshRef.current >= 10_000) {
        jobsDisplayedRefreshRef.current = now;
        setJobsRefreshedAt(new Date(now).toISOString());
      }
    } catch (err) {
      if (!controller.signal.aborted && jobsRequestRef.current === request && showLoading) {
        setJobsError(err instanceof Error ? err.message : 'Failed to load jobs');
      }
    } finally {
      options?.signal?.removeEventListener('abort', abort);
      if (jobsRequestRef.current === request) {
        jobsRequestRef.current = null;
        setJobsLoading(false);
      }
    }
  }, [jobsQueryKey, jobsQueryParams]);

  React.useEffect(() => {
    const timer = window.setTimeout(() => {
      setJobsPage(1);
      setJobsSearch(jobsSearchInput.trim());
    }, 250);
    return () => window.clearTimeout(timer);
  }, [jobsSearchInput]);

  const handleJobsSort = React.useCallback((field: JobSortBy) => {
    setJobsPage(1);
    if (jobsSortBy === field) {
      setJobsSortDir((direction) => (direction === 'asc' ? 'desc' : 'asc'));
      return;
    }
    setJobsSortDir(field === 'queue_position' ? 'asc' : 'desc');
    setJobsSortBy(field);
  }, [jobsSortBy]);

  const renderJobsSortLabel = React.useCallback(
    (field: JobSortBy, label: string) => (
      <button className="jobs-sort-button" type="button" onClick={() => handleJobsSort(field)}>
        <span>{label}</span>
        <span className="jobs-sort-button__mark">{jobsSortBy === field ? (jobsSortDir === 'asc' ? '↑' : '↓') : ''}</span>
      </button>
    ),
    [handleJobsSort, jobsSortBy, jobsSortDir],
  );

  const updateTrackedTaskAfterCancel = React.useCallback((updated: TaskStatus) => {
    const clearIfSame = (current: TaskStatus | null) => (current?.task_id === updated.task_id ? null : current);
    setFullPipelineTask(clearIfSame);
    setAutoDetectTask(clearIfSame);
    setStructureAddonTask(clearIfSame);
    setAssayAddonTask(clearIfSame);
    setStructureTask(clearIfSame);
    setAssayTask(clearIfSame);
  }, []);

  const handleCancelJob = React.useCallback(
    async (job: TaskStatus) => {
      if (!isCancelableTask(job)) return;
      try {
        const updated = await cancelTask(job.task_id);
        updateTrackedTaskAfterCancel(updated);
        showToast('Job canceled.');
        void loadJobs({ force: true });
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Could not cancel job');
      }
    },
    [loadJobs, updateTrackedTaskAfterCancel],
  );

  const coerceStructureFilterStrictness = React.useCallback((value: unknown): StructureFilterStrictness => {
    if (value === 'balanced' || value === 'permissive' || value === 'strict') {
      return value;
    }
    return 'strict';
  }, []);

  const coerceAutoDetectionFlag = React.useCallback((value: unknown) => {
    return typeof value === 'boolean' ? value : true;
  }, []);

  const applyDetectedStructurePages = React.useCallback((value: unknown) => {
    const detectedPages = parsePageListParam(value);
    if (!detectedPages.length) return;
    const signature = pagesToString(detectedPages);
    if (appliedStructureDetectedPagesRef.current === signature) return;
    appliedStructureDetectedPagesRef.current = signature;
    setStructureSelection(new Set<number>(detectedPages));
    setStructurePagesInput(signature);
    lastStructurePageRef.current = detectedPages[detectedPages.length - 1] ?? null;
  }, []);

  const applyDetectedAssayPages = React.useCallback((value: unknown) => {
    const detectedPages = parsePageListParam(value);
    if (!detectedPages.length) return;
    const signature = pagesToString(detectedPages);
    if (appliedAssayDetectedPagesRef.current === signature) return;
    appliedAssayDetectedPagesRef.current = signature;
    setAssaySelection(new Set<number>(detectedPages));
    setAssayPagesInput(signature);
    lastAssayPageRef.current = detectedPages[detectedPages.length - 1] ?? null;
  }, []);

  const restoredEvidencePagesRef = React.useRef('');
  React.useEffect(() => {
    if (!loadedStructureTaskId || !editedStructures.length || restoredEvidencePagesRef.current === loadedStructureTaskId) return;
    restoredEvidencePagesRef.current = loadedStructureTaskId;
    const structurePages = new Set<number>();
    const resultPages = new Set<number>();
    for (const record of editedStructures) {
      if (record.SMILES || record.SEGMENT_FILE || record.MARKUSH_SCAFFOLD_IMAGE_FILE) {
        const page = getRecordPrimaryPageNumber(record); if (page) structurePages.add(page);
        const scaffoldPage = Number(record.MARKUSH_SCAFFOLD_PAGE); if (scaffoldPage > 0) structurePages.add(scaffoldPage);
      }
      try { for (const observation of JSON.parse(String(record.BIOACTIVITY_OBSERVATIONS || '[]'))) { const page = Number(observation.page); if (page > 0) resultPages.add(page); } } catch { /* original evidence is preserved */ }
    }
    if (!structureSelection.size && structurePages.size) applyDetectedStructurePages([...structurePages].sort((a, b) => a - b));
    if (!assaySelection.size && resultPages.size) applyDetectedAssayPages([...resultPages].sort((a, b) => a - b));
  }, [loadedStructureTaskId, editedStructures, structureSelection.size, assaySelection.size, applyDetectedStructurePages, applyDetectedAssayPages]);

  const applyDetectedAssayNames = React.useCallback((value: unknown) => {
    const detectedNames = parseStringListParam(value);
    if (!detectedNames.length) return;
    const signature = detectedNames.join('\n');
    if (appliedAssayNamesRef.current === signature) return;
    appliedAssayNamesRef.current = signature;
    setAssayNames((prev) => mergeAssayNameLists(prev, detectedNames));
  }, []);

  const handleStructuresReady = React.useCallback(() => {
    if (autoAdvanceRef.current) return;
    autoAdvanceRef.current = true;
  }, []);

  const clearWorkspace = React.useCallback(() => {
    liveResultsRef.current = null;
    setLiveResults(null);
    liveRevisionRef.current = null;
    setStructurePagesInput('');
    setAssayPagesInput('');
    setStructureSelection(new Set<number>());
    setAssaySelection(new Set<number>());
    setAutoDetectStructurePages(true);
    setAutoDetectAssayPages(true);
    setAutoDetectAssayNames(true);
    lastStructurePageRef.current = null;
    lastAssayPageRef.current = null;
    restoredEvidencePagesRef.current = '';
    appliedStructureDetectedPagesRef.current = '';
    appliedAssayDetectedPagesRef.current = '';
    appliedAssayNamesRef.current = '';

    setStructureTask(null);
    setAssayTask(null);
    setStructureAddonTask(null);
    setAssayAddonTask(null);
    setAutoDetectTask(null);
    setFullPipelineTask(null);
    setIsFullPipelineSubmitting(false);
    setStructureSelectionFeedback(null);
    setAssaySelectionFeedback(null);
    setPendingStructureAddonPages([]);
    setPendingAssayAddonPages([]);
    structureAddonSubmittedPagesRef.current = [];
    assayAddonSubmittedPagesRef.current = [];
    loadedStructureAddonStorageKeyRef.current = null;
    loadedAssayAddonStorageKeyRef.current = null;
    skipNextStructureAddonStoreRef.current = false;
    skipNextAssayAddonStoreRef.current = false;
    setStructureFilterStrictness('strict');
    pdfLocateSequenceRef.current += 1;
    setPdfTarget(null);
    setActiveReviewRowIndex(null);
    setStructures([]);
    setEditedStructures([]);
    setFilteredStructures([]);
    setStructurePreviewCache({});
    structurePreviewCacheRef.current = {};
    setLoadingStructurePreviews(new Set());
    loadingStructurePreviewsRef.current = new Set();
    editedStructuresRef.current = [];
    setLoadedStructureTaskId(undefined);
    setSaveStatus('idle');
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }
    setAssayRecords([]);
    setAssayNames([]);
    setAssayNameDraft('');
    setImageCache({});
    artifactEpochRef.current += 1;
    setArtifactErrors({});
    activeArtifactPathsRef.current = new Set();
    setLoadingArtifacts(new Set());
    loadingArtifactsRef.current = new Set();

    pendingAssayRequestRef.current = null;
    setIsAssayWaitingForStructures(false);
    autoAdvanceRef.current = false;
    structurePagesAutoAdvancedRef.current = false;
    assayPagesAutoAdvancedRef.current = false;
    pdfInitializedRef.current = false;
    requestedStepRef.current = null;
    suppressAutoStepUntilNextJobRef.current = false;
    setCurrentStep(1);
  }, []);

  const clearJobResultState = React.useCallback(() => {
    setStructurePagesInput('');
    setAssayPagesInput('');
    setStructureSelection(new Set<number>());
    setAssaySelection(new Set<number>());
    setStructureSelectionFeedback(null);
    setAssaySelectionFeedback(null);
    setPendingStructureAddonPages([]);
    setPendingAssayAddonPages([]);
    structureAddonSubmittedPagesRef.current = [];
    assayAddonSubmittedPagesRef.current = [];
    loadedStructureAddonStorageKeyRef.current = null;
    loadedAssayAddonStorageKeyRef.current = null;
    skipNextStructureAddonStoreRef.current = false;
    skipNextAssayAddonStoreRef.current = false;
    pendingAssayRequestRef.current = null;
    setIsAssayWaitingForStructures(false);

    setStructureTask(null);
    setAssayTask(null);
    setStructureAddonTask(null);
    setAssayAddonTask(null);
    setAutoDetectTask(null);
    setFullPipelineTask(null);
    setIsFullPipelineSubmitting(false);
    liveResultsRef.current = null;
    setLiveResults(null);
    liveRevisionRef.current = null;

    pdfLocateSequenceRef.current += 1;
    setPdfTarget(null);
    setActiveReviewRowIndex(null);
    setStructures([]);
    setEditedStructures([]);
    editedStructuresRef.current = [];
    setLoadedStructureTaskId(undefined);
    setFilteredStructures([]);
    setAssayRecords([]);
    setAssayNames([]);
    setAssayNameDraft('');
    setSaveStatus('idle');
    setStructurePreviewCache(previous => {
      const retained = Object.fromEntries(Object.entries(previous).filter(([, image]) => image).slice(-128));
      structurePreviewCacheRef.current = retained; return retained;
    });
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }

    setImageCache({});
    artifactEpochRef.current += 1;
    setArtifactErrors({});
    activeArtifactPathsRef.current = new Set();
    setLoadingArtifacts(new Set());
    loadingArtifactsRef.current = new Set();

    setModalArtifact(null);
    setModalBox(null);
    setOriginalImageSize(null);
    setVisibleRowIndices(new Set());
    autoAdvanceRef.current = false;
    suppressAutoStepUntilNextJobRef.current = false;
    restoredEvidencePagesRef.current = '';
    appliedStructureDetectedPagesRef.current = '';
    appliedAssayDetectedPagesRef.current = '';
    appliedAssayNamesRef.current = '';

  }, []);

  const [patentNumber, setPatentNumber] = React.useState('');

  const openSourcePdf = React.useCallback((info: UploadPDFResponse) => {
    documentSessionRef.current++;
    clearWorkspace();
    setSelectedJobId(null);
    setPdfInfo(info);
    pdfInitializedRef.current = true;
  }, [clearWorkspace]);

  const handlePatentFetch = async (event: React.FormEvent<HTMLFormElement>) => {
    resetNotifications();
    event.preventDefault();
    const number = patentNumber.trim();
    if (!number || sourceImportRef.current || openingJobId) return;
    sourceImportRef.current = true;
    try {
      if (!(await flushPendingEdits())) return;
      setIsUploading(true);
      setUploadProgress(null);
      const response = await fetchPatentPdf(number);
      openSourcePdf(response);
      showToast(`Patent ${number} downloaded: ${response.total_pages} pages.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Patent download failed');
    } finally {
      sourceImportRef.current = false;
      setIsUploading(false);
    }
  };

  const uploadSourceFile = async (file: File) => {
    if (sourceImportRef.current || openingJobId) return;
    resetNotifications();
    const workspaceFile = file.name.toLowerCase().endsWith('.bci');
    if (!workspaceFile && !file.name.toLowerCase().endsWith('.pdf')) {
      setError('Choose a PDF or .bci workspace.');
      return;
    }
    sourceImportRef.current = true;
    try {
      if (!(await flushPendingEdits())) return;
      setIsUploading(true);
      setUploadProgress(0);
      if (workspaceFile) {
        const result = await importWorkspace(file, pdfInfoRef.current?.pdf_id, setUploadProgress);
        await handleOpenJob(result.task, true);
        return;
      }
      const response = await uploadPdf(file, (percent) => setUploadProgress(percent));
      registerLocalPdf(response.pdf_id, file);
      openSourcePdf(response);
      showToast(`Upload complete: ${response.total_pages} page${response.total_pages === 1 ? '' : 's'}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      sourceImportRef.current = false;
      setIsUploading(false);
      setUploadProgress(null);
    }
  };

  const handleFileUpload: React.ChangeEventHandler<HTMLInputElement> = (event) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (file) void uploadSourceFile(file);
  };

  const pages = React.useMemo(() => {
    if (!pdfInfo) return [] as number[];
    return Array.from({ length: pdfInfo.total_pages }, (_, idx) => idx + 1);
  }, [pdfInfo]);

  React.useEffect(() => {
    pdfInfoRef.current = pdfInfo;

  }, [pdfInfo]);

  React.useEffect(() => {
    loadingArtifactsRef.current = loadingArtifacts;
  }, [loadingArtifacts]);

  React.useEffect(() => {
    structurePreviewCacheRef.current = structurePreviewCache;
  }, [structurePreviewCache]);

  React.useEffect(() => {
    loadingStructurePreviewsRef.current = loadingStructurePreviews;
  }, [loadingStructurePreviews]);

  React.useEffect(() => {
    editedStructuresRef.current = editedStructures;
  }, [editedStructures]);

  React.useEffect(
    () => () => {
      if (autoSaveTimerRef.current) {
        window.clearTimeout(autoSaveTimerRef.current);
      }
    },
    [],
  );

  React.useEffect(() => {
    if (currentStep !== 4 || isPdfRestoring || isUploading) return;
    const pending = new Set<string>();
    const visiblePaths = new Set<string>();
    const addFirstArtifact = (record: StructureRecord, keys: string[]) => {
      for (const key of keys) {
        const value = record[key as keyof StructureRecord];
        if (typeof value !== 'string' || !value) continue;
        if (isDataImage(value) || markdownImageRegex.test(value)) return;
        visiblePaths.add(value);
        if (artifactErrors[value]) continue;
        if (imageCache[value] || loadingArtifactsRef.current.has(value)) return;
        pending.add(value);
        return;
      }
    };
    paginatedStructureRows.forEach((row) => {
      if (!visibleRowIndices.has(row.index)) return;
      const record = row.record;
      if (!pdfInfo?.pdf_id) addFirstArtifact(record, ['Structure', 'PAGE_IMAGE_FILE', 'IMAGE_FILE', 'Segment File']);
      if (!pdfInfo?.pdf_id || !row.primaryPageNumber) addFirstArtifact(record, ['Segment', 'SEGMENT_FILE']);
      if ((record.STRUCTURE_TYPE as string | undefined)?.trim() === 'markush_assembled' && (!pdfInfo?.pdf_id || !row.scaffoldPageNumber)) {
        addFirstArtifact(record, ['MARKUSH_SCAFFOLD_IMAGE_FILE']);
      }
    });
    activeArtifactPathsRef.current = visiblePaths;
    const available = Math.max(0, 6 - loadingArtifactsRef.current.size);
    const epoch = artifactEpochRef.current;
    [...pending].slice(0, available).forEach((path) => {
      const loading = new Set(loadingArtifactsRef.current);
      loading.add(path);
      loadingArtifactsRef.current = loading;
      setLoadingArtifacts(loading);
      fetchArtifact(path)
        .then((artifact) => {
          if (artifactEpochRef.current !== epoch) return;
          const dataUri = `data:${artifact.mime_type};base64,${artifact.content}`;
          setImageCache((previous) => withBoundedArtifactCache(previous, path, dataUri, activeArtifactPathsRef.current));
        })
        .catch((error) => {
          if (artifactEpochRef.current !== epoch) return;
          setArtifactErrors((previous) => ({ ...previous, [path]: error instanceof Error ? error.message : 'Image unavailable' }));
        })
        .finally(() => {
          if (artifactEpochRef.current !== epoch) return;
          const loading = new Set(loadingArtifactsRef.current);
          loading.delete(path);
          loadingArtifactsRef.current = loading;
          setLoadingArtifacts(loading);
        });
    });
  }, [currentStep, paginatedStructureRows, imageCache, visibleRowIndices, artifactErrors, loadingArtifacts, pdfInfo?.pdf_id, isPdfRestoring, isUploading]);

  React.useEffect(() => {
    if (currentStep > maxStep) {
      setCurrentStep(maxStep);
    }
  }, [currentStep, maxStep]);

  React.useEffect(() => {
    if (!requestedStepRef.current) return;
    const requested = requestedStepRef.current;
    if (requested <= maxStep) {
      setCurrentStep(requested);
      requestedStepRef.current = null;
    }
  }, [maxStep]);

  React.useEffect(() => {
    if (!structureTask) {
      autoAdvanceRef.current = false;
      return;
    }
    if (structureTask.status === 'running' || structureTask.status === 'pending') {
      autoAdvanceRef.current = false;
    }
    if (structureTask.status === 'completed') {
      handleStructuresReady();
    }
  }, [structureTask?.status, handleStructuresReady]);

  React.useEffect(() => {
    if (structures.length > 0) {
      handleStructuresReady();
    }
  }, [structures.length, handleStructuresReady]);

  const structurePagesAutoAdvancedRef = React.useRef(false);
  const assayPagesAutoAdvancedRef = React.useRef(false);
  const assayAutoAdvancedRef = React.useRef(false);
  React.useEffect(() => {
    if (
      assayRecords.length > 0 &&
      currentStep < 4 &&
      !liveResults &&
      !assayAutoAdvancedRef.current &&
      !suppressAutoStepUntilNextJobRef.current
    ) {
      assayAutoAdvancedRef.current = true;
      setCurrentStep(4);
    }
    if (assayRecords.length === 0) {
      assayAutoAdvancedRef.current = false;
    }
  }, [assayRecords.length, currentStep, liveResults]);

  React.useEffect(() => {
    if (!pdfInfo) {
      pdfInitializedRef.current = false;
      setCurrentStep(1);
    }
  }, [pdfInfo]);

  React.useEffect(() => {
    const key = buildAddonStorageKey('structure', pdfInfo?.pdf_id, structureTask?.task_id);
    if (!key || loadedStructureAddonStorageKeyRef.current === key) return;
    loadedStructureAddonStorageKeyRef.current = key;
    const storedPages = loadStoredPages(key);
    if (storedPages.length) {
      skipNextStructureAddonStoreRef.current = true;
      setPendingStructureAddonPages((prev) =>
        Array.from(new Set([...prev, ...storedPages])).sort((a, b) => a - b),
      );
      setStructureSelectionFeedback(
        `Restored ${storedPages.length} selected structure page${storedPages.length === 1 ? '' : 's'}.`,
      );
    }
  }, [pdfInfo?.pdf_id, structureTask?.task_id]);

  React.useEffect(() => {
    const key = buildAddonStorageKey('assay', pdfInfo?.pdf_id, assayTask?.task_id);
    if (!key || loadedAssayAddonStorageKeyRef.current === key) return;
    loadedAssayAddonStorageKeyRef.current = key;
    const storedPages = loadStoredPages(key);
    if (storedPages.length) {
      skipNextAssayAddonStoreRef.current = true;
      setPendingAssayAddonPages((prev) =>
        Array.from(new Set([...prev, ...storedPages])).sort((a, b) => a - b),
      );
      setAssaySelectionFeedback(
        `Restored ${storedPages.length} selected bioactivity page${storedPages.length === 1 ? '' : 's'}.`,
      );
    }
  }, [assayTask?.task_id, pdfInfo?.pdf_id]);

  React.useEffect(() => {
    const key = buildAddonStorageKey('structure', pdfInfo?.pdf_id, structureTask?.task_id);
    if (skipNextStructureAddonStoreRef.current && pendingStructureAddonPages.length === 0) {
      skipNextStructureAddonStoreRef.current = false;
      return;
    }
    skipNextStructureAddonStoreRef.current = false;
    storePages(key, pendingStructureAddonPages);
  }, [pdfInfo?.pdf_id, pendingStructureAddonPages, structureTask?.task_id]);

  React.useEffect(() => {
    const key = buildAddonStorageKey('assay', pdfInfo?.pdf_id, assayTask?.task_id);
    if (skipNextAssayAddonStoreRef.current && pendingAssayAddonPages.length === 0) {
      skipNextAssayAddonStoreRef.current = false;
      return;
    }
    skipNextAssayAddonStoreRef.current = false;
    storePages(key, pendingAssayAddonPages);
  }, [assayTask?.task_id, pdfInfo?.pdf_id, pendingAssayAddonPages]);

  const reportStructureSelectionEdit = React.useCallback((nextPages: number[]) => {
    const taskPages = getTaskSelectedPages(structureTask);
    if (!structureTask || !taskPages.length) return;
    const delta = summarizePageDelta(nextPages, taskPages);
    if (!delta) {
      if (isTaskInFlight(structureTask)) {
        setPendingStructureAddonPages([]);
      }
      setStructureSelectionFeedback(null);
      return;
    }
    if (isTaskInFlight(structureTask)) {
      const taskSet = new Set(taskPages);
      const added = nextPages.filter((page) => !taskSet.has(page));
      const nextSet = new Set(nextPages);
      if (added.length) {
        setPendingStructureAddonPages((prev) =>
          Array.from(new Set([...prev.filter((page) => nextSet.has(page)), ...added])).sort((a, b) => a - b),
        );
      } else {
        setPendingStructureAddonPages((prev) => prev.filter((page) => nextSet.has(page)));
      }
      setStructureSelectionFeedback(
        added.length
          ? `Selection updated (${delta}). Added page${added.length === 1 ? '' : 's'} are selected for your next extraction.`
          : `Selection updated (${delta}). Task running; click Extract after it finishes to process the new page set.`,
      );
      return;
    }
    if (structureTask.status === 'completed') {
      setStructureSelectionFeedback(
        `Selection updated (${delta}). Click Extract to process the updated page set.`,
      );
    }
  }, [structureTask]);

  const reportAssaySelectionEdit = React.useCallback((nextPages: number[]) => {
    const taskPages = getTaskSelectedPages(assayTask);
    if (!assayTask || !taskPages.length || assayTask.task_id.startsWith('pending-')) return;
    const delta = summarizePageDelta(nextPages, taskPages);
    if (!delta) {
      if (isTaskInFlight(assayTask)) {
        setPendingAssayAddonPages([]);
      }
      setAssaySelectionFeedback(null);
      return;
    }
    if (isTaskInFlight(assayTask)) {
      const taskSet = new Set(taskPages);
      const added = nextPages.filter((page) => !taskSet.has(page));
      const nextSet = new Set(nextPages);
      if (added.length) {
        setPendingAssayAddonPages((prev) =>
          Array.from(new Set([...prev.filter((page) => nextSet.has(page)), ...added])).sort((a, b) => a - b),
        );
      } else {
        setPendingAssayAddonPages((prev) => prev.filter((page) => nextSet.has(page)));
      }
      setAssaySelectionFeedback(
        added.length
          ? `Selection updated (${delta}). Added page${added.length === 1 ? '' : 's'} are selected for your next extraction.`
          : `Selection updated (${delta}). Task running; click Extract after it finishes to process the new page set.`,
      );
      return;
    }
    if (assayTask.status === 'completed') {
      setAssaySelectionFeedback(
        `Selection updated (${delta}). Click Extract to process the updated page set.`,
      );
    }
  }, [assayTask]);

  const updateStructureSelection = React.useCallback((updater: (prev: Set<number>) => Set<number>) => {
    setStructureSelection((prev) => {
      const next = updater(prev);
      const sorted = Array.from(next).sort((a, b) => a - b);
      setStructurePagesInput(sorted.length ? pagesToString(sorted) : '');
      reportStructureSelectionEdit(sorted);
      return next;
    });
  }, [reportStructureSelectionEdit]);

  const updateAssaySelection = React.useCallback((updater: (prev: Set<number>) => Set<number>) => {
    setAssaySelection((prev) => {
      const next = updater(prev);
      const sorted = Array.from(next).sort((a, b) => a - b);
      setAssayPagesInput(sorted.length ? pagesToString(sorted) : '');
      reportAssaySelectionEdit(sorted);
      return next;
    });
  }, [reportAssaySelectionEdit]);

  const toggleStructurePage = (page: number) => {
    updateStructureSelection((prev) => {
      const next = new Set(prev);
      if (next.has(page)) {
        next.delete(page);
      } else {
        next.add(page);
      }
      return next;
    });
  };

  const toggleAssayPage = (page: number) => {
    updateAssaySelection((prev) => {
      const next = new Set(prev);
      if (next.has(page)) {
        next.delete(page);
      } else {
        next.add(page);
      }
      return next;
    });
  };

  const handleCardClick = (page: number, event: { shiftKey: boolean }) => {
    resetNotifications();
    const shiftPressed = event.shiftKey;
    if (activeSelectionMode === 'assay') {
      setAutoDetectAssayPages(false);
      if (shiftPressed && lastAssayPageRef.current !== null) {
        const start = Math.min(lastAssayPageRef.current, page);
        const end = Math.max(lastAssayPageRef.current, page);
        updateAssaySelection((prev) => {
          const next = new Set(prev);
          for (let idx = start; idx <= end; idx += 1) {
            next.add(idx);
          }
          return next;
        });
      } else {
        toggleAssayPage(page);
      }
      lastAssayPageRef.current = page;
    } else {
      setAutoDetectStructurePages(false);
      if (shiftPressed && lastStructurePageRef.current !== null) {
        const start = Math.min(lastStructurePageRef.current, page);
        const end = Math.max(lastStructurePageRef.current, page);
        updateStructureSelection((prev) => {
          const next = new Set(prev);
          for (let idx = start; idx <= end; idx += 1) {
            next.add(idx);
          }
          return next;
        });
      } else {
        toggleStructurePage(page);
      }
      lastStructurePageRef.current = page;
    }
  };

  const renderPdfPreview = (page: number | null, label: string, boxPath?: string, fallback?: string | null, fallbackPath?: string) => pdfInfo?.pdf_id && page ? (
    <React.Suspense fallback={<span className="preview-loading" aria-label={`Loading ${label}`} />}>
      <PdfThumbnail pdfId={pdfInfo.pdf_id} page={page} boxPath={boxPath} label={label} fallback={fallback} fallbackPath={fallbackPath} />
    </React.Suspense>
  ) : fallback ? <img src={fallback} alt={label} loading="lazy" decoding="async" /> : null;

  const renderPageGallery = (mode: SelectionMode) => (
    <div
      className="gallery-grid"
    >
      {pages.map((page) => {
                const isStructureSelected = structureSelection.has(page);
        const isAssaySelected = assaySelection.has(page);
        const isActiveSelected = mode === 'assay' ? isAssaySelected : isStructureSelected;
        const isProcessing = mode === 'assay' ? activeAssayPages.has(page) : activeStructurePages.has(page);
        const classNames = [
          'page-card',
          isStructureSelected ? 'structure-selected' : '',
          isAssaySelected ? 'assay-selected' : '',
          isActiveSelected ? `active-mode-${mode}` : '',
          isProcessing ? `page-card--processing page-card--processing-${mode}` : '',
        ]
          .filter(Boolean)
          .join(' ');
        return (
          <div
            key={page}
            className={classNames}
            onClick={(event) => handleCardClick(page, event)}
            onKeyDown={(event) => {
              if (event.target !== event.currentTarget) return;
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                handleCardClick(page, event);
              }
            }}
            aria-label={isProcessing ? `Page ${page}, processing` : `Page ${page}`}
            aria-busy={isProcessing}
            aria-pressed={isActiveSelected}
            role="button"
            tabIndex={0}
            data-page={page}
          >
            <div className="page-card__inner">
              <div className="page-card__body">
                {renderPdfPreview(page, `Page ${page}`)}
                {isProcessing && <span className="page-card__status">Processing</span>}
              </div>
              <div className="page-card__footer">
                <div className="page-card__magnify">
                  <button
                    className="magnify-btn"
                    onClick={(event) => {
                      event.stopPropagation();
                      pdfLocateSequenceRef.current += 1;
                      landingRef.current.navigated = true; setActiveReviewRowIndex(null); setPdfTarget(null); setDocumentPage(page); setDocumentCollapsed(false);
                    }}
                    type="button"
                    title="Read this page in the PDF" aria-label={`Enlarge page ${page}`}
                  >
                    <Icon name="search" className="button-icon button-icon--small" />
                  </button>
                </div>
                <span className="page-card__label">Page {page}</span>
                <div className="flex-gap">
                  {isStructureSelected && <span className="badge badge-structure">S</span>}
                  {isAssaySelected && <span className="badge badge-assay">A</span>}
                </div>
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );

  const handleStructureInputChange: React.ChangeEventHandler<HTMLTextAreaElement> = (event) => {
    const value = event.target.value;
    setStructurePagesInput(value);
    const parsed = parsePagesInput(value);
    setStructureSelection(new Set<number>(parsed));
    reportStructureSelectionEdit(parsed);
    lastStructurePageRef.current = parsed.length ? parsed[parsed.length - 1] : null;
  };

  const handleAssayInputChange: React.ChangeEventHandler<HTMLTextAreaElement> = (event) => {
    const value = event.target.value;
    setAssayPagesInput(value);
    const parsed = parsePagesInput(value);
    setAssaySelection(new Set<number>(parsed));
    reportAssaySelectionEdit(parsed);
    lastAssayPageRef.current = parsed.length ? parsed[parsed.length - 1] : null;
  };

  const addAssayNames = React.useCallback((raw: string) => {
    const extras = parseAssayNames(raw);
    if (!extras.length) return;
    setAssayNames((prev) => mergeAssayNameLists(prev, extras));
    if (isTaskInFlight(assayTask) || isTaskInFlight(assayAddonTask)) {
      setAssaySelectionFeedback('Assay names updated. Running tasks keep their submitted names; changes apply to the next run.');
    } else if (assayTask?.status === 'completed') {
      setAssaySelectionFeedback('Assay names updated. Click Extract to re-run with the new names.');
    }
  }, [assayAddonTask, assayTask]);

  const removeAssayName = (index: number) => {
    setAssayNames((prev) => prev.filter((_, idx) => idx !== index));
    if (isTaskInFlight(assayTask) || isTaskInFlight(assayAddonTask)) {
      setAssaySelectionFeedback('Assay names updated. Running tasks keep their submitted names; changes apply to the next run.');
    } else if (assayTask?.status === 'completed') {
      setAssaySelectionFeedback('Assay names updated. Click Extract to re-run with the new names.');
    }
  };

  const clearAssayNames = () => {
    setAssayNames([]);
    setAssayNameDraft('');
    if (isTaskInFlight(assayTask) || isTaskInFlight(assayAddonTask)) {
      setAssaySelectionFeedback('Assay names cleared. Running tasks keep their submitted names; changes apply to the next run.');
    } else if (assayTask?.status === 'completed') {
      setAssaySelectionFeedback('Assay names cleared. Click Extract to re-run.');
    }
  };

  const commitAssayDraft = React.useCallback(() => {
    if (!assayNameDraft.trim()) return;
    addAssayNames(assayNameDraft);
    setAssayNameDraft('');
  }, [assayNameDraft, addAssayNames]);

  const handleAssayNameKeyDown: React.KeyboardEventHandler<HTMLInputElement> = (event) => {
    if (event.key === 'Enter' || event.key === 'Tab' || event.key === ',' || event.key === ';') {
      event.preventDefault();
      commitAssayDraft();
    }
  };

  const handleAssayNamePaste: React.ClipboardEventHandler<HTMLInputElement> = (event) => {
    const data = event.clipboardData.getData('text');
    if (!data) return;
    event.preventDefault();
    addAssayNames(data);
    setAssayNameDraft('');
  };

  const loadExplicitStructureSource = React.useCallback(
    async (sourceTaskId: string, isCurrentRequest?: () => boolean) => {
      if (!isUsableId(sourceTaskId)) return;
      const sourceTask = await fetchTask(sourceTaskId);
      if (isCurrentRequest && !isCurrentRequest()) return;
      if (
        sourceTask.status !== 'completed' ||
        (sourceTask.type !== 'structure_extraction' && sourceTask.type !== 'full_pipeline')
      ) {
        return;
      }

      if (sourceTask.type === 'structure_extraction') {
        setStructureTask(sourceTask);
        setStructureFilterStrictness(coerceStructureFilterStrictness(sourceTask.params?.structure_filter_strictness));
        setAutoDetectStructurePages(coerceAutoDetectionFlag(sourceTask.params?.auto_detect_pages));
        applyDetectedStructurePages(sourceTask.params?.detected_pages ?? sourceTask.params?.pages);
      } else {
        setFullPipelineTask(sourceTask);
        const sourceParams = sourceTask.params as Record<string, unknown>;
        if (Object.prototype.hasOwnProperty.call(sourceParams ?? {}, 'detected_structure_pages')) {
          applyDetectedStructurePages(sourceParams?.detected_structure_pages);
        }
        if (Object.prototype.hasOwnProperty.call(sourceParams ?? {}, 'detected_assay_pages')) {
          applyDetectedAssayPages(sourceParams?.detected_assay_pages);
        }
        applyDetectedAssayNames(sourceParams?.detected_assay_names);
      }

      const structureResults = await fetchTaskStructures(sourceTaskId);
      if (isCurrentRequest && !isCurrentRequest()) return;
      const nextRecords = structureResults.records.map((record) => ({ ...record }));
      const nextFilteredRecords = (structureResults.filtered_records ?? []).map((record) => ({ ...record }));
      setStructures(structureResults.records);
      editedStructuresRef.current = nextRecords;
      setEditedStructures(nextRecords);
      setLoadedStructureTaskId(sourceTaskId);
      setFilteredStructures(nextFilteredRecords);
      setSaveStatus(structureResults.records.length ? 'saved' : 'idle');
    },
    [
      applyDetectedAssayNames,
      applyDetectedStructurePages,
      applyDetectedAssayPages,
      coerceAutoDetectionFlag,
      coerceStructureFilterStrictness,
    ],
  );

  const loadPartialResults = React.useCallback(async (updated: TaskStatus, signal?: AbortSignal) => {
    const revision = updated.partial_revision;
    if (!isTaskInFlight(updated) || revision == null) return;
    if (liveRevisionRef.current?.taskId === updated.task_id && liveRevisionRef.current.revision === revision) return;
    const partial = await fetchTaskPartial(updated.task_id, signal).catch((err: unknown) => {
      if ((err as { response?: { status?: number } })?.response?.status === 409) return null;
      throw err;
    });
    if (!partial || signal?.aborted || !Object.values(trackedTasksRef.current).includes(updated.task_id)) return;
    const first = liveResultsRef.current?.taskId !== updated.task_id;
    const structures = updated.type === 'structure_extraction' || updated.type === 'full_pipeline';
    const assays = updated.type === 'bioactivity_extraction' || updated.type === 'full_pipeline';
    liveRevisionRef.current = { taskId: updated.task_id, revision };
    if (first) forgetArtifacts();
    liveResultsRef.current = { taskId: updated.task_id, structures, assays };
    setLiveResults(liveResultsRef.current);
    if (structures) applyStructureResults(updated.task_id, { task: updated, records: partial.structures ?? [], filtered_records: [] }, (partial.structures?.length ? 'saved' : 'idle'));
    if (assays) setAssayRecords(partial.assays ?? []);
    if (first && currentStep !== 4 && (partial.structures?.length || partial.assays?.length)) {
      showToast('Results are arriving live. Open Review to watch the table fill in.');
    }
  }, [currentStep]);

  const clearLiveResults = React.useCallback((updated: Pick<TaskStatus, 'task_id' | 'status'>) => {
    const live = liveResultsRef.current;
    if (live?.taskId !== updated.task_id) return;
    liveResultsRef.current = null;
    setLiveResults(null);
    if (updated.status === 'completed') return;
    if (live.structures) {
      setStructures([]);
      editedStructuresRef.current = [];
      setEditedStructures([]);
      setLoadedStructureTaskId(undefined);
      setFilteredStructures([]);
      setSaveStatus('idle');
    }
    if (live.assays) setAssayRecords([]);
  }, []);

  React.useEffect(() => {
    if (!liveResults) return;
    const task = [structureTask, fullPipelineTask, assayTask].find((item) => item?.task_id === liveResults.taskId);
    if (task && isTaskInFlight(task)) return;
    clearLiveResults(task ?? { task_id: liveResults.taskId, status: 'canceled' });
  }, [liveResults, structureTask, fullPipelineTask, assayTask, clearLiveResults]);

  const refreshStructureTask = React.useCallback(async (taskId: string, signal?: AbortSignal) => {
    const updated = await fetchTask(taskId, signal, false);
    if (signal?.aborted) return;
    if (trackedTasksRef.current.structure !== taskId) return;
    if (isTaskInFlight(updated)) {
      setStructureTask(updated);
      applyDetectedStructurePages(updated.params?.detected_pages ?? updated.params?.pages);
      await loadPartialResults(updated, signal);
      return;
    }
    if (updated.status === 'completed') {
      const results = await fetchTaskStructures(taskId);
      if (trackedTasksRef.current.structure !== taskId) return;
      setStructureTask(updated);
      applyDetectedStructurePages(updated.params?.detected_pages ?? updated.params?.pages);
      clearLiveResults(updated);
      applyStructureResults(taskId, results, results.records.length ? 'saved' : 'idle');
      showToast(
        `Structure extraction complete: ${results.records.length} record${
          results.records.length === 1 ? '' : 's'
        }${(results.filtered_records ?? []).length ? `, ${results.filtered_records.length} filtered` : ''}. Continue in Step 3 for bioactivity.`,
      );
      return;
    }
    setStructureTask(updated);
    clearLiveResults(updated);
    if (updated.status === 'failed') {
      setError(updated.error || 'Structure extraction failed');
    }
    if (updated.status === 'canceled') {
      showToast(updated.message || 'Structure extraction canceled.');
    }
  }, [applyDetectedStructurePages, loadPartialResults, clearLiveResults]);

  const refreshStructureAddonTask = React.useCallback(async (taskId: string, signal?: AbortSignal) => {
    const updated = await fetchTask(taskId, signal, false);
    if (signal?.aborted) return;
    if (trackedTasksRef.current.structureAddon !== taskId) return;
    setStructureAddonTask(updated);
    if (updated.status === 'completed') {
      const results = await fetchTaskStructures(taskId);
      if (trackedTasksRef.current.structureAddon !== taskId) return;
      const addRecords = results.records.map((record) => ({ ...record }));
      const addFilteredRecords = (results.filtered_records ?? []).map((record) => ({ ...record }));
      const mergedRecords = mergeStructureRecordLists(editedStructuresRef.current, addRecords);
      const mergedFilteredRecords = mergeStructureRecordLists(filteredStructures, addFilteredRecords);
      editedStructuresRef.current = mergedRecords;
      setStructures(mergedRecords);
      setEditedStructures(mergedRecords);
      setFilteredStructures(mergedFilteredRecords);
      const completedPages = getTaskSelectedPages(updated);
      const completedSet = new Set(
        completedPages.length ? completedPages : structureAddonSubmittedPagesRef.current,
      );
      setPendingStructureAddonPages((prev) => prev.filter((page) => !completedSet.has(page)));
      structureAddonSubmittedPagesRef.current = [];
      setStructureSelectionFeedback(null);
      if (structureTask?.status === 'completed' && mergedRecords.length) {
        setSaveStatus('pending');
        void updateTaskStructures(structureTask.task_id, mergedRecords).then(() => {
          setSaveStatus('saved');
        }, (err) => {
          setSaveStatus('error');
          setError(err instanceof Error ? err.message : 'Failed to save structures');
        });
      } else {
        setSaveStatus('idle');
      }
      showToast(
        `Structure add-on complete: added ${addRecords.length} record${addRecords.length === 1 ? '' : 's'}.`,
      );
    }
    if (updated.status === 'failed') {
      setError(updated.error || 'Additional structure extraction failed');
    }
    if (updated.status === 'canceled') {
      showToast(updated.message || 'Additional structure extraction canceled.');
    }
  }, [filteredStructures, structureTask]);

  const refreshAssayTask = React.useCallback(async (taskId: string, signal?: AbortSignal) => {
    const updated = await fetchTask(taskId, signal, false);
    if (signal?.aborted) return;
    if (trackedTasksRef.current.assay !== taskId) return;
    if (isTaskInFlight(updated)) {
      setAssayTask(updated);
      applyDetectedAssayPages(updated.params?.detected_pages ?? updated.params?.pages);
      applyDetectedAssayNames(updated.params?.detected_assay_names);
      await loadPartialResults(updated, signal);
      return;
    }
    if (updated.status === 'completed') {
      const results = await fetchTaskAssays(taskId);
      if (trackedTasksRef.current.assay !== taskId) return;
      setAssayTask(updated);
      applyDetectedAssayPages(updated.params?.detected_pages ?? updated.params?.pages);
      applyDetectedAssayNames(updated.params?.detected_assay_names);
      clearLiveResults(updated);
      setAssayRecords(results.records);
      showToast(
        `Bioactivity extraction complete: ${results.records.length} record${
          results.records.length === 1 ? '' : 's'
        }. Review in Step 4.`,
      );
      return;
    }
    setAssayTask(updated);
    clearLiveResults(updated);
    if (updated.status === 'failed') {
      setError(updated.error || 'Bioactivity extraction failed');
    }
    if (updated.status === 'canceled') {
      showToast(updated.message || 'Bioactivity extraction canceled.');
    }
  }, [applyDetectedAssayNames, applyDetectedAssayPages, loadPartialResults, clearLiveResults]);

  const refreshAssayAddonTask = React.useCallback(async (taskId: string, signal?: AbortSignal) => {
    const updated = await fetchTask(taskId, signal, false);
    if (signal?.aborted) return;
    if (trackedTasksRef.current.assayAddon !== taskId) return;
    setAssayAddonTask(updated);
    if (updated.status === 'completed') {
      const results = await fetchTaskAssays(taskId);
      if (trackedTasksRef.current.assayAddon !== taskId) return;
      setAssayRecords((prev) => mergeAssayRecordLists(prev, results.records));
      const completedPages = getTaskSelectedPages(updated);
      const completedSet = new Set(
        completedPages.length ? completedPages : assayAddonSubmittedPagesRef.current,
      );
      setPendingAssayAddonPages((prev) => prev.filter((page) => !completedSet.has(page)));
      assayAddonSubmittedPagesRef.current = [];
      setAssaySelectionFeedback(null);
      showToast(
        `Bioactivity add-on complete: merged ${results.records.length} record${results.records.length === 1 ? '' : 's'}.`,
      );
    }
    if (updated.status === 'failed') {
      setError(updated.error || 'Additional bioactivity extraction failed');
    }
    if (updated.status === 'canceled') {
      showToast(updated.message || 'Additional bioactivity extraction canceled.');
    }
  }, []);

  const refreshAutoDetectTask = React.useCallback(async (taskId: string, signal?: AbortSignal) => {
    const updated = await fetchTask(taskId, signal, false);
    if (signal?.aborted) return;
    if (trackedTasksRef.current.autoDetect !== taskId) return;
    setAutoDetectTask(updated);
    if (Object.prototype.hasOwnProperty.call(updated.params ?? {}, 'detected_structure_pages')) {
      applyDetectedStructurePages(updated.params?.detected_structure_pages);
      const pages = parsePageListParam(updated.params?.detected_structure_pages);
      if (!suppressAutoStepUntilNextJobRef.current && pages.length > 0 && !structurePagesAutoAdvancedRef.current) {
        structurePagesAutoAdvancedRef.current = true;
        setCurrentStep((prev) => (prev < 2 ? 2 : prev));
      }
    }
    if (Object.prototype.hasOwnProperty.call(updated.params ?? {}, 'detected_assay_pages')) {
      applyDetectedAssayPages(updated.params?.detected_assay_pages);
      const pages = parsePageListParam(updated.params?.detected_assay_pages);
      if (!suppressAutoStepUntilNextJobRef.current && pages.length > 0 && !assayPagesAutoAdvancedRef.current) {
        assayPagesAutoAdvancedRef.current = true;
        setCurrentStep((prev) => (prev < 3 ? 3 : prev));
      }
    }
    applyDetectedAssayNames(updated.params?.detected_assay_names);
    if (updated.status === 'completed') {
      showToast('Detection ready. Review Steps 2-3, then start extraction.');
    }
    if (updated.status === 'failed') {
      setError(updated.error || 'Automatic detection failed');
    }
    if (updated.status === 'canceled') {
      showToast(updated.message || 'Automatic detection canceled.');
    }
  }, [applyDetectedAssayNames, applyDetectedAssayPages, applyDetectedStructurePages]);

  const refreshFullPipelineTask = React.useCallback(async (taskId: string, signal?: AbortSignal) => {
    const updated = await fetchTask(taskId, signal, false);
    if (signal?.aborted) return;
    if (trackedTasksRef.current.fullPipeline !== taskId) return;
    if (updated.status !== 'completed') setFullPipelineTask(updated);
    if (isTaskInFlight(updated)) await loadPartialResults(updated, signal);
    else clearLiveResults(updated);
    const params = updated.params as Record<string, unknown>;

    if (Object.prototype.hasOwnProperty.call(params ?? {}, 'detected_structure_pages')) {
      applyDetectedStructurePages(params?.detected_structure_pages);
      const pages = parsePageListParam(params?.detected_structure_pages);
      if (!suppressAutoStepUntilNextJobRef.current && pages.length > 0 && !structurePagesAutoAdvancedRef.current) {
        structurePagesAutoAdvancedRef.current = true;
        setCurrentStep((prev) => (prev < 2 ? 2 : prev));
      }
    }
    if (Object.prototype.hasOwnProperty.call(params ?? {}, 'detected_assay_pages')) {
      applyDetectedAssayPages(params?.detected_assay_pages);
      const pages = parsePageListParam(params?.detected_assay_pages);
      if (!suppressAutoStepUntilNextJobRef.current && pages.length > 0 && updated.progress >= 0.55 && !assayPagesAutoAdvancedRef.current) {
        assayPagesAutoAdvancedRef.current = true;
        setCurrentStep((prev) => (prev < 3 ? 3 : prev));
      }
    }
    if (params?.detected_assay_names) {
      applyDetectedAssayNames(params?.detected_assay_names);
    }

    if (updated.status === 'completed') {
      const [structureResults, assayResults] = await Promise.all([
        fetchTaskStructures(taskId),
        fetchTaskAssays(taskId),
      ]);
      if (trackedTasksRef.current.fullPipeline !== taskId) return;
      setFullPipelineTask(updated);
      applyStructureResults(taskId, structureResults, 'saved');
      setAssayRecords(assayResults.records);
      const structureCount = structureResults.records.length;
      const filteredCount = (structureResults.filtered_records ?? []).length;
      const assayCount = assayResults.records.length;
      showToast(
        `Document extraction complete: ${structureCount} structure${structureCount === 1 ? '' : 's'}` +
        `${filteredCount ? `, ${filteredCount} filtered` : ''}` +
        `, ${assayCount} assay record${assayCount === 1 ? '' : 's'}. Review results in Step 4.`,
      );
      if (!suppressAutoStepUntilNextJobRef.current) setCurrentStep(4);
    }
    if (updated.status === 'failed') {
      setError(updated.error || 'Document extraction failed');
    }
    if (updated.status === 'canceled') {
      showToast(updated.message || 'Document extraction canceled.');
    }
  }, [applyDetectedAssayPages, applyDetectedStructurePages, applyDetectedAssayNames, loadPartialResults, clearLiveResults]);

  const restoreWorkspaceView = React.useCallback((task: TaskStatus, scope: string) => {
    const importedView = task.params.workspace_view as Partial<WorkspaceView> | undefined;
    if (!importedView) return;
    const { layout, search, view, metadataColumns, collapsedGroups, density,
      smiles, thumbnails, assemblyEvidence, rowHeight, page } = importedView;
    if (layout && typeof layout === 'object') storeReviewLayout(scope, layout);
    if (typeof search === 'string') setReviewSearch(search);
    if (view === 'table' || view === 'cards') setReviewView(view);
    if (Array.isArray(metadataColumns)) setActiveMetadataColumns(new Set(metadataColumns.filter(value => typeof value === 'string')));
    if (Array.isArray(collapsedGroups)) {
      importedGroupsRef.current = true;
      setCollapsedGroups(new Set(collapsedGroups.filter(value => typeof value === 'string')));
    }
    if (density === 'compact' || density === 'roomy') setReviewDensity(density);
    if (typeof smiles === 'boolean') setShowReviewSmiles(smiles);
    if (typeof thumbnails === 'boolean') setShowPageThumbnails(thumbnails);
    if (typeof assemblyEvidence === 'boolean') setShowAssemblyEvidence(assemblyEvidence);
    if (typeof rowHeight === 'number' && rowHeight >= 72 && rowHeight <= 240) setRowHeight(rowHeight);
    if (typeof page === 'number' && Number.isSafeInteger(page) && page > 0) importedPageRef.current = page;
  }, []);

  const handleOpenJob = React.useCallback(async (job: TaskStatus, imported = false) => {
    if (openingJobId === job.task_id || (sourceImportRef.current && !imported)) return;
    if (!(await flushPendingEdits())) return;
    if (selectedJobId === job.task_id && canViewResults) { setCurrentStep(4); setJobsOpen(false); return; }
    resetNotifications();
    const requestSeq = ++openJobRequestSeqRef.current;
    const isCurrent = () => requestSeq === openJobRequestSeqRef.current;
    setPendingResultRestores(new Set()); setOpeningJobId(job.task_id);
    let committed = false;
    try {
      let updated = await fetchTask(job.task_id);
      if (!isCurrent()) return;
      if (updated.type === 'results_export') {
        const sourceId = updated.params?.source_task_id;
        if (!isUsableId(sourceId)) throw new Error('This export has no linked source job.');
        updated = await fetchTask(sourceId).catch(error => {
          if (isHttpNotFound(error)) throw new Error('The source job for this export is no longer available.');
          throw error;
        });
        if (!isCurrent()) return;
        if (updated.status === 'deleted') throw new Error('The source job for this export was deleted.');
      }
      if (!hasJobResultView(updated)) throw new Error('This job has no Workbench results.');
      const pdfId = isUsableId(updated.pdf_id) ? updated.pdf_id : null;
      if (updated.type === 'patent_import' && pdfId) {
        const info = await fetchPdfInfo(pdfId);
        if (!isCurrent()) return;
        openSourcePdf(info);
        setJobsOpen(false);
        committed = true;
        return;
      }
      setPreparingPdfId(pdfId && pdfId !== pdfInfoRef.current?.pdf_id ? pdfId : null);
      let pdfError = false;
      const pdfPromise = pdfId && pdfId !== pdfInfoRef.current?.pdf_id
        ? fetchPdfInfo(pdfId).catch(() => { pdfError = true; return null; })
        : Promise.resolve(pdfId ? pdfInfoRef.current : null);
      const completed = updated.status === 'completed';
      const structureId = completed && ['structure_extraction', 'full_pipeline'].includes(updated.type) ? updated.task_id
        : completed && updated.type === 'bioactivity_extraction' && isUsableId(updated.params?.structure_task_id) ? String(updated.params.structure_task_id) : null;
      const structurePromise = structureId ? fetchTaskStructures(structureId).catch(error => { if (structureId === updated.task_id) throw error; return null; }) : Promise.resolve(null);
      const assayPromise = completed && ['bioactivity_extraction', 'full_pipeline'].includes(updated.type) ? fetchTaskAssays(updated.task_id) : Promise.resolve(null);
      const linkedTaskPromise = structureId && structureId !== updated.task_id ? fetchTask(structureId).catch(() => null) : Promise.resolve(null);
      const [info, structuresResult, assaysResult, linkedTask] = await Promise.all([pdfPromise, structurePromise, assayPromise, linkedTaskPromise]);
      if (!isCurrent()) return;
      documentSessionRef.current++;
      clearJobResultState();
      suppressAutoStepUntilNextJobRef.current = false;
      setSelectedJobId(updated.task_id); setPdfInfo(info);
      const structureOwner = linkedTask ?? (['structure_extraction', 'full_pipeline'].includes(updated.type) ? updated : structuresResult?.task ?? null);
      if (structureOwner?.type === 'structure_extraction') {
        setStructureTask({ ...structureOwner, params: { ...structureOwner.params, ...structuresResult?.task?.params } });
        setStructureFilterStrictness(coerceStructureFilterStrictness(structureOwner.params?.structure_filter_strictness));
        setAutoDetectStructurePages(coerceAutoDetectionFlag(structureOwner.params?.auto_detect_pages));
        applyDetectedStructurePages(structureOwner.params?.detected_pages ?? structureOwner.params?.pages);
      }
      if (structureOwner?.type === 'full_pipeline' || updated.type === 'full_pipeline') {
        const owner = structureOwner?.type === 'full_pipeline' ? structureOwner : updated;
        setFullPipelineTask({ ...owner, params: { ...owner.params, ...structuresResult?.task?.params } });
        if (Object.prototype.hasOwnProperty.call(owner.params ?? {}, 'detected_structure_pages')) applyDetectedStructurePages(owner.params.detected_structure_pages);
        if (Object.prototype.hasOwnProperty.call(owner.params ?? {}, 'detected_assay_pages')) applyDetectedAssayPages(owner.params.detected_assay_pages);
        applyDetectedAssayNames(owner.params?.detected_assay_names);
      }
      if (updated.type === 'bioactivity_extraction') {
        setAssayTask(updated);
        setAutoDetectAssayPages(coerceAutoDetectionFlag(updated.params?.auto_detect_pages));
        setAutoDetectAssayNames(coerceAutoDetectionFlag(updated.params?.auto_detect_assay_names));
        applyDetectedAssayPages(updated.params?.detected_pages ?? updated.params?.pages);
        applyDetectedAssayNames(updated.params?.detected_assay_names);
      }
      if (updated.type === 'auto_detect_plan') {
        setAutoDetectTask(updated);
        if (Object.prototype.hasOwnProperty.call(updated.params ?? {}, 'detected_structure_pages')) applyDetectedStructurePages(updated.params.detected_structure_pages);
        if (Object.prototype.hasOwnProperty.call(updated.params ?? {}, 'detected_assay_pages')) applyDetectedAssayPages(updated.params.detected_assay_pages);
        applyDetectedAssayNames(updated.params?.detected_assay_names);
      }
      if (structuresResult && structureId) {
        const records = structuresResult.records.map(record => ({ ...record }));
        setStructures(structuresResult.records); setEditedStructures(records); editedStructuresRef.current = records;
        setLoadedStructureTaskId(structureId); setFilteredStructures(structuresResult.filtered_records ?? []);
        setSaveStatus(records.length ? 'saved' : 'idle');
      }
      if (assaysResult) setAssayRecords(assaysResult.records);
      restoreWorkspaceView(updated, structureId ?? updated.task_id);
      if (completed && (structuresResult || assaysResult)) setCurrentStep(4);
      else setCurrentStep(updated.type === 'bioactivity_extraction' || updated.type === 'full_pipeline' && updated.progress >= .55 ? 3 : 2);
      committed = true; setJobsOpen(false);
      if (pdfError) { setPreparingPdfId(null); setError('The job is open, but its source PDF could not be loaded.'); }
      else if (updated.status === 'failed') setError(updated.error || updated.message);
      else showToast(imported ? 'Workspace imported.' : completed ? 'Job opened.' : 'Job added to this workspace.');
    } catch (error) {
      if (isCurrent()) setError(error instanceof Error ? error.message : 'Could not open this job.');
    } finally { if (isCurrent()) { setOpeningJobId(null); if (!committed) setPreparingPdfId(null); } }
  }, [openingJobId, selectedJobId, canViewResults, openSourcePdf, flushPendingEdits, clearJobResultState, restoreWorkspaceView,
    applyDetectedAssayNames, applyDetectedAssayPages, applyDetectedStructurePages,
    applyDetectedStructurePages, coerceAutoDetectionFlag, coerceStructureFilterStrictness]);

  const resumableTask = (kind: 'structure' | 'assay', request: object): TaskStatus | null => {
    const stopped = (task: TaskStatus | null) => Boolean(task) && (task!.status === 'failed' || task!.status === 'canceled')
      && task!.can_manage !== false && task!.pdf_id === pdfInfo?.pdf_id;
    const stage = kind === 'structure' ? structureTask : assayTask;
    const type = kind === 'structure' ? 'structure_extraction' : 'bioactivity_extraction';
    if (stage && stopped(stage) && stage.type === type && sameExtractionRequest(stage, request)) return stage;
    return fullPipelineTask && stopped(fullPipelineTask) ? fullPipelineTask : null;
  };

  const resumableTaskRef = React.useRef(resumableTask);
  resumableTaskRef.current = resumableTask;
  const assayJobRef = React.useRef(assayTask);
  assayJobRef.current = assayTask;

  const submitAssayTask = React.useCallback(
    async (request: AssayTaskRequest) => {
      const openJob = assayJobRef.current;
      const assayJob = openJob && openJob.type === 'bioactivity_extraction' && openJob.pdf_id === request.pdf_id ? openJob : null;
      const stoppedPipeline = !assayJob && resumableTaskRef.current('assay', request);
      try {
        setIsAssaySubmitting(true);
        const taskStatus = assayJob ? await rerunTask(assayJob.task_id, request)
          : stoppedPipeline ? await resumeTask(stoppedPipeline.task_id)
          : await queueAssayTask(request);
        setSelectedJobId(taskStatus.task_id);
        if (taskStatus.type === 'full_pipeline') setFullPipelineTask(taskStatus);
        else setAssayTask(taskStatus);
        setAssaySelectionFeedback(null);
        setAssayRecords([]);
        showToast(assayJob ? 'Rerunning the open job.' : stoppedPipeline ? 'Resuming the job.' : 'Bioactivity extraction submitted.');
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to submit bioactivity extraction task');
      } finally {
        setIsAssaySubmitting(false);
      }
    },
    [queueAssayTask],
  );

  useTaskPolling({
    task: autoDetectTask,
    trackedRef: trackedTasksRef,
    key: 'autoDetect',
    refresh: refreshAutoDetectTask,
    clearTask: () => setAutoDetectTask(null),
    onError: (m) => setError(m),
    baseInterval: 1800,
  });

  useTaskPolling({
    task: fullPipelineTask,
    trackedRef: trackedTasksRef,
    key: 'fullPipeline',
    refresh: refreshFullPipelineTask,
    clearTask: () => setFullPipelineTask(null),
    onError: (m) => setError(m),
    baseInterval: 2000,
  });

  useTaskPolling({
    task: structureTask,
    trackedRef: trackedTasksRef,
    key: 'structure',
    refresh: refreshStructureTask,
    clearTask: () => setStructureTask(null),
    onError: (m) => setError(m),
    baseInterval: 1800,
  });

  useTaskPolling({
    task: structureAddonTask,
    trackedRef: trackedTasksRef,
    key: 'structureAddon',
    refresh: refreshStructureAddonTask,
    clearTask: () => setStructureAddonTask(null),
    onError: (m) => setError(m),
    baseInterval: 1800,
  });

  React.useEffect(() => {
    if (!structureTask) return;
    if (structureTask.status === 'completed') {
      if (!pendingAssayRequestRef.current) return;
      const pendingRequest: AssayTaskRequest = {
        ...pendingAssayRequestRef.current,
        structure_task_id: structureTask.task_id,
      };
      pendingAssayRequestRef.current = null;
      setIsAssayWaitingForStructures(false);
      void submitAssayTask(pendingRequest);
      return;
    }
    if (structureTask.status === 'failed' || structureTask.status === 'canceled') {
      if (!pendingAssayRequestRef.current) return;
      pendingAssayRequestRef.current = null;
      setIsAssayWaitingForStructures(false);
      setError('Structure extraction did not complete. Start bioactivity extraction again.');
    }
  }, [structureTask, submitAssayTask]);

  useTaskPolling({
    task: assayTask && assayTask.task_id.startsWith('pending-') ? null : assayTask,
    trackedRef: trackedTasksRef,
    key: 'assay',
    refresh: refreshAssayTask,
    clearTask: () => setAssayTask(null),
    onError: (m) => setError(m),
    baseInterval: 2000,
  });

  useTaskPolling({
    task: assayAddonTask,
    trackedRef: trackedTasksRef,
    key: 'assayAddon',
    refresh: refreshAssayAddonTask,
    clearTask: () => setAssayAddonTask(null),
    onError: (m) => setError(m),
    baseInterval: 2000,
  });

  const handleStartStructureExtraction = async () => {
    resetNotifications();
    if (!pdfInfo) {
      setError('Upload a PDF first.');
      return;
    }
    if (!(await flushPendingEdits())) return;
    const pagesSelected = Array.from(structureSelection).sort((a, b) => a - b);
    const useSelectedPages = pagesSelected.length > 0;
    const useAutomaticPages = !useSelectedPages && autoDetectStructurePages;
    if (!useSelectedPages && !useAutomaticPages) {
      setError('Select structure pages or enable automatic page detection.');
      return;
    }
    const pageString = pagesToString(pagesSelected);
    if (useSelectedPages) {
      setStructurePagesInput(pageString);
    }
    const request: StructureTaskRequest = {
      pdf_id: pdfInfo.pdf_id,
      pages: useSelectedPages ? pageString : undefined,
      auto_detect_pages: useAutomaticPages,
      structure_filter_strictness: structureFilterStrictness,
      assemble_markush: assembleMarkush && assemblyAvailable,
    };
    const resumable = resumableTask('structure', request);
    try {
      setIsStructureSubmitting(true);
      if (useAutomaticPages) {
        appliedStructureDetectedPagesRef.current = '';
      }
      const taskStatus = resumable ? await resumeTask(resumable.task_id) : await queueStructureTask(request);
      suppressAutoStepUntilNextJobRef.current = false;
      setSelectedJobId(taskStatus.task_id);
      if (taskStatus.type === 'full_pipeline') setFullPipelineTask(taskStatus);
      else setStructureTask(taskStatus);
      setStructureAddonTask(null);
      setPendingStructureAddonPages([]);
      structureAddonSubmittedPagesRef.current = [];
      setStructureSelectionFeedback(null);
      setStructures([]);
      setEditedStructures([]);
      setFilteredStructures([]);
      editedStructuresRef.current = [];
      setLoadedStructureTaskId(undefined);
      setSaveStatus('idle');
      showToast(resumable ? 'Resuming the job.' : 'Structure extraction submitted.');
      autoAdvanceRef.current = false;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to submit structure extraction task');
    } finally {
      setIsStructureSubmitting(false);
    }
  };

  const handleStartAssayExtraction = async () => {
    resetNotifications();
    if (!pdfInfo) {
      setError('Upload a PDF first.');
      return;
    }
    const pagesSelected = Array.from(assaySelection).sort((a, b) => a - b);
    const useSelectedPages = pagesSelected.length > 0;
    const useAutomaticPages = !useSelectedPages && autoDetectAssayPages;
    if (!useSelectedPages && !useAutomaticPages) {
      setError('Select bioactivity pages or enable automatic page detection.');
      return;
    }
    let namesList = assayNames;
    if (assayNameDraft.trim()) {
      const pending = parseAssayNames(assayNameDraft);
      const merged = pending.length ? mergeAssayNameLists(assayNames, pending) : assayNames;
      setAssayNames(merged);
      namesList = merged;
      setAssayNameDraft('');
    }
    const useProvidedNames = namesList.length > 0;
    const useAutomaticNames = !useProvidedNames && autoDetectAssayNames;
    if (!useProvidedNames && !useAutomaticNames) {
      setError('Add an assay name or enable automatic assay-name detection.');
      return;
    }
    const pageString = pagesToString(pagesSelected);
    if (useSelectedPages) {
      setAssayPagesInput(pageString);
    }

    const requestBase: AssayTaskRequest = {
      pdf_id: pdfInfo.pdf_id,
      pages: useSelectedPages ? pageString : undefined,
      assay_names: useProvidedNames ? namesList : [],
      auto_detect_pages: useAutomaticPages,
      auto_detect_assay_names: useAutomaticNames,
    };
    if (useAutomaticPages) {
      appliedAssayDetectedPagesRef.current = '';
    }
    if (useAutomaticNames) {
      appliedAssayNamesRef.current = '';
    }

    if (structureTask && structureTask.status !== 'completed') {
      suppressAutoStepUntilNextJobRef.current = false;
      pendingAssayRequestRef.current = requestBase;
      setIsAssayWaitingForStructures(true);
      const now = new Date().toISOString();
      const pendingParams: Record<string, unknown> = { ...requestBase };
      setAssayTask({
        task_id: `pending-${structureTask.task_id}`,
        type: 'assay',
        status: 'pending',
        progress: 0,
        message: 'Waiting for structure extraction…',
        pdf_id: pdfInfo.pdf_id,
        params: pendingParams,
        created_at: now,
        updated_at: now,
      });
      showToast('Bioactivity extraction queued; waiting for structure extraction.');
      return;
    }

    pendingAssayRequestRef.current = null;
    setIsAssayWaitingForStructures(false);
    setAssayAddonTask(null);
    setPendingAssayAddonPages([]);
    assayAddonSubmittedPagesRef.current = [];
    setAssaySelectionFeedback(null);
    const explicitStructureSourceTaskId = getExplicitStructureSourceTaskId(structureTask, fullPipelineTask);
    const finalRequest: AssayTaskRequest = {
      ...requestBase,
      structure_task_id: explicitStructureSourceTaskId,
    };
    suppressAutoStepUntilNextJobRef.current = false;
    await submitAssayTask(finalRequest);
  };

  const canSubmitEmail = mailAvailable && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim());

  const handleStartFullPipeline = async (resumeOf?: string) => {
    if (fullPipelineSubmissionRef.current || (!resumeOf && !canSubmitEmail)) return;
    resetNotifications();
    if (!pdfInfo) { setError('Upload a PDF first.'); return; }
    if (!resumeOf && !pdfReadyForDetection) { setError('Wait for the PDF to finish loading.'); return; }
    const submission = { cancelRequested: false };
    fullPipelineSubmissionRef.current = submission;
    setIsFullPipelineSubmitting(true);
    try {
      if (!(await flushPendingEdits())) return;
      if (submission.cancelRequested) {
        showToast('Submission canceled.');
        return;
      }
      structurePagesAutoAdvancedRef.current = false;
      assayPagesAutoAdvancedRef.current = false;
      const request: FullPipelineRequest = {
        notification_email: email.trim(),
        pdf_id: pdfInfo.pdf_id,
        structure_filter_strictness: structureFilterStrictness,
        assemble_markush: assembleMarkush && assemblyAvailable,
      };
      const taskStatus = resumeOf ? await resumeTask(resumeOf) : await queueFullPipelineTask(request);
      setEmail('');
      clearJobResultState();
      setSelectedJobId(taskStatus.task_id);
      suppressAutoStepUntilNextJobRef.current = false;
      setFullPipelineTask(taskStatus);
      if (submission.cancelRequested) {
        if (isCancelableTask(taskStatus)) {
          try {
            const updated = await cancelTask(taskStatus.task_id);
            setFullPipelineTask(updated);
            if (updated.status === 'canceled') showToast('Cancellation accepted.');
            else if (isCancelableTask(updated)) setError('Cancellation was not accepted. The job is still being tracked.');
            else showToast('The job finished before cancellation.');
          } catch (err) {
            setError(err instanceof Error ? err.message : 'Could not cancel the job. Still tracking its progress.');
          }
        } else {
          showToast('The job finished before cancellation.');
        }
      } else {
        showToast(resumeOf ? 'Resuming the job.' : 'Extraction started.');
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start document extraction');
    } finally {
      if (fullPipelineSubmissionRef.current === submission) fullPipelineSubmissionRef.current = null;
      setIsFullPipelineSubmitting(false);
      setIsCanceling(false);
    }
  };

  const automaticExtractionActive = Boolean(
    isStructureSubmitting ||
      isAssaySubmitting ||
      isAssayWaitingForStructures ||
      isFullPipelineSubmitting ||
      [autoDetectTask, structureTask, assayTask, structureAddonTask, assayAddonTask, fullPipelineTask].some(isTaskInFlight),
  );

  const runningTask = [fullPipelineTask, structureTask, assayTask, autoDetectTask, structureAddonTask, assayAddonTask]
    .find(isTaskInFlight);
  const accessTask = reviewTask ?? (loadedStructureTaskId ? undefined :
    runningTask ?? fullPipelineTask ?? structureTask ?? assayTask);
  const taskAccess = (task: TaskStatus | null | undefined, launch = false) => {
    const id = task?.task_id;
    const ready = task?.status === 'completed';
    const locked = !task?.can_manage || isPublicExampleTask(id);
    return (
      <ReviewAccess key={id || 'workspace'} taskId={id} readOnly={locked} ready={ready} launch={launch}
        emailRecovery={ready && task?.email_recovery} recover={recoverId === id}
        onUnlock={() => {
          if (!id) return;
          const grant = (current: TaskStatus | null) =>
            current?.task_id === id ? { ...current, can_manage: true } : current;
          for (const update of [setFullPipelineTask, setStructureTask, setAssayTask, setAutoDetectTask,
            setStructureAddonTask, setAssayAddonTask]) update(grant);
          void loadJobs({ force: true });
          showToast('Access granted. Task added to My jobs.');
        }} />
    );
  };
  const waitingForPerception = runningTask?.status === 'awaiting_perception';
  const perceptionTask = waitingForPerception && runningTask.perception_pending !== 0 ? runningTask : null;
  const runningTaskLabel = fullPipelineTask === runningTask && runningTask ? 'Document'
    : structureTask === runningTask && runningTask ? 'Structures'
    : assayTask === runningTask && runningTask ? 'Bioactivity'
    : autoDetectTask === runningTask && runningTask ? 'Page detection'
    : runningTask ? 'Follow-up extraction' : '';

  const activeJobCount = jobsOpen && jobsInfo
    ? jobsInfo.running_count + jobsInfo.pending_count + (jobsInfo.awaiting_perception_count ?? 0)
    : automaticExtractionActive
    ? 1
    : 0;

  useVisiblePolling(jobsOpen ? jobsQueryKey : null, signal => loadJobs({ silent: true, signal }),
    () => activeJobCount > 0 ? 2500 : 8000);

  const handleCancelAutomaticExtraction = React.useCallback(async () => {
    if (isCanceling) return;
    setIsCanceling(true);
    setError(null);
    showToast(null);
    if (fullPipelineSubmissionRef.current) {
      fullPipelineSubmissionRef.current.cancelRequested = true;
      return;
    }
    const activeTasks = Array.from(new Map([
      fullPipelineTask, autoDetectTask, structureAddonTask, assayAddonTask, structureTask, assayTask,
    ].filter(isCancelableTask).map((task) => [task!.task_id, task!])).values());
    const outcomes = await Promise.all(activeTasks.map(async (task) => {
      try {
        const updated = await cancelTask(task.task_id);
        return { taskId: task.task_id, updated, error: isCancelableTask(updated) ? 'Cancellation was not accepted.' : '' };
      } catch (err) {
        return { taskId: task.task_id, updated: null, error: err instanceof Error ? err.message : 'Cancellation failed' };
      }
    }));
    const canceled = new Map(outcomes.filter((outcome) => outcome.updated?.status === 'canceled')
      .map((outcome) => [outcome.taskId, outcome.updated!]));
    const updates = new Map(outcomes.filter((outcome) => outcome.updated).map((outcome) => [outcome.taskId, outcome.updated!]));
    const applyCancellation = (current: TaskStatus | null) => current ? updates.get(current.task_id) ?? current : current;
    automaticExtractionRunRef.current += 1;
    structurePagesAutoAdvancedRef.current = false;
    assayPagesAutoAdvancedRef.current = false;
    pendingAssayRequestRef.current = null;
    setPendingStructureAddonPages([]);
    setPendingAssayAddonPages([]);
    structureAddonSubmittedPagesRef.current = [];
    assayAddonSubmittedPagesRef.current = [];
    setIsStructureSubmitting(false);
    setIsAssaySubmitting(false);
    setIsFullPipelineSubmitting(false);
    setIsAssayWaitingForStructures(false);
    setFullPipelineTask(applyCancellation);
    setAutoDetectTask(applyCancellation);
    setStructureAddonTask(applyCancellation);
    setAssayAddonTask(applyCancellation);
    setStructureTask(applyCancellation);
    setAssayTask(applyCancellation);
    const failures = outcomes.filter((outcome) => outcome.error);
    if (failures.length) {
      setError(`Could not cancel ${failures.length} job${failures.length === 1 ? '' : 's'}. Still tracking their progress.\n${failures.map((outcome) => outcome.error).join('\n')}`);
    } else {
      showToast(canceled.size ? 'Cancellation accepted.' : 'Jobs finished before cancellation. Checking their results.');
    }
    setIsCanceling(false);
    void loadJobs({ force: true });
  }, [assayAddonTask, assayTask, autoDetectTask, fullPipelineTask, isCanceling, loadJobs, structureAddonTask, structureTask]);

  const scheduleAutoSave = React.useCallback(() => {
    if (!editableTaskId) return;
    redoEdits.current = [];
    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
    }
    setSaveStatus((prev) => (prev === 'saving' ? 'saving' : 'pending'));
    autoSaveTimerRef.current = window.setTimeout(() => {
      autoSaveTimerRef.current = null;
      void performAutoSave();
    }, 800);
  }, [editableTaskId, performAutoSave]);

  const handleCellChange = (rowIndex: number, column: string, value: string) => {
    setEditedStructures((prev) => {
      const next = prev.map((row, idx) => (idx === rowIndex ? { ...row, [column]: value } : row));
      return next;
    });

    if (column !== 'COMPOUND_ID') {
      scheduleAutoSave();
    }
  };

  React.useEffect(() => {
    if (!reviewTask?.task_id || (saveStatus !== 'saved' && saveStatus !== 'idle')) return;
    let canceled = false;
    void api.get(`/tasks/${reviewTask.task_id}/sar`).then((response) => { if (!canceled) setSarReport(response.data?.coverage && Array.isArray(response.data?.gaps) ? response.data : null); }).catch(() => { if (!canceled) setSarReport(null); });
    return () => { canceled = true; };
  }, [reviewTask?.task_id, saveStatus]);

  const isReservedMeasurementName=(name:string)=>['RECORD_ID','COMPOUND_ID','SMILES','MOLBLOCK','PAGE_NUM'].includes(name)||STRUCTURE_IGNORED_COLUMNS.has(name)||structureDisplayColumns.includes(name)||/^(USER_|PREVIOUS_|MARKUSH_|LOCAL_EVIDENCE_|MEASUREMENT_)/.test(name);
  const handleAddReviewData = (values: { name: string; unit: string; target: string; sourceKind: string }) => {
    if (!editableTaskId) return;
    if (reviewAddKind === 'compound') {
      const index = editedStructuresRef.current.length;
      const record: StructureRecord = { RECORD_ID: crypto.randomUUID(), COMPOUND_ID: values.name, SMILES: '', PAGE_NUM: documentPage, SOURCE: 'manual', ID_SOURCE: 'manual', USER_LOCKED_FIELDS: JSON.stringify(['COMPOUND_ID']) };
      const updated = [...editedStructuresRef.current, record];
      editedStructuresRef.current = updated; setEditedStructures(updated); setStructures(updated);
      setReviewPage(Math.max(1, Math.ceil(updated.length / reviewPageSize)));
      setActiveReviewRowIndex(index); setEditorState({ open: true, rowIndex: index, smiles: '', molblock: '' });
    } else {
      let column = values.target ? `${values.target} · ${values.name}` : values.name;
      if (values.unit) column += ` (${values.unit.replace('uM', 'µM').replace('μ', 'µ')})`;
      if (values.sourceKind === 'predicted' || values.sourceKind === 'calculated') column += ` · ${values.sourceKind}`;
      if (assayColumnNames.includes(column)) return 'This measurement already exists. Edit its cells directly.';
      if (isReservedMeasurementName(column)) return 'This name is reserved for structure or review data. Choose a different measurement name.';
      const updated = editedStructuresRef.current.map((record) => {
        let removed: string[] = []; try { removed = JSON.parse(String(record.USER_REMOVED_MEASUREMENTS || '[]')); } catch { /* older rows */ }
        return { ...record, [column]: '', USER_MEASUREMENT_EDITS: JSON.stringify({ ...measurementEdits(record), [column]: '' }), USER_REMOVED_MEASUREMENTS: JSON.stringify(removed.filter((name) => name !== column)) };
      });
      editedStructuresRef.current = updated; setEditedStructures(updated);
    }
    setReviewAddKind(null); scheduleAutoSave();
  };

  const removeMeasurement = (column: string) => {
    const updated = editedStructuresRef.current.map((record) => {
      const next = { ...record }; delete next[column];
      const edits = measurementEdits(record); delete edits[column];
      let removed: string[] = []; try { removed = JSON.parse(String(record.USER_REMOVED_MEASUREMENTS || '[]')); } catch { /* older rows */ }
      return { ...next, USER_MEASUREMENT_EDITS: JSON.stringify(edits), USER_REMOVED_MEASUREMENTS: JSON.stringify([...new Set([...removed, column])]) };
    });
    editedStructuresRef.current = updated; setEditedStructures(updated); scheduleAutoSave();
    showToast(`Removed column ${column}.`, { label: 'Undo', run: () => void undoLastEdit(column) });
  };

  const matchUnlinked = async () => {
    const taskId = editableTaskId;
    if (!taskId || reviewRestoring || !(await flushPendingEdits())) return;
    setReviewRestoreBusy(true);
    try {
      const result = await matchUnlinkedCompounds(taskId);
      if (result.pending) { showToast('Waiting for the perception prompt.'); return; }
      if (activeSaveTaskRef.current !== taskId) return;
      setAssayRecords((await fetchTaskAssays(taskId)).records);
      const count = (labels: string[], text: string) => labels.length ? `${labels.length} ${text}` : '';
      showToast([count(result.matched, 'matched'), count(result.unmatched, 'without a structure'), count(result.structures_without_assay, 'without assay data')].filter(Boolean).join(' · ') + '.');
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Matching failed'); }
    finally { setReviewRestoreBusy(false); }
  };
  const restoreEdit = async (revision: string, side: 'before' | 'after') => {
    if (!editableTaskId) return false;
    setReviewRestoreBusy(true);
    try {
      const result = await restoreReviewRevision(editableTaskId, revision, undefined, 'event', undefined, undefined, undefined, side);
      if (result.task.task_id !== activeSaveTaskRef.current) return false;
      const records = result.records.map((row) => ({ ...row }));
      editedStructuresRef.current = records; setEditedStructures(records); setStructures(records); setSaveStatus('saved');
      derivedEdits.current.add(String(result.task.params?.records_revision || ''));
      return true;
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Restore failed'); return false; }
    finally { setReviewRestoreBusy(false); }
  };
  const undoLastEdit = async (column?: string) => {
    if (!editableTaskId || reviewRestoring || !(await flushPendingEdits())) return;
    try {
      const target = (await fetchReviewHistory(editableTaskId)).revisions.find((event) =>
        !derivedEdits.current.has(event.revision) && !undoneEdits.current.has(event.revision) && (!column || event.columns?.removed?.includes(column)));
      if (!target) { showToast('Nothing to undo.'); return; }
      if (!(await restoreEdit(target.revision, 'before'))) return;
      undoneEdits.current.add(target.revision); redoEdits.current.push(target.revision);
      showToast('Change undone. Redo with Ctrl+Shift+Z.');
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Undo failed'); }
  };
  const redoLastEdit = async () => {
    const revision = redoEdits.current.at(-1);
    if (!editableTaskId || reviewRestoring || !revision || !(await flushPendingEdits())) return;
    if (!(await restoreEdit(revision, 'after'))) return;
    redoEdits.current.pop(); undoneEdits.current.delete(revision);
    showToast('Change restored.');
  };

  const startSarRecovery = async () => {
    if (!editableTaskId || !(await flushPendingEdits())) return;
    try {
      const result = await api.post<TaskStatus>(`/tasks/${editableTaskId}/sar/recover`, { max_actions: 8 });
      setStructureTask(result.data); showToast('Recovery started as a new task. Your current records and edits are preserved.');
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Recovery failed to start'); }
  };

  const saveSequenceField = (index: number, field: string, value: string) => {
    const current = editedStructuresRef.current;
    if (!activeSaveTaskRef.current || !current[index]) return;
    const next = current.map((row, i) => {
      if (index !== i) return row;
      if (field === 'COMPOUND_ID') return { ...row, USER_SOURCE_LABEL: value.trim() };
      if (field !== peptideSequenceColumn) return { ...row, [field]: value.trim() };
      return { ...row, SEQUENCE_ORIGINAL: row.SEQUENCE_ORIGINAL ?? peptideSequence(row),
        SEQUENCE_REVIEW_SOURCE: 'user', SEQUENCE_TEXT: value.trim(), SEQUENCE_SMILES: '' };
    });
    editedStructuresRef.current = next;
    setEditedStructures(next);
    scheduleAutoSave();
  };

  const updateReviewRecord = (index: number, change: (record: StructureRecord) => StructureRecord) => {
    if (!editableTaskId || reviewRestoring || activeSaveTaskRef.current !== editableTaskId) return;
    const current = editedStructuresRef.current;
    const row = processedStructureRows.find(item => item.index === index);
    if (!row) return;
    const next = [...current];
    if (row.index >= editedStructures.length) {
      if (current.some(item => item.REVIEW_ASSAY_SOURCE === row.record.REVIEW_ASSAY_SOURCE)) return;
      gridLayout.update({ rows: orderedRowKeys() });
      next.push(change({ ...row.record, RECORD_ID: crypto.randomUUID() }));
      setActiveReviewRowIndex(current.length);
    } else {
      if (!current[index] || current[index].RECORD_ID !== row.record.RECORD_ID) return;
      next[index] = change(current[index]);
    }
    editedStructuresRef.current = next;
    setEditedStructures(next);
    scheduleAutoSave();
  };

  const handleMeasurementSave = (index: number, column: string, value: string) =>
    updateReviewRecord(index, row => editMeasurement(row, column, value));

  const handleCompoundIdSave = (index: number, value: string) =>
    updateReviewRecord(index, row => saveIdentifier(row, value));

  const handleDeleteStructureRow = (rowIndex: number) => {
    if (!editableTaskId || readOnlyReview || rowIndex < 0 || rowIndex >= editedStructuresRef.current.length) return;
    if (!window.confirm('Delete this row? You can restore the previous version in History.')) return;

    pdfLocateSequenceRef.current += 1;
    setActiveReviewRowIndex(null);
    setPdfTarget(null);
    const updatedStructures = editedStructuresRef.current.filter((_, idx) => idx !== rowIndex);
    setEditedStructures(updatedStructures);
    editedStructuresRef.current = updatedStructures;
    setStructures((prev) => prev.filter((_, idx) => idx !== rowIndex));

    if (autoSaveTimerRef.current) {
      window.clearTimeout(autoSaveTimerRef.current);
      autoSaveTimerRef.current = null;
    }

    setSaveStatus('saving');
    void performAutoSave();
  };

  React.useEffect(() => {
    const show = (event: Event) => {
      const page = Number((event as CustomEvent<{ page?: number }>).detail?.page);
      if (!Number.isSafeInteger(page) || page < 1 || !pdfInfo?.pdf_id || page > pdfInfo.total_pages) return;
      setDocumentCollapsed(false);
      setDocumentPage(page);
      setPdfTarget({ page, requestId: ++pdfLocateSequenceRef.current });
    };
    window.addEventListener('bci:show-page', show);
    return () => window.removeEventListener('bci:show-page', show);
  }, [pdfInfo]);
  const locateRowInPdf = async (row: { index: number; record: Record<string, unknown>; normalizedPrimaryPage?: string | number }, source?: { page: number; boxPath?: string; measurement?: boolean; rect?: PdfTarget["rect"] }, options: { revealRow?: boolean; expandSource?: boolean } = {}) => {
    revealReviewRowRef.current = options.revealRow ? row.index : null;
    const page = source?.page ?? getRecordPrimaryPageNumber(row.record as StructureRecord);
    setActiveReviewRowIndex(row.index);
    const sequence = ++pdfLocateSequenceRef.current;
    if (!page || !Number.isSafeInteger(page) || page < 1 || !pdfInfo?.pdf_id || page > pdfInfo.total_pages) {
      setPdfTarget(null);
      return;
    }
    landingRef.current.navigated = true;
    if (options.expandSource !== false) setDocumentCollapsed(false);
    setDocumentPage(page);
    const rect = source?.rect ?? (row.record.STRUCTURE_TYPE === 'sequence_only' && !source?.measurement ? sourceRect(row.record.SEQUENCE_REGIONS, page) : undefined);
    setPdfTarget({ page, requestId: sequence, rect });
    if (rect) return;
    const boxPath = source ? source.boxPath : row.record.BOX_COORDS_FILE;
    if (typeof boxPath !== 'string' || !boxPath) return;
    try {
      const artifact = await fetchBoxArtifact(boxPath);
      if (sequence !== pdfLocateSequenceRef.current) return;
      const rect = readEvidenceRect(artifact.content, page);
      if (rect) setPdfTarget({ page, requestId: sequence, rect });
    } catch { /* Page navigation remains usable if a source box is unavailable. */ }
  };

  React.useEffect(() => {
    if (!featuredId || currentStep !== 4 || !pdfInfo || pendingResultRestores.size || landingRef.current.navigated) return;
    const first = paginatedStructureRows[0];
    if (first?.record.RECORD_ID === featuredId) void locateRowInPdf(first);
  }, [featuredId, currentStep, pdfInfo?.pdf_id, pendingResultRestores.size, paginatedStructureRows]);

  const selectReviewRow = (row: Parameters<typeof locateRowInPdf>[0], revealRow = false) => {
    void locateRowInPdf(row, undefined, { revealRow, expandSource: false });
  };

  navigateReviewRowRef.current = (row) => {const keys=rowGroups(row as (typeof processedStructureRows)[number]);setCollapsedGroups(previous=>new Set([...previous].filter(key=>!keys.includes(key))));selectReviewRow(row, true);};

  const recognizeManualRegion = async (page: number, rect: NonNullable<PdfTarget['rect']>, purpose: 'structure' | 'table' | 'fragment' = 'structure') => {
    if (!pdfInfo?.pdf_id) throw new Error('Open a PDF first');
    const taskId = activeSaveTaskRef.current;
    const restoreEpoch=reviewRestoreEpoch.current;
    if (purpose === 'table') {
      const response = await extractPdfRegion<{ records: StructureRecord[]; gaps: string[] }>(pdfInfo.pdf_id, 'measurements', { page, ...rect });
      if (!taskId || taskId !== activeSaveTaskRef.current || restoreEpoch!==reviewRestoreEpoch.current) throw new Error('The result set changed. Select the region again.');
      let updated = [...editedStructuresRef.current];
      for (const incoming of response.data.records) {
        incoming.RECORD_ID ||= crypto.randomUUID();
        const matches = updated.map((row, index) => ({ row, index })).filter(({ row }) => row.COMPOUND_ID === incoming.COMPOUND_ID);
        if (matches.length === 1 && matches[0].row.SMILES && matches[0].row.LOCAL_EVIDENCE_STATUS !== 'needs_review' && matches[0].row.MEASUREMENT_LINK_STATUS !== 'identifier_unverified' && !['markush', 'fragment', 'text_substituent'].includes(String(matches[0].row.STRUCTURE_TYPE || ''))) {
          const { row, index } = matches[0];
          let existing: unknown[] = []; try { existing = JSON.parse(String(row.BIOACTIVITY_OBSERVATIONS || '[]')); } catch { /* older rows */ }
          const observations = JSON.parse(String(incoming.BIOACTIVITY_OBSERVATIONS || '[]'));
          updated[index] = { ...row, BIOACTIVITY_OBSERVATIONS: JSON.stringify([...existing, ...observations]), RESULT_SOURCE_PAGES: incoming.RESULT_SOURCE_PAGES };
        } else updated.push(incoming);
      }
      editedStructuresRef.current = updated; setEditedStructures(updated); setStructures(updated); scheduleAutoSave();
      showToast(`Added ${response.data.records.length} result records. Check the editable measurement cells.`);
      return;
    }
    const response = await extractPdfRegion<StructureRecord>(pdfInfo.pdf_id, 'recognize', { page, ...rect });
    if (!taskId || taskId !== activeSaveTaskRef.current || restoreEpoch!==reviewRestoreEpoch.current) throw new Error('The result set changed. Select the region again.');
    const identified: StructureRecord = { ...response.data, RECORD_ID: response.data.RECORD_ID || crypto.randomUUID() };
    const record: StructureRecord = purpose === 'fragment' ? { ...identified, STRUCTURE_TYPE: 'fragment', ASSEMBLY_STATUS: 'pending' } : identified;
    const index = editedStructuresRef.current.length;
    const updated = [...editedStructuresRef.current, record];
    editedStructuresRef.current = updated;
    setEditedStructures(updated);
    setStructures(updated);
    setActiveReviewRowIndex(index);
    setPdfTarget({ page, rect, requestId: ++pdfLocateSequenceRef.current });
    setEditorState({ open: true, rowIndex: index, smiles: String(record.SMILES || ''), molblock: getMolblockValue(record) });
    scheduleAutoSave();
  };

  const handleOpenStructureEditor = (rowIndex: number) => {
    const record = editedStructures[rowIndex];
    if (!record) return;
    void locateRowInPdf({ index: rowIndex, record });
    const smiles = draftBlock(record) ? '' : String(record.SMILES || record.NAME_STRUCTURE_CANDIDATE || '');
    const molblock = getMolblockValue(record, requiresSourcePose(record));
    setEditorState({ open: true, rowIndex, smiles, molblock });
  };

  const handleStructureEditorCancel = () => {
    setEditorState({ open: false, rowIndex: null, smiles: '', molblock: '' });
  };

  const handleStructureEditorSave = ({
    smiles,
    molblock,
    image,
  }: {
    smiles: string;
    molblock?: string;
    image?: string;
  }) => {
    if (readOnlyReview || editorState.rowIndex === null) {
      setEditorState({ open: false, rowIndex: null, smiles: '', molblock: '' });
      return;
    }
    const molblockValue = typeof molblock === 'string' ? molblock : '';
    setEditedStructures((prev) =>
      prev.map((row, idx) => {
        if (idx !== editorState.rowIndex) return row;
        return saveStructure(editorState.replacement ?? row, smiles, molblockValue);
      }),
    );
    const previewKey = getStructurePreviewKey(smiles, molblockValue);
    if (image && previewKey) {
      setStructurePreviewCache((prev) => {
        const next = { ...prev };
        if (!Object.prototype.hasOwnProperty.call(prev, previewKey)) {
          next[previewKey] = image;
        }
        return next;
      });
    }
    scheduleAutoSave();
    setEditorState({ open: false, rowIndex: null, smiles: '', molblock: '' });
  };

  const handleInlineStructureSave = ({
    smiles,
    molblock,
    image,
  }: {
    smiles: string;
    molblock?: string;
    image?: string;
  }) => {
    if (modalRowIndex === null) {
      return;
    }
    const molblockValue = typeof molblock === 'string' ? molblock : '';
    setEditedStructures((prev) =>
      prev.map((row, idx) => {
        if (idx !== modalRowIndex) return row;
        return saveStructure(row, smiles, molblockValue);
      }),
    );
    const previewKey = getStructurePreviewKey(smiles, molblockValue);
    if (image && previewKey) {
      setStructurePreviewCache((prev) => {
        const next = { ...prev };
        if (!Object.prototype.hasOwnProperty.call(prev, previewKey)) {
          next[previewKey] = image;
        }
        return next;
      });
    }
    scheduleAutoSave();
  };

  const openArtifact = async (source: unknown, label?: string, options?: { rowIndex?: number | null }) => {
    const request = ++previewRequestRef.current;
    const epoch = artifactEpochRef.current;
    const current = () => request === previewRequestRef.current && epoch === artifactEpochRef.current;
    setModalBox(null);
    setOriginalImageSize(null);
    if (typeof source !== 'string' || !source) return;

    if (options?.rowIndex !== null && options?.rowIndex !== undefined) {
      const record = editedStructures[options.rowIndex];
      const isMarkushAssembled =
        (record?.STRUCTURE_TYPE as string | undefined)?.trim() === 'markush_assembled';
      const isScaffoldClick = isMarkushAssembled && (label || '').startsWith('Scaffold');
      const boxCoordsFile = isScaffoldClick
        ? (record?.MARKUSH_SCAFFOLD_BOX_COORDS_FILE as string | undefined)
        : (record?.BOX_COORDS_FILE as string | undefined);
      if (boxCoordsFile) {
        try {
          const artifact = await fetchBoxArtifact(boxCoordsFile);
          if (!current()) return;
          const coordsData = JSON.parse(atob(artifact.content));
          if (coordsData && coordsData.box) {
            setModalBox(coordsData.box);
          }
        } catch (err) {
          console.error('Failed to fetch or parse box coordinates', err);
        }
      }
    }

    const showDataImage = (dataUri: string, pathLabel?: string) => {
      if (!current()) return;
      const img = new Image();
      img.onload = () => {
        if (!current()) return;
        setOriginalImageSize({ width: img.naturalWidth, height: img.naturalHeight });
      };
      img.src = dataUri;

      setModalArtifact({
        path: pathLabel ?? 'Preview',
        mime: 'image/png',
        data: dataUri,
        rowIndex: options?.rowIndex ?? null,
      });
    };

    if (isDataImage(source)) {
      showDataImage(source, label ?? 'Preview');
      return;
    }

    const markdownMatch = source.match(markdownImageRegex);
    if (markdownMatch) {
      showDataImage(markdownMatch[1], label ?? 'Preview');
      return;
    }

    if (imageCache[source]) {
      showDataImage(imageCache[source], label ?? source);
      return;
    }

    setModalArtifact({
      path: label ?? source,
      mime: 'loading',
      data: '',
      rowIndex: options?.rowIndex ?? null,
      kind: 'image',
    });

    try {
      const artifact = await fetchArtifact(source);
      if (!current()) return;
      const dataUri = `data:${artifact.mime_type};base64,${artifact.content}`;
      setImageCache((prev) => ({ ...prev, [source]: dataUri }));
      showDataImage(dataUri, source);
    } catch (err) {
      if (!current()) return;
      setModalArtifact(null);
      setError(err instanceof Error ? err.message : 'Could not load image');
    }
  };

  const closeModal = () => {
    previewRequestRef.current += 1;
    setModalArtifact(null);
    setModalBox(null);
    setOriginalImageSize(null);
    setBoxStyle({});
  };

  const downloadFile = async (taskId: string | undefined, filename: string, getFile: (id: string) => Promise<Blob>) => {
    if (!taskId || isDownloading) return;
    setIsDownloading(true);
    try {
      if (editableTaskId === taskId && !(await flushPendingEdits())) return;
      const url = URL.createObjectURL(await getFile(taskId));
      const link = document.createElement('a');
      link.href = url;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Download failed');
    } finally {
      setIsDownloading(false);
    }
  };

  const downloadResults = (taskId: string | undefined) =>
    downloadFile(taskId, 'biocheminsight_results.zip', fetchTaskDownload);

  const completedActivityId = assayTask?.status === 'completed' ? assayTask.task_id : undefined;
  const workspaceExportTaskId = reviewTaskId ?? completedActivityId;

  const downloadWorkspace = (includeSource: boolean) => {
    const { pageSize, query, hidden, hiddenColumns, columns, rows, widths, frozen } = gridLayout;
    const view: WorkspaceView = {
      layout: { pageSize, query, hidden, hiddenColumns, columns, rows, widths, frozen },
      search: reviewSearch, view: reviewView, metadataColumns: [...activeMetadataColumns],
      collapsedGroups: [...collapsedGroups], density: reviewDensity, smiles: showReviewSmiles,
      thumbnails: showPageThumbnails, assemblyEvidence: showAssemblyEvidence, rowHeight, page: boundedReviewPage,
    };
    const linkedAssay = reviewTask?.type === 'structure_extraction' ? completedActivityId : undefined;
    const sourceName = pdfInfo?.filename ?? 'workspace';
    const filename = (sourceName.toLowerCase().endsWith('.pdf') ? sourceName.slice(0, -4) : sourceName) + '.bci';
    return downloadFile(workspaceExportTaskId, filename, id => exportWorkspace(id, view, includeSource, linkedAssay));
  };

  const downloadStructuresCsv = () => { void downloadResults(reviewTaskId); };
  const downloadAssayCsv = () => {
    void downloadResults(fullPipelineTask?.status === 'completed' ? fullPipelineTask.task_id : assayTask?.task_id);
  };

  const clearStructureSelection = () => {
    reportStructureSelectionEdit([]);
    setStructureSelection(new Set<number>());
    setStructurePagesInput('');
    lastStructurePageRef.current = null;
  };

  const clearAssaySelection = () => {
    reportAssaySelectionEdit([]);
    setAssaySelection(new Set<number>());
    setAssayPagesInput('');
    lastAssayPageRef.current = null;
  };

  React.useEffect(() => {
    if (initializedFromUrl.current) return;
    initializedFromUrl.current = true;
    const params = new URLSearchParams(window.location.search);
    const restoreSequence = openJobRequestSeqRef.current;
    const isCurrentRestore = () => openJobRequestSeqRef.current === restoreSequence;
    const pdfParam = params.get('pdf');
    let restoredAssayPagesParam = '';
    let restoredAssayNames: string[] = [];

    const stepParam = params.get('step');
    if (stepParam) {
      const parsedStep = Number(stepParam);
      if (parsedStep === 2 || parsedStep === 3 || parsedStep === 4) {
        requestedStepRef.current = parsedStep as StepId;
      }
    } else {
      const legacyMode = params.get('mode');
      if (legacyMode === 'assay') {
        requestedStepRef.current = 3;
      }
    }

    const structPagesParam = params.get('structPages');
    if (structPagesParam) {
      setAutoDetectStructurePages(false);
      setStructurePagesInput(structPagesParam);
      const parsed = parsePagesInput(structPagesParam);
      setStructureSelection(new Set<number>(parsed));
      lastStructurePageRef.current = parsed.length ? parsed[parsed.length - 1] : null;
    }

    const assayPagesParam = params.get('assayPages');
    if (assayPagesParam) {
      restoredAssayPagesParam = assayPagesParam;
      setAutoDetectAssayPages(false);
      setAssayPagesInput(assayPagesParam);
      const parsed = parsePagesInput(assayPagesParam);
      setAssaySelection(new Set<number>(parsed));
      lastAssayPageRef.current = parsed.length ? parsed[parsed.length - 1] : null;
    }

    const assayNamesParam = params.get('assayNames');
    if (assayNamesParam) {
      restoredAssayNames = parseAssayNames(assayNamesParam);
      setAutoDetectAssayNames(false);
      setAssayNames(restoredAssayNames);
    }

    if (isUsableId(pdfParam)) {
      fetchPdfInfo(pdfParam)
        .then((info: UploadPDFResponse) => {
          if (!isCurrentRestore()) return;
          setPdfInfo(info);

        })
        .catch(() => { if (isCurrentRestore()) setError('Could not restore the PDF. Upload it again.'); })
        .finally(() => setIsPdfRestoring(false));
    }

    const structureTaskId = params.get('structureTask');
    if (isUsableId(structureTaskId)) {
      fetchTask(structureTaskId)
        .then((task) => {
          if (!isCurrentRestore()) return;
          setStructureTask(task);
          setStructureFilterStrictness(coerceStructureFilterStrictness(task.params?.structure_filter_strictness));
          setAutoDetectStructurePages(coerceAutoDetectionFlag(task.params?.auto_detect_pages));
          applyDetectedStructurePages(task.params?.detected_pages ?? task.params?.pages);
          if (task.status === 'completed') {
            return fetchTaskStructures(structureTaskId).then((results) => {
              if (!isCurrentRestore()) return;
              const nextRecords = results.records.map((record) => ({ ...record }));
              const nextFilteredRecords = (results.filtered_records ?? []).map((record) => ({ ...record }));
              setStructures(results.records);
              editedStructuresRef.current = nextRecords;
              setEditedStructures(nextRecords);
              setLoadedStructureTaskId(structureTaskId);
              setFilteredStructures(nextFilteredRecords);
              setSaveStatus(results.records.length ? 'saved' : 'idle');
              restoreWorkspaceView(task, structureTaskId);
              if (results.records.length > 0 && !suppressAutoStepUntilNextJobRef.current) {
                autoAdvanceRef.current = true;
                setCurrentStep((prev) => (prev < 4 ? 4 : prev));
              }
            });
          }
          return undefined;
        })
        .catch(() => { if (isCurrentRestore()) setError('Could not restore the structure task.'); }).finally(() => finishResultRestore('structureTask'));
    }

    const assayTaskId = params.get('assayTask');
    if (isPendingAssayTaskId(assayTaskId)) {
      if (isUsableId(pdfParam)) {
        const hasProvidedAssayPages = restoredAssayPagesParam.trim().length > 0;
        const hasProvidedAssayNames = restoredAssayNames.length > 0;
        const pendingRequest: AssayTaskRequest = {
          pdf_id: pdfParam,
          pages: hasProvidedAssayPages ? restoredAssayPagesParam : undefined,
          assay_names: hasProvidedAssayNames ? restoredAssayNames : [],
          auto_detect_pages: !hasProvidedAssayPages,
          auto_detect_assay_names: !hasProvidedAssayNames,
        };
        pendingAssayRequestRef.current = pendingRequest;
        setIsAssayWaitingForStructures(true);
        const now = new Date().toISOString();
        setAssayTask({
          task_id: assayTaskId,
          type: 'assay',
          status: 'pending',
          progress: 0,
          message: 'Waiting for structure extraction…',
          pdf_id: pdfParam,
          params: { ...pendingRequest },
          created_at: now,
          updated_at: now,
        });
      }
    } else if (isUsableId(assayTaskId)) {
      fetchTask(assayTaskId)
        .then((task) => {
          if (!isCurrentRestore()) return;
          setAssayTask(task);
          setAutoDetectAssayPages(coerceAutoDetectionFlag(task.params?.auto_detect_pages));
          setAutoDetectAssayNames(coerceAutoDetectionFlag(task.params?.auto_detect_assay_names));
          applyDetectedAssayPages(task.params?.detected_pages ?? task.params?.pages);
          applyDetectedAssayNames(task.params?.detected_assay_names);
          if (task.status === 'completed') {
            const linkedStructureTaskId =
              typeof task.params?.structure_task_id === 'string' ? task.params.structure_task_id : '';
            const structurePromise = isUsableId(linkedStructureTaskId)
              ? loadExplicitStructureSource(linkedStructureTaskId, isCurrentRestore).catch((err) => {
                  console.warn('Failed to load linked structure job', err);
                })
              : Promise.resolve();
            return Promise.all([structurePromise, fetchTaskAssays(assayTaskId)]).then(([, results]) => {
              if (!isCurrentRestore() || !results) return;
              setAssayRecords(results.records);
              restoreWorkspaceView(task, assayTaskId);
              if (results.records.length > 0 && !suppressAutoStepUntilNextJobRef.current) {
                setCurrentStep((prev) => (prev < 4 ? 4 : prev));
              }
            });
          }
          return undefined;
        })
        .catch(() => { if (isCurrentRestore()) setError('Could not restore the bioactivity task.'); }).finally(() => finishResultRestore('assayTask'));
    }

    const structureAddonTaskId = params.get('structureAddonTask');
    if (isUsableId(structureAddonTaskId)) {
      fetchTask(structureAddonTaskId)
        .then((task) => {
          if (!isCurrentRestore()) return;
          setStructureAddonTask(task);
          structureAddonSubmittedPagesRef.current = getTaskSelectedPages(task);
        })
        .catch(() => { if (isCurrentRestore()) setError('Could not restore the structure add-on task.'); });
    }

    const assayAddonTaskId = params.get('assayAddonTask');
    if (isUsableId(assayAddonTaskId)) {
      fetchTask(assayAddonTaskId)
        .then((task) => {
          if (!isCurrentRestore()) return;
          setAssayAddonTask(task);
          assayAddonSubmittedPagesRef.current = getTaskSelectedPages(task);
        })
        .catch(() => { if (isCurrentRestore()) setError('Could not restore the bioactivity add-on task.'); });
    }

    const autoDetectTaskId = params.get('autoDetectTask');
    if (isUsableId(autoDetectTaskId)) {
      fetchTask(autoDetectTaskId)
        .then((task) => {
          if (!isCurrentRestore()) return;
          setAutoDetectTask(task);
          setAutoDetectStructurePages(coerceAutoDetectionFlag(task.params?.detect_structure_pages));
          setAutoDetectAssayPages(coerceAutoDetectionFlag(task.params?.detect_assay_pages));
          setAutoDetectAssayNames(coerceAutoDetectionFlag(task.params?.detect_assay_names));
          if (Object.prototype.hasOwnProperty.call(task.params ?? {}, 'detected_structure_pages')) {
            applyDetectedStructurePages(task.params?.detected_structure_pages);
          }
          if (Object.prototype.hasOwnProperty.call(task.params ?? {}, 'detected_assay_pages')) {
            applyDetectedAssayPages(task.params?.detected_assay_pages);
          }
          applyDetectedAssayNames(task.params?.detected_assay_names);
        })
        .catch(() => { if (isCurrentRestore()) setError('Could not restore the detection task.'); });
    }

    const fullPipelineTaskId = params.get('fullPipelineTask');
    if (isUsableId(fullPipelineTaskId)) {
      fetchTask(fullPipelineTaskId)
        .then((task) => {
          if (!isCurrentRestore()) return;
          setFullPipelineTask(task);
          if (task.status === 'failed') setError(task.error || 'Document extraction failed.');
          const taskParams = task.params as Record<string, unknown>;
          if (Object.prototype.hasOwnProperty.call(taskParams ?? {}, 'detected_structure_pages')) {
            applyDetectedStructurePages(taskParams?.detected_structure_pages);
          }
          if (Object.prototype.hasOwnProperty.call(taskParams ?? {}, 'detected_assay_pages')) {
            applyDetectedAssayPages(taskParams?.detected_assay_pages);
          }
          applyDetectedAssayNames(taskParams?.detected_assay_names);
          if (task.status === 'completed') {
            return Promise.all([
              fetchTaskStructures(fullPipelineTaskId),
              fetchTaskAssays(fullPipelineTaskId),
            ]).then(([structureResults, assayResults]) => {
          if (!isCurrentRestore()) return;
              const nextStructures = structureResults.records.map((record) => ({ ...record }));
              setStructures(structureResults.records);
              editedStructuresRef.current = nextStructures;
              setEditedStructures(nextStructures);
              setLoadedStructureTaskId(fullPipelineTaskId);
              setFilteredStructures(structureResults.filtered_records ?? []);
              setAssayRecords(assayResults.records);
              setSaveStatus('saved');
              restoreWorkspaceView(task, fullPipelineTaskId);
            });
          }
          return undefined;
        })
        .catch(() => { if (isCurrentRestore()) setError('Could not restore the document extraction job.'); }).finally(() => finishResultRestore('fullPipelineTask'));
    }
  }, [
    applyDetectedAssayNames,
    applyDetectedAssayPages,
    applyDetectedStructurePages,
    applyDetectedAssayPages,
    coerceAutoDetectionFlag,
    coerceStructureFilterStrictness,
    restoreWorkspaceView,
    loadExplicitStructureSource,
  ]);

  React.useEffect(() => {
    const params = new URLSearchParams();

    if (isUsableId(pdfInfo?.pdf_id)) {
      params.set('pdf', pdfInfo.pdf_id);
    }
    if (structurePagesInput) {
      params.set('structPages', structurePagesInput);
    }
    if (assayPagesInput) {
      params.set('assayPages', assayPagesInput);
    }
    if (assayNames.length) {
      params.set('assayNames', assayNames.join(','));
    }
    if (currentStep > 1) {
      params.set('step', String(currentStep));
    }
    if (isUsableId(structureTask?.task_id)) {
      params.set('structureTask', structureTask.task_id);
    }
    if (isUsableId(assayTask?.task_id)) {
      params.set('assayTask', assayTask.task_id);
    }
    if (isUsableId(structureAddonTask?.task_id)) {
      params.set('structureAddonTask', structureAddonTask.task_id);
    }
    if (isUsableId(assayAddonTask?.task_id)) {
      params.set('assayAddonTask', assayAddonTask.task_id);
    }
    if (isUsableId(autoDetectTask?.task_id)) {
      params.set('autoDetectTask', autoDetectTask.task_id);
    }
    if (isUsableId(fullPipelineTask?.task_id)) {
      params.set('fullPipelineTask', fullPipelineTask.task_id);
    }

    const query = params.toString();
    const newUrl = query ? `${window.location.pathname}?${query}` : window.location.pathname;

    if (lastUrlRef.current !== newUrl) {
      window.history.replaceState(null, '', newUrl);
      lastUrlRef.current = newUrl;
    }
  }, [
    pdfInfo,
    structurePagesInput,
    assayPagesInput,
    assayNames,
    currentStep,
    structureTask?.task_id,
    assayTask?.task_id,
    structureAddonTask?.task_id,
    assayAddonTask?.task_id,
    autoDetectTask?.task_id,
    fullPipelineTask?.task_id,
  ]);

  const imageModalOpen = modalArtifact !== null;
  React.useEffect(() => {
    if (!imageModalOpen) {
      return;
    }
    const previousFocus = document.activeElement as HTMLElement | null;
    document.body.classList.add('no-scroll');
    imageDialogRef.current?.querySelector<HTMLButtonElement>('.image-dialog__close')?.focus();
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); closeModal(); }
      if (event.key !== 'Tab') return;
      const controls = Array.from(imageDialogRef.current?.querySelectorAll<HTMLElement>(
        'button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex="0"]',
      ) ?? []).filter((element) => element.getClientRects().length > 0);
      const first = controls[0], last = controls[controls.length - 1];
      if (event.shiftKey && (document.activeElement === first || !imageDialogRef.current?.contains(document.activeElement))) {
        event.preventDefault(); last?.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault(); first?.focus();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => {
      document.body.classList.remove('no-scroll');
      window.removeEventListener('keydown', handleKey);
      previousFocus?.focus();
    };
  }, [imageModalOpen]);

  React.useEffect(() => {
    const handleScroll = () => {
      setShowScrollTop(window.scrollY > 400);
    };
    window.addEventListener('scroll', handleScroll, { passive: true });
    handleScroll();
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  const scrollToTop = React.useCallback(() => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const changeReviewPage = (page: number) => {
    revealReviewRowRef.current = null;
    setReviewPage(Math.min(reviewTotalPages, Math.max(1, page)));
  };

  const renderReviewPagination = (placement: 'top' | 'bottom') => {
    const firstRow = reviewTotalRows === 0 ? 0 : reviewStartIndex + 1;
    const lastRow = reviewEndIndex;
    const isFirstPage = boundedReviewPage <= 1;
    const isLastPage = boundedReviewPage >= reviewTotalPages;
    return (
      <div aria-label="Result pages" className={`review-toolbar__pager review-pagination review-pagination--${placement}`}>
        <span className="review-pagination__summary" title={`${firstRow}–${lastRow} of ${reviewTotalRows} records`} aria-label={`${firstRow}–${lastRow} of ${reviewTotalRows} records`}>
          {reviewTotalRows ? boundedReviewPage : 0}/{reviewTotalRows ? reviewTotalPages : 0}
        </span>
        <div className="review-toolbar__control review-pagination__buttons">
          <button
            type="button"
            className="icon-btn"
            title="First page"
            aria-label="First page"
            disabled={isFirstPage}
            onClick={() => changeReviewPage(1)}
          >
            <Icon name="first" className="icon-btn__svg" />
          </button>
          <button
            type="button"
            className="icon-btn"
            title="Previous page"
            aria-label="Previous page"
            disabled={isFirstPage}
            onClick={() => changeReviewPage(boundedReviewPage - 1)}
          >
            <Icon name="previous" className="icon-btn__svg" />
          </button>
          <button
            type="button"
            className="icon-btn"
            title="Next page"
            aria-label="Next page"
            disabled={isLastPage}
            onClick={() => changeReviewPage(boundedReviewPage + 1)}
          >
            <Icon name="next" className="icon-btn__svg" />
          </button>
          <button
            type="button"
            className="icon-btn"
            title="Last page"
            aria-label="Last page"
            disabled={isLastPage}
            onClick={() => changeReviewPage(reviewTotalPages)}
          >
            <Icon name="last" className="icon-btn__svg" />
          </button>
        </div>
      </div>
    );
  };

  const [selectedCell, setSelectedCell] = React.useState<CellTarget>();
  const [capture, setCapture] = React.useState<CaptureSession>();
  const canCapture = Boolean(currentStep === 4 && editableTaskId && pdfInfo && !reviewRestoring && reviewView === 'table');
  React.useEffect(() => {
    setSelectedCell(undefined);
    setCapture(undefined);
  }, [editableTaskId, pdfInfo?.pdf_id, canCapture]);

  type ReviewRow = (typeof processedStructureRows)[number];
  const cellTarget = (row: ReviewRow, key: string): CellTarget | undefined => {
    if (!canCapture || (row.group && !row.group.expanded)) return;
    const { record, index } = row;
    const virtual = index >= editedStructures.length;
    const sequence = record.STRUCTURE_TYPE === 'sequence_only';
    const editable = key.startsWith('meta:') && key !== sequenceGridKey
      ? !virtual && isEditableColumn(key.slice(5), record[key.slice(5)]) : sequence;
    const kind = cellKind(key, record, editable);
    if (!kind || (key === 'id' && sequence) || (key === 'sample' && String(record.RESULT_ONLY).toLowerCase() !== 'true')) return;
    const id = row.id ? (/^compound\s/i.test(row.id) ? row.id : 'Compound ' + row.id) : 'Row ' + (index + 1);
    const field = gridColumnLabel(key);
    const value = kind === 'structure' ? record.SMILES || record.SEGMENT_FILE
      : key.startsWith('assay:') ? row.assayData[key.slice(6)]
      : key.startsWith('meta:') ? record[key.slice(5)] : row.id;
    return { record, key, kind, virtual, label: id + ' · ' + field, value: formatCellValue(value) };
  };
  const beginCapture = (session?: CaptureSession) => {
    if (session) {
      setDocumentCollapsed(false);
      setSelectedCell(session.target);
      pdfLocateSequenceRef.current += 1;
    }
    setCapture(session);
  };
  const chooseCell = (event: React.MouseEvent<HTMLTableElement>) => {
    const cell = (event.target as Element).closest<HTMLElement>('td[data-column]');
    if (!cell || !canCapture) return;
    const row = processedStructureRows.find(item => item.index === Number(cell.closest('tr')?.dataset.rowIndex));
    const target = row && cellTarget(row, cell.dataset.column!);
    if (capture) {
      event.stopPropagation();
      event.preventDefault();
      if (!target) return showToast('Choose an editable value or structure cell.');
      beginCapture({ target });
      return;
    }
    setSelectedCell(target);
    if (row && target) {
      const source = cellSources(row.record)[target.key];
      if (source && !target.key.startsWith('assay:')) {
        event.stopPropagation();
        void locateRowInPdf(row, source);
      }
    }
  };
  const applyCell = (target: CellTarget, region: CellRegion, result: CellResult) => {
    const rows = editedStructuresRef.current;
    const index = captureIndex(rows, target);
    const current = processedStructureRows.find(row => target.virtual
      ? row.record.REVIEW_ASSAY_SOURCE === target.record.REVIEW_ASSAY_SOURCE && row.index >= rows.length
      : row.index === index);
    if (!canCapture || capture?.target !== target || index < 0 || !current || !displayedGridColumns.includes(target.key)
        || cellTarget(current, target.key)?.value !== target.value) {
      throw new Error('The destination changed. Select the cell again.');
    }
    const original = rows[index] ?? { ...target.record, RECORD_ID: crypto.randomUUID() };
    const key = target.key;
    const next = 'structure' in result
      ? attachStructure(original, result.structure, region.page)
      : applyText(original, key, result.text, region);
    if ('structure' in result && draftBlock(next) && original.SMILES) {
      setEditorState({ open: true, rowIndex: index, smiles: '', molblock: draftBlock(next), replacement: next });
      return;
    }
    const updated = [...rows];
    updated[index] = next;
    editedStructuresRef.current = updated;
    setEditedStructures(updated);
    if ('structure' in result && draftBlock(next)) {
      setEditorState({ open: true, rowIndex: index, smiles: '', molblock: draftBlock(next) });
    }
    setActiveReviewRowIndex(index);
    setPdfTarget({ ...region, preserveViewport: true, requestId: ++pdfLocateSequenceRef.current });
    setSelectedCell(undefined);
    scheduleAutoSave();
  };

  React.useEffect(() => setInsertion(undefined), [reviewLayoutScope, reviewView, reviewRestoring, readOnlyReview]);
  const insertReviewRow = (anchor: ReviewRow, after: boolean, value: string) => {
    setInsertion(undefined);
    if (!editableTaskId || activeSaveTaskRef.current !== editableTaskId || reviewRestoring) return;
    const keys = orderedRowKeys();
    const target = keys.indexOf(reviewRowKey(anchor));
    if (target < 0) return;
    const records = [...editedStructuresRef.current];
    const sample = String(anchor.record.RESULT_ONLY).toLowerCase() === 'true';
    const id = crypto.randomUUID();
    const record = saveIdentifier({
      RECORD_ID: id, SMILES: '', SOURCE: 'manual', MEASUREMENT_LINK_STATUS: 'manual',
      RESULT_ONLY: sample ? 'true' : 'false',
    }, value);
    const position = anchor.index >= editedStructures.length ? records.length : anchor.index + Number(after);
    records.splice(position, 0, record);
    keys.splice(target + Number(after), 0, id);
    gridLayout.update({ rows: keys });
    editedStructuresRef.current = records;
    setEditedStructures(records);
    setSelectedCell(undefined);
    setActiveReviewRowIndex(position);
    revealReviewRowRef.current = position;
    scheduleAutoSave();
  };

  const [reviewMenu, setReviewMenu] = React.useState<ReviewMenu | null>(null);
  const closeReviewMenu = React.useCallback(() => setReviewMenu(null), []);
  React.useEffect(closeReviewMenu, [currentStep, reviewView, loadedStructureTaskId, queryKey, readOnlyReview, reviewRestoring, reviewPage]);
  const toggleFrozenColumn = (key: string) => gridLayout.update({
    frozen: gridLayout.frozen.includes(key) ? gridLayout.frozen.filter(column => column !== key) : [...gridLayout.frozen, key],
  });
  const setRecordColumnVisible = (key: string, visible: boolean) => {
    if (!visible && selectedCell?.key === key) setSelectedCell(undefined);
    const hiddenColumns = gridLayout.hiddenColumns.filter(column => column !== key);
    if (!visible) hiddenColumns.push(key);
    gridLayout.update({ hiddenColumns });
  };
  const openReviewMenu = (event: React.MouseEvent<HTMLTableElement>) => {
    const cell = (event.target as HTMLElement).closest<HTMLElement>('[data-column]');
    const key = cell?.dataset.column;
    if (!cell || !key || reviewRestoring) return;
    event.preventDefault();
    const index = Number(cell.closest('tr')?.dataset.rowIndex);
    const row = processedStructureRows.find(item => item.index === index);
    const fields: Record<string, string> = {
      id: 'COMPOUND_ID', sample: 'COMPOUND_ID', smiles: 'SMILES', 'seq-id': 'structure:SEQUENCE_REF', chain: 'structure:CHAIN_ROLE',
    };
    const column = fields[key] ?? key.replace(/^meta:/, 'structure:');
    const measurement = key.startsWith('assay:') ? key.slice(6) : '';
    const actions: MenuAction[] = [];
    const insert: MenuAction[] = [];
    const query: MenuAction[] = [];
    const layout: MenuAction[] = [];
    const remove: MenuAction[] = [];
    const copy = async (text: string) => {
      try {
        await navigator.clipboard.writeText(text);
        showToast('Copied');
      } catch { showToast('Clipboard access denied.'); }
    };
    const value = row ? formatCellValue(getReviewColumnValue(row, column)) : '';
    if (row) {
      const target = cellTarget(row, key);
      const rowEditable = !readOnlyReview && !row.group && index < editedStructures.length;
      if (rowEditable && isMolecularReviewRow(row.record)) actions.push({ label: 'Edit structure', run: () => handleOpenStructureEditor(index) });
      if (target && !capture) actions.push({ label: 'Fill from PDF', run: () => beginCapture({ target }) });
      if (value) actions.push({ label: 'Copy cell', run: () => copy(value) });
      if (row.record.SMILES && key !== 'smiles') actions.push({ label: 'Copy SMILES', run: () => copy(String(row.record.SMILES)) });
      const sequence = peptideSequence(row.record);
      if (sequence && key !== sequenceGridKey) actions.push({ label: 'Copy sequence', run: () => copy(sequence) });
      if (row.primaryPageNumber || measurement && value) {
        actions.push({ label: 'Show in PDF', run: () => measurement && value ? locateMeasurement(row, measurement) : void locateRowInPdf(row) });
      }
      const input = cell.querySelector<HTMLInputElement>('input:not(:disabled):not([readonly])');
      const inline = cell.querySelector<HTMLButtonElement>('button.review-inline-value:enabled');
      if (inline && !readOnlyReview) actions.push({ label: 'Edit cell', run: () => inline.click() });
      if (input && !readOnlyReview) actions.push({ label: 'Edit cell', run: () => { input.focus(); input.select(); } });
      if (rowEditable && editableTaskId) remove.push({ label: 'Delete row', run: () => handleDeleteStructureRow(index), danger: true });
      if (editableTaskId && !capture && !row.group && row.record.STRUCTURE_TYPE !== 'sequence_only') {
        const anchor = reviewRowKey(row);
        const start = (after: boolean) => {
          setSelectedCell(undefined);
          const column = String(row.record.RESULT_ONLY).toLowerCase() === 'true' ? 'sample' : 'id';
          setInsertion({ anchor, after, column });
        };
        insert.push(
          { label: 'Insert row above', run: () => start(false) },
          { label: 'Insert row below', run: () => start(true) },
        );
      }
    }
    if (reviewColumnFilterOptions.some(field => field.value === column)) {
      if (row) query.push({ label: value ? 'Filter by this value' : 'Filter by empty cells', run: () => gridLayout.update({
        query: { ...reviewQuery, filters: [...reviewQuery.filters.filter(rule => rule.column !== column), { column, operator: value ? 'equals' : 'empty', value }] },
      }) });
      if (reviewQuery.filters.some(rule => rule.column === column)) query.push({ label: 'Clear column filter', run: () => gridLayout.update({
        query: { ...reviewQuery, filters: reviewQuery.filters.filter(rule => rule.column !== column) },
      }) });
      for (const descending of [false, true]) query.push({ label: descending ? 'Sort descending' : 'Sort ascending', run: () => gridLayout.update({
        query: { ...reviewQuery, sorts: [{ column, descending }, ...reviewQuery.sorts.filter(rule => rule.column !== column)] },
      }) });
      if (reviewQuery.sorts.some(rule => rule.column === column)) query.push({ label: 'Clear column sort', run: () => gridLayout.update({
        query: { ...reviewQuery, sorts: reviewQuery.sorts.filter(rule => rule.column !== column) },
      }) });
    }
    layout.push({ label: gridLayout.frozen.includes(key) ? 'Unfreeze column' : 'Freeze column', run: () => toggleFrozenColumn(key) });
    if (recordColumns.includes(key) && key !== capture?.target?.key) {
      layout.push({ label: 'Hide column', run: () => setRecordColumnVisible(key, false) });
    }
    if (measurement) layout.push({ label: 'Hide column', run: () => setHiddenMeasurements(previous => new Set([...previous, measurement])) });
    setReviewMenu({ anchor: cell, x: event.clientX, y: event.clientY, groups: [actions, insert, query, layout, remove].filter(group => group.length) });
  };

  const cardLocate = useEventCallback(locateRowInPdf);
  const cardSelect = useEventCallback(selectReviewRow);
  const cardSaveId = useEventCallback(handleCompoundIdSave);
  const measurementCursor = React.useRef({ key: '', index: 0 });
  const locateMeasurement = useEventCallback((row: Parameters<typeof locateRowInPdf>[0] & { assayData: Record<string, unknown>; group?: { members: { record: Record<string, unknown> }[] } }, column: string) => {
    const sourceCell = cellSources(row.record)['assay:' + column];
    if (sourceCell) return void locateRowInPdf(row, { ...sourceCell, measurement: true });
    const members = row.group?.members ?? [row];
    let sources = members.flatMap(member => observationSources(member.record, column));
    if (!sources.some(source => source.rect)) {
      const pages = evidencePages([{ page: row.assayData[`${column}__source_page`] }]);
      const linked = measurementSources(row.assayData[`${column}__source_cell`], pages);
      if (!sources.length || linked.some(source => source.rect)) sources = linked;
    }
    if (!sources.length) {
      pdfLocateSequenceRef.current += 1;
      setPdfTarget(null);
      if (formatCellValue(row.assayData[column])) showToast('No source page recorded for this measurement.');
      return;
    }
    const key = JSON.stringify([loadedStructureTaskId, row.index, column]);
    const previous = measurementCursor.current;
    const index = previous.key === key ? (previous.index + 1) % sources.length : 0;
    measurementCursor.current = { key, index };
    void locateRowInPdf(row, { ...sources[index], measurement: true });
    const source = sources[index];
    if (source.warning) showToast(source.warning);
    else if (!source.rect) showToast('Only the source page is available for this measurement.');
    else if (sources.length > 1) showToast(`Source ${index + 1} of ${sources.length} · Click again for next`);
  });
  const cardSaveSequence = useEventCallback(saveSequenceField);
  const cardSaveMeasurement = useEventCallback(handleMeasurementSave);
  const cardEdit = useEventCallback(handleOpenStructureEditor);
  const cardDelete = useEventCallback(handleDeleteStructureRow);
  const cardOpenArtifact = useEventCallback(openArtifact);
  const cardRetryArtifact = React.useCallback((path: string) => {
    setArtifactErrors(previous => {
      const next = { ...previous }; delete next[path]; return next;
    });
  }, []);

  const renderStageHeading = (mode: SelectionMode) => {
    const structure = mode === 'structure';
    const busy = isTaskInFlight(fullPipelineTask) || (structure ? isStructureSubmitting || isTaskInFlight(structureTask) : isAssaySubmitting || isTaskInFlight(assayTask));
    const count = structure ? structureSelection.size : assaySelection.size;
    const disabled = busy || !pdfInfo || (structure
      ? !autoDetectStructurePages && !structureSelection.size
      : (!autoDetectAssayPages && !assaySelection.size) || (!autoDetectAssayNames && !assayNames.length && !assayNameDraft.trim()) || isAssayWaitingForStructures);
    const resumable = Boolean(fullPipelineTask) && !busy && (fullPipelineTask!.status === 'failed' || fullPipelineTask!.status === 'canceled')
      && fullPipelineTask!.can_manage !== false && fullPipelineTask!.pdf_id === pdfInfo?.pdf_id;
    return <div className="stage-workspace__heading">
      <StepGlyph type={structure ? 'structures' : 'bioactivity'} className="stage-heading-icon" />
      <h2>{structure ? 'Structures' : 'Activity & ADME'}</h2>
      <span className="stage-workspace__document" title={pdfInfo?.filename}>{pdfInfo?.filename}</span>
      <span className="stage-workspace__selection" title="Selected pages">{count ? `${count} selected` : 'Auto'}</span>
      <button type="button" className="stage-options-toggle" aria-label="Page settings" title="Page settings" aria-expanded={stageOptionsOpen} onClick={() => setStageOptionsOpen((open) => !open)}><Icon name="filter" className="button-icon" /></button>
      <button type="button" className="stage-results-button" aria-label="Review results" title="Review results" disabled={!canViewResults} onClick={() => handleStepNavigation(4)}><StepGlyph type="review" className="button-icon" /></button>
      <button type="button" className="stage-run-button" disabled={disabled} aria-label={resumable ? 'Resume job' : structure ? 'Extract structures' : 'Extract bioactivity'} title={busy ? 'Running' : resumable ? 'Continue the stopped job' : structure ? 'Extract structures' : 'Extract bioactivity'} onClick={structure ? handleStartStructureExtraction : handleStartAssayExtraction}><Icon name="play" className="button-icon" /><span>{busy ? 'Running' : resumable ? 'Resume' : 'Run'}</span></button>
    </div>;
  };

  const renderStageContent = (mode: SelectionMode) => (
    <div className="stage-data">{renderStageHeading(mode)}<div className="selector-gallery">{renderPageGallery(mode)}</div></div>
  );

  const editorRow = editorState.open ? structureRows.find(row => row.index === editorState.rowIndex) : undefined;

  return (
    <div className={`container container--workspace${currentStep === 1 ? ' container--upload' : ''}${currentStep === 2 || currentStep === 3 ? ' container--workflow' : ''}${currentStep === 4 ? ` container--review${reviewFocusMode ? ' container--review-focus' : ''}` : ''}`}>
      <header className="app-header">
        <div className="app-header__copy">
          <h1><a href="/" className="workbench-home-link"><img className="brand-logo" src="/brand-mark.svg" width="26" height="26" alt="" />BioChemInsight</a> <span>Workbench</span></h1>
          <p>
            Structures, activity, and source evidence — side by side.
          </p>
        </div>
        {runningTask && (
          <div className={`pipeline-chip${waitingForPerception ? ' pipeline-chip--waiting' : ''}`} role="status" aria-live="polite">
            <span className="pipeline-chip__dot" aria-hidden="true" />
            <span className="pipeline-chip__label">{runningTaskLabel}</span>
            <span className="pipeline-chip__message">{runningTask.message || runningTask.status}</span>
            {!waitingForPerception && <span className="pipeline-chip__pct">{Math.round((runningTask.progress ?? 0) * 100)}%</span>}
          </div>
        )}
      </header>
      {perceptionTask && (
        <section className="perception-resume" aria-label="Continue extraction">
          <div>
            <strong>{perceptionTask.message || 'Waiting for coding agent'}</strong>
            <p>
              {hasLongPerceptionWait(perceptionTask)
                ? 'This stage has been waiting for at least 5 minutes. If the agent session closed, paste the resume prompt into a new session with BioChemInsight Harness.'
                : 'Use the same task ID to continue in any coding session with BioChemInsight Harness.'}
            </p>
            <code>{perceptionTask.task_id}</code>
          </div>
          <button type="button" className="secondary" onClick={async () => {
            const prompt = `Continue BioChemInsight task ${perceptionTask.task_id} on ${window.location.origin} using Harness. Check task_status, follow next_action, and keep the same task ID.`;
            try {
              await navigator.clipboard.writeText(prompt);
              showToast('Resume prompt copied.');
            } catch {
              setError('Could not copy. Select the task ID to copy it manually.');
            }
          }}>
            Copy resume prompt
          </button>
        </section>
      )}
        <button
          className={`jobs-button${activeJobCount > 0 ? ' jobs-button--active' : ''}`}
          type="button"
          onClick={() => {
            if (!jobsOpen) {
              jobsRequestRef.current?.controller.abort();
              jobsRevisionRef.current = null;
              setJobsInfo(null);
              setJobsError(null);
              setJobsRefreshedAt(null);
            }
            setJobsOpen(!jobsOpen);
          }}
          aria-expanded={jobsOpen}
        >
          <span className="jobs-button__dot" aria-hidden="true" />
          Jobs
          {activeJobCount > 0 && <span className="jobs-button__count">{activeJobCount}</span>}
        </button>

      {jobsOpen && (
        <section className="jobs-panel" aria-label="Background jobs">
          <div className="jobs-panel__header">
            <div>
              <div className="jobs-panel__title-row">
                <h2>My jobs</h2>
                <button
                  type="button"
                  className={`verification-toggle${verificationMode ? ' verification-toggle--active' : ''}`}
                  aria-pressed={verificationMode}
                  onClick={() => setVerificationMode((current) => !current)}
                >
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
                    <path d="m9 12 2 2 4-4" />
                    <path d="M12 3 4 6v6c0 5 8 9 8 9s8-4 8-9V6l-8-3Z" />
                  </svg>
                  Structure review
                </button>
                <AgentJobs onChange={() => {
                  jobsRevisionRef.current = null;
                  setJobsInfo(null);
                  void loadJobs({ force: true });
                }} />
              </div>
              <p>
                Running {jobsInfo?.running_count ?? 0}/{jobsInfo?.max_concurrent_tasks ?? '-'} slots · {jobsInfo?.pending_count ?? 0} queued
                {(jobsInfo?.awaiting_perception_count ?? 0) > 0 && ` · ${jobsInfo?.awaiting_perception_count} waiting`}
              </p>
              <div className="jobs-panel__refresh" role="status">
                {jobsError ? (
                  <>
                    <span>{jobsInfo ? 'Could not update jobs. Showing the last loaded list.' : `Failed to load jobs: ${jobsError}`}</span>
                    <button type="button" className="secondary" onClick={() => void loadJobs({ force: true })}>Retry</button>
                  </>
                ) : jobsRefreshedAt && <span>Last checked {formatTaskTime(jobsRefreshedAt)}</span>}
              </div>
            </div>
            <button type="button" className="jobs-panel__close" aria-label="Close jobs" onClick={() => setJobsOpen(false)}>
              <Icon name="close" />
            </button>
          </div>
          <div className="jobs-toolbar">
            <label className="jobs-search">
              <span>Search</span>
              <input
                type="search"
                value={jobsSearchInput}
                onChange={(event) => setJobsSearchInput(event.target.value)}
                placeholder="ID, type, message…"
              />
            </label>
            <label>
              <span>Status</span>
              <select
                value={jobsStatusFilter}
                onChange={(event) => {
                  setJobsPage(1);
                  setJobsStatusFilter(event.target.value);
                }}
              >
                <option value="all">All</option>
                <option value="pending">Queued</option>
                <option value="running">Running</option>
                <option value="awaiting_perception">Waiting</option>
                <option value="completed">Completed</option>
                <option value="failed">Failed</option>
                <option value="canceled">Canceled</option>
              </select>
            </label>
            <label>
              <span>Type</span>
              <select
                value={jobsTypeFilter}
                onChange={(event) => {
                  setJobsPage(1);
                  setJobsTypeFilter(event.target.value);
                }}
              >
                <option value="all">All</option>
                {jobTypeOptions.map((type) => (
                  <option value={type} key={type}>
                    {formatTaskType(type)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              <span>Rows</span>
              <select
                value={jobsPageSize}
                onChange={(event) => {
                  setJobsPage(1);
                  setJobsPageSize(Number(event.target.value));
                }}
              >
                <option value={10}>10</option>
                <option value={20}>20</option>
                <option value={50}>50</option>
                <option value={100}>100</option>
              </select>
            </label>
            <label>
              <span>From</span>
              <input
                type="date"
                value={jobsDateFrom}
                onChange={(event) => {
                  setJobsPage(1);
                  setJobsDateFrom(event.target.value);
                }}
                title="Defaults to the last 30 days. Clear to show older jobs."
              />
            </label>
            <label>
              <span>To</span>
              <input
                type="date"
                value={jobsDateTo}
                onChange={(event) => {
                  setJobsPage(1);
                  setJobsDateTo(event.target.value);
                }}
              />
            </label>
          </div>
          <div className="jobs-table-wrap">
            {(jobsInfo?.tasks ?? []).length === 0 ? (
              <div className="jobs-empty">{jobsInfo ? 'No jobs to display.' : jobsError ? null : 'Loading jobs…'}</div>
            ) : (
              <table className="jobs-table">
                <thead>
                  <tr>
                    <th>{renderJobsSortLabel('status', 'Status')}</th>
                    <th>{renderJobsSortLabel('type', 'Type')}</th>
                    <th>{renderJobsSortLabel('task_id', 'Job')}</th>
                    <th>{renderJobsSortLabel('progress', 'Progress')}</th>
                    <th>{renderJobsSortLabel('updated_at', 'Updated')}</th>
                    <th>{renderJobsSortLabel('created_at', 'Created')}</th>
                    <th>{renderJobsSortLabel('queue_position', 'Queue')}</th>
                    <th className="jobs-table__actions-heading">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {(jobsInfo?.tasks ?? []).map((job) => {
                    const displayProgressPercent = Math.round(getTaskDisplayProgress(job) * 100);
                    const jobTitle = job.filename || job.pdf_id || job.task_id;
                    const jobMessage = job.status === 'awaiting_perception'
                      ? (job.perception_pending ? `${job.perception_pending} requests` : 'Resuming')
                      : job.message;
                    const updateAge = jobsRefreshedAt == null ? 0 :
                      (Date.parse(jobsRefreshedAt) - Date.parse(job.updated_at)) / 1000;
                    return (
                      <tr className={selectedJobId === job.task_id ? 'jobs-table__row--selected' : ''} key={job.task_id}>
                        <td>
                          <span className={`job-status job-status--${job.status}`}>
                            {formatTaskState(job.status)}
                          </span>
                        </td>
                        <td>{formatTaskType(job.type)}</td>
                        <td className="jobs-table__job">
                          <div className="jobs-table__id" title={jobTitle}>
                            {jobTitle}
                          </div>
                          <div className="jobs-table__message" title={job.message || job.task_id}>
                            {jobMessage}
                          </div>
                          {job.can_view_details !== false && job.type === 'full_pipeline' && <React.Suspense fallback={null}><JobExecution job={job} /></React.Suspense>}
                        </td>
                        <td>
                          <div className="jobs-progress">
                            <span>{displayProgressPercent}%</span>
                            <div className="jobs-progress__bar" aria-hidden="true">
                              <span style={{ width: `${displayProgressPercent}%` }} />
                            </div>
                          </div>
                          <div className="jobs-progress__detail">
                            {job.work_progress && `${job.work_progress.completed}/${job.work_progress.total} ${job.work_progress.unit}`}
                            {job.status === 'running' && job.work_progress?.estimated_remaining_seconds != null &&
                              ` · Step ETA ${formatDuration(job.work_progress.estimated_remaining_seconds)}`}
                          </div>
                        </td>
                        <td>
                          {formatTaskDateTime(job.updated_at)}
                          <div className="jobs-progress__detail">
                            {job.status === 'running' && updateAge > 20 && `Last update ${formatDuration(updateAge)} ago`}
                            {job.status === 'awaiting_perception' && updateAge > 0 && `Waiting ${formatDuration(updateAge)}`}
                          </div>
                        </td>
                        <td>{formatTaskDateTime(job.created_at)}</td>
                        <td>
                          {job.queue_position ? `#${job.queue_position} · ${job.queued_ahead ?? job.queue_position - 1} ahead` : '—'}
                          {job.estimated_start_seconds != null && <div>{job.estimated_start_seconds === 0 ? 'Ready to start' : `About ${job.estimated_start_seconds}s`}</div>}
                        </td>
                        <td>
                          <div className="jobs-table__actions">
                            {isCancelableTask(job) && (
                              <button
                                className="icon-btn job-row__action job-row__action--cancel"
                                type="button"
                                onClick={() => void handleCancelJob(job)}
                                title="Cancel job"
                                aria-label={`Cancel job ${job.task_id}`}
                              >
                                <Icon name="cancel" className="icon-btn__svg" />
                              </button>
                            )}
                            {job.status === 'completed' && job.result_path && job.type !== 'results_export' && (
                              <button
                                type="button"
                                className="icon-btn job-row__action"
                                onClick={() => void downloadResults(job.task_id)}
                                disabled={isDownloading}
                                title="Download result"
                                aria-label={`Download result for job ${job.task_id}`}
                              >
                                <Icon name="download" className="icon-btn__svg" />
                              </button>
                            )}
                            {job.can_view_details !== false && (hasJobResultView(job) || job.type === 'results_export') && <button
                              className="icon-btn job-row__action job-row__action--open"
                              type="button"
                              onClick={() => void handleOpenJob(job)}
                              title={job.type === 'results_export' ? 'Open source job results' : 'Open job'}
                              disabled={isUploading || openingJobId === job.task_id} aria-busy={openingJobId === job.task_id}
                              aria-label={`Open job ${job.task_id}`}
                            >
                              <>{openingJobId === job.task_id ? <span className="upload-progress__indicator" aria-hidden="true" /> : <Icon name="open" className="icon-btn__svg" />}<span>Open</span></>
                            </button>}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            )}
          </div>
          <div className="jobs-pagination">
            <span>
              {jobsInfo?.total_count ?? 0} job{(jobsInfo?.total_count ?? 0) === 1 ? '' : 's'} · page {jobsInfo?.page ?? jobsPage} of{' '}
              {jobsInfo?.total_pages ?? 1}
            </span>
            <div>
              <button
                className="icon-btn"
                type="button"
                disabled={(jobsInfo?.page ?? jobsPage) <= 1 || jobsLoading}
                onClick={() => setJobsPage(1)}
                title="First page"
                aria-label="First page"
              >
                <Icon name="first" className="icon-btn__svg" />
              </button>
              <button
                className="icon-btn"
                type="button"
                disabled={(jobsInfo?.page ?? jobsPage) <= 1 || jobsLoading}
                onClick={() => setJobsPage((value) => Math.max(1, value - 1))}
                title="Previous page"
                aria-label="Previous page"
              >
                <Icon name="previous" className="icon-btn__svg" />
              </button>
              <button
                className="icon-btn"
                type="button"
                disabled={(jobsInfo?.page ?? jobsPage) >= (jobsInfo?.total_pages ?? 1) || jobsLoading}
                onClick={() => setJobsPage((value) => value + 1)}
                title="Next page"
                aria-label="Next page"
              >
                <Icon name="next" className="icon-btn__svg" />
              </button>
              <button
                className="icon-btn"
                type="button"
                disabled={(jobsInfo?.page ?? jobsPage) >= (jobsInfo?.total_pages ?? 1) || jobsLoading}
                onClick={() => setJobsPage(jobsInfo?.total_pages ?? 1)}
                title="Last page"
                aria-label="Last page"
              >
                <Icon name="last" className="icon-btn__svg" />
              </button>
            </div>
          </div>
        </section>
      )}

      <nav className="step-nav" aria-label="Process steps">
        {stepDefinitions.map((step, index) => {
          const disabled = step.id > maxStep;
          const isActive = step.id === currentStep;
          const isCompleted = step.id < currentStep && step.id <= maxStep;
          const canNavigate = !disabled;
          return (
            <React.Fragment key={step.id}>
              <button
                type="button"
                className={`step-nav__button${isActive ? ' active' : ''}${isCompleted ? ' completed' : ''}`}
                onClick={() => handleStepNavigation(step.id)}
                disabled={!canNavigate}
                aria-current={isActive ? 'step' : undefined}
              >
                <span className="step-nav__icon">
                  <StepGlyph type={step.icon} className="step-nav__icon-glyph" />
                </span>
                <span className="step-nav__text">
                  <span className="step-nav__step">Step {step.id}</span>
                  <span className="step-nav__label">{step.label}</span>
                </span>
              </button>
              {index < stepDefinitions.length - 1 && (
                <span className={`step-nav__connector${step.id < maxStep ? ' active' : ''}`} />
              )}
            </React.Fragment>
          );
        })}
      </nav>

      <div className="content-stack">
        {preparingPdfId && <React.Suspense fallback={null}><PdfPreload pdfId={preparingPdfId} /></React.Suspense>}
        {openingJobId && <div className="job-opening-note" role="status"><span className="upload-progress__indicator" aria-hidden="true" /><strong>Opening job</strong><span>{preparingPdfId ? <DocumentTransferStatus pdfId={preparingPdfId} /> : 'Preparing linked results…'}</span></div>}
        <ResizableSplit busy={Boolean(openingJobId)} className="workbench-split" storageKey="bci:workbench:split">
          <div className={documentCollapsed ? 'workbench-document workbench-document--collapsed' : 'workbench-document'} aria-label="Document preview">
            <div className="workbench-document__bar">
              <span className="workbench-document__page"><StepGlyph type="upload" /><span>Source PDF <small>Page {documentPage}</small></span></span>
              <button type="button" className="workbench-document__toggle" aria-controls="source-document-body" aria-expanded={!documentCollapsed} onClick={() => setDocumentCollapsed((value) => !value)}>
                <span>{documentCollapsed ? 'Open PDF' : 'Collapse'}</span><svg className="workbench-document__chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="m6 9 6 6 6-6" /></svg>
              </button>
            </div>
            <div id="source-document-body" className="workbench-document__body" hidden={documentCollapsed}>
            {pdfInfo?.pdf_id ? <React.Suspense fallback={<div className="pdf-pane pdf-pane--loading" role="status"><DocumentLoading pdfId={pdfInfo.pdf_id} /></div>}><PdfPane pdfId={pdfInfo.pdf_id} onDocumentMount={(id) => setPreparingPdfId(current => current === id ? null : current)} priorityPages={pdfPriorityPages} deferPage={currentStep === 4 && pendingResultRestores.size > 0}
              selectedCell={canCapture ? selectedCell : undefined} capture={canCapture ? capture : undefined}
              onCapture={canCapture ? beginCapture : undefined} onApplyCell={applyCell}
              onRecognizeRegion={currentStep === 4 && editableTaskId && !reviewRestoring ? recognizeManualRegion : undefined}
              target={currentStep === 4 && activeReviewRowIndex !== null && pdfTarget ? pdfTarget : { page: documentPage }}
              onUserNavigate={(action) => {
                landingRef.current.navigated = true;
                pdfLocateSequenceRef.current += 1;
                if (action === 'scroll' && pdfTarget?.rect) return;
                setActiveReviewRowIndex(null);
                setPdfTarget(null);
              }}
              onPageChange={(page) => { landingRef.current.navigated = true; setDocumentPage(page); }} /></React.Suspense> : (
              <div className="upload-document__empty"><span className="upload-document__paper" aria-hidden="true"><StepGlyph type="upload" /><i /><i /><i /></span><h2>PDF preview</h2></div>
            )}
            </div>
          </div>
          <div className="workbench-content">
      {currentStep === 1 && (
          <section className="upload-controls">
          <h2>Source document</h2>
          <details className={`source-import${pdfInfo ? ' source-import--loaded' : ''}`} open={!pdfInfo} key={pdfInfo?.pdf_id ?? 'empty'}>
            <summary><StepGlyph type="upload" /><span>Change source</span><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="m6 8 4 4 4-4" /></svg></summary>
          <form onSubmit={handlePatentFetch} className="patent-import">
            <input
              type="text"
              value={patentNumber}
              onChange={(e) => setPatentNumber(e.target.value)}
              aria-label="Patent number"
              placeholder="Patent number · WO2024163691A1"
              style={{ flex: 1, padding: '6px 10px' }}
            />
            <button type="submit" disabled={isUploading || !patentNumber.trim()}>
              {isUploading ? 'Downloading…' : 'Fetch PDF'}
            </button>
          </form>
          <label className={`source-drop${isUploading ? ' source-drop--busy' : ''}${pdfInfo ? ' source-drop--loaded' : ''}`}
            onDragOver={(event) => { event.preventDefault(); }}
            onDrop={(event) => {
              event.preventDefault();
              const file = event.dataTransfer.files[0];
              if (file) void uploadSourceFile(file);
            }}>
            <input type="file" accept="application/pdf,.pdf,.bci" onChange={handleFileUpload} disabled={isUploading} />
            <span className="source-drop__art" aria-hidden="true"><StepGlyph type="upload" /></span>
            <strong>{isUploading ? 'Importing…' : pdfInfo ? 'Open a PDF or workspace' : 'Drop a PDF or .bci here'}</strong>
            <span>or click to browse</span>
            <span className="source-drop__flow" aria-hidden="true">
              <StepGlyph type="structures" /><span>Structures</span><span>→</span>
              <StepGlyph type="bioactivity" /><span>Activity</span><span>→</span>
              <StepGlyph type="review" /><span>Review</span>
            </span>
          </label>
          </details>
          {isUploading && (
            <div className="upload-progress" role="status" aria-live="polite">
              <span className="upload-progress__indicator" aria-hidden="true" />
              <span className="upload-progress__label">{uploadProgress === null ? 'Fetching the patent…' : uploadProgress >= 100 ? 'Upload received · preparing your document…' : `Uploading your PDF · ${uploadProgress}%`}</span>
            </div>
          )}
          {pdfInfo && (
            <div className="planning-panel">
              <div className="launch-card">
                <div className="launch-card__info">
                  <div className="launch-card__file">
                    <span className="launch-card__filename" title={pdfInfo.filename}>{pdfInfo.filename}</span>
                    <span className="launch-card__pages">{pdfInfo.total_pages} page{pdfInfo.total_pages === 1 ? '' : 's'}</span>
                  </div>
                  <ExtractionOptions
                    assemblyAvailability={assemblyAvailability}
                    includeMarkush={assembleMarkush}
                    disabled={automaticExtractionActive}
                    onMarkushChange={setAssembleMarkush}
                    onAvailabilityRetry={() => setAssemblyCheckAttempt((attempt) => attempt + 1)}
                  />
                  {mailAvailable && !automaticExtractionActive && <div className="result-email">
                    <label htmlFor="result-email">Email address *</label>
                    <input type="email" required id="result-email" autoComplete="email" placeholder="you@example.com"
                      disabled={isFullPipelineSubmitting} maxLength={254} value={email}
                      onChange={event => setEmail(event.target.value)} />
                  </div>}
                  {!automaticExtractionActive && !mailAvailable && assemblyAvailability !== 'checking' && (
                    <div role="alert">Email delivery is unavailable. Please try again later.</div>
                  )}
                </div>
                {runningTask?.can_manage === false ? taskAccess(runningTask, true) : (
                  <button
                    className={automaticExtractionActive ? 'button--cancel' : 'button--start'}
                    type="button"
                    onClick={automaticExtractionActive ? handleCancelAutomaticExtraction : () => void handleStartFullPipeline()}
                    disabled={isCanceling || (!automaticExtractionActive && (!pdfReadyForDetection || !canSubmitEmail))}
                  >
                    {automaticExtractionActive
                      ? (
                        <>
                          <Icon name="cancel" className="button-icon" />
                          {isCanceling ? 'Canceling…' : 'Cancel'}
                        </>
                      )
                      : pdfReadyForDetection
                      ? (
                        <>
                          <Icon name="play" className="button-icon" />
                          Start extraction
                        </>
                      )
                      : (
                        <>
                          <Icon name="play" className="button-icon" />
                          Preparing…
                        </>
                      )}
                  </button>
                )}
              </div>

              {(fullPipelineTask || autoDetectTask || structureTask || assayTask) && (
                <div className="pipeline-progress">
                  <div className="pipeline-progress__header">
                    <span className="pipeline-progress__label">
                      {fullPipelineTask
                        ? fullPipelineTask.message || fullPipelineTask.status
                        : autoDetectTask && (autoDetectTask.status === 'running' || autoDetectTask.status === 'pending')
                        ? autoDetectTask.message || 'Detecting…'
                        : structureTask && (structureTask.status === 'running' || structureTask.status === 'pending')
                        ? structureTask.message || 'Extracting structures…'
                        : assayTask && (assayTask.status === 'running' || assayTask.status === 'pending')
                        ? assayTask.message || 'Extracting bioactivity…'
                        : 'Processing…'}
                    </span>
                    {fullPipelineTask?.status !== 'awaiting_perception' && <span className="pipeline-progress__pct">
                      {Math.round(
                        ((fullPipelineTask?.progress ?? 0) ||
                         (autoDetectTask?.progress ?? 0) ||
                         (structureTask?.progress ?? 0) ||
                         (assayTask?.progress ?? 0)) * 100,
                      )}%
                    </span>}
                  </div>
                  {fullPipelineTask?.status !== 'awaiting_perception' && <div className="pipeline-progress__bar">
                    <span
                      className="pipeline-progress__fill"
                      style={{
                        width: `${Math.round(
                          ((fullPipelineTask?.progress ?? 0) ||
                           (autoDetectTask?.progress ?? 0) ||
                           (structureTask?.progress ?? 0) ||
                           (assayTask?.progress ?? 0)) * 100,
                        )}%`,
                      }}
                    />
                  </div>}
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {pdfInfo && currentStep === 2 && (
        <section className={`stage-workspace stage-workspace--structures${stageOptionsOpen ? ' stage-workspace--options' : ''}`}>
          <div className="selector-layout">
            <div className="selector-toolbar selector-toolbar--structure">
              <div className="selector-field">
                <div className="selector-field__heading">
                  <label htmlFor="structure-pages">Pages</label>
                  <label className="selector-check" htmlFor="auto-structure-pages">
                    <input
                      id="auto-structure-pages"
                      type="checkbox"
                      checked={autoDetectStructurePages}
                      onChange={(event) => {
                        setAutoDetectStructurePages(event.target.checked);
                        if (event.target.checked) setStructureSelectionFeedback('Selected pages are retained. Clear the selection to discover pages again.');
                      }}
                    />
                    Auto
                  </label>
                </div>
                <textarea
                  id="structure-pages"
                  placeholder="e.g. 12-18, 24, 31"
                  value={structurePagesInput}
                  onChange={handleStructureInputChange}
                  rows={2}
                />
                <div className="selector-compact-row">
                  <span className="tag">
                    {structureSelection.size > 0
                      ? `${structureSelection.size} selected`
                      : 'Auto'}
                  </span>
                  {structureSelection.size > 0 && (
                    <button className="small-btn" onClick={clearStructureSelection} type="button">
                      Clear
                    </button>
                  )}
                </div>
              </div>
              <div className="selector-field selector-field--filter">
                <label htmlFor="structure-filter-strictness">Filter</label>
                <span className="filter-select filter-select--wide">
                  <select
                    id="structure-filter-strictness"
                    value={structureFilterStrictness}
                    title="Structure filter strictness"
                    onChange={(event) =>
                      setStructureFilterStrictness(event.target.value as StructureFilterStrictness)
                    }
                  >
                    <option value="strict">Strict</option>
                    <option value="balanced">Balanced</option>
                    <option value="permissive">Permissive</option>
                  </select>
                </span>
              </div>

              <div className="selector-actions">

                {structureTask && structureTask.status !== 'completed' && structureTask.status !== 'failed' && (
                  <div className="selector-status">
                    <span>Structure task: {structureTask.message || structureTask.status}</span>
                    <div className="progress-bar slim">
                      <span style={{ width: `${Math.round(structureTask.progress * 100)}%` }} />
                    </div>
                  </div>
                )}
                {structureAddonTask && structureAddonTask.status !== 'completed' && structureAddonTask.status !== 'failed' && (
                  <div className="selector-status">
                    <span>Additional structure pages: {structureAddonTask.message || structureAddonTask.status}</span>
                    <div className="progress-bar slim">
                      <span style={{ width: `${Math.round(structureAddonTask.progress * 100)}%` }} />
                    </div>
                  </div>
                )}
                {currentStep === 2 && structures.length === 0 && filteredStructures.length > 0 && loadedStructureTaskId && (
                  <div className="selector-status" role="note">
                    <span>
                      The last extraction accepted no structures — {filteredStructures.length} candidate
                      {filteredStructures.length === 1 ? '' : 's'} were detected and filtered:
                    </span>
                    <ul style={{ margin: '4px 0 0 16px', padding: 0, fontSize: '0.85em' }}>
                      {filteredStructures.slice(0, 8).map((candidate, index) => (
                        <li key={index} style={{ marginBottom: 2 }}>
                          {`page ${candidate.PAGE_NUM ?? candidate.page_num ?? '?'}: ${(
                            candidate.STRUCTURE_FILTER_REASON
                            || candidate.structure_filter_reason
                            || candidate.STRUCTURE_TYPE
                            || candidate.structure_type
                            || 'filtered'
                          ).toString().slice(0, 160)}`}
                        </li>
                      ))}
                    </ul>
                    {filteredStructures.length > 8 && (
                      <span>… and {filteredStructures.length - 8} more (see filtered_structures.csv in the task download).</span>
                    )}
                    <span>
                      Tip: switch the structure filter strictness (e.g. to Balanced or Permissive) and run again to keep more candidates.
                    </span>
                  </div>
                )}
                {structureSelectionFeedback && (
                  <small className="selector-actions__hint selector-actions__hint--notice">{structureSelectionFeedback}</small>
                )}
              </div>
            </div>

            {renderStageContent('structure')}
          </div>
        </section>
      )}

      {pdfInfo && currentStep === 3 && (
        <section className={`stage-workspace stage-workspace--assays${stageOptionsOpen ? ' stage-workspace--options' : ''}`}>
          <div className="selector-layout">
            <div className="selector-toolbar selector-toolbar--assay">
              <div className="selector-field">
                <div className="selector-field__heading">
                  <label htmlFor="assay-pages">Pages</label>
                  <label className="selector-check" htmlFor="auto-assay-pages">
                    <input
                      id="auto-assay-pages"
                      type="checkbox"
                      checked={autoDetectAssayPages}
                      onChange={(event) => {
                        setAutoDetectAssayPages(event.target.checked);
                        if (event.target.checked) setAssaySelectionFeedback('Selected pages are retained. Clear the selection to discover pages again.');
                      }}
                    />
                    Auto
                  </label>
                </div>
                <textarea
                  id="assay-pages"
                  placeholder="e.g. 42, 76-81"
                  value={assayPagesInput}
                  onChange={handleAssayInputChange}
                  rows={2}
                />
                <div className="selector-compact-row">
                  <span className="tag">
                    {assaySelection.size > 0
                      ? `${assaySelection.size} selected`
                      : 'Auto'}
                  </span>
                  {assaySelection.size > 0 && (
                    <button className="small-btn" onClick={clearAssaySelection} type="button">
                      Clear
                    </button>
                  )}
                </div>
              </div>
              <div className="selector-field">
                <div className="selector-field__heading">
                  <label htmlFor="assay-names">Assay names</label>
                  <label className="selector-check" htmlFor="auto-assay-names">
                    <input
                      id="auto-assay-names"
                      type="checkbox"
                      checked={autoDetectAssayNames}
                      onChange={(event) => setAutoDetectAssayNames(event.target.checked)}
                    />
                    Auto
                  </label>
                </div>
                <div className="assay-name-editor">
                  <input
                    id="assay-names"
                    type="text"
                    placeholder="IC50, EC50…"
                    value={assayNameDraft}
                    onChange={(event) => setAssayNameDraft(event.target.value)}
                    onKeyDown={handleAssayNameKeyDown}
                    onBlur={commitAssayDraft}
                    onPaste={handleAssayNamePaste}
                  />
                  <button
                    className="small-btn add-btn"
                    onClick={commitAssayDraft}
                    type="button"
                    disabled={!assayNameDraft.trim()}
                  >
                    Add
                  </button>
                </div>
                {assayNames.length > 0 && (
                  <div className="assay-name-chip-list">
                    {assayNames.map((name, index) => (
                      <span className="assay-name-chip" key={`${name}-${index}`}>
                        {name}
                        <button
                          type="button"
                          className="assay-name-chip__remove"
                          onClick={() => removeAssayName(index)}
                          aria-label={`Remove ${name}`}
                        >
                          ×
                        </button>
                      </span>
                    ))}
                    <button className="small-btn subtle" type="button" onClick={clearAssayNames}>
                      Clear list
                    </button>
                  </div>
                )}
              </div>

              <div className="selector-actions">

              {assayTask && assayTask.status !== 'completed' && assayTask.status !== 'failed' && (
                <div className="selector-status">
                  <span>Bioactivity task: {assayTask.message || assayTask.status}</span>
                  <div className="progress-bar slim">
                    <span style={{ width: `${Math.round(assayTask.progress * 100)}%` }} />
                  </div>
                </div>
              )}
              {assayAddonTask && assayAddonTask.status !== 'completed' && assayAddonTask.status !== 'failed' && (
                <div className="selector-status">
                  <span>Additional bioactivity pages: {assayAddonTask.message || assayAddonTask.status}</span>
                  <div className="progress-bar slim">
                    <span style={{ width: `${Math.round(assayAddonTask.progress * 100)}%` }} />
                  </div>
                </div>
              )}
              {assaySelectionFeedback && (
                <small className="selector-actions__hint selector-actions__hint--notice">{assaySelectionFeedback}</small>
              )}
              </div>
              </div>

            {renderStageContent('assay')}
          </div>
        </section>
      )}

          {currentStep === 4 && (
        <section className="results-workspace" aria-label="Document and results">
          {(pdfInfo || structures.length > 0 || assayRecords.length > 0 || editableTaskId) && (
            <div className={`review-layout${reviewView === 'cards' ? ' review-layout--cards' : ''}${sourcePaneVisible ? ' review-layout--with-source' : ''}${reviewDensity === 'compact' ? ' review-layout--compact' : ''}${showReviewSmiles ? ' review-layout--smiles' : ''}${showPageThumbnails ? ' review-layout--page-thumbs' : ''}`}>
              <div className="review-main">
                {verificationMode && (
                  <React.Suspense fallback={<div className="annot-loading">Loading verification…</div>}>
                    <VerificationWorkspace />
                  </React.Suspense>
                )}
                {debugAnnotationMode && !readOnlyReview && fullPipelineTask?.status === 'completed' && fullPipelineTask?.task_id && (
                  <React.Suspense fallback={<div className="annot-loading">Loading…</div>}>
                    <AnnotationWorkspace
                      taskId={fullPipelineTask.task_id}
                      onClose={() => setDebugAnnotationMode(false)}
                    />
                  </React.Suspense>
                )}
                  <div className="review-split__list">
                <ReviewToolbar key={reviewTaskId||'workspace'} ref={reviewToolbarRef} query={reviewQuery} onQuery={query=>gridLayout.update({query})} fields={reviewColumnFilterOptions}
                  search={reviewSearch} onSearch={setReviewSearch} historyOpen={reviewHistoryOpen} canEdit={Boolean(editableTaskId)&&!reviewRestoring}
                  onHistory={async()=>{if(reviewHistoryOpen){setReviewHistoryOpen(false);return;}if(await flushPendingEdits())setReviewHistoryOpen(true);}}
                  onAddCompound={()=>setReviewAddKind('compound')} onAddMeasurement={()=>setReviewAddKind('measurement')}
                  onReset={()=>{gridLayout.reset();setReviewSearch('');setCollapsedGroups(new Set());}}
                  onUndo={()=>void undoLastEdit()} onRedo={()=>void redoLastEdit()} onReview={()=>setSarOpen(value=>!value)} onRecover={()=>void startSarRecovery()} onMatch={()=>void matchUnlinked()}
                  exportOptions={workspaceExportTaskId && pendingResultRestores.size === 0 ? <>
                    <button type="button" disabled={isDownloading} onClick={() => void downloadFile(
                      workspaceExportTaskId, 'extraction.json',
                      id => exportExtraction(id, reviewTask?.type === 'structure_extraction' ? completedActivityId : undefined),
                    )}>Results JSON</button>
                    <button type="button" onClick={() => void downloadWorkspace(false)} disabled={isDownloading}>Workspace (.bci)</button>
                    <button type="button" onClick={() => void downloadWorkspace(true)} disabled={isDownloading}>Workspace with PDF</button>
                    {reviewTaskId && <button type="button" onClick={downloadStructuresCsv} disabled={isDownloading}>Results ZIP</button>}
                    {fullPipelineTask?.status !== 'completed' && assayRecords.length > 0 &&
                      <button type="button" onClick={downloadAssayCsv} disabled={isDownloading}>Activity &amp; ADME ZIP</button>}
                  </> : undefined}
                  onCollapseGroups={()=>setCollapsedGroups(new Set(reviewGroups.keys()))} onExpandGroups={()=>setCollapsedGroups(new Set())}
                  pager={renderReviewPagination('top')} columns={<>                        <input type="search" className="review-field-search" aria-label="Find a field" placeholder="Find a field…" value={columnSearch} onChange={(event) => setColumnSearch(event.target.value)} />
                        <p className="review-field-hint">Drag headers or use Arrange columns to change field order. Drag a header edge to resize.</p>
                        <details className="review-field-order"><summary>Arrange columns</summary><div>{arrangedGridColumns.filter((key) => gridColumnLabel(key).toLowerCase().includes(columnSearch.trim().toLowerCase())).map((key) => <div key={key}><span title={gridColumnLabel(key)}>{gridColumnLabel(key)}</span><button type="button" disabled={arrangedGridColumns.indexOf(key) === 0} aria-label={`Move ${gridColumnLabel(key)} left`} onClick={() => moveGridColumn(key, arrangedGridColumns[arrangedGridColumns.indexOf(key) - 1])}>‹</button><button type="button" disabled={arrangedGridColumns.indexOf(key) === arrangedGridColumns.length - 1} aria-label={`Move ${gridColumnLabel(key)} right`} onClick={() => moveGridColumn(key, arrangedGridColumns[arrangedGridColumns.indexOf(key) + 1], true)}>›</button></div>)}</div></details>
                        <div className="columns-picker__hint">Record fields</div>
                        {recordColumns.filter(key => gridColumnKeys.includes(key) && gridColumnLabel(key).toLowerCase().includes(columnSearch.trim().toLowerCase())).map(key => (
                          <label key={key} className="columns-picker__option">
                            <input type="checkbox" checked={!gridLayout.hiddenColumns.includes(key)} disabled={capture?.target?.key === key}
                              onChange={event => setRecordColumnVisible(key, event.target.checked)} />
                            <span>{gridColumnLabel(key)}</span>
                          </label>
                        ))}
                        <div className="review-field-actions"><button type="button" onClick={() => setHiddenMeasurements(new Set())}>Show measurements</button><button type="button" onClick={() => setHiddenMeasurements(new Set(assayColumnNames))}>Hide measurements</button></div>
                        <div className="columns-picker__hint">Measurement columns</div>
                        {assayColumnNames.filter((column) => column.toLowerCase().includes(columnSearch.trim().toLowerCase())).map((column) => <label key={column} className="columns-picker__option"><input type="checkbox" checked={!hiddenMeasurements.has(column)} onChange={() => setHiddenMeasurements((previous) => { const next = new Set(previous); if (next.has(column)) next.delete(column); else next.add(column); return next; })} /><span>{column}</span></label>)}
                        <div className="columns-picker__hint">Additional fields</div>
                        {structureColumnsToRender.length === 0 && (
                          <span className="muted">No extra columns available</span>
                        )}
                        {structureColumnsToRender.filter((column) => (STRUCTURE_COLUMN_LABELS[column] || column).toLowerCase().includes(columnSearch.trim().toLowerCase())).map((column) => (
                          <label key={column} className="columns-picker__option">
                            <input
                              type="checkbox"
                              checked={activeMetadataColumns.has(column)}
                              onChange={(event) => {
                                const checked = event.target.checked;
                                setActiveMetadataColumns((prev) => {
                                  const next = new Set(prev);
                                  if (checked) next.add(column);
                                  else next.delete(column);
                                  return next;
                                });
                              }}
                            />
                            <span>{STRUCTURE_COLUMN_LABELS[column] ?? column}</span>
                          </label>
                        ))}
</>} display={<>                    <label className="review-row-height">
                      <span>Row height</span>
                      <div className="review-toolbar__control review-row-height__control">
                        <input
                          type="range"
                          min={72}
                          max={240}
                          step={8}
                          value={rowHeight}
                          onChange={(event) => setRowHeight(Number(event.target.value))}
                        />
                        <strong>{rowHeight}px</strong>
                      </div>
                    </label>
                    <label>
                      <span>Rows</span>
                      <select aria-label="Rows per page"
                        value={reviewPageSize}
                        onChange={(event) => setReviewPageSize(Number(event.target.value))}
                      >
                        {REVIEW_PAGE_SIZE_OPTIONS.map((size) => (
                          <option key={size} value={size}>
                            {size}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label><span>Density</span><select aria-label="Result density" value={reviewDensity} onChange={(event) => setReviewDensity(event.target.value === 'roomy' ? 'roomy' : 'compact')}><option value="compact">Compact</option><option value="roomy">Comfortable</option></select></label>
                    <label className="review-page-thumbs-option"><input type="checkbox" checked={showPageThumbnails} onChange={(event) => setShowPageThumbnails(event.target.checked)} /> Page thumbnails</label>
                    {hasSmiles && <label className="review-smiles-option"><input type="checkbox" checked={showReviewSmiles} onChange={(event) => setShowReviewSmiles(event.target.checked)} /> SMILES</label>}
                    <label><input type="checkbox" checked={showAssemblyEvidence} onChange={(event) => setShowAssemblyEvidence(event.target.checked)} /> Markush and fragment evidence</label>
</>} view={<>
                {taskAccess(accessTask)}
                <div className="review-toolbar__views" role="group" aria-label="Result view">
                    <button type="button"
                            className={reviewView === 'table' ? 'is-active' : ''}
                            aria-pressed={reviewView === 'table'} aria-label="Table" title="Table view" onClick={() => setReviewView('table')}><Icon name="table" className="button-icon" /></button>
                    <button type="button"
                            className={reviewView === 'cards' ? 'is-active' : ''}
                            aria-pressed={reviewView === 'cards'} aria-label="Cards" title="Card view" onClick={() => setReviewView('cards')}><Icon name="cards" className="button-icon" /></button>
                  </div>
</>} focus={<>                    <button type="button" className="review-focus-button" aria-label={reviewFocusMode ? 'Exit focus mode' : 'Focus review'} title={reviewFocusMode ? 'Exit focus mode (Esc)' : 'Focus review'} onClick={() => setReviewFocusMode((value) => !value)}>
                      <svg viewBox="0 0 20 20" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.4"><path d="M7 3H3v4m10-4h4v4M3 13v4h4m10-4v4h-4" /></svg>
                    </button>
</>} status={<>                    {saveStatusMeta && (
                      <div className={`review-main__status review-save--${reviewRestoring ? 'saving' : saveStatus}`} role="status" title={saveStatusMeta.label} aria-label={saveStatusMeta.label} aria-busy={reviewRestoring || saveStatus === 'saving'}>
                        {saveStatus === 'error'
                          ? <button type="button" className="review-save-retry" aria-label="Retry save" title={saveConflictRef.current ? 'Not saved · Reload the latest records' : 'Not saved · Retry save'} onClick={() => { void retrySave(); }}><Icon name="retry" className="button-icon" /></button>
                          : reviewRestoring || saveStatus === 'saving'
                          ? <span className="review-save-spinner" aria-hidden="true" />
                          : saveStatus === 'pending'
                          ? <span className="review-save-pending" aria-hidden="true" />
                          : <Icon name="check" className="button-icon" />}
                      </div>
                    )}
</>}
                  shortcuts={<WorkbenchShortcuts onDraw={()=>{setDocumentCollapsed(false);window.dispatchEvent(new CustomEvent('bci:draw-region'));}}
                    onSearch={()=>reviewToolbarRef.current?.open('search')} onFilter={()=>reviewToolbarRef.current?.open('filter')} onSort={()=>reviewToolbarRef.current?.open('sort')}
                    onUndo={()=>void undoLastEdit()} onRedo={()=>void redoLastEdit()} onHistory={()=>reviewToolbarRef.current?.anchor('history')?.click()}
                    onSave={async()=>{if(await flushPendingEdits())showToast('All changes saved.');}}
                    onEdit={()=>{if(activeReviewRowIndex!==null)document.querySelector<HTMLInputElement>(`[data-row-index="${activeReviewRowIndex}"] input:not(:disabled)`)?.focus();}}/>}/>

                {renamingMeasurement && <form ref={columnRenameRef} className="review-column-rename" onKeyDown={event=>{if(event.key==='Escape'){event.preventDefault();event.stopPropagation();setRenamingMeasurement(null);}}} onSubmit={(event) => { event.preventDefault(); const name = measurementNameDraft.trim(); if (!name || name === renamingMeasurement) { setRenamingMeasurement(null); return; } if (assayColumnNames.includes(name)) { setError('A column with this name already exists.'); return; } if(isReservedMeasurementName(name)){setError('This name is reserved for structure or review data.');return;} const old = renamingMeasurement; const columnOrder = [...gridLayout.columns.filter((key) => gridColumnKeys.includes(key)), ...gridColumnKeys.filter((key) => !gridLayout.columns.includes(key))]; const widths = { ...gridLayout.widths }; if (widths[`assay:${old}`]) { widths[`assay:${name}`] = widths[`assay:${old}`]; delete widths[`assay:${old}`]; } gridLayout.update({ frozen: gridLayout.frozen.map(key => key === `assay:${old}` ? `assay:${name}` : key), columns: columnOrder.map((key) => key === `assay:${old}` ? `assay:${name}` : key), widths }); gridLayout.update({hidden:[...hiddenMeasurements].map(key=>key===old?name:key),query:{...reviewQuery,filters:reviewQuery.filters.map(rule=>rule.column===`assay:${old}`?{...rule,column:`assay:${name}`}:rule),sorts:reviewQuery.sorts.map(rule=>rule.column===`assay:${old}`?{...rule,column:`assay:${name}`}:rule),groups:reviewQuery.groups.map(rule=>rule.column===`assay:${old}`?{...rule,column:`assay:${name}`}:rule)}}); const updated = editedStructuresRef.current.map((record) => { const value = measurementValues(record)[old] ?? record[old] ?? processedStructureRows.find((row) => row.record === record)?.assayData[old] ?? ''; let removed: string[] = []; try { removed = JSON.parse(String(record.USER_REMOVED_MEASUREMENTS || '[]')); } catch {} const edits = measurementEdits(record); delete edits[old]; return { ...record, USER_MEASUREMENT_EDITS: JSON.stringify({ ...edits, [name]: String(value) }), USER_REMOVED_MEASUREMENTS: JSON.stringify([...new Set([...removed, old])].filter((column) => column !== name)) }; }); editedStructuresRef.current = updated; setEditedStructures(updated); setRenamingMeasurement(null); scheduleAutoSave(); }}><label>Column name<input autoFocus aria-label="Column name" value={measurementNameDraft} onChange={(event) => setMeasurementNameDraft(event.target.value)} /></label><button type="submit" className="primary">Save name</button><button type="button" className="secondary" onClick={() => setRenamingMeasurement(null)}>Cancel</button></form>}
                {liveResults && liveTask && <div className="review-live" role="status">
                  <span className="review-live__dot" aria-hidden="true" />
                  <strong>Live</strong>
                  <span>{liveTask.message || 'Extracting'}{liveTask.work_progress ? ` · ${liveTask.work_progress.completed}/${liveTask.work_progress.total} ${liveTask.work_progress.unit}` : ''}</span>
                  <span className="review-live__count">{editedStructures.length} row{editedStructures.length === 1 ? '' : 's'} so far</span>
                  <span className="review-live__note">Editing opens when extraction completes.</span>
                </div>}
                {reviewView !== 'cards' && (
                <div className="table-wrapper" style={tableStyle as React.CSSProperties} ref={tableWrapperRef}>
                  {reviewMenu && <ReviewContextMenu menu={reviewMenu} close={closeReviewMenu} />}
                  <table className="review-table" data-picking={Boolean(capture)} onMouseDownCapture={event => {
                    if (capture && event.button === 0 && (event.target as Element).closest('td')) event.preventDefault();
                  }} onClickCapture={chooseCell} onContextMenu={openReviewMenu}>
                    <thead>
                      <ReviewGridRow order={gridLayout.columns} widths={gridLayout.widths} frozen={gridLayout.frozen} onMoveColumn={moveGridColumn}
                        onFreeze={toggleFrozenColumn}
                        onResizeColumn={(column, width) => gridLayout.update({ widths: { ...gridLayout.widths, [column]: width } })}>
                        {displayedGridColumns.includes('page') && <th data-column="page">Page</th>}
                        <th data-column="preview" className="review-column--page-preview">PDF preview</th>
                        {showCompoundId && <th data-column="id">Compound ID</th>}
                        {showSequenceId && <th data-column="seq-id">Seq ID</th>}
                        {showSequenceLabel && <th data-column="sequence-label">Source label</th>}
                        {displayedGridColumns.includes('sample') && <th data-column="sample">Sample</th>}
                        {showChain && <th data-column="chain">Chain</th>}
                        {showPeptideSequence && <th data-column={sequenceGridKey}>{gridColumnLabel(sequenceGridKey)}</th>}
                        {showSourceStructure && <th data-column="source">Source structure</th>}
                        {showExtractedStructure && <th data-column="structure">Extracted structure</th>}
                        {hasSmiles && <th data-column="smiles" className="review-column--smiles">SMILES</th>}
                        {otherStructureColumns.map((column) => (
                          <th
                            key={column} data-column={`meta:${column}`}
                            className="column-header column-header--structure"
                          >
                            <span className="column-header__inner">
                              <span className="column-header__icon" aria-hidden="true">🧬</span>
                              <span>{STRUCTURE_COLUMN_LABELS[column] ?? column}</span>
                            </span>
                          </th>
                        ))}
                        {visibleMeasurementColumns.map((column) => (
                          <th data-column={`assay:${column}`} key={`assay-${column}`}>
                            <MeasurementHeading name={column} taskId={reviewTask?.task_id} rename={readOnlyReview ? undefined : () => {
                              setRenamingMeasurement(column);
                              setMeasurementNameDraft(column);
                            }} />
                            {!readOnlyReview && <button type="button" className="review-remove-measurement" aria-label={`Remove measurement ${column}`} disabled={!editableTaskId} onClick={() => removeMeasurement(column)}>×</button>}
                          </th>
                        ))}
                      </ReviewGridRow>
                    </thead>
                    <tbody ref={tableBodyRef}>
                      {paginatedStructureRows.length === 0 && (
                        <tr>
                          <td
                            className="review-table__cell review-table__cell--empty"
                            colSpan={displayedGridColumns.length}
                          >
                            {structures.length === 0
                              ? (liveResults
                                ? 'Waiting for the first pages to be read…'
                                : loadedStructureTaskId
                                ? (filteredStructures.length ? `${filteredStructures.length} candidates were extracted and filtered out; see the notice in Step 2 (adjust strictness and re-run).` : 'No records in this result.')
                                : 'Run a structure extraction to populate this table.')
                              : 'No rows match the current filters.'}
                          </td>
                        </tr>
                      )}
                      {paginatedStructureRows.map((row) => {
                        const {
                          record,
                          pagePreviewImage,
                          pagePreviewSource,
                          fragmentPagePreviewImage,
                          fragmentPagePreviewSource,
                          segmentImage,
                          segmentSource,
                          structurePreviewKey,
                          structurePreview,

                          primaryPageNumber,
                          assayData,
                          index,
                          normalizedPrimaryPage,
                          rowSpan,
                          showPageCell,
                          isMarkushAssembled,

                          displayedScaffoldImage,
                          scaffoldPageNumber,
                        } = row;
                        const smilesValue = String(record.SMILES || record.SEQUENCE_SMILES || '');
                        const compoundIdRaw = record.COMPOUND_ID;
                        const compoundIdValue =
                          typeof compoundIdRaw === 'string' ? compoundIdRaw : formatCellValue(compoundIdRaw);
                        const grouped = row.group && !row.group.expanded;
                        const canOpenStructure = index >= 0 && index < editedStructures.length;
                        const canEditStructure = !readOnlyReview && !grouped && canOpenStructure;
                        const sequenceField = (field: string, value: string) =>
                          record.STRUCTURE_TYPE === 'sequence_only' && editableTaskId && canEditStructure
                            ? <ReviewValueInput value={value} label={`${field} for row ${index + 1}`}
                                onSave={next => saveSequenceField(index, field, next)} />
                            : value || <span className="muted">—</span>;
                        const resultOnly = String(record.RESULT_ONLY).toLowerCase() === 'true';
                        const molecularRow = isMolecularReviewRow(record);
                        const inserting = insertion?.anchor === reviewRowKey(row);
                        const newRow = inserting && <ReviewGridRow order={gridLayout.columns} widths={gridLayout.widths}
                          frozen={gridLayout.frozen} captureColumn={insertion.column} className="review-insert-row">
                          {displayedGridColumns.map(column => <td key={column} data-column={column}>
                            {column === insertion.column && <RowIdentifierInput label={gridColumnLabel(column)}
                              onCancel={() => setInsertion(undefined)}
                              onSave={value => insertReviewRow(row, insertion.after, value)} />}
                          </td>)}
                        </ReviewGridRow>;
                        const draft = draftBlock(record);
                        const destination = selectedCell && (selectedCell.record === record || (selectedCell.virtual &&
                          selectedCell.record.REVIEW_ASSAY_SOURCE === record.REVIEW_ASSAY_SOURCE)) ? selectedCell.key : undefined;
                        const identityIssue = structureIdentityIssue(record);
const isPreviewLoading = Boolean(pagePreviewSource && loadingArtifacts.has(pagePreviewSource));
const isFragmentPreviewLoading = Boolean(fragmentPagePreviewSource && loadingArtifacts.has(fragmentPagePreviewSource));
                        const previewFailed = (structureReviewIssue(record))
                          || Boolean(structurePreviewKey && Object.prototype.hasOwnProperty.call(structurePreviewCache, structurePreviewKey) && !structurePreview);
                        const isStructurePreviewLoading = Boolean(structurePreviewKey && loadingStructurePreviews.has(structurePreviewKey));
                        const rowHandle = (
                          <ReviewRowHandle rowKey={reviewRowKey(row)} label={compoundIdValue || String(index + 1)}
                            disabled={Boolean(activeQuery.sorts.length || activeQuery.groups.length)} onMove={moveGridRow}
                            onStep={direction => {
                              const position = filteredReviewRows.findIndex(item => item.index === index);
                              const adjacent = filteredReviewRows[position + direction];
                              if (adjacent) moveGridRow(reviewRowKey(row), reviewRowKey(adjacent), direction > 0);
                            }} />
                        );
                        const rowHandleColumn = displayedGridColumns.includes('page') ? null
                          : ['id', 'sample'].find(key => displayedGridColumns.includes(key)) ?? 'row-handle';
                        const pageCell = (
                          <td data-column="page"
                            className="review-table__cell review-table__cell--page-number"
                            rowSpan={rowSpan}
                          >
                            <div className="page-number">
                              {canEditStructure && editableTaskId && <DeleteRow onDelete={() => handleDeleteStructureRow(index)} />}
                              {rowHandle}
                              <button type="button" className="review-page-link" aria-label={`Go to PDF page ${primaryPageNumber}`} onClick={() => void locateRowInPdf(row)}>{primaryPageNumber ?? "—"}</button>

                            </div>
                          </td>
                        );
                        return (
                          <React.Fragment key={reviewRowKey(row)}>{renderGroupHeaders(row,true)}
                            {!insertion?.after && newRow}
                            {rowExpanded(row)&&<ReviewGridRow order={gridLayout.columns} widths={gridLayout.widths} frozen={gridLayout.frozen} data-row-key={reviewRowKey(row)} key={`${selectedJobId ?? 'workspace'}-${index}`} captureColumn={destination} data-row-index={index} data-kind={record.STRUCTURE_TYPE}
                              onClick={(event) => { if (!(event.target as HTMLElement).closest('button,a,summary') && (!(event.target as HTMLElement).closest('input,textarea,select,[contenteditable="true"]') || activeReviewRowIndex !== index)) selectReviewRow(row); }}
                              onFocusCapture={(event) => { if ((event.target as HTMLElement).matches(".review-value-input")) return; if (activeReviewRowIndex !== index && (event.target as HTMLElement).matches('input,textarea,select,[contenteditable="true"]')) selectReviewRow(row); }}
                              aria-selected={activeReviewRowIndex === index}
                              className={`review-row${activeReviewRowIndex === index ? ' review-row--active' : ''}`}>
                            {displayedGridColumns.includes('page') && pageCell}
                            <td data-column="preview" className="review-table__cell review-table__cell--preview">
                              <div className="page-cell">
                                <div className="page-cell__media" style={isMarkushAssembled ? { display: 'flex', gap: 6, alignItems: 'flex-start' } : undefined}>
                                  {isMarkushAssembled ? (
                                    <>
                                      {(pagePreviewImage || (pdfInfo?.pdf_id && scaffoldPageNumber)) ? (
                                        <button
                                          type="button"
                                          className="page-cell__image"
                                          disabled={!pdfInfo?.pdf_id && !pagePreviewSource && !pagePreviewImage}
                                          onClick={() => { void locateRowInPdf(row, row.scaffoldPageNumber ? { page: row.scaffoldPageNumber, boxPath: row.scaffoldBoxCoordsPath || undefined, rect: sourceRect(record.MARKUSH_SCAFFOLD_REGION, row.scaffoldPageNumber) } : undefined); }}
                                        >
                                          {renderPdfPreview(scaffoldPageNumber, "Scaffold page", undefined, pagePreviewImage)}
                                        </button>
                                      ) : (
                                        <div className="page-cell__placeholder page-cell__placeholder--compact" style={{ maxWidth: 120 }}>
                                          {isPreviewLoading ? 'Loading…' : 'No scaffold page'}
                                        </div>
                                      )}
                                      {(fragmentPagePreviewImage || (pdfInfo?.pdf_id && primaryPageNumber)) ? (
                                        <button
                                          type="button"
                                          className="page-cell__image"
                                          disabled={!pdfInfo?.pdf_id && !fragmentPagePreviewSource && !fragmentPagePreviewImage}
                                          onClick={() => { void locateRowInPdf(row); }}
                                        >
                                          {renderPdfPreview(primaryPageNumber, "Fragment page", undefined, fragmentPagePreviewImage)}
                                        </button>
                                      ) : (
                                        <div className="page-cell__placeholder page-cell__placeholder--compact" style={{ maxWidth: 120 }}>
                                          {isFragmentPreviewLoading ? 'Loading…' : 'No fragment page'}
                                        </div>
                                      )}
                                    </>
                                  ) : (pagePreviewImage || (pdfInfo?.pdf_id && primaryPageNumber)) ? (
                                    <button
                                      type="button"
                                      className="page-cell__image"
                                      disabled={!pdfInfo?.pdf_id && !pagePreviewSource && !pagePreviewImage}
                                      onClick={() => { void locateRowInPdf(row); }}
                                    >
                                      {renderPdfPreview(primaryPageNumber, "PDF page", undefined, pagePreviewImage)}
                                    </button>
                                  ) : (
                                    <div className="page-cell__placeholder">
                                      {isPreviewLoading ? 'Loading…' : 'No preview'}
                                    </div>
                                  )}
                                </div>
                              </div>
                            </td>
                            {showCompoundId && <td data-column="id" className="review-table__cell review-table__cell--id">
                              {rowHandleColumn === 'id' && rowHandle}
                              {resultOnly && <strong className="review-result-id">{compoundIdValue}</strong>}
                              {molecularRow && <CompoundIdInput
                                initialValue={compoundIdValue}
                                rowIndex={index}
                                disabled={!canEditStructure}
                                onSave={handleCompoundIdSave}
                              />}
                              {row.linkFlag === 'structure_missing' && <span className="review-link-flag">No structure</span>}
                              {row.linkFlag === 'ambiguous' && <span className="review-link-flag">Ambiguous</span>}
                              {row.linkFlag === 'assay_missing' && <span className="review-link-flag">No assay</span>}
                              {identityIssue && <div className="muted">{identityIssue}</div>}
                            </td>}
                            {showSequenceId && <td data-column="seq-id">{sequenceField("SEQUENCE_REF", formatCellValue(record.SEQUENCE_REF))}</td>}
                            {showSequenceLabel && <td data-column="sequence-label">{sequenceField("COMPOUND_ID", sequenceSourceLabel(record))}</td>}
                            {displayedGridColumns.includes('sample') && <td data-column="sample" onDoubleClick={event => {
                              if (event.target === event.currentTarget) event.currentTarget.querySelector('button')?.click();
                            }}>
                              {resultOnly && <ReviewValueInput value={compoundIdValue} label={`Sample for row ${index + 1}`}
                                disabled={!editableTaskId || grouped || reviewRestoring} onActivate={() => selectReviewRow(row)}
                                onSave={value => handleCompoundIdSave(index, value)} />}
                              {rowHandleColumn === 'sample' && rowHandle}
                            </td>}
                            {showChain && <td data-column="chain">{sequenceField("CHAIN_ROLE", formatCellValue(record.CHAIN_ROLE))}</td>}
                            {showPeptideSequence && (
                              <td data-column={sequenceGridKey} className="review-table__cell review-table__cell--sequence">
                                {!grouped && sequenceField(peptideSequenceColumn, peptideSequence(record))}
                                {row.group && <SequenceReadings group={row.group} toggle={() => toggleSequence(index)}
                                  locate={(source, page) => void locateRowInPdf({ index, record: source }, { page })} />}
                                {!row.group && record.SEQUENCE_STATUS === 'source_conflict' && <div className="muted">Conflicting readings</div>}
                                {record.SEQUENCE_STATUS === 'unresolved' && <div className="muted">Needs review</div>}
                              </td>
                            )}
                            {showSourceStructure && <td data-column="source" className="review-table__cell review-table__cell--structure">
                              {resultOnly && <span className="muted">{canCapture ? '—' : 'No linked structure'}</span>}
                              {hasSourceStructure(row) && (isMarkushAssembled ? (
                                <AssemblySources record={record} pdfId={pdfInfo?.pdf_id}
                                  onLocate={source => void locateRowInPdf(row, source)}
                                  onOpen={(path, label) => void openArtifact(path, label)} />
                              ) : (segmentImage || (pdfInfo?.pdf_id && row.primaryPageNumber)) ? (
                                <button
                                  type="button"
                                  className="structure-image-btn"
                                  disabled={!pdfInfo?.pdf_id && !segmentSource && !pagePreviewSource && !segmentImage}
                                  onClick={() => { void locateRowInPdf(row); }}
                                >
                                  {isMarkushAssembled && (displayedScaffoldImage || row.scaffoldPageNumber) && renderPdfPreview(row.scaffoldPageNumber, "Assembly scaffold source", row.scaffoldBoxCoordsPath || undefined, displayedScaffoldImage, String(record.MARKUSH_SCAFFOLD_IMAGE_FILE || ""))}
                                  {renderPdfPreview(row.primaryPageNumber, "Source structure", row.boxCoordsPath || undefined, segmentImage, segmentSource)}
                                </button>
                              ) : primaryPageNumber ? (
                                <button type="button" className="review-source-link" onClick={() => void locateRowInPdf(row)} title="Open the source page; this result has no dedicated structure crop">View source · {primaryPageNumber}</button>
                              ) : (
                                <span className="muted">Source not linked</span>
                              ))}
                            </td>}
                            {showExtractedStructure && <td data-column="structure" className="review-table__cell review-table__cell--structure">
                              {resultOnly && <span className="muted">—</span>}
                              {hasExtractedStructure(row) && <div className="structure-cell-content">
                                <button
                                  type="button"
                                  className={structurePreview ? 'structure-image-btn' : 'smiles-chip'}
                                  data-draft={draft ? 'true' : undefined}
                                  title={draft ? ['Correct draft in JSME', draftRejectionReason(record)].filter(Boolean).join(' — ') : molecularRow ? "Open in JSME" : "Sequence-derived structure"}
                                  disabled={molecularRow ? !canOpenStructure : !structurePreview}
                                  onClick={() => molecularRow ? handleOpenStructureEditor(index) : void openArtifact(structurePreview, 'Sequence-derived structure')}
                                >
                                  {draft && <span className="structure-draft-label">Needs correction</span>}
                                  {structurePreview ? (
                                    <img src={structurePreview} alt={draft ? 'Draft structure' : 'Extracted structure'} loading="lazy" decoding="async" />
                                  ) : draft ? null : isStructurePreviewLoading ? (
                                    'Rendering…'
                                  ) : previewFailed ? (
                                    'Review structure'
                                  ) : smilesValue ? (
                                    <span className="smiles-text">{smilesValue}</span>
                                  ) : (
                                    record.NAME_STRUCTURE_CANDIDATE ? 'Review proposal' : 'Add SMILES'
                                  )}
                                </button>
                              </div>}
                            </td>}
                            {hasSmiles && <td data-column="smiles"
                              className="review-table__cell review-table__cell--smiles"
                              title={smilesValue || undefined}
                            >
                              {smilesValue || <span className="muted">—</span>}
                            </td>}
                            {otherStructureColumns.map((column) => {
                              const value = record[column];
                              const editable = isEditableColumn(column, value) && canEditStructure;
                              return (
                                <td data-column={`meta:${column}`} key={column} className="review-table__cell review-table__cell--structure">
                                  {editable ? (
                                    <input
                                      type="text"
                                      value={formatCellValue(value)}
                                      onChange={(event) => handleCellChange(index, column, event.target.value)}
                                    />
                                  ) : (
                                    formatCellValue(column === 'Structure' ? record.Structure : value)
                                  )}
                                </td>
                              );
                            })}
                            {visibleMeasurementColumns.map((column) => (
                              <td data-column={`assay:${column}`}
                                key={column}
                                className="review-table__cell review-table__cell--assay"
                                onClick={event => {
                                  event.stopPropagation();
                                  locateMeasurement(row, column);
                                }}
                              >
                                {canCapture && !capture && !grouped && !formatCellValue(assayData[column]).trim() && (
                                  <button type="button" className="capture-value" title="Fill from PDF"
                                    aria-label={`Fill ${column} for ${compoundIdValue || index + 1} from PDF`}
                                    onClick={event => {
                                      event.stopPropagation();
                                      beginCapture({ target: cellTarget(row, 'assay:' + column) });
                                    }}>
                                    <svg width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" aria-hidden="true">
                                      <path d="M2 6V2h4m4 0h4v4m0 4v4h-4m-4 0H2v-4M5 8h6M8 5v6" />
                                    </svg>
                                  </button>
                                )}
                                <ReviewValueInput value={assayData[column]} onActivate={() => locateMeasurement(row, column)} label={`${column} for compound ${compoundIdValue || index + 1}`} disabled={!editableTaskId || grouped}
                                  onSave={(value) => handleMeasurementSave(index, column, value)} />
                              </td>
                            ))}
                            {rowHandleColumn === 'row-handle' && <td data-column="row-handle" className="review-table__cell review-table__cell--grip">{rowHandle}</td>}
                          </ReviewGridRow>}
                          {insertion?.after && newRow}
                          </React.Fragment>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                )}

                {editedStructures.some((record) => record.MEASUREMENT_NOTES) && <details className="review-source-note"><summary>How to read these results</summary>{Array.from(new Set(editedStructures.map((record) => String(record.MEASUREMENT_NOTES || '')).filter(Boolean))).map((note) => <p key={note}>{note}</p>)}</details>}
                {reviewView === 'cards' && <div ref={reviewCardsRef} className="review-cards review-cards--active">
                  {paginatedStructureRows.map(row => (
                    <React.Fragment key={row.index}>{renderGroupHeaders(row,false)}{rowExpanded(row)&&<ReviewCompoundCard key={row.index} row={row} pdfId={pdfInfo?.pdf_id} assayTaskId={reviewTask?.task_id}
                      active={activeReviewRowIndex === row.index} onToggleSequence={toggleSequence} canEdit={!readOnlyReview && (!row.group || row.group.expanded) && row.index < editedStructures.length}
                      canOpenStructure={row.index < editedStructures.length}
                      canEditValues={Boolean(editableTaskId && (!row.group || row.group.expanded))} measurementColumns={visibleMeasurementColumns}
                      artifactErrors={artifactErrors}
                      previewUnavailable={Boolean(structureReviewIssue(row.record))
                        || Boolean(row.structurePreviewKey && Object.prototype.hasOwnProperty.call(structurePreviewCache, row.structurePreviewKey) && !row.structurePreview)}
                      livePreview={Boolean(liveResults?.structures)}
                      onLocateMeasurement={locateMeasurement} onSaveSequence={cardSaveSequence} onLocate={cardLocate} onSelect={cardSelect} onSaveId={cardSaveId} onSaveMeasurement={cardSaveMeasurement}
                      onEdit={cardEdit} onDelete={cardDelete} onOpenArtifact={cardOpenArtifact} onRetryArtifact={cardRetryArtifact} />}</React.Fragment>
                  ))}
                  {paginatedStructureRows.length === 0 && (
                    <div className="review-card">
                      <span>
                        {structures.length === 0
                          ? (liveResults
                            ? 'Waiting for the first pages to be read…'
                            : loadedStructureTaskId
                            ? (filteredStructures.length ? `${filteredStructures.length} candidates require review in Step 2.` : 'No records in this result.')
                            : 'Run a structure extraction to populate this table.')
                          : 'No rows match the current filters.'}
                      </span>
                    </div>
                  )}
                </div>}
                  </div>
              </div>
            </div>
          )}
        </section>
      )}

          </div>
        </ResizableSplit>
      </div>

      {error && (
        <ErrorNotice message={error} onClose={() => setError(null)}>
          {fullPipelineTask?.can_manage !== false && !fullPipelineTask?.private && fullPipelineTask?.retry_pages?.length && fullPipelineTask.pdf_id === pdfInfo?.pdf_id ? (
            <button
              className="secondary"
              type="button"
              disabled={isFullPipelineSubmitting}
              onClick={() => void handleStartFullPipeline(fullPipelineTask.task_id)}
            >
              Retry measurement review
            </button>
          ) : null}
        </ErrorNotice>
      )}
      {toast && !error && (
        <div role="status" className="status-banner" style={{ background: '#ecfdf5', borderColor: '#bbf7d0', color: '#065f46' }}>
          <span>{toast}</span>
          {toastAction && (
            <button className="secondary" onClick={() => { const { run } = toastAction; setToastAction(null); run(); }} type="button">
              {toastAction.label}
            </button>
          )}
          <button className="secondary" onClick={() => showToast(null)} type="button">
            Got it
          </button>
        </div>
      )}

      <React.Suspense fallback={<div role="status" className="status-banner">Loading review…</div>}>
      {sarOpen && (
        <ReviewPopover anchor={reviewToolbarRef.current?.anchor('more') || null} title="Needs review" width={420}
          onClose={() => setSarOpen(false)} actions={
            <button type="button" className="review-text-button" disabled={!editableTaskId || reviewRestoring}
              onClick={() => void startSarRecovery()}>Find missing data</button>
          }>
          <ReviewEvidenceGaps report={sarReport} locate={(gap) => {
            const row = processedStructureRows.find(item => item.index === gap.row_index);
            if (row) void locateRowInPdf(row);
            else if (gap.page) setDocumentPage(Number(gap.page));
          }} />
        </ReviewPopover>
      )}
      {reviewHistoryOpen && editableTaskId && <ReviewHistory key={editableTaskId} taskId={editableTaskId} onBusyChange={setReviewRestoreBusy} anchor={reviewToolbarRef.current?.anchor('history')||null} initialRecordId={activeReviewRowIndex===null?undefined:String(editedStructures[activeReviewRowIndex]?.RECORD_ID||'')} initialRecordLabel={activeReviewRowIndex===null?undefined:String(editedStructures[activeReviewRowIndex]?.COMPOUND_ID||'')} onClose={() => setReviewHistoryOpen(false)} onRestored={(result, message) => { if(result.task.task_id!==activeSaveTaskRef.current)return;const records = result.records.map(row => ({...row})); editedStructuresRef.current = records; setEditedStructures(records); setStructures(records); setSaveStatus('saved'); showToast(message, { label: 'Undo', run: () => void undoLastEdit() }); }} />}
      {reviewAddKind && <ReviewAddDialog kind={reviewAddKind} returnFocus={reviewToolbarRef.current?.anchor('add') ?? null} onClose={() => setReviewAddKind(null)} onAdd={handleAddReviewData} />}
      </React.Suspense>
      {modalArtifact && (
        <div ref={imageDialogRef} className="modal" onClick={closeModal} role="dialog" aria-modal="true" aria-label="Image preview">
          <button type="button" className="image-dialog__close" aria-label="Close image"
            onClick={(event) => { event.stopPropagation(); closeModal(); }}>
            <Icon name="cancel" className="button-icon" />
          </button>
          <div
            className="modal-content modal-content--image-only"
            onClick={(event) => event.stopPropagation()}
            onPointerDown={(e) => handleModalImagePointerDown(e, e.currentTarget)}
            onPointerMove={handleModalImagePointerMove}
            onPointerUp={handleModalImagePointerUp}
            onPointerCancel={handleModalImagePointerUp}
          >
            {modalArtifact.mime === 'loading' ? (
              <div className="modal-spinner">
                <div className="spinner" />
                <span>Loading…</span>
              </div>
            ) : (
              <div style={{ position: 'relative', display: 'inline-block' }}>
                <img
                  ref={modalImageRef}
                  src={modalArtifact.data}
                  alt={modalArtifact.path}
                  className="magnify-preview"
                  style={{ display: 'block' }}
                />
                {modalBox && (
                  <div
                    style={boxStyle}
                  />
                )}
              </div>
            )}
          </div>
          {showModalQuickEdit && (
            <div
              ref={modalEditorPanelRef}
              className="floating-panel"
              style={{ top: modalEditorPosition.y, left: modalEditorPosition.x }}
              onPointerMove={handleModalEditorPointerMove}
              onPointerUp={handleModalEditorPointerUp}
              onPointerCancel={handleModalEditorPointerUp}
              onClick={(event) => event.stopPropagation()}
            >
              <div
                className="floating-panel__handle"
                onPointerDown={handleModalEditorPointerDown}
              >
                <span className="floating-panel__title">Quick edit</span>
                <span className="floating-panel__hint">Drag anywhere</span>
              </div>
              <div className="floating-panel__body">
                <label className="floating-panel__field">
                  <span className="floating-panel__field-label">Compound ID</span>
                  <CompoundIdInput
                    initialValue={modalCompoundIdValue}
                    rowIndex={modalRowIndex!}
                    onSave={handleCompoundIdSave}
                  />
                  <div className="inline-editor__actions floating-panel__structure-actions">
                    <button
                      className="inline-editor__icon-btn"
                      type="button"
                      onClick={() => modalInlineEditorRef.current?.save()}
                      title="Save structure"
                      aria-label="Save structure"
                    >
                      <svg viewBox="0 0 24 24" aria-hidden="true">
                        <path d="M5 12.5 9.2 17 19 7" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </button>
                    <button
                      className="inline-editor__icon-btn"
                      type="button"
                      onClick={() => modalInlineEditorRef.current?.reset()}
                      title="Reset structure"
                      aria-label="Reset structure"
                    >
                      <svg viewBox="0 0 24 24" aria-hidden="true">
                        <path d="M6.5 9A6.5 6.5 0 1 1 5 13" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
                        <path d="M6.5 5v4h4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    </button>
                  </div>
                </label>
                <StructureEditorInline
                  ref={modalInlineEditorRef}
                  draft={modalRowCanEdit && Boolean(draftBlock(editedStructures[modalRowIndex!]))}
                  smiles={modalRowCanEdit ? String(editedStructures[modalRowIndex!]?.SMILES || '') : ''}
                  molblock={modalRowCanEdit ? getMolblockValue(editedStructures[modalRowIndex!]) : ''}
                  onSave={handleInlineStructureSave}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {showScrollTop && (
        <button type="button" className="scroll-top" onClick={scrollToTop} aria-label="Back to top">
          <svg className="scroll-top__icon" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M6.5 13.5 12 8l5.5 5.5" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
            <path d="M6.5 18 12 12.5 17.5 18" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" opacity="0.72" />
          </svg>
        </button>
      )}

      {editorState.open && <React.Suspense fallback={<div role="status" className="status-banner">Loading structure editor…</div>}>
      <StructureEditorModal
        open
        readOnly={readOnlyReview}
        initialSmiles={editorState.smiles}
        initialMolblock={editorState.molblock}
        draft={Boolean(editorState.replacement || (editorRow && draftBlock(editorRow.record)))}
        onCancel={handleStructureEditorCancel}
        proposalName={!editorState.replacement && editorState.rowIndex !== null && !editedStructures[editorState.rowIndex]?.SMILES && editedStructures[editorState.rowIndex]?.NAME_STRUCTURE_CANDIDATE ? String(editedStructures[editorState.rowIndex]?.COMPOUND_NAME || '') : undefined}
        sourceImage={editorState.replacement ? undefined : editorRow?.segmentImage ?? undefined}
        segmentSource={editorState.replacement ? undefined : editorRow?.segmentSource || undefined}
        sourceReference={editorState.replacement
          ? renderPdfPreview(Number(editorState.replacement.PAGE_NUM), 'Original structure reference',
              String(editorState.replacement.BOX_COORDS_FILE), null, String(editorState.replacement.SEGMENT_FILE))
          : editorRow?.boxCoordsPath && !editorRow.segmentImage
          ? renderPdfPreview(editorRow.primaryPageNumber, 'Original structure reference', editorRow.boxCoordsPath, null, editorRow.segmentSource)
          : undefined}
        extractedImage={editorState.replacement ? undefined : editorRow?.structurePreview ?? undefined}
        showExtractedReference
        compoundLabel={editorState.rowIndex !== null ? String(editedStructures[editorState.rowIndex]?.COMPOUND_ID || '') : ''}
        onSave={handleStructureEditorSave}
      />
      </React.Suspense>}
    </div>
  );
};

export default App;
