import axios from 'axios';
import type { ReviewLayout } from '../utils/reviewLayout';
import { seedAssayContext } from '../utils/assayContext';
import type {
  ArtifactResponse,
  AssayContext,
  AssayContextResult,
  AssayResult,
  PartialResults,
  AssayTaskRequest,
  FullPipelineRequest,
  StructureTaskRequest,
  StructuresResult,
  TaskListParams,
  TaskListResponse,
  TaskStatus,
  UploadPDFResponse,
} from '../types';

function stripTrailingSlash(value: string): string {
  const trimmed = value.replace(/\/+$/, '');
  return trimmed.length > 0 ? trimmed : '/';
}

function resolveApiBase(): string {
  const explicit = import.meta.env.VITE_API_BASE;
  if (explicit && explicit.trim().length > 0) {
    return stripTrailingSlash(explicit.trim());
  }

  if (typeof window !== 'undefined') {
    const { port } = window.location;

    if (!port || port === '3000' || port === '5173') {
      return '/api';
    }

    const { protocol, hostname } = window.location;
    const hostPrefix = `${protocol}//${hostname}`;
    const configuredPort = import.meta.env.VITE_API_PORT?.toString().trim();
    if (configuredPort) {
      return `${hostPrefix}:${configuredPort}/api`;
    }
    return `${hostPrefix}:${port}/api`;
  }

  return '/api';
}

function assertUsableId(value: string, label: string): void {
  if (!value || value === 'undefined' || value === 'null') {
    throw new Error(`${label} is missing`);
  }
}

export const api = axios.create({
  baseURL: resolveApiBase(),
  withCredentials: false,
  timeout: 600000,
});

const agentConnections = '/task-sessions/connections';

export async function getAgentConnections(signal: AbortSignal): Promise<string[]> {
  return (await api.get<string[]>(agentConnections, { signal })).data;
}

export async function linkAgentJobs(code: string): Promise<string[]> {
  return (await api.post<string[]>(agentConnections, { code })).data;
}

export async function unlinkAgentJobs(id: string): Promise<string[]> {
  return (await api.delete<string[]>(`${agentConnections}/${encodeURIComponent(id)}`)).data;
}

const taskSubmissionPaths = new Set([
  agentConnections,
  '/tasks/full-pipeline', '/tasks/auto-detect', '/tasks/structures', '/tasks/assays',
  '/tasks/merge', '/patents/fetch', '/workspaces/import',
]);

let taskSession: Promise<void> | undefined;

api.interceptors.request.use(async (request) => {
  const path = request.url ?? '';
  const taskAction = path.startsWith('/tasks/') &&
    ['/access', '/resume', '/exports', '/sar/recover', '/email-code', '/email-recovery'].some(action => path.endsWith(action));
  const pdfRegion = path.startsWith('/pdfs/') && path.includes('/regions/');
  if (request.method === 'post' && (taskSubmissionPaths.has(path) || taskAction || pdfRegion)) {
    taskSession ??= Promise.resolve(navigator.locks.request('biocheminsight-task-session', async () => {
      await api.post('/task-sessions');
    })).finally(() => {
      taskSession = undefined;
    });
    await taskSession;
    request.headers.set('X-Task-Session', 'workbench');
  }
  return request;
});

export interface StructureIssues {
  message: string;
  atoms: number[];
  bonds: number[];
}

export function correctionFailure(error: unknown): StructureIssues | undefined {
  if (!axios.isAxiosError(error) || error.response?.status !== 422) return undefined;
  const detail = error.response.data?.detail;
  if (!detail || typeof detail !== 'object' || Array.isArray(detail) || typeof detail.message !== 'string') return undefined;
  return {
    message: detail.message,
    atoms: Array.isArray(detail.atoms) ? detail.atoms.filter((index: unknown) => Number.isInteger(index)) : [],
    bonds: Array.isArray(detail.bonds) ? detail.bonds.filter((index: unknown) => Number.isInteger(index)) : [],
  };
}

api.interceptors.response.use((response) => response, (error: unknown) => {
  if (axios.isAxiosError(error)) {
    const payload = error.response?.data;
    const detail = payload?.detail ?? payload?.error;
    const structured = detail && typeof detail === 'object' && !Array.isArray(detail) && typeof detail.message === 'string' ? detail : undefined;
    if (typeof detail === 'string' && detail.trim()) {
      error.message = detail;
    } else if (structured && structured.message.trim()) {
      error.message = structured.message;
    } else if (Array.isArray(detail)) {
      const messages = detail.map((item: { msg?: string }) => item?.msg).filter(Boolean);
      if (messages.length) error.message = messages.join('; ');
    } else if (!error.response) {
      error.message = error.code === 'ECONNABORTED'
        ? 'The request timed out. Check the job before starting it again.'
        : 'Cannot reach the service. Check your connection and try again.';
    }
  }
  return Promise.reject(error);
});

export async function uploadPdf(
  file: File,
  onUploadProgress?: (percent: number) => void,
): Promise<UploadPDFResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const response = await api.post<UploadPDFResponse>('/pdfs', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: (event) => {
      if (!event.total) return;
      const percent = Math.round((event.loaded / event.total) * 100);
      if (onUploadProgress) {
        onUploadProgress(Math.max(0, Math.min(100, percent)));
      }
    },
  });
  return response.data;
}

export async function fetchPatentPdf(number: string): Promise<UploadPDFResponse> {
  const { data: queued } = await api.post<TaskStatus>('/patents/fetch', { number });
  const task = await waitForQueuedTask(queued);
  if (!task.pdf_id) throw new Error('The patent task returned no PDF ID.');
  return fetchPdfInfo(task.pdf_id);
}

export async function fetchPdfInfo(pdfId: string): Promise<UploadPDFResponse> {
  assertUsableId(pdfId, 'PDF ID');
  const response = await api.get<UploadPDFResponse>(`/pdfs/${pdfId}`);
  return response.data;
}

export function apiUrl(path: string): string {
  return `${(api.defaults.baseURL ?? '/api').replace(/\/$/, '')}${path.startsWith('/') ? path : `/${path}`}`;
}

export function getVerificationSheetUrl(itemId: string): string {
  return apiUrl(`/verification/sheet/${encodeURIComponent(itemId)}`);
}

export function getPdfFileUrl(pdfId: string): string {
  assertUsableId(pdfId, 'PDF ID');
  return apiUrl(`/pdfs/${encodeURIComponent(pdfId)}/file`);
}

export async function queueStructureTask(payload: StructureTaskRequest): Promise<TaskStatus> {
  const response = await api.post<TaskStatus>('/tasks/structures', payload);
  return response.data;
}

export async function queueFullPipelineTask(payload: FullPipelineRequest): Promise<TaskStatus> {
  const response = await api.post<TaskStatus>('/tasks/full-pipeline', payload);
  return response.data;
}

export async function resumeTask(taskId: string): Promise<TaskStatus> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.post<TaskStatus>(`/tasks/${taskId}/resume`);
  return response.data;
}

export async function rerunTask(taskId: string, payload: AssayTaskRequest): Promise<TaskStatus> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.post<TaskStatus>(`/tasks/${taskId}/rerun`, payload);
  return response.data;
}

export async function fetchTask(taskId: string, signal?: AbortSignal, includeExecution = true): Promise<TaskStatus> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.get<TaskStatus>(`/tasks/${taskId}`, { signal, params: includeExecution ? undefined : { include_execution: false } });
  return response.data;
}

const HIDDEN_POLL_MS = 10000;

async function waitForQueuedTask(queued: TaskStatus): Promise<TaskStatus> {
  let task = queued;
  while (task.status === 'pending' || task.status === 'running') {
    const hidden = typeof document !== 'undefined' && document.visibilityState === 'hidden';
    await new Promise(resolve => setTimeout(resolve, hidden ? HIDDEN_POLL_MS : task.status === 'pending' ? 1800 : 1000));
    task = await fetchTask(task.task_id);
  }
  if (task.status !== 'completed') throw new Error(task.error || task.message);
  return task;
}

export async function extractPdfRegion<T>(pdfId: string, operation: 'recognize' | 'measurements' | 'text', region: object, signal?: AbortSignal) {
  return api.post<T>(`/pdfs/${pdfId}/regions/${operation}`, region, { signal });
}

export async function cancelTask(taskId: string): Promise<TaskStatus> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.post<TaskStatus>(`/tasks/${taskId}/cancel`);
  return response.data;
}

export async function fetchTasks(
  params: TaskListParams,
  options: { signal: AbortSignal; revision?: string },
): Promise<TaskListResponse | null> {
  const response = await api.get<TaskListResponse>('/tasks', {
    params,
    signal: options.signal,
    headers: options.revision ? { 'If-None-Match': `"${options.revision}"` } : undefined,
    validateStatus: status => status === 200 || status === 304,
  });
  return response.status === 304 ? null : response.data;
}

const structureRevisions = new Map<string, string>();

const structuresInFlight = new Map<string, Promise<StructuresResult>>();

export function fetchTaskStructures(taskId: string): Promise<StructuresResult> {
  assertUsableId(taskId, 'Task ID');
  const pending = structuresInFlight.get(taskId);
  if (pending) return pending;
  const request = api.get<StructuresResult>(`/tasks/${taskId}/structures`).then((response) => {
    structureRevisions.set(taskId, String(response.data.task?.params?.records_revision || '0'));
    seedAssayContext(taskId, response.data.assay_context);
    return response.data;
  }).finally(() => { if (structuresInFlight.get(taskId) === request) structuresInFlight.delete(taskId); });
  structuresInFlight.set(taskId, request);
  return request;
}

export async function updateTaskStructures(taskId: string, records: StructuresResult['records']): Promise<StructuresResult> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.put<StructuresResult>(`/tasks/${taskId}/structures`, { records, base_revision: structureRevisions.get(taskId) ?? '0', actor_session: reviewActorSession() });
  structureRevisions.set(taskId, String(response.data.task?.params?.records_revision || '0'));
  seedAssayContext(taskId, response.data.assay_context);
  return response.data;
}

export async function queueAssayTask(payload: AssayTaskRequest): Promise<TaskStatus> {
  const response = await api.post<TaskStatus>('/tasks/assays', payload);
  return response.data;
}

export async function fetchTaskAssays(taskId: string): Promise<AssayResult> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.get<AssayResult>(`/tasks/${taskId}/assays`);
  return response.data;
}

export async function fetchTaskPartial(taskId: string, signal?: AbortSignal): Promise<PartialResults> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.get<PartialResults>(`/tasks/${taskId}/partial`, { signal });
  return response.data;
}

export interface CompoundMatchResult { pending: boolean; matched: string[]; unmatched: string[]; structures_without_assay: string[] }

export async function matchUnlinkedCompounds(taskId: string): Promise<CompoundMatchResult> {
  const response = await api.post<CompoundMatchResult>(`/tasks/${encodeURIComponent(taskId)}/assays/match`, {}, { timeout: 600_000 });
  return response.data;
}

export interface AnnotationItem {
  row_key: string;
  kind: string;
  compound_id: string;
  smiles: string;
  molblock: string;
  segment_file: string;
  page?: string | number | null;
}

export interface AnnotationRecord {
  row_key: string;
  status: 'confirmed' | 'wrong' | 'corrected';
  original_smiles?: string | null;
  corrected_smiles?: string | null;
  corrected_molblock?: string | null;
  segment_file?: string | null;
  compound_id?: string | null;
  kind?: string | null;
  updated_at?: string | null;
}

export interface AnnotationUpsertPayload {
  row_key: string;
  status: 'confirmed' | 'wrong' | 'corrected';
  corrected_smiles?: string;
  corrected_molblock?: string;
  original_smiles?: string;
  segment_file?: string;
  compound_id?: string;
  kind?: string;
}

export async function fetchAnnotationItems(taskId: string): Promise<{ items: AnnotationItem[]; counts: Record<string, number> }> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.get(`/tasks/${taskId}/annotation-items`);
  return response.data;
}

export async function fetchAnnotations(taskId: string): Promise<Record<string, AnnotationRecord>> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.get(`/tasks/${taskId}/annotations`);
  return response.data.annotations || {};
}

export async function upsertAnnotation(taskId: string, payload: AnnotationUpsertPayload): Promise<Record<string, AnnotationRecord>> {
  assertUsableId(taskId, 'Task ID');
  const response = await api.post(`/tasks/${taskId}/annotations`, payload);
  return response.data.annotations || {};
}

export function getAnnotationsExportUrl(taskId: string): string {
  assertUsableId(taskId, 'Task ID');
  return apiUrl(`/tasks/${taskId}/annotations/export`);
}

const artifactRequests = new Map<string, Promise<ArtifactResponse>>();
const artifactCache = new Map<string, Promise<ArtifactResponse>>();
const ARTIFACT_CACHE_SIZE = 600;
const boxArtifacts = new Map<string, Promise<ArtifactResponse>>();
export function fetchArtifact(path: string): Promise<ArtifactResponse> {
  const pending = artifactRequests.get(path);
  if (pending) return pending;
  const cached = artifactCache.get(path);
  if (cached) return cached;
  const request = api.get<ArtifactResponse>('/artifacts', { params: { path } })
    .then((response) => response.data)
    .catch((error: unknown) => { artifactCache.delete(path); throw error; })
    .finally(() => artifactRequests.delete(path));
  artifactRequests.set(path, request);
  artifactCache.set(path, request);
  if (artifactCache.size > ARTIFACT_CACHE_SIZE) artifactCache.delete(artifactCache.keys().next().value as string);
  return request;
}

export function forgetArtifacts(): void {
  artifactCache.clear();
}

export function fetchBoxArtifact(path: string): Promise<ArtifactResponse> {
  const existing = boxArtifacts.get(path);
  if (existing) { boxArtifacts.delete(path); boxArtifacts.set(path, existing); return existing; }
  const request = fetchArtifact(path).catch((error) => { boxArtifacts.delete(path); throw error; });
  boxArtifacts.set(path, request);
  if (boxArtifacts.size > 128) boxArtifacts.delete(boxArtifacts.keys().next().value!);
  return request;
}

export async function fetchTaskDownload(taskId: string): Promise<Blob> {
  assertUsableId(taskId, 'Task ID');
  try {
    const { data: queued } = await api.post<TaskStatus>(`/tasks/${encodeURIComponent(taskId)}/exports`);
    const task = await waitForQueuedTask(queued);
    const response = await api.get<Blob>(`/tasks/${encodeURIComponent(task.task_id)}/download`, { responseType: 'blob' });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error) && error.response?.data instanceof Blob) {
      try {
        const payload = JSON.parse(await error.response.data.text());
        if (typeof payload.detail === 'string') error.message = payload.detail;
      } catch { /* Preserve the network error if the body is not JSON. */ }
    }
    throw error;
  }
}

export interface WorkspaceView {
  layout: ReviewLayout;
  search: string;
  view: 'table' | 'cards';
  metadataColumns: string[];
  collapsedGroups: string[];
  density: 'compact' | 'roomy';
  smiles: boolean;
  thumbnails: boolean;
  assemblyEvidence: boolean;
  rowHeight: number;
  page: number;
}

export async function exportExtraction(taskId: string, assayTaskId?: string): Promise<Blob> {
  const response = await api.get<Blob>(`/tasks/${encodeURIComponent(taskId)}/extraction.json`, {
    params: { assay_task_id: assayTaskId }, responseType: 'blob',
  });
  return response.data;
}

export async function exportWorkspace(taskId: string, view: WorkspaceView, includeSource: boolean, assayTaskId?: string): Promise<Blob> {
  try {
    const response = await api.post<Blob>(`/tasks/${encodeURIComponent(taskId)}/workspace`, {
      view, include_source: includeSource, assay_task_id: assayTaskId,
    }, { responseType: 'blob' });
    return response.data;
  } catch (error) {
    if (axios.isAxiosError(error) && error.response?.data instanceof Blob &&
        error.response.data.type.includes('application/json')) {
      const payload = JSON.parse(await error.response.data.text());
      if (typeof payload.detail === 'string') error.message = payload.detail;
    }
    throw error;
  }
}

export async function importWorkspace(file: File, pdfId: string | undefined, onProgress: (percent: number) => void) {
  const form = new FormData();
  form.append('file', file);
  if (pdfId) form.append('pdf_id', pdfId);
  const { data } = await api.post<{task: TaskStatus}>('/workspaces/import', form, {
    onUploadProgress: (event) => {
      if (event.total) onProgress(Math.round(event.loaded * 100 / event.total));
    },
  });
  return data;
}

export async function renderSmiles(
  smiles: string,
  options?: { width?: number; height?: number; molblock?: string; draft?: boolean; imageFormat?: 'png' | 'svg'; preserveSourcePose?: boolean; signal?: AbortSignal },
): Promise<string> {
  const response = await api.post<RenderSmilesResponse>('/chem/render', {
    smiles,
    width: options?.width,
    height: options?.height,
    molblock: options?.molblock,
    structure_type: options?.draft ? 'draft' : undefined,
    image_format: options?.imageFormat,
    preserve_source_pose: options?.preserveSourcePose || undefined,
  }, { signal: options?.signal });
  return response.data.image;
}

export async function validateCorrection(smiles: string, molblock: string): Promise<void> {
  await api.post('/chem/validate-correction', { smiles, molblock });
}

export async function prepareJSMEMolblock(
  molblock: string,
  smiles = '',
  options?: { preserveSourcePose?: boolean },
): Promise<string> {
  const normalized = (molblock || '').trimEnd();
  if (!normalized && !smiles.trim()) return '';
  const response = await api.post<{ molblock: string; changed: boolean }>('/chem/normalize-molblock', {
    molblock: normalized, smiles, preserve_source_pose: options?.preserveSourcePose || undefined,
  });
  return response.data.molblock || normalized;
}

export async function fetchAssayContext(taskId: string): Promise<AssayContext[]> {
  const response = await api.get<AssayContextResult>(`/tasks/${encodeURIComponent(taskId)}/assay-context`);
  return response.data.assay_context ?? [];
}

export const ASSAY_CONTEXT_MAX_ATTEMPTS = 40;

export async function prepareAssayContext(taskId: string, wait: (ms: number, signal: AbortSignal) => Promise<void>, signal: AbortSignal): Promise<AssayContext[]> {
  for (let attempt = 0; attempt < ASSAY_CONTEXT_MAX_ATTEMPTS && !signal.aborted; attempt += 1) {
    const response = await api.post<AssayContextResult>(`/tasks/${encodeURIComponent(taskId)}/assay-context`, {}, { signal });
    if (!response.data.pending) return response.data.assay_context ?? [];
    await wait(Math.min(20000, 2000 * 2 ** attempt), signal);
  }
  return [];
}

export interface RenderSmilesBatchItem {
  key: string;
  smiles?: string;
  width?: number;
  height?: number;
  molblock?: string;
  structure_type?: string;
  preserve_source_pose?: boolean;
}

export interface RenderSmilesBatchResult {
  key: string;
  smiles: string;
  image: string;
  error?: string | null;
}

export async function renderSmilesBatch(items: RenderSmilesBatchItem[]): Promise<RenderSmilesBatchResult[]> {
  if (!items.length) return [];
  const response = await api.post<{ results: RenderSmilesBatchResult[] }>('/chem/render-batch', { items });
  return response.data.results;
}

interface RenderSmilesResponse {
  smiles: string;
  image: string;
}

export interface ReviewChange { record_id: string; compound_id: string; operation: string; fields: {field: string; before: unknown; after: unknown}[] }
export interface ReviewRevision { revision: string; saved_at: string; reason: string; restore_of?: string; actor: {kind: string; label: string}; changes: ReviewChange[]; columns: {removed: string[]; added: string[]} }
export async function fetchReviewHistory(taskId: string): Promise<{revisions: ReviewRevision[]; current_revision: string}> {
  return (await api.get(`/tasks/${taskId}/structures/history`)).data;
}
export async function restoreReviewRevision(taskId: string, revision: string, baseRevision: string | undefined, scope: 'version' | 'record' | 'field' | 'column' | 'event', recordId?: string, field?: string, column?: string, side: 'before' | 'after' = 'before'): Promise<StructuresResult> {
  const response = await api.post<StructuresResult>(`/tasks/${taskId}/structures/restore`, {revision, base_revision: baseRevision ?? structureRevisions.get(taskId) ?? '0', scope, record_id: recordId, field, column, side, actor_session: reviewActorSession()});
  structureRevisions.set(taskId, String(response.data.task?.params?.records_revision || '0'));
  seedAssayContext(taskId, response.data.assay_context);
  return response.data;
}
function reviewActorSession(): string {
  try {
    let value = localStorage.getItem('bci-review-session');
    if (!value) { value = crypto.randomUUID(); localStorage.setItem('bci-review-session', value); }
    return value;
  } catch { return ''; }
}

export async function authorizeReview(id: string, token: string) {
  const response = await api.post(`/tasks/${encodeURIComponent(id)}/access`, null, {
    headers: { Authorization: `Bearer ${token}` },
    validateStatus: status => status === 204 || status === 403,
  });
  return response.status === 204;
}

export async function requestRecoveryCode(id: string) {
  await api.post(`/tasks/${encodeURIComponent(id)}/email-code`);
}

export async function recoverTask(id: string, code: string) {
  await api.post(`/tasks/${encodeURIComponent(id)}/email-recovery`, { code });
}
