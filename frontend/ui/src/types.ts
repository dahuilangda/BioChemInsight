export interface UploadPDFResponse {
  pdf_id: string;
  filename: string;
  total_pages: number;
}

export interface TaskExecutionStatus {
  plan: string[];
  steps: { name: string; status: string; elapsed_ms: number | null; attempts: number }[];
  result_counts: Record<string, number>;
  usage: {
    answered_requests: number | null;
    agent_tokens: number | null;
    deployment_calls: number;
    deployment_tokens: number | null;
    deployment_token_calls: number;
  };
}

export interface TaskStatus {
  task_id: string;
  type: string;
  status: 'pending' | 'running' | 'awaiting_perception' | 'completed' | 'failed' | 'canceled' | 'deleted';
  progress: number;
  message: string;
  pdf_id?: string;
  filename?: string | null;
  result_path?: string;
  error?: string | null;
  params: Record<string, unknown>;
  created_at: string;
  updated_at: string;
  last_progress_at?: string | null;
  queue_position?: number | null;
  queued_ahead?: number | null;
  queue_size?: number | null;
  estimated_start_seconds?: number | null;
  estimated_remaining_seconds?: number | null;
  perception_pending?: number | null;
  retry_pages?: number[] | null;
  private?: boolean;
  can_view_details?: boolean;
  can_manage?: boolean;
  email_recovery?: boolean;
  elapsed_seconds?: number | null;
  work_progress?: {
    completed: number;
    total: number;
    unit: string;
    estimated_remaining_seconds?: number | null;
  } | null;
  execution?: TaskExecutionStatus | null;
}

export interface TaskListResponse {
  tasks: TaskStatus[];
  revision: string;
  running_count: number;
  pending_count: number;
  awaiting_perception_count?: number;
  max_concurrent_tasks: number;
  structure_task_concurrency: number;
  total_count: number;
  page: number;
  page_size: number;
  total_pages: number;
  search: string;
  status_filter: string;
  type_filter: string;
  date_from: string;
  date_to: string;
  sort_by: string;
  sort_dir: 'asc' | 'desc';
}

export interface TaskListParams {
  page?: number;
  page_size?: number;
  search?: string;
  status?: string;
  task_type?: string;
  date_from?: string;
  date_to?: string;
  sort_by?: string;
  sort_dir?: 'asc' | 'desc';
}

export interface StructureTaskRequest {
  pdf_id: string;
  assemble_markush?: boolean;
  pages?: string;
  page_numbers?: number[];
  auto_detect_pages?: boolean;
  structure_filter_strictness?: 'strict' | 'balanced' | 'permissive';
}

export interface AutoDetectTaskRequest {
  pdf_id: string;
  assay_names?: string[];
  detect_structure_pages?: boolean;
  detect_assay_pages?: boolean;
  detect_assay_names?: boolean;
}

export type StructureRecord = Record<string, string | number | string[] | null>;

export interface AssayLegendEntry {
  symbol: string;
  meaning: string;
}

export interface AssayCitation {
  page: number;
  quote: string;
}

export interface AssayContext {
  column: string;
  assay_class: string;
  result_type: string;
  unit: string;
  method: string;
  data_analysis: string;
  value_meaning: string;
  legend: AssayLegendEntry[];
  related_results: Array<AssayCitation & { name: string }>;
  standard_missing: string[];
  protocol_pages: number[];
  evidence: AssayCitation[];
  status: 'described' | 'values' | 'not_described';
}

export interface AssayContextResult {
  assay_context: AssayContext[];
  pending?: boolean;
}

export interface StructuresResult {
  task: TaskStatus;
  records: StructureRecord[];
  filtered_records: StructureRecord[];
  markush_relationships?: Record<string, unknown>[];
  assay_context?: AssayContext[];
}

export interface ArtifactResponse {
  path: string;
  content: string;
  mime_type: string;
}

export interface AssayTaskRequest {
  pdf_id: string;
  assay_names: string[];
  pages?: string;
  page_numbers?: number[];
  auto_detect_pages?: boolean;
  auto_detect_assay_names?: boolean;
  lang?: string;
  structure_task_id?: string;
}

export type AssayRecord = Record<string, string | number | string[] | null>;

export interface AssayResult {
  task: TaskStatus;
  records: AssayRecord[];
}

export interface FullPipelineRequest {
  notification_email: string;
  pdf_id: string;
  assemble_markush?: boolean;
  structure_filter_strictness?: 'strict' | 'balanced' | 'permissive';
  lang?: string;
}
