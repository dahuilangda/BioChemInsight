import React from 'react';
import ReviewPopover from './ReviewPopover';
import {
  fetchReviewHistory,
  restoreReviewRevision,
  type ReviewRevision,
  type ReviewChange,
  renderSmiles,
} from '../api/client';
import type { StructuresResult } from '../types';
import './ReviewHistory.css';

const text = (value: unknown) =>
  value == null || value === ''
    ? 'Empty'
    : typeof value === 'object'
      ? JSON.stringify(value, null, 2)
      : String(value);
const fieldName = (value: string) =>
  ({
    COMPOUND_ID: 'Compound ID',
    PAGE_NUM: 'Page',
    MOLBLOCK: '2D coordinates',
    DRAFT_MOLBLOCK: 'Structure draft',
    SMILES: 'SMILES',
    __row_position: 'Row position',
    STRUCTURE_POSE_SOURCE: 'Coordinate source',
  })[value] || value.replaceAll('_', ' ');
const operationLabels: Record<string, string> = {
  add: 'Added',
  delete: 'Deleted',
  update: 'Modified',
};
const recordButtons: Record<string, string> = { add: 'Undo addition', delete: 'Recover record', update: 'Restore record' };
const recordVerbs: Record<string, string> = { add: 'removed', delete: 'recovered', update: 'restored' };
const columnMetadata = new Set(['USER_MEASUREMENT_EDITS', 'USER_REMOVED_MEASUREMENTS', 'BIOACTIVITY_OBSERVATIONS']);
type ColumnOperation = { column: string; kind: 'removed' | 'added' };
function columnOperations(event: ReviewRevision): ColumnOperation[] {
  return [
    ...(event.columns?.removed ?? []).map((column) => ({ column, kind: 'removed' as const })),
    ...(event.columns?.added ?? []).map((column) => ({ column, kind: 'added' as const })),
  ];
}
function shownFields(change: ReviewChange) {
  return change.fields.filter((field) => !isDetailField(field.field));
}
function recordChanges(event: ReviewRevision) {
  const touched = new Set(columnOperations(event).map((operation) => operation.column));
  return event.changes.filter(
    (change) =>
      change.operation !== 'update' ||
      !change.fields.every((field) => columnMetadata.has(field.field) || touched.has(field.field.split('__')[0])),
  );
}
function compoundLabel(change: ReviewChange) {
  return change.compound_id || 'Unnamed compound';
}
function eventSummary(event: ReviewRevision) {
  const changes = recordChanges(event);
  const updates = changes.filter((change) => change.operation === 'update');
  const additions = changes.filter((change) => change.operation === 'add');
  const deletions = changes.filter((change) => change.operation === 'delete');
  const parts = [];
  if (updates.length === 1) {
    const fields = shownFields(updates[0]);
    parts.push(
      fields.length === 1
        ? `Edited ${fieldName(fields[0].field)} in ${compoundLabel(updates[0])}`
        : `Edited ${compoundLabel(updates[0])}`,
    );
  } else if (updates.length) parts.push(`Edited ${updates.length} compounds`);
  if (additions.length === 1) parts.push(`Added compound ${compoundLabel(additions[0])}`);
  else if (additions.length) parts.push(`Added ${additions.length} compounds`);
  if (deletions.length === 1) parts.push(`Deleted compound ${compoundLabel(deletions[0])}`);
  else if (deletions.length) parts.push(`Deleted ${deletions.length} compounds`);
  return parts.join(' · ');
}
function isDetailField(field: string) {
  return (
    /^(USER_|PREVIOUS_|MARKUSH_|LOCAL_EVIDENCE_|MEASUREMENT_)/.test(field) ||
    field === 'BIOACTIVITY_OBSERVATIONS' ||
    field === 'ID_SOURCE' ||
    field === 'STRUCTURE_POSE_SOURCE' ||
    field.endsWith('_FILE') ||
    field.endsWith('_PATH') ||
    field.includes('__')
  );
}
const molblockFields = ['MOLBLOCK', 'DRAFT_MOLBLOCK'];
const lockedFields = ['MOLBLOCK', 'DRAFT_MOLBLOCK', 'SMILES'];

function AuditValue({ value, field }: { value: unknown; field: string }) {
  const [open, setOpen] = React.useState(false);
  const [image, setImage] = React.useState('');
  React.useEffect(() => {
    if (!open || !value || !molblockFields.includes(field)) return;
    let live = true;
    renderSmiles('', {
      molblock: String(value),
      draft: field === 'DRAFT_MOLBLOCK',
      width: 360,
      height: 200,
    })
      .then((img) => {
        if (live) setImage(img);
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [open, value, field]);
  if (molblockFields.includes(field) && value)
    return (
      <details className="audit-structure" onToggle={(e) => setOpen(e.currentTarget.open)}>
        <summary>View molecular structure</summary>
        {image && <img src={image} alt="Historical molecular structure" />}
        <details className="audit-raw">
          <summary>View raw data</summary>
          <pre>{text(value)}</pre>
        </details>
      </details>
    );
  return <span>{text(value)}</span>;
}
export default function ReviewHistory({
  taskId,
  anchor,
  initialRecordId,
  initialRecordLabel,
  onClose,
  onRestored,
  onBusyChange,
}: {
  taskId: string;
  anchor: HTMLElement | null;
  initialRecordId?: string;
  initialRecordLabel?: string;
  onClose: () => void;
  onRestored: (result: StructuresResult, message: string) => void;
  onBusyChange: (busy: boolean) => void;
}) {
  const [history, setHistory] = React.useState<ReviewRevision[]>([]);
  const [base, setBase] = React.useState('');
  const [loading, setLoading] = React.useState(true);
  const [error, setError] = React.useState('');
  const [query, setQuery] = React.useState('');
  const [record, setRecord] = React.useState(initialRecordId || '');
  const [operation, setOperation] = React.useState('');
  const [confirming, setConfirming] = React.useState<{ revision: string; side: 'before' | 'after' } | null>(null);
  const [busy, setBusy] = React.useState(false);
  const [expanded, setExpanded] = React.useState<Set<string>>(new Set());
  const [eventLimit, setEventLimit] = React.useState(30);
  const [changeLimits, setChangeLimits] = React.useState<Record<string, number>>({});

  React.useEffect(() => {
    let live = true;
    fetchReviewHistory(taskId)
      .then((data) => {
        if (live) {
          setHistory(data.revisions);
          setBase(data.current_revision);
        }
      })
      .catch((e) => {
        if (live) setError(e.message);
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [taskId]);
  const records = new Map(
    [...history]
      .reverse()
      .flatMap((e) =>
        e.changes.map((c) => [c.record_id, String(c.compound_id || c.record_id)] as const),
      ),
  );
  if (initialRecordId) records.set(initialRecordId, initialRecordLabel || initialRecordId);
  React.useEffect(() => {
    setEventLimit(30);
    setChangeLimits({});
  }, [record, query, operation]);
  const search = query.trim().toLowerCase();
  const columnFilter = operation === 'column_removed' || operation === 'column_added';
  const filtered = history
    .map((e) => {
      const columns = columnFilter
        ? { removed: operation === 'column_removed' ? e.columns.removed : [], added: operation === 'column_added' ? e.columns.added : [] }
        : operation ? { removed: [], added: [] } : e.columns;
      const candidate = { ...e, columns };
      const matches = (c: ReviewChange) =>
        (!record || c.record_id === record) &&
        (!operation || columnFilter || c.operation === operation) &&
        (!search || JSON.stringify(c).toLowerCase().includes(search));
      return { ...candidate, changes: columnFilter ? [] : recordChanges(candidate).filter(matches) };
    })
    .filter(
      (e) =>
        e.changes.length ||
        columnOperations(e).some((item) => !search || item.column.toLowerCase().includes(search)),
    );
  React.useEffect(() => {
    if (!record) return;
    const latest = history.find((event) =>
      recordChanges(event).some((change) => change.record_id === record),
    );
    if (latest) setExpanded((previous) => new Set([...previous, latest.revision]));
  }, [record, history]);
  async function restore(
    event: ReviewRevision,
    scope: 'version' | 'record' | 'field' | 'column',
    message: string,
    options: { recordId?: string; field?: string; column?: string } = {},
    side: 'before' | 'after' = 'before',
  ) {
    setBusy(true);
    onBusyChange(true);
    setError('');
    try {
      const result = await restoreReviewRevision(
        taskId, event.revision, base, scope, options.recordId, options.field, options.column, side,
      );
      onRestored(result, message);
      onClose();
      anchor?.focus({ preventScroll: true });
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Restore failed. Reload history and try again.');
    } finally {
      setBusy(false);
      onBusyChange(false);
    }
  }
  function download() {
    const url = URL.createObjectURL(
      new Blob(
        [
          JSON.stringify(
            {
              task_id: taskId,
              current_revision: base,
              scope: { record_id: record || null, operation: operation || null, search: query },
              revisions: filtered,
            },
            null,
            2,
          ),
        ],
        { type: 'application/json' },
      ),
    );
    const a = document.createElement('a');
    a.href = url;
    a.download = `${taskId}-edit-history.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 30_000);
  }
  const renderField = (event: ReviewRevision, field: ReviewChange['fields'][number], change: ReviewChange) => (
    <div className="audit-field" key={field.field}>
      <div>
        <strong>{fieldName(field.field)}</strong>
        {!isDetailField(field.field) &&
          field.field !== 'RECORD_ID' &&
          !lockedFields.includes(field.field) &&
          change.operation === 'update' && (
            <button
              disabled={busy}
              onClick={() =>
                void restore(event, 'field', `${fieldName(field.field)} in ${compoundLabel(change)} restored.`, {
                  recordId: change.record_id,
                  field: field.field,
                })
              }
            >
              Restore value
            </button>
          )}
      </div>
      <div className="audit-values">
        <div className="audit-value">
          <small>Before</small>
          <AuditValue field={field.field} value={field.before} />
        </div>
        <div className="audit-value">
          <small>After</small>
          <AuditValue field={field.field} value={field.after} />
        </div>
      </div>
    </div>
  );
  const recordActions = {
    delete: ['Recover record', 'recovered'],
    add: ['Undo addition', 'removed'],
    update: ['Restore record', 'restored'],
  } as const;
  return (
    <ReviewPopover
      anchor={anchor}
      title="Edit history"
      width={600}
      onClose={onClose}
      actions={
        <button
          type="button"
          className="review-text-button"
          disabled={loading || !filtered.length}
          onClick={download}
        >
          Export log
        </button>
      }
      className="review-history-popover"
    >
      <section
        className="audit-panel"
        onKeyDown={(event) => {
          if (event.key === 'Escape' && confirming && !busy) {
            event.preventDefault();
            event.stopPropagation();
            setConfirming(null);
          }
        }}
      >
        <div className="audit-filters">
          <input
            aria-label="Search edit history"
            placeholder="Search compound, field or value…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <select
            aria-label="Filter history by compound"
            value={record}
            onChange={(e) => setRecord(e.target.value)}
          >
            <option value="">All compounds</option>
            {[...records].map(([id, label]) => (
              <option key={id} value={id}>
                {label}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter history by change"
            value={operation}
            onChange={(event) => setOperation(event.target.value)}
          >
            <option value="">All changes</option>
            <option value="add">Added compounds</option>
            <option value="delete">Deleted compounds</option>
            <option value="update">Edited compounds</option>
            <option value="column_removed">Removed columns</option>
            <option value="column_added">Added columns</option>
          </select>
        </div>
        {error && (
          <p role="alert" className="audit-error">
            {error}
          </p>
        )}
        <div className="audit-timeline" aria-busy={loading}>
          {loading ? (
            <p>Loading history…</p>
          ) : !filtered.length ? (
            <div className="audit-empty">
              <p>
                {query || operation
                  ? 'No changes match these filters.'
                  : record
                    ? `No changes recorded for ${records.get(record) || 'this record'}.`
                    : 'No saved changes yet.'}
              </p>
              {record && (
                <button type="button" className="review-text-button" onClick={() => setRecord('')}>
                  Show all records
                </button>
              )}
            </div>
          ) : (
            filtered.slice(0, eventLimit).map((event) => {
              const operations = columnOperations(event);
              const changes = event.changes;
              return (
                <article key={event.revision}>
                  <div className="audit-event-title">
                    <time dateTime={event.saved_at}>
                      {new Date(
                        event.saved_at.endsWith('Z') ? event.saved_at : `${event.saved_at}Z`,
                      ).toLocaleString()}
                    </time>
                    <span
                      title={
                        event.actor?.kind === 'browser_session'
                          ? 'Browser session; account identity is not verified'
                          : undefined
                      }
                    >
                      {event.actor?.label || 'Author not recorded'}
                    </span>
                  </div>
                  <div className="audit-event-meta">
                    <span className="audit-event-summary">
                      {eventSummary(event)}
                      {event.restore_of && ` · Restored from ${event.restore_of.slice(0, 8)}`}
                    </span>
                    <code title={event.revision}>{event.revision.slice(0, 8)}</code>
                  </div>
                  {operations.map((item) => (
                    <div className="audit-column" key={`${item.kind}:${item.column}`}>
                      <div className="audit-column__row">
                        <span>
                          {item.kind === 'removed' ? 'Removed' : 'Added'} column <strong>{item.column}</strong>
                        </span>
                        <button
                          disabled={busy}
                          onClick={() =>
                            void restore(
                              event,
                              'column',
                              item.kind === 'removed' ? `Column ${item.column} restored.` : `Column ${item.column} removed.`,
                              { column: item.column },
                            )
                          }
                        >
                          {item.kind === 'removed' ? 'Restore column' : 'Remove column'}
                        </button>
                      </div>
                    </div>
                  ))}
                  {changes.length > 0 && (
                  <details
                    open={expanded.has(event.revision)}
                    onToggle={(e) => {
                      const isOpen = e.currentTarget.open;
                      setExpanded((previous) => {
                        const next = new Set(previous);
                        if (isOpen) next.add(event.revision);
                        else next.delete(event.revision);
                        return next;
                      });
                    }}
                  >
                    <summary>Review changes</summary>
                    {expanded.has(event.revision) && (
                      <>
                        {changes.slice(0, changeLimits[event.revision] || 100).map((change) => (
                          <div className="audit-record" key={change.record_id}>
                            <div className="audit-record-title">
                              <strong>{compoundLabel(change)}</strong>
                              <span>
                                {change.operation === 'update' &&
                                change.fields.every((field) => isDetailField(field.field))
                                  ? 'Source / review updated'
                                  : operationLabels[change.operation] || change.operation}
                              </span>
                              <button
                                disabled={busy}
                                onClick={() =>
                                  void restore(event, 'record', `Compound ${compoundLabel(change)} ${recordVerbs[change.operation]}.`, {
                                    recordId: change.record_id,
                                  })
                                }
                              >
                                {recordButtons[change.operation]}
                              </button>
                            </div>
                            {change.fields
                              .filter((field) => !isDetailField(field.field))
                              .map((field) => renderField(event, field, change))}
                            {change.fields.some((field) => isDetailField(field.field)) && (
                              <details className="audit-source-details">
                                <summary>Source and review details</summary>
                                {change.fields
                                  .filter((field) => isDetailField(field.field))
                                  .map((field) => renderField(event, field, change))}
                              </details>
                            )}
                          </div>
                        ))}
                        {changes.length > (changeLimits[event.revision] || 100) && (
                          <button
                            className="audit-show-more"
                            onClick={() =>
                              setChangeLimits((previous) => ({
                                ...previous,
                                [event.revision]: (previous[event.revision] || 100) + 100,
                              }))
                            }
                          >
                            Show 100 more compounds
                          </button>
                        )}
                      </>
                    )}
                  </details>
                  )}
                  <details className="audit-version-options">
                    <summary>Version options</summary>
                    <footer>
                      {confirming?.revision === event.revision ? (
                        <div className="audit-confirm" role="status">
                          <strong>
                            {confirming.side === 'before'
                              ? 'Replace all current records with the state before this change?'
                              : 'Replace all current records with this version?'}
                          </strong>
                          <p>The replaced records stay in history. A new history entry will be saved.</p>
                          <button
                            disabled={busy}
                            onClick={() => void restore(event, 'version', 'Version restored.', {}, confirming.side)}
                          >
                            {busy ? 'Restoring…' : 'Confirm restore'}
                          </button>
                          <button disabled={busy} onClick={() => setConfirming(null)}>
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <>
                          <button
                            disabled={busy}
                            onClick={() => setConfirming({ revision: event.revision, side: 'before' })}
                          >
                            Restore before this change
                          </button>
                          <button
                            disabled={busy}
                            onClick={() => setConfirming({ revision: event.revision, side: 'after' })}
                          >
                            Restore this version
                          </button>
                        </>
                      )}
                    </footer>
                  </details>
              </article>
              );
            })
          )}
          {filtered.length > eventLimit && (
            <button
              className="audit-show-more"
              onClick={() => setEventLimit((value) => value + 30)}
            >
              Show 30 more saves
            </button>
          )}
        </div>
      </section>
    </ReviewPopover>
  );
}
