import { useState } from 'react';
import { useVisiblePolling } from '../utils/useVisiblePolling';
import { formatDuration, formatTaskState } from '../utils/taskFormat';
import { fetchTask } from '../api/client';
import type { TaskStatus } from '../types';


export default function JobExecution({ job }: { job: TaskStatus }) {
  const [open, setOpen] = useState(false);
  const [detail, setDetail] = useState<TaskStatus | null>(null);
  const [error, setError] = useState(false);
  const active = job.status === 'pending' || job.status === 'running' || job.status === 'awaiting_perception';

  useVisiblePolling(open ? `${job.task_id}:${job.status}` : null, async (signal) => {
    try {
      const next = await fetchTask(job.task_id, signal);
      if (!signal.aborted) {
        setDetail(next);
        setError(false);
      }
    } catch {
      if (!signal.aborted) setError(true);
    }
  }, () => active ? 6000 : null);

  const execution = detail?.execution;
  const usage = execution?.usage;
  return (
    <details className="job-execution" onToggle={event => setOpen(event.currentTarget.open)}>
      <summary>Execution details</summary>
      {error && <p role="status">Could not refresh execution details.</p>}
      {!error && open && !detail && <p>Loading execution details…</p>}
      {detail && execution && (
        <>
          {execution.plan.length > 0 && <ol className="job-execution__plan">{execution.plan.map(step => <li key={step}>{step}</li>)}</ol>}
          <div className="job-execution__metrics">
            {detail.elapsed_seconds != null && <span>Elapsed <strong>{formatDuration(detail.elapsed_seconds)}</strong></span>}
            {detail.estimated_remaining_seconds != null && <span>Estimated remaining <strong>{formatDuration(detail.estimated_remaining_seconds)}</strong></span>}
            {Object.entries(execution.result_counts).map(([name, count]) => (
              <span key={name}><strong>{count.toLocaleString()}</strong> {name.split('_').join(' ')}</span>
            ))}
            {detail.params.perception_provider === 'agent' && (
              <>
                {usage?.answered_requests != null && <span><strong>{usage.answered_requests.toLocaleString()}</strong> requests answered</span>}
                <span>{usage?.agent_tokens == null ? 'Agent tokens unavailable' : `${usage.agent_tokens.toLocaleString()} agent tokens`}</span>
              </>
            )}
            {usage?.deployment_tokens != null && (
              <span><strong>{usage.deployment_tokens.toLocaleString()}</strong> reported tokens · {usage.deployment_token_calls}/{usage.deployment_calls} calls</span>
            )}
          </div>
          {execution.steps.length > 0 && (
            <ul className="job-execution__steps">
              {execution.steps.map(step => (
                <li key={step.name}>
                  <span>{step.name}<small>{formatTaskState(step.status)}{step.attempts > 1 && ` · ${step.attempts} attempts`}</small></span>
                  <strong>{step.elapsed_ms == null ? '—' : formatDuration(step.elapsed_ms / 1000)}</strong>
                </li>
              ))}
            </ul>
          )}
        </>
      )}
    </details>
  );
}
