import { useEffect, useState } from 'react';
import { fetchTask } from '../api/client';
import type { TaskStatus } from '../types';

export function formatDuration(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  if (whole < 60) return `${whole}s`;
  const minutes = Math.floor(whole / 60);
  if (minutes < 60) return `${minutes}m ${whole % 60}s`;
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}

export default function JobExecution({ job }: { job: TaskStatus }) {
  const [open, setOpen] = useState(false);
  const [detail, setDetail] = useState<TaskStatus | null>(null);
  const [error, setError] = useState(false);
  const active = job.status === 'pending' || job.status === 'running' || job.status === 'awaiting_perception';

  useEffect(() => {
    if (!open) return;
    let canceled = false;
    let timer: number | undefined;
    const refresh = async () => {
      try {
        if (!document.hidden) {
          const next = await fetchTask(job.task_id);
          if (!canceled) {
            setDetail(next);
            setError(false);
          }
        }
      } catch {
        if (!canceled) setError(true);
      } finally {
        if (!canceled && active) timer = window.setTimeout(refresh, 4000);
      }
    };
    void refresh();
    return () => {
      canceled = true;
      window.clearTimeout(timer);
    };
  }, [active, job.status, job.task_id, open]);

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
                  <span>{step.name}<small>{step.status.split('_').join(' ')}{step.attempts > 1 && ` · ${step.attempts} attempts`}</small></span>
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
