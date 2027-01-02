import type { TaskStatus } from '../types';
import { isTaskInFlight } from '../utils/taskFormat';

export default function TaskStatusBar({ label, task }: { label: string; task: TaskStatus | null }) {
  if (!task || !isTaskInFlight(task)) return null;
  return (
    <div className="selector-status" role="status">
      <span>{label}: {task.message || task.status}</span>
      {task.status !== 'awaiting_perception' && (
        <div className="progress-bar slim">
          <span style={{ width: `${Math.round(task.progress * 100)}%` }} />
        </div>
      )}
    </div>
  );
}
