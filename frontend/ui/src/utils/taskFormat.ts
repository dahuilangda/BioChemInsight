import type { TaskStatus } from '../types';

export function formatDuration(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  if (whole < 60) return `${whole}s`;
  const minutes = Math.floor(whole / 60);
  if (minutes < 60) return `${minutes}m ${whole % 60}s`;
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}

export function formatTaskState(status: string): string {
  switch (status) {
    case 'awaiting_perception': return 'Waiting';
    case 'pending': return 'Queued';
    case 'timed_out': return 'Timed out';
    default: return status.charAt(0).toUpperCase() + status.slice(1);
  }
}

export function isTaskInFlight(task: TaskStatus | null): boolean {
  return Boolean(task && (task.status === 'running' || task.status === 'pending' || task.status === 'awaiting_perception'));
}

export function isTaskTerminal(task: TaskStatus | null): boolean {
  return Boolean(task && (task.status === 'completed' || task.status === 'failed' || task.status === 'canceled' || task.status === 'deleted'));
}
