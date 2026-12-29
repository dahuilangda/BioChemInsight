import { useEffect, useState } from 'react';
import { fetchAssayContext, prepareAssayContext } from '../api/client';
import type { AssayContext } from '../types';

export type AssayContextState = { status: 'loading' | 'ready' | 'failed'; context: AssayContext[] };

const pending = new Map<string, Promise<AssayContext[]>>();
const states = new Map<string, AssayContextState>();
const listeners = new Set<() => void>();

const publish = (taskId: string, state: AssayContextState) => {
  states.set(taskId, state);
  listeners.forEach(notify => notify());
};

export function seedAssayContext(taskId: string, context: AssayContext[] | undefined) {
  if (!taskId || !context?.length) return;
  publish(taskId, { status: 'ready', context });
}

function request(taskId: string) {
  const running = pending.get(taskId);
  if (running) return running;
  publish(taskId, { status: 'loading', context: states.get(taskId)?.context ?? [] });
  const promise = fetchAssayContext(taskId)
    .then(saved => (saved.length ? saved : prepareAssayContext(taskId, ms => new Promise(resolve => window.setTimeout(resolve, ms)))))
    .then(context => { publish(taskId, { status: 'ready', context }); return context; })
    .catch(() => { publish(taskId, { status: 'failed', context: [] }); return [] as AssayContext[]; })
    .finally(() => { pending.delete(taskId); });
  pending.set(taskId, promise);
  return promise;
}

export function useAssayContext(taskId: string | undefined): AssayContextState {
  const [, redraw] = useState(0);
  useEffect(() => {
    const notify = () => redraw(value => value + 1);
    listeners.add(notify);
    return () => { listeners.delete(notify); };
  }, []);
  useEffect(() => {
    if (taskId && !pending.has(taskId) && states.get(taskId)?.status !== 'ready') void request(taskId);
  }, [taskId]);
  return (taskId && states.get(taskId)) || { status: 'loading', context: [] };
}
