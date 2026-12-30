import { useEffect, useState } from 'react';
import { fetchAssayContext, prepareAssayContext } from '../api/client';
import type { AssayContext } from '../types';

export type AssayContextState = { status: 'loading' | 'ready' | 'failed'; context: AssayContext[] };

const pending = new Map<string, Promise<AssayContext[]>>();
const controllers = new Map<string, AbortController>();
const interests = new Map<string, number>();
const states = new Map<string, AssayContextState>();
const listeners = new Set<() => void>();

const wait = (ms: number, signal: AbortSignal) => new Promise<void>((resolve, reject) => {
  const timer = window.setTimeout(resolve, ms);
  signal.addEventListener('abort', () => { window.clearTimeout(timer); reject(signal.reason); }, { once: true });
});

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
  const controller = new AbortController();
  const promise = fetchAssayContext(taskId)
    .then(saved => (saved.length ? saved : prepareAssayContext(taskId, wait, controller.signal)))
    .then(context => { publish(taskId, { status: 'ready', context }); return context; })
    .catch(() => {
      publish(taskId, { status: controller.signal.aborted ? 'loading' : 'failed', context: [] });
      return [] as AssayContext[];
    })
    .finally(() => { pending.delete(taskId); controllers.delete(taskId); });
  pending.set(taskId, promise);
  controllers.set(taskId, controller);
  return promise;
}

function release(taskId: string) {
  const count = (interests.get(taskId) ?? 1) - 1;
  if (count > 0) {
    interests.set(taskId, count);
    return;
  }
  interests.delete(taskId);
  controllers.get(taskId)?.abort();
}

export function useAssayContext(taskId: string | undefined): AssayContextState {
  const [, redraw] = useState(0);
  useEffect(() => {
    const notify = () => redraw(value => value + 1);
    listeners.add(notify);
    return () => { listeners.delete(notify); };
  }, []);
  useEffect(() => {
    if (!taskId) return;
    interests.set(taskId, (interests.get(taskId) ?? 0) + 1);
    if (!pending.has(taskId) && states.get(taskId)?.status !== 'ready') void request(taskId);
    return () => { release(taskId); };
  }, [taskId]);
  return (taskId && states.get(taskId)) || { status: 'loading', context: [] };
}
