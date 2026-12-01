import { useEffect, useRef } from 'react';

export function useVisiblePolling(
  key: string | null,
  run: (signal: AbortSignal) => Promise<unknown>,
  interval: () => number | null,
  immediate = true,
): void {
  const latest = useRef({ run, interval });
  latest.current = { run, interval };

  useEffect(() => {
    if (key === null) return;
    let stopped = false;
    let timer: number | undefined;
    let request: AbortController | undefined;
    let refreshOnFinish = false;

    const schedule = () => {
      const delay = latest.current.interval();
      if (!stopped && !document.hidden && delay !== null) {
        timer = window.setTimeout(refresh, delay);
      }
    };

    const refresh = () => {
      window.clearTimeout(timer);
      if (stopped || document.hidden) return;
      if (request) {
        refreshOnFinish = true;
        return;
      }
      const controller = new AbortController();
      request = controller;
      void latest.current.run(controller.signal).finally(() => {
        request = undefined;
        if (stopped || document.hidden) return;
        if (refreshOnFinish) {
          refreshOnFinish = false;
          refresh();
        } else {
          schedule();
        }
      });
    };

    const onVisibility = () => {
      window.clearTimeout(timer);
      if (document.hidden) {
        refreshOnFinish = false;
        request?.abort();
      } else {
        refresh();
      }
    };

    document.addEventListener('visibilitychange', onVisibility);
    if (immediate) refresh();
    else schedule();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
      request?.abort();
      document.removeEventListener('visibilitychange', onVisibility);
    };
  }, [key, immediate]);
}
