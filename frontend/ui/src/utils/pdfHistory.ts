import React from 'react';
import type { PdfTarget } from '../components/PdfPane';
import { useEventCallback } from './useEventCallback';

export type PdfAnchor = { page: number; fraction: number };
export type PdfLocation = PdfAnchor & {
  left: number;
  zoom: number | 'fit';
  rect?: PdfTarget['rect'];
};

export function pageAtCenter(pages: Map<number, HTMLDivElement>, center: number): PdfAnchor | null {
  let anchor: PdfAnchor | null = null;
  for (const [page, element] of pages) {
    const top = element.offsetTop;
    if (top > center && anchor) break;
    anchor = { page, fraction: (center - top) / Math.max(1, element.offsetHeight) };
  }
  return anchor;
}

type Direction = 'back' | 'forward';
type History = Record<Direction, PdfLocation[]>;
const empty: History = { back: [], forward: [] };

export function usePdfHistory(
  pdfId: string,
  enabled: boolean,
  read: () => PdfLocation | null,
  restore: (location: PdfLocation) => void,
) {
  const [history, setHistory] = React.useState(empty);
  const lastRequest = React.useRef<number>();
  React.useLayoutEffect(() => {
    lastRequest.current = undefined;
    setHistory(empty);
  }, [pdfId]);

  const remember = useEventCallback((request: number) => {
    if (request === lastRequest.current) return;
    const location = read();
    if (!location) return;
    lastRequest.current = request;
    setHistory(previous => ({ back: [...previous.back.slice(-49), location], forward: [] }));
  });

  const go = useEventCallback((direction: Direction) => {
    const destination = history[direction].at(-1);
    if (!enabled) return false;
    const current = read();
    if (!current) return false;
    if (!destination) return Boolean(history.back.length || history.forward.length);
    const opposite = direction === 'back' ? 'forward' : 'back';
    setHistory({
      ...history,
      [direction]: history[direction].slice(0, -1),
      [opposite]: [...history[opposite], current],
    });
    restore(destination);
    return true;
  });

  React.useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.isComposing || event.defaultPrevented) return;
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
      if (event.target instanceof Element && event.target.closest('input,textarea,select,[contenteditable]:not([contenteditable=false]),th,[role=menu],[role=dialog]')) return;
      if (document.querySelector('[aria-modal=true]')) return;
      if (go(event.key === 'ArrowLeft' ? 'back' : 'forward')) event.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go]);

  return { back: history.back.at(-1), forward: history.forward.at(-1), remember, go };
}
