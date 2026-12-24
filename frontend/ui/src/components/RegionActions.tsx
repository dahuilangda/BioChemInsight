import React from 'react';

interface Props {
  viewport: React.RefObject<HTMLDivElement>;
  release?: { x: number; y: number };
  children: React.ReactNode;
}

export default function RegionActions({ viewport, release, children }: Props) {
  const panel = React.useRef<HTMLDivElement>(null);

  React.useLayoutEffect(() => {
    const root = viewport.current;
    const element = panel.current;
    const pane = element?.parentElement;
    if (!root || !element || !pane) return;
    const box = root.querySelector<HTMLElement>('.pdf-region-box');
    const initial = box?.getBoundingClientRect();
    const fromLeft = release && initial && release.x < initial.left + initial.width / 2;
    const fromTop = release && initial && release.y < initial.top + initial.height / 2;
    const place = () => {
      const area = root.getBoundingClientRect();
      const origin = pane.getBoundingClientRect();
      const margin = 10;
      const left = area.left + margin;
      const top = area.top + margin;
      const bottom = area.top + root.clientHeight - margin;
      const right = area.left + root.clientWidth - margin;
      element.style.maxHeight = Math.max(0, bottom - top) + 'px';
      element.style.maxWidth = Math.max(0, right - left) + 'px';
      const { width, height } = element.getBoundingClientRect();
      const rect = box?.getBoundingClientRect();
      let x = (left + right - width) / 2;
      let y = bottom - height;
      if (rect) {
        const below = rect.bottom + margin;
        const above = rect.top - margin - height;
        x = (fromLeft ? rect.left : rect.right) - width / 2;
        if (fromTop && above >= top) y = above;
        else if (below + height <= bottom) y = below;
        else if (above >= top) y = above;
        else if (rect.right + margin + width <= right || rect.left - margin - width >= left) {
          x = rect.right + margin + width <= right ? rect.right + margin : rect.left - margin - width;
          y = fromTop ? rect.top : rect.bottom - height;
        } else if (rect.top - top > bottom - rect.bottom) y = top;
      }
      element.style.left = Math.round(Math.max(left, Math.min(right - width, x)) - origin.left - pane.clientLeft) + 'px';
      const panelTop = Math.max(top, Math.min(bottom - height, y));
      const anchorBottom = rect && panelTop + height <= rect.top;
      element.style.top = anchorBottom ? 'auto' : Math.round(panelTop - origin.top - pane.clientTop) + 'px';
      element.style.bottom = anchorBottom ? Math.round(origin.bottom - pane.clientTop - panelTop - height) + 'px' : 'auto';
    };
    const observer = new ResizeObserver(place);
    observer.observe(root);
    observer.observe(element);
    if (box) observer.observe(box);
    root.addEventListener('scroll', place, { passive: true });
    place();
    return () => {
      observer.disconnect();
      root.removeEventListener('scroll', place);
    };
  }, [viewport, release]);

  return <div className="region-actions" ref={panel}>{children}</div>;
}
