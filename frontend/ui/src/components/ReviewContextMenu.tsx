import React from 'react';
import { createPortal } from 'react-dom';
import './ReviewContextMenu.css';

export type MenuAction = { label: string; run: () => void; danger?: boolean };
export type ReviewMenu = { anchor?: Element; label?: string; x: number; y: number; groups: MenuAction[][] };

export default function ReviewContextMenu({ menu, close }: { menu: ReviewMenu; close: () => void }) {
  const ref = React.useRef<HTMLDivElement>(null);
  React.useLayoutEffect(() => {
    const element = ref.current!;
    const previous = document.activeElement;
    const { width, height } = element.getBoundingClientRect();
    element.style.left = Math.max(8, Math.min(menu.x, window.innerWidth - width - 8)) + 'px';
    element.style.top = Math.max(8, Math.min(menu.y, window.innerHeight - height - 8)) + 'px';
    element.querySelector('button')?.focus({ preventScroll: true });
    const outside = (event: Event) => {
      if (!element.contains(event.target as Node)) close();
    };
    const onScroll = (event: Event) => {
      if (!menu.anchor || (event.target instanceof Node && event.target.contains(menu.anchor))) outside(event);
    };
    const dismiss = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        close();
        if (previous instanceof HTMLElement) previous.focus({ preventScroll: true });
      }
    };
    document.addEventListener('pointerdown', outside, true);
    document.addEventListener('scroll', onScroll, true);
    document.addEventListener('focusin', outside);
    document.addEventListener('keydown', dismiss, true);
    window.addEventListener('resize', close);
    return () => {
      document.removeEventListener('pointerdown', outside, true);
      document.removeEventListener('scroll', onScroll, true);
      document.removeEventListener('focusin', outside);
      document.removeEventListener('keydown', dismiss, true);
      window.removeEventListener('resize', close);
    };
  }, [menu, close]);

  return createPortal(
    <div className="review-context-menu" role="menu" aria-label={menu.label || 'Table actions'} ref={ref}
      onContextMenu={event => event.preventDefault()}
      onKeyDown={event => {
        event.stopPropagation();
        const items = Array.from(ref.current!.querySelectorAll('button'));
        const index = items.indexOf(document.activeElement as HTMLButtonElement);
        const next = { ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: items.length - 1 }[event.key];
        if (next === undefined) return;
        event.preventDefault();
        items[(next + items.length) % items.length].focus();
      }}>
      {menu.groups.map(group => <div key={group[0].label} role="group">
        {group.map(({ label, run, danger }) => <button type="button" key={label} role="menuitem" tabIndex={-1} className={danger ? 'danger' : undefined}
          onClick={() => { close(); run(); }}>{label}</button>)}
      </div>)}
    </div>,
    document.fullscreenElement ?? document.body,
  );
}
