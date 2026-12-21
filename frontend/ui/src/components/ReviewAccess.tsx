import React from 'react';
import ReviewPopover from './ReviewPopover';
import { authorizeReview } from '../api/client';

export default function ReviewAccess({ taskId, privateTask, onUnlock }: {
  taskId: string; privateTask: boolean; onUnlock: () => void;
}) {
  const [open, setOpen] = React.useState(false);
  const [error, setError] = React.useState('');
  const [busy, setBusy] = React.useState(false);
  const anchor = React.useRef<HTMLButtonElement>(null);
  const label = privateTask ? 'Read-only · Edit with token' : 'Shared task · Read-only';
  const close = () => {
    setOpen(false);
    setError('');
  };
  return <>
    <button type="button" ref={anchor} aria-label={label} title={label} className="review-command review-lock"
      aria-expanded={open} aria-haspopup="dialog" onClick={() => open ? close() : setOpen(true)}>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
        <rect x="5" y="10" width="14" height="11" rx="2.5" />
        <path d="M8 10V7a4 4 0 0 1 8 0v3M12 14v3" />
      </svg>
    </button>
    {open && <ReviewPopover anchor={anchor.current} title="Shared task · Read-only" onClose={close} width={320}>
      {!privateTask ? <span>Open in the browser that created this task to edit.</span> :
      <form className="review-access" onSubmit={async event => {
        event.preventDefault();
        const input = event.currentTarget.elements.namedItem('token') as HTMLInputElement;
        const token = input.value.trim().replace(/^Bearer\s+/i, '');
        input.value = '';
        setBusy(true);
        setError('');
        try {
          if (await authorizeReview(taskId, token)) onUnlock();
          else setError('Use the connection token that created this task.');
        } catch {
          setError('Could not verify the token. Try again.');
        } finally {
          setBusy(false);
        }
      }}>
        <input autoFocus required type="password" name="token" autoComplete="off" placeholder="Connection token" aria-label="Connection token" />
        <button disabled={busy} type="submit">Unlock</button>
        {error && <span role="alert">{error}</span>}
      </form>}
    </ReviewPopover>}
  </>;
}
