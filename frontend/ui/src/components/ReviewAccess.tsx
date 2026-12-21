import React from 'react';
import ReviewPopover from './ReviewPopover';
import { authorizeReview } from '../api/client';

export default function ReviewAccess({ taskId, readOnly, onUnlock }: {
  taskId?: string; readOnly: boolean; onUnlock: () => void;
}) {
  const [open, setOpen] = React.useState(false);
  const [error, setError] = React.useState('');
  const [busy, setBusy] = React.useState(false);
  const anchor = React.useRef<HTMLButtonElement>(null);
  const label = readOnly ? 'Shared task · Read-only' : 'Editing enabled';
  const close = () => {
    setOpen(false);
    setError('');
  };
  return <>
    <button type="button" ref={anchor} aria-label={label} title={label} className="review-command review-lock" data-locked={readOnly}
      aria-expanded={open} aria-haspopup="dialog" onClick={() => open ? close() : setOpen(true)}>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
        <rect x="5" y="10" width="14" height="11" rx="2.5" />
        <path d={readOnly ? 'M8 10V7a4 4 0 0 1 8 0v3' : 'M8 10V7a4 4 0 0 1 8 0'} />
        <path d="M12 14v3" />
      </svg>
    </button>
    {open && <ReviewPopover anchor={anchor.current} title={label} onClose={close} width={320}>
      {!readOnly ? <span>You can edit and save changes to this task.</span> :
       !taskId ? <span>These results are read-only.</span> :
      <form className="review-access" onSubmit={async event => {
        event.preventDefault();
        const input = event.currentTarget.elements.namedItem('token') as HTMLInputElement;
        const token = input.value.trim().replace(/^Bearer\s+/i, '');
        input.value = '';
        setBusy(true);
        setError('');
        try {
          if (await authorizeReview(taskId, token)) { close(); onUnlock(); }
          else setError('This token does not grant write access to this task.');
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
