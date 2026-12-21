import React from 'react';
import { authorizeReview } from '../api/client';

export default function ReviewAccess({ taskId, privateTask, onUnlock }: {
  taskId: string; privateTask: boolean; onUnlock: () => void;
}) {
  const [open, setOpen] = React.useState(false);
  const [error, setError] = React.useState('');
  const [busy, setBusy] = React.useState(false);
  return <div className="review-example-note">
    <strong>Shared task</strong><span>Read-only</span>
    {!privateTask ? <span>Open in the browser that created this task to edit.</span> :
      !open ? <button type="button" className="review-source-link" onClick={() => setOpen(true)}>Edit with token</button> :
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
        <button disabled={busy} type="button" onClick={() => { setOpen(false); setError(''); }}>Cancel</button>
        {error && <span role="alert">{error}</span>}
      </form>}
  </div>;
}
