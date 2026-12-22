import React from 'react';
import ReviewPopover from './ReviewPopover';
import { authorizeReview, recoverTask, requestRecoveryCode } from '../api/client';

export default function ReviewAccess({ taskId, readOnly, onUnlock, emailRecovery, recover, ready, launch }: {
  ready: boolean; launch: boolean;
  taskId?: string; emailRecovery?: boolean; recover?: boolean; readOnly: boolean; onUnlock: () => void;
}) {
  const [open, setOpen] = React.useState(false);
  const [error, setError] = React.useState('');
  const [busy, setBusy] = React.useState(false);
  const [byEmail, setByEmail] = React.useState(false);
  const [sent, setSent] = React.useState(false);
  React.useEffect(() => {
    if (recover && emailRecovery && readOnly) {
      setByEmail(true);
      setOpen(true);
    }
  }, [recover, emailRecovery, readOnly]);
  const send = async () => {
    if (!taskId) return;
    setBusy(true);
    setError('');
    try {
      await requestRecoveryCode(taskId);
      setSent(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not send a code.');
    } finally {
      setBusy(false);
    }
  };
  const anchor = React.useRef<HTMLButtonElement>(null);
  const label = readOnly ? 'Shared task · Read-only' : ready ? 'Editing enabled' : 'Task access granted';
  const close = () => {
    setOpen(false);
    setError('');
  };
  return <>
    <button type="button" ref={anchor} aria-label={launch ? 'Unlock task' : label} title={label} className={launch ? 'button--start' : 'review-command review-lock'} data-locked={readOnly}
      aria-expanded={open} aria-haspopup="dialog" onClick={() => open ? close() : setOpen(true)}>
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true">
        <rect x="5" y="10" width="14" height="11" rx="2.5" />
        <path d={readOnly ? 'M8 10V7a4 4 0 0 1 8 0v3' : 'M8 10V7a4 4 0 0 1 8 0'} />
        <path d="M12 14v3" />
      </svg>
      {launch && <span>Unlock task</span>}
    </button>
    {open && <ReviewPopover anchor={anchor.current} title={label} onClose={close} width={320}>
      {!readOnly ? <span>{ready ? 'You can edit and save changes to this task.' : 'You have access. Editing will be available when results are ready.'}</span> :
       !taskId ? <span>These results are read-only.</span> :
      <form className="review-access" onSubmit={async event => {
        event.preventDefault();
        if (byEmail) {
          if (!sent) return send();
          const code = String(new FormData(event.currentTarget).get('code'));
          setBusy(true);
          setError('');
          try {
            await recoverTask(taskId, code);
            close();
            onUnlock();
          } catch (err) {
            setError(err instanceof Error ? err.message : 'Could not verify the code.');
          } finally {
            setBusy(false);
          }
          return;
        }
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
        {byEmail ? <>
          <p>{sent ? 'Enter the code sent to the linked inbox.'
            : 'Send a code to the email address linked to this task.'}</p>
          {sent && <input autoFocus required name="code" inputMode="numeric" pattern="[0-9]{6}"
            maxLength={6} autoComplete="one-time-code" placeholder="6-digit code" aria-label="Recovery code" />}
          <button type="submit" disabled={busy}>{sent ? 'Unlock' : 'Send code'}</button>
          {sent && <button type="button" disabled={busy} onClick={send}>Resend</button>}
        </> : <>
          <input autoFocus required type="password" name="token" autoComplete="off" placeholder="Access token" aria-label="Access token" />
          <button disabled={busy} type="submit">Unlock</button>
        </>}
        {emailRecovery && <button type="button" className="review-access__switch" disabled={busy}
          onClick={() => { setByEmail(!byEmail); setError(''); }}>
          {byEmail ? 'Use access token' : 'Use email code'}
        </button>}
        {error && <span role="alert">{error}</span>}
      </form>}
    </ReviewPopover>}
  </>;
}
