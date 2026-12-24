import React from 'react';
import { getAgentConnections, linkAgentJobs, unlinkAgentJobs } from '../api/client';
import ReviewPopover from './ReviewPopover';

function Connections({ onChange }: { onChange: () => void }) {
  const [ids, setIds] = React.useState<string[]>([]);
  const [message, setMessage] = React.useState('');
  const [error, setError] = React.useState('');
  const [busy, setBusy] = React.useState(true);

  React.useEffect(() => {
    const controller = new AbortController();
    getAgentConnections(controller.signal)
      .then(setIds)
      .catch(() => {
        if (!controller.signal.aborted) setError('Could not load connections.');
      })
      .finally(() => {
        if (!controller.signal.aborted) setBusy(false);
      });
    return () => controller.abort();
  }, []);

  async function update(action: () => Promise<string[]>, success: string) {
    setBusy(true);
    setMessage('');
    setError('');
    try {
      setIds(await action());
      setMessage(success);
      onChange();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not update connections.');
    } finally {
      setBusy(false);
    }
  }

  return <>
    <form className="review-access" onSubmit={event => {
      event.preventDefault();
      const form = event.currentTarget;
      const code = String(new FormData(form).get('code')).trim();
      form.reset();
      void update(() => linkAgentJobs(code), 'Agent connected.');
    }}>
      <p>Ask your agent to run <code>pair_jobs</code>. Paste the one-time code within 5 minutes.</p>
      <input name="code" type="text" aria-label="Pairing code" placeholder="BCI-…" autoComplete="off"
        spellCheck={false} autoCapitalize="none" pattern="BCI-[A-Za-z0-9_\-]{24}" maxLength={28} required />
      <button type="submit" disabled={busy}>Connect</button>
      <p>This browser can list past and future jobs from that connection. Editing permissions stay the same.</p>
      {error && <p role="alert">{error}</p>}
      {message && <p role="status">{message}</p>}
    </form>
    {ids.map(id => (
      <div key={id} className="agent-connection">
        <code>{id}</code>
        <button type="button" disabled={busy} aria-label={`Disconnect ${id}`}
          onClick={() => void update(() => unlinkAgentJobs(id), 'Disconnected. Jobs are still saved.')}>
          Disconnect
        </button>
      </div>
    ))}
  </>;
}

export default function AgentJobs({ onChange }: { onChange: () => void }) {
  const anchor = React.useRef<HTMLButtonElement>(null);
  const [open, setOpen] = React.useState(false);
  return <>
    <button type="button" ref={anchor} className="verification-toggle" aria-expanded={open}
      aria-haspopup="dialog" onClick={() => setOpen(!open)}>
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
        strokeWidth="1.7" strokeLinecap="round" aria-hidden="true">
        <path d="m10 14 4-4m-5 1-3 3a4 4 0 0 0 6 6l3-3m0-4 3-3a4 4 0 0 0-6-6L9 7" />
      </svg>
      Agent jobs
    </button>
    {open && <ReviewPopover anchor={anchor.current} title="Agent jobs" className="agent-jobs"
      onClose={() => setOpen(false)}>
      <Connections onChange={onChange} />
    </ReviewPopover>}
  </>;
}
