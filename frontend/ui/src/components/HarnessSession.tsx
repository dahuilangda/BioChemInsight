import { useLayoutEffect, useRef, useState } from 'react';
import './harness-session.css';

const taskId = 'demo-841c';
const states = [
  { status: 'Ready', action: 'Run sample PDF' },
  { status: 'Waiting for agent', action: 'Resume task' },
  { status: 'Complete', action: 'Replay' },
] as const;

const turns = [
  {
    prompt: 'Use BioChemInsight Harness to extract structures and measurements from ./sample.pdf. Keep the source pages, flag anything you can’t verify, and send me the results ZIP and Workbench link.',
    tool: 'task_status',
    status: '3 page requests pending',
    output: {
      task_id: taskId,
      status: 'awaiting_perception',
      awaiting_perception: { pending: 3 },
      next_action: 'perception_batch',
    },
    reply: `Three page requests are waiting. If you close this session, use task ${taskId} to continue in a new one.`,
  },
  {
    prompt: `Check task ${taskId} with BioChemInsight Harness. Follow next_action using the same task ID.`,
    tool: 'download_task_result',
    status: 'ZIP saved',
    output: `./${taskId}.zip`,
    reply: `I answered the remaining requests and saved ${taskId}.zip. Open compound 1 in Workbench to check the structure and measurements against the source.`,
  },
] as const;

export default function HarnessSession({ exampleUrl, preview, pdfUrl }: {
  exampleUrl: string;
  preview: string;
  pdfUrl: string;
}) {
  const [step, setStep] = useState(0);
  const transcript = useRef<HTMLDivElement>(null);
  const current = states[step];
  const complete = step === states.length - 1;

  useLayoutEffect(() => {
    const box = transcript.current;
    if (box) box.scrollTop = box.scrollHeight;
  }, [step]);

  return (
    <section className="agent-demo" aria-label="Sample Harness session">
      <header className="agent-demo__header">
        <strong>Sample session</strong>
        <span className="agent-demo__status" role="status">{current.status}</span>
      </header>
      <div className="agent-demo__transcript" ref={transcript} role="log" aria-label="Sample conversation" tabIndex={0}>
        {turns.slice(0, Math.max(1, step)).map((turn, index) => (
          <article className="agent-demo__turn" key={turn.prompt}>
            {step === 0 && (
              <a className="agent-demo__file" href={pdfUrl} target="_blank" rel="noreferrer">
                <span aria-hidden="true">PDF</span>
                <span><strong>sample.pdf</strong><small>Molbank M1070</small></span>
                <span>Open PDF ↗</span>
              </a>
            )}
            <div className="agent-demo__message agent-demo__message--user">
              <strong>You</strong>
              <p>{turn.prompt}</p>
            </div>
            {step > index && (
              <div className="agent-demo__message">
                <strong>Agent</strong>
                <p>{turn.reply}</p>
                <details className="agent-demo__tool">
                  <summary><span>{turn.status}</span><code>{turn.tool}</code></summary>
                  <pre>{JSON.stringify(turn.output, null, 2)}</pre>
                </details>
              </div>
            )}
            {index === 1 && (
              <a className="agent-demo__result" href={exampleUrl}>
                <img src={preview} width={56} height={56} alt="" loading="lazy" decoding="async" />
                <span><strong>Tortozanthoxylamide</strong><small>Compound 1 · Source figure and measurements</small></span>
                <span>Open in Workbench ↗</span>
              </a>
            )}
          </article>
        ))}
      </div>
      <footer className="agent-demo__footer">
        {step > 0 && <span>Task <code>{taskId}</code></span>}
        <button type="button" onClick={() => setStep(complete ? 0 : step + 1)}>
          {current.action}<span aria-hidden="true">{complete ? '↺' : '→'}</span>
        </button>
      </footer>
    </section>
  );
}
