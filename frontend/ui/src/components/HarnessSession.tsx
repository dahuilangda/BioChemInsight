import { useLayoutEffect, useRef, useState } from 'react';
import './harness-session.css';

const taskId = 'demo-841c';
const clients = [
  { id: 'codex', name: 'Codex', mark: '>_', prompt: '/bci ./sample.pdf' },
  { id: 'claude', name: 'Claude Code', mark: '✳', prompt: '/bci ./sample.pdf' },
  { id: 'workbuddy', name: 'WorkBuddy', mark: 'W', prompt: 'Extract structures and activity from sample.pdf.' },
] as const;

const stages = [
  {
    label: 'Connect',
    prompt: 'Can you connect to BioChemInsight?',
    tool: 'deployment_status',
    output: { pipeline: true },
    status: 'Connected',
    reply: 'Connected. Send a PDF to start extraction.',
  },
  {
    label: 'Extract',
    tool: 'start_full_pipeline',
    output: { task_id: taskId, status: 'pending' },
    status: 'Queued',
    reply: 'I submitted sample.pdf. You can use this task ID to pick up the run from another session.',
  },
  {
    label: 'Resume',
    prompt: `Continue task ${taskId} from my last session.`,
    tool: 'task_status',
    output: { task_id: taskId, status: 'awaiting_perception', pending: 3, next_action: 'perception_batch' },
    status: '3 requests waiting',
    reply: 'The run saved its place. I’ll read the three remaining source crops and submit the answers under the same task ID.',
  },
  {
    label: 'Review',
    prompt: 'Open the extracted records and their source evidence.',
    tool: 'download_task_result',
    output: { task_id: taskId, status: 'completed', file: 'sample-results.zip' },
    status: 'Completed',
    reply: 'The results are ready. Select any record in Workbench to see the original figure or table beside it.',
  },
] as const;

export default function HarnessSession({ exampleUrl, preview }: { exampleUrl: string; preview: string }) {
  const [clientIndex, setClientIndex] = useState(0);
  const [stepIndex, setStepIndex] = useState(0);
  const transcript = useRef<HTMLDivElement>(null);
  const client = clients[clientIndex];
  const nextStep = stages[stepIndex + 1];

  useLayoutEffect(() => {
    const box = transcript.current;
    if (box) box.scrollTop = box.scrollHeight;
  }, [clientIndex, stepIndex]);

  return (
    <div className="agent-demo">
      <div className="agent-demo__toolbar">
        <div className="agent-demo__clients" role="group" aria-label="Coding agent">
          {clients.map(({ name, mark }, index) => (
            <button key={name} type="button" aria-pressed={index === clientIndex}
              onClick={() => setClientIndex(index)}>
              <span aria-hidden="true">{mark}</span>{name}
            </button>
          ))}
        </div>
        <span className="agent-demo__caption">Interactive demo</span>
      </div>
      <div className="agent-demo__window" data-client={client.id}>
        <div className="agent-demo__titlebar">
          <strong><span aria-hidden="true">{client.mark}</span>{client.name}</strong>
          <span className="agent-demo__mcp"><i />BioChemInsight MCP</span>
        </div>
        <div className="agent-demo__transcript" ref={transcript} role="log" aria-label="Agent transcript" tabIndex={0}>
          {stages.slice(0, stepIndex + 1).map((step) => (
            <article className="agent-demo__turn" key={step.label}>
              <div className="agent-demo__prompt">
                <span aria-hidden="true">›</span>
                <p>{'prompt' in step ? step.prompt : client.prompt}</p>
              </div>
              <details className="agent-demo__tool">
                <summary>
                  <code>{step.tool}</code>
                  <span>{step.status}</span>
                </summary>
                <pre>{JSON.stringify(step.output, null, 2)}</pre>
              </details>
              <div className="agent-demo__reply">
                <span aria-hidden="true">{client.mark}</span>
                <p>{step.reply}</p>
              </div>
              {step.label === 'Review' && (
                <a className="agent-demo__result" href={exampleUrl}>
                  <img src={preview} width={44} height={44} alt="" loading="lazy" decoding="async" />
                  <span><strong>Tortozanthoxylamide</strong><small>Sample record and source figure</small></span>
                  <span>Open in Workbench ↗</span>
                </a>
              )}
            </article>
          ))}
        </div>
        <button className="agent-demo__send" type="button"
          onClick={() => setStepIndex(nextStep ? stepIndex + 1 : 0)}>
          {nextStep ? (
            <>
              <span>{'prompt' in nextStep ? nextStep.prompt : client.prompt}</span>
              <strong>Send <span aria-hidden="true">↵</span></strong>
            </>
          ) : (
            <><span>Replay session</span><strong aria-hidden="true">↺</strong></>
          )}
        </button>
      </div>
      <div className="agent-demo__stages" role="group" aria-label="Session stage">
        {stages.map(({ label }, index) => (
          <button key={label} type="button" aria-pressed={index === stepIndex}
            onClick={() => setStepIndex(index)}>
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}
