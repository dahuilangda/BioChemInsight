import { useId, useState } from 'react';
import './harness-session.css';

const clients = [
  { name: 'Codex', mark: '>_', accent: 'mint', prompt: '/bci ./sample.pdf' },
  { name: 'Claude Code', mark: '✳', accent: 'peach', prompt: '/bci ./sample.pdf' },
  { name: 'WorkBuddy', mark: 'W', accent: 'blue', prompt: 'Use BioChemInsight Harness to extract structures and activity from ./sample.pdf.' },
] as const;

const stages = [
  {
    label: 'Connect',
    prompt: 'Check my BioChemInsight Harness connection.',
    tool: 'deployment_status',
    output: { pipeline: true },
    reply: 'The pipeline is connected. Send a PDF from your working folder.',
    next: 'Submit sample PDF',
  },
  {
    label: 'Submit',
    tool: 'upload_pdf → start_full_pipeline',
    output: { task_id: 'demo-841c', status: 'pending' },
    reply: 'I submitted sample.pdf. Keep this task ID to check the run or pick it up in another session.',
    next: 'Check status',
  },
  {
    label: 'Resume',
    prompt: 'Continue task demo-841c from my previous session.',
    tool: 'task_status',
    output: { status: 'awaiting_perception', pending: 3, next_action: 'perception_batch' },
    reply: 'Three source-reading requests are waiting. I’ll load them and submit the answers under the same task ID.',
    next: 'View finished run',
  },
  {
    label: 'Review',
    prompt: 'Download the results and open the evidence in Workbench.',
    tool: 'task_status → download_task_result',
    output: { status: 'completed', file: 'sample-results.zip' },
    reply: 'The results ZIP is ready. In Workbench, select a record to see its source in the PDF.',
    next: 'Replay session',
  },
] as const;

export default function HarnessSession({ exampleUrl }: { exampleUrl: string }) {
  const [clientIndex, setClientIndex] = useState(0);
  const [stepIndex, setStepIndex] = useState(0);
  const id = useId();
  const client = clients[clientIndex];
  const step = stages[stepIndex];
  const isReview = stepIndex === stages.length - 1;
  const prompt = 'prompt' in step ? step.prompt : client.prompt;

  return (
    <div className="agent-demo" data-accent={client.accent}>
      <div className="agent-demo__header">
        <strong>Agent session</strong>
        <span>Interactive demo</span>
      </div>
      <div className="agent-demo__clients" role="group" aria-label="Coding agent">
        {clients.map(({ name, mark }, index) => (
          <button key={name} type="button" aria-pressed={index === clientIndex}
            onClick={() => setClientIndex(index)}>
            <span aria-hidden="true">{mark}</span> {name}
          </button>
        ))}
      </div>
      <div className="agent-demo__stages" role="group" aria-label="Session stage">
        {stages.map(({ label }, index) => (
          <button key={label} type="button" aria-pressed={index === stepIndex}
            onClick={() => setStepIndex(index)}>
            {label}
          </button>
        ))}
      </div>
      <section className="agent-demo__transcript" aria-label={`${client.name} · ${step.label}`} aria-live="polite">
        <div className="agent-demo__prompt">
          <span>You</span>
          <p>{prompt}</p>
        </div>
        <div className="agent-demo__reply">
          <strong><span aria-hidden="true">{client.mark}</span> {client.name}</strong>
          <p>{step.reply}</p>
        </div>
        <details className="agent-demo__tool" key={step.label}>
          <summary><code>{step.tool}</code><span>Tool output</span></summary>
          <pre>{JSON.stringify(step.output, null, 2)}</pre>
        </details>
      </section>
      <div className="agent-demo__footer">
        <span id={id}>{stepIndex + 1} of {stages.length}</span>
        {isReview && <a href={exampleUrl}>Open sample result <span aria-hidden="true">↗</span></a>}
        <button type="button" aria-describedby={id}
          onClick={() => setStepIndex((stepIndex + 1) % stages.length)}>
          {step.next} <span aria-hidden="true">{isReview ? '↺' : '→'}</span>
        </button>
      </div>
    </div>
  );
}
