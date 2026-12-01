import { useEffect, useState } from 'react';
import './harness-workflow.css';

const stages = [
  {
    name: 'Install',
    title: 'Connect the Harness',
    status: 'Connected',
    actions: ['Install the Harness', 'Register it in your coding agent', 'Check the connection'],
    description: 'Set up the connector and install the bci shortcut once.',
    anchor: 'harness-setup',
  },
  {
    name: 'Submit',
    title: 'Send a PDF to your agent',
    status: 'Queued',
    actions: ['Choose a local PDF', 'Tell the agent what to extract', 'Keep the task ID'],
    description: 'Start with the bci shortcut or describe the results you need in chat.',
    anchor: 'harness-run',
  },
  {
    name: 'Wait',
    title: 'Follow the same job',
    status: 'Waiting',
    actions: ['Check the plan in Jobs', 'Agent reads requested evidence', 'Resume with the same task ID'],
    description: 'The agent reads images and answers text requests in its own session.',
    anchor: 'harness-status',
  },
  {
    name: 'Finish',
    title: 'Open the finished result',
    status: 'Completed',
    actions: ['Review results beside the PDF', 'Check any flagged gaps', 'Download results or a workspace'],
    description: 'Use the Workbench link to inspect the evidence and export the result.',
    anchor: 'workspace-archives',
  },
] as const;

export default function HarnessWorkflow({ docs = false }: { docs?: boolean }) {
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const stage = stages[index];

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      if (index === stages.length - 1) setPlaying(false);
      else setIndex(index + 1);
    }, 4200);
    return () => window.clearTimeout(timer);
  }, [index, playing]);

  function select(next: number) {
    setPlaying(false);
    setIndex(next);
  }

  function togglePlayback() {
    if (!playing && index === stages.length - 1) setIndex(0);
    setPlaying(!playing);
  }

  return (
    <div className="harness-workflow" aria-label="Harness workflow preview">
      <div className="harness-workflow__header">
        <strong>Workflow preview</strong>
        <button type="button" className="harness-workflow__play" onClick={togglePlayback}>
          <span aria-hidden="true">{playing ? 'Ⅱ' : '▶'}</span> {playing ? 'Pause' : 'Play'}
        </button>
      </div>
      <div className="harness-workflow__stages" role="group" aria-label="Workflow stages">
        {stages.map(({ name }, step) => (
          <button type="button" key={name} aria-pressed={step === index} onClick={() => select(step)}>
            <span aria-hidden="true" />
            {name}
          </button>
        ))}
      </div>
      <div className="harness-workflow__scene" key={stage.name} aria-live={playing ? 'off' : 'polite'}>
        <div className="harness-workflow__title">
          <strong>{stage.title}</strong>
          <span className="harness-workflow__status" data-status={stage.status}>{stage.status}</span>
        </div>
        <ul className="harness-workflow__actions">
          {stage.actions.map((action, step) => <li key={action} style={{ animationDelay: `${step * 65}ms` }}>{action}</li>)}
        </ul>
        <p>{stage.description}</p>
        <a href={`${docs ? '' : '/docs'}#${stage.anchor}`}>Read this step <span aria-hidden="true">→</span></a>
      </div>
    </div>
  );
}
