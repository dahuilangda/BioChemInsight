import { useLayoutEffect, useRef, useState } from 'react';
import './harness-workflow.css';

const turns = [
  {
    prompt: 'Install BioChemInsight Harness and connect it to the Workbench.',
    tool: 'deployment_status',
    output: [['pipeline', 'true'], ['connected', 'true']],
    explanation: 'These fields confirm that your agent can reach BioChemInsight. You can now submit a PDF.',
    guide: 'Set up the connector',
    anchor: 'harness-setup',
  },
  {
    prompt: '/bci ./paper.pdf',
    tool: 'start_full_pipeline',
    output: [['task_id', '<task_id>'], ['status', 'pending']],
    explanation: 'The task is queued. Keep its ID to check progress in the agent or open the task in Jobs.',
    guide: 'Submit a PDF',
    anchor: 'harness-run',
  },
  {
    prompt: 'Check the task and continue from where it stopped.',
    tool: 'task_status',
    output: [['status', 'awaiting_perception'], ['next_action', 'perception_batch']],
    explanation: 'Workbench shows Waiting. The agent loads the outstanding requests with perception_batch and submits its answers with perception_answers, using the same task ID.',
    guide: 'Check or resume a task',
    anchor: 'harness-status',
  },
  {
    prompt: 'Open the finished result in the Workbench.',
    tool: 'task_status',
    output: [['status', 'completed'], ['next_action', 'download_task_result']],
    explanation: 'The agent can download the results ZIP and provide the Workbench link. In Review, you can check results against the PDF and export a .bci archive.',
    guide: 'Save a workspace archive',
    anchor: 'workspace-archives',
  },
] as const;

const continuation = ['Submit a PDF', 'Follow the task', 'Open the result', 'Start again'];

export default function HarnessWorkflow() {
  const [index, setIndex] = useState(0);
  const transcript = useRef<HTMLDivElement>(null);
  const latestTurn = useRef<HTMLElement>(null);

  useLayoutEffect(() => {
    if (transcript.current && latestTurn.current) {
      transcript.current.scrollTop = latestTurn.current.offsetTop;
    }
  }, [index]);

  return (
    <div className="harness-session">
      <div className="harness-session__bar">
        <strong>Example session</strong>
        <span>Selected tool output</span>
      </div>
      <div className="harness-session__body" ref={transcript} aria-label="Example conversation" tabIndex={0}>
        {turns.slice(0, index + 1).map((turn, step) => (
          <article className="harness-session__conversation" key={turn.tool + turn.prompt}
            ref={step === index ? latestTurn : undefined}>
            <div className="harness-session__prompt">
              <span>You</span>
              {step === 1 ? <code>{turn.prompt}</code> : <p>{turn.prompt}</p>}
            </div>
            <div className="harness-session__reply">
              <div className="harness-session__output">
                <code>{turn.tool}</code>
                <dl>
                  {turn.output.map(([field, value]) => (
                    <div key={field}><dt><code>{field}</code></dt><dd><code>{value}</code></dd></div>
                  ))}
                </dl>
              </div>
              <p>{turn.explanation}</p>
              <a href={`#${turn.anchor}`}>{turn.guide}</a>
            </div>
          </article>
        ))}
      </div>
      <div className="harness-session__footer">
        <span aria-live="polite">{index + 1} of {turns.length}</span>
        <button type="button" onClick={() => setIndex((index + 1) % turns.length)}>
          {continuation[index]} <span aria-hidden="true">→</span>
        </button>
      </div>
    </div>
  );
}
