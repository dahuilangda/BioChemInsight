import { useState } from 'react';
import './harness-workflow.css';

const scenes = [
  {
    name: 'Install',
    command: 'Install BioChemInsight Harness and connect it to the Workbench.',
    reply: 'I’ll register the connector, install the shortcut, and check the connection.',
    events: [['Setup', 'Harness registered in this agent'], ['Shortcut', 'bci installed'], ['deployment_status', 'Pipeline connected']],
    summary: 'Ready. Send a PDF with the bci shortcut or describe what you want to extract.',
    anchor: 'harness-setup',
  },
  {
    name: 'Submit',
    command: '/bci ./paper.pdf',
    reply: 'I’ll upload the PDF, extract the structures and measurements, and keep their source pages.',
    events: [['Source', 'paper.pdf uploaded'], ['Extraction', 'Task created · queued']],
    summary: 'The job is in Workbench under Jobs. I’ll follow this task through completion.',
    anchor: 'harness-run',
  },
  {
    name: 'Wait',
    command: 'Check the job and continue from where it stopped.',
    reply: 'The job is waiting for evidence review. I’ll read the requested page images and answer the text requests here.',
    events: [['task_status', 'Waiting · review requests pending'], ['Evidence review', 'Answers sent to the same task'], ['task_status', 'Running · extraction resumed']],
    summary: 'Keep the task ID if you need to continue from another session.',
    anchor: 'harness-status',
  },
  {
    name: 'Finish',
    command: 'Open the result and save a copy of the workspace.',
    reply: 'Extraction is complete. You can inspect the results beside the source PDF.',
    events: [['open_review_workspace', 'Workbench link ready'], ['download_task_workspace', 'Workspace saved as .bci']],
    summary: 'Open the Workbench link to check flagged records and their source pages.',
    anchor: 'workspace-archives',
  },
] as const;

export default function HarnessWorkflow() {
  const [index, setIndex] = useState(0);
  const scene = scenes[index];

  return (
    <div className="harness-session" aria-label="Example coding agent conversation">
      <div className="harness-session__bar">
        <span><i aria-hidden="true" /> Agent session</span>
        <span>Illustrated walkthrough</span>
      </div>
      <div className="harness-session__steps" role="group" aria-label="Conversation step">
        {scenes.map(({ name }, step) => (
          <button key={name} type="button" aria-pressed={index === step} onClick={() => setIndex(step)}>
            {name}
          </button>
        ))}
      </div>
      <div className="harness-session__body" aria-live="polite">
        <div className="harness-session__conversation" key={scene.name}>
          <div className="harness-session__prompt">
            <span>You</span>
            {index === 1 ? <code>{scene.command}</code> : <p>{scene.command}</p>}
          </div>
          <div className="harness-session__reply">
            <span>Agent</span>
            <p>{scene.reply}</p>
            <ul className="harness-session__events">
              {scene.events.map(([name, result]) => (
                <li key={result}><span aria-hidden="true" /><code>{name}</code><small>{result}</small></li>
              ))}
            </ul>
            <p>{scene.summary}</p>
          </div>
        </div>
      </div>
      <div className="harness-session__footer">
        <a href={`#${scene.anchor}`}>Read the instructions</a>
        {index < scenes.length - 1 && (
          <button type="button" onClick={() => setIndex(index + 1)}>Next <span aria-hidden="true">→</span></button>
        )}
      </div>
    </div>
  );
}
