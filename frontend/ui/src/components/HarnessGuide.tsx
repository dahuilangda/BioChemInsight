import { useState } from 'react';
import { publicExamples } from '../publicExamples';
import { getPdfFileUrl } from '../api/client';
import { harness, smallMoleculeExample } from '../PublicLayout';
import './harness-guide.css';

const executable = '"$HOME/.local/share/biocheminsight-harness/bin/biocheminsight-harness"';
const deployment = 'https://www.biocheminsight.top';
const endpoint = `BIOCHEMINSIGHT_URL=${deployment}`;
const install = [
  'python3 -m venv "$HOME/.local/share/biocheminsight-harness" &&',
  '"$HOME/.local/share/biocheminsight-harness/bin/python" -m pip install \\',
  '  "git+https://github.com/dahuilangda/biocheminsight-harness.git" &&',
  '  "$HOME/.local/share/biocheminsight-harness/bin/biocheminsight-install-shortcuts" --force',
].join('\n');
const clients = {
  Codex: `codex mcp add biocheminsight-harness --env ${endpoint} -- \\\n  ${executable}\ncodex mcp list`,
  'Claude Code': `claude mcp add --transport stdio --scope user biocheminsight-harness --env ${endpoint} \\\n  -- ${executable}\nclaude mcp list`,
};
type Client = keyof typeof clients;

const setupPrompt = [
  `Install ${harness} and add it as an MCP server for this agent. Run biocheminsight-install-shortcuts --force to install the bci shortcut.`,
  `Set BIOCHEMINSIGHT_URL to ${deployment}. Run deployment_status and tell me whether pipeline is true.`,
].join('\n\n');
const setupPromptZh = [
  `安装 ${harness}，注册到当前 Agent 的 MCP 配置。运行 biocheminsight-install-shortcuts --force 安装 bci 快捷命令。`,
  `将 BIOCHEMINSIGHT_URL 设为 ${deployment}，调用 deployment_status 检查 pipeline 是否为 true。`,
].join('\n\n');

const checkPrompt = 'Run deployment_status for BioChemInsight and tell me whether pipeline is true.';
const runPrompt = [
  'Use BioChemInsight Harness to extract structures and measurements from ./sample.pdf.',
  'Include the source pages and flag records you could not verify.',
  'Answer any image or text requests in this session. When the job finishes, save the results ZIP here and give me the Workbench link.',
].join('\n\n');
const runPromptZh = [
  '用 BioChemInsight Harness 从 ./sample.pdf 提取结构和测量值。',
  '保留原文页码，标出无法确认的记录。',
  '在当前会话中处理图像和文本请求。完成后把结果 ZIP 存到当前目录，并给我 Workbench 链接。',
].join('\n\n');
const resumePrompt = 'Check task JOB_ID with BioChemInsight Harness. Follow next_action using the same task ID.';
const resumePromptZh = '用 BioChemInsight Harness 检查任务 JOB_ID。按 next_action 继续处理这条任务。';

function CopyBlock({ text, label }: { text: string; label: string }) {
  const [status, setStatus] = useState('');
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setStatus('Copied');
    } catch {
      setStatus('Could not copy. Select the text to copy it.');
    }
  };
  return (
    <div className="harness-code">
      <div className="harness-code-bar"><span>{label}</span><button type="button" onClick={() => void copy()}>Copy</button></div>
      <pre><code>{text}</code></pre>
      <span className="harness-copy-status" role="status">{status}</span>
    </div>
  );
}

export default function HarnessGuide() {
  const [client, setClient] = useState<Client>('Codex');
  const [chinese, setChinese] = useState(() => navigator.language.toLowerCase().startsWith('zh'));

  return (
    <>
      <section id="harness">
        <div className="docs-harness-intro">
          <div>
            <h2>Set up the Harness</h2>
            <p>The Harness connects Codex, Claude Code and WorkBuddy to BioChemInsight. Set it up once for each client you use.</p>
            <a className="landing-button landing-primary" href={harness}>Harness on GitHub</a>
          </div>
        </div>

        <h3 id="harness-setup">Ask your agent to install the Harness</h3>
        <p>Paste the setup message into your agent’s chat. Approve installation and reload the MCP tools if your client asks.</p>
        <div className="harness-choice" role="group" aria-label="Setup prompt language">
          <button type="button" aria-pressed={!chinese} onClick={() => setChinese(false)}>English</button>
          <button type="button" aria-pressed={chinese} onClick={() => setChinese(true)}>中文</button>
        </div>
        <div lang={chinese ? 'zh-CN' : 'en'}>
          <CopyBlock label={chinese ? '粘贴到 Agent 对话框' : 'Agent chat · Install and connect'} text={chinese ? setupPromptZh : setupPrompt} />
        </div>
        <p>Once the agent reports <code>pipeline: true</code>, <a href="#harness-run">run a PDF</a>.</p>

        <details>
          <summary>Manual installation and MCP registration</summary>
          <p>On macOS or Linux, install the Harness in a terminal with Python 3.11 or later and Git.</p>
          <CopyBlock label="Terminal · Install" text={install} />
          <div className="harness-choice" role="group" aria-label="Coding agent">
            {(Object.keys(clients) as Client[]).map((name) => (
              <button key={name} type="button" aria-pressed={client === name} onClick={() => setClient(name)}>{name}</button>
            ))}
          </div>
          <CopyBlock label={`Terminal · ${client}`} text={clients[client]} />
          <p>For WorkBuddy, add a local MCP connector that runs <code>biocheminsight-harness</code>. Set <code>{endpoint}</code> in the connector environment. <a href="https://docs.ardot.tencent.com/ardot-mcp/ide-integration.html">WorkBuddy connector setup</a></p>
          <p>Open a new agent session and check the connection.</p>
          <CopyBlock label="Agent chat · Test connection" text={checkPrompt} />
        </details>
      </section>

      <section id="harness-run">
        <h2>Run a PDF</h2>
        <p><a href={getPdfFileUrl(publicExamples.smallMolecule.pdfId)} download="sample.pdf">Download the sample PDF</a> and save it as <code>sample.pdf</code> in the folder your agent has open. To use your own PDF, change the path in the prompt.</p>
        <div className="harness-choice" role="group" aria-label="Prompt language">
          <button type="button" aria-pressed={!chinese} onClick={() => setChinese(false)}>English</button>
          <button type="button" aria-pressed={chinese} onClick={() => setChinese(true)}>中文</button>
        </div>
        <div lang={chinese ? 'zh-CN' : 'en'}><CopyBlock label={chinese ? '粘贴到 Agent 聊天框' : 'Agent chat · Start extraction'} text={chinese ? runPromptZh : runPrompt} /></div>
        <p>You can also start with <code>/bci</code>. Keep the task ID in case you need to <a href="#harness-status">resume the job</a>.</p>
        <p>When the job finishes, open the Workbench link from your agent. Click a source image or page link to check it against the PDF.</p>
        <p><a href={smallMoleculeExample}>Open the sample result</a></p>
      </section>

      <section id="harness-status">
        <h2>Resume an interrupted job</h2>
        <p>Find the task ID in <strong>Jobs</strong> or in your previous chat. Open a new agent session with the same Harness connection. Paste the message below with your task ID.</p>
        <div lang={chinese ? 'zh-CN' : 'en'}>
          <CopyBlock label={chinese ? 'Agent 对话 · 继续已有任务' : 'Agent chat · Continue an existing task'} text={chinese ? resumePromptZh : resumePrompt} />
        </div>
        <p>The agent calls <code>task_status</code> and follows <code>next_action</code>.</p>
        <dl className="docs-status">
          <div><dt>Queued or running</dt><dd>Check the same task for updates. Jobs shows a queue position or time estimate when available.</dd></div>
          <div><dt>Waiting</dt><dd>The agent answers the remaining page requests in batches. Processing resumes when the answers are in.</dd></div>
          <div><dt>Failed or canceled</dt><dd>If <code>next_action</code> is <code>resume_task</code> or <code>retry_measurement_review</code>, ask the agent to run it with the original ID.</dd></div>
          <div><dt>Completed</dt><dd>Open the result in Workbench or ask your agent to download it.</dd></div>
        </dl>
        <details>
          <summary>Troubleshooting</summary>
          <ul>
            <li><strong>Tool missing.</strong> Check the connector with your client’s <code>mcp list</code> command, then open a new agent session.</li>
            <li><strong>PDF path unavailable.</strong> Move the PDF into the folder your agent has open or give it the full path.</li>
            <li><strong>Cannot connect.</strong> Check <code>BIOCHEMINSIGHT_URL</code> in the connector settings and run <code>deployment_status</code>.</li>
          </ul>
        </details>
        <p><a href={harness + '/blob/main/WORKFLOW.md'}>Harness tool reference</a></p>
      </section>
    </>
  );
}
