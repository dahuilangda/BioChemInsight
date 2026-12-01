import { useState } from 'react';
import harnessEditors from '../assets/harness-editors.webp';
import smallMolecule from '../assets/small-molecule-review.webp';
import { publicExamples } from '../publicExamples';
import { Screenshot, harness, smallMoleculeExample, workbench } from '../PublicLayout';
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
  `Install ${harness} and register it as an MCP server in this agent. Run the installed biocheminsight-install-shortcuts --force command to install the bci shortcut.`,
  `Connect it to the existing BioChemInsight deployment at ${deployment} and use deployment_status to verify that the pipeline is connected.`,
].join('\n\n');
const setupPromptZh = [
  `帮我安装 ${harness}，并把它注册为当前 Agent 的 MCP 服务。运行已安装的 biocheminsight-install-shortcuts --force，安装 bci 快捷命令。`,
  `连接已部署的 BioChemInsight 服务 ${deployment}，然后调用 deployment_status 确认 pipeline 已连接。`,
].join('\n\n');

const checkPrompt = 'Call the BioChemInsight Harness deployment_status tool. Tell me whether the pipeline is connected.';
const runPrompt = [
  'Use BioChemInsight Harness to analyze ./sample.pdf.',
  'Extract the molecular structures and reported measurements across the PDF. Keep source pages and flag any unresolved evidence.',
  'Start with perception_provider="agent". Read pending images and answer text requests yourself. When it completes, download the results ZIP to this folder and give me the workbench review link.',
].join('\n\n');
const runPromptZh = [
  '用 BioChemInsight Harness 解析当前目录下的 ./sample.pdf。',
  '提取全文的分子结构和实验测量，保留原文页码，并标出无法确认的记录。',
  '使用 perception_provider="agent" 启动，亲自判读图像并回答文本请求。完成后把结果 ZIP 下载到当前目录，并给我工作台的复核链接。',
].join('\n\n');

function CopyBlock({ text, label }: { text: string; label: string }) {
  const [status, setStatus] = useState('');
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setStatus('Copied');
    } catch {
      setStatus('Select the text to copy');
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
            <h2>Use BioChemInsight from your coding agent</h2>
            <p>Install the Harness from the chat in Codex, Claude Code or WorkBuddy. Once connected, give your agent a PDF and ask for the records you need.</p>
            <a className="landing-button landing-primary" href={harness}>Harness on GitHub</a>
          </div>
          <img src={harnessEditors} width={1200} height={800} alt="" loading="lazy" decoding="async" />
        </div>

        <ol className="harness-flow" aria-label="Harness workflow">
          <li><strong>Install once</strong><span>Register the Harness in your agent.</span></li>
          <li><strong>Submit a PDF</strong><span>Ask for the records you need.</span></li>
          <li><strong>Review and export</strong><span>Open the result beside the source PDF.</span></li>
        </ol>

        <h3>Ask your agent to install the Harness</h3>
        <p>Copy this message into your agent’s chat. If your client asks you to approve installation or reload its MCP tools, follow the on-screen instructions.</p>
        <div className="harness-choice" role="group" aria-label="Setup prompt language">
          <button type="button" aria-pressed={!chinese} onClick={() => setChinese(false)}>English</button>
          <button type="button" aria-pressed={chinese} onClick={() => setChinese(true)}>中文</button>
        </div>
        <div lang={chinese ? 'zh-CN' : 'en'}>
          <CopyBlock label={chinese ? '粘贴到 Agent 对话框' : 'Agent chat · Install and connect'} text={chinese ? setupPromptZh : setupPrompt} />
        </div>
        <p>When the agent reports <code>pipeline: true</code>, <a href="#harness-run">try the sample PDF</a>. Use the <a href={workbench}>workbench</a> to review results in your browser.</p>

        <details>
          <summary>Manual installation and MCP registration</summary>
          <p>In a macOS or Linux terminal with Python 3.11 or later and Git, install the Harness.</p>
          <CopyBlock label="Terminal · Install" text={install} />
          <div className="harness-choice" role="group" aria-label="Coding agent">
            {(Object.keys(clients) as Client[]).map((name) => (
              <button key={name} type="button" aria-pressed={client === name} onClick={() => setClient(name)}>{name}</button>
            ))}
          </div>
          <CopyBlock label={`Terminal · ${client}`} text={clients[client]} />
          <p>In WorkBuddy, add a local MCP connector pointing to the installed <code>biocheminsight-harness</code> executable. Set <code>{endpoint}</code> in its environment. <a href="https://docs.ardot.tencent.com/ardot-mcp/ide-integration.html">WorkBuddy connector setup</a></p>
          <p>Start a new session and paste the connection check into chat.</p>
          <CopyBlock label="Agent chat · Test connection" text={checkPrompt} />
        </details>
      </section>

      <section id="harness-run">
        <h2>Run your first PDF</h2>
        <p><a href={`/api/pdfs/${publicExamples.smallMolecule.pdfId}/file`} download="sample.pdf">Download the sample PDF</a> and save it as <code>sample.pdf</code> in the folder your agent opened. You can also use your own PDF by changing the path in the prompt.</p>
        <div className="harness-choice" role="group" aria-label="Prompt language">
          <button type="button" aria-pressed={!chinese} onClick={() => setChinese(false)}>English</button>
          <button type="button" aria-pressed={chinese} onClick={() => setChinese(true)}>中文</button>
        </div>
        <div lang={chinese ? 'zh-CN' : 'en'}><CopyBlock label={chinese ? '粘贴到 Agent 聊天框' : 'Agent chat · Start extraction'} text={chinese ? runPromptZh : runPrompt} /></div>
        <p>The agent handles the tool calls and any page-reading requests. Keep the session open and save the job ID if you need to resume later.</p>
        <p>When the job completes, check the ZIP path and review link. In the workbench, click a source image or page link to inspect the matching PDF evidence.</p>
        <p><a href={smallMoleculeExample}>Open the finished sample result</a></p>
        <Screenshot src={smallMolecule} title="Review the result against the source PDF" alt="Compound 1 and its measurements appear next to the source drawing, highlighted on PDF page 4." />
      </section>

      <section id="harness-status">
        <h2>Check or resume a job</h2>
        <dl className="docs-status">
          <div><dt>Queued</dt><dd>The server is waiting for capacity. The agent can report how many jobs are ahead and the estimated start time when available.</dd></div>
          <div><dt>Running</dt><dd>Keep the session open. The agent can check progress and any available estimate.</dd></div>
          <div><dt>Awaiting perception</dt><dd>The job needs the agent to read a page or crop. Ask it to process the pending requests for this job ID.</dd></div>
          <div><dt>Completed</dt><dd>Ask the agent to download the ZIP and provide the workbench link. Review flagged gaps alongside the source.</dd></div>
        </dl>
        <CopyBlock label="Agent chat · Resume an existing job" text="Use BioChemInsight Harness to check job JOB_ID. Handle any pending page-reading requests, then download the ZIP when it completes. Use this job ID." />
        <p>Replace <code>JOB_ID</code> with the ID from your previous session.</p>
        <details>
          <summary>Troubleshooting</summary>
          <ul>
            <li><strong>Tool missing.</strong> Run your client’s <code>mcp list</code> command in the terminal and open a new agent session.</li>
            <li><strong>PDF path unavailable.</strong> Put the file in the current working folder or give the agent its full path.</li>
            <li><strong>Cannot connect.</strong> Check that the registration command points to your deployment and confirm the pipeline is reachable with <code>deployment_status</code>.</li>
          </ul>
        </details>
        <p><a href={harness + '/blob/main/WORKFLOW.md'}>Read the Harness tool workflow</a></p>
      </section>
    </>
  );
}
