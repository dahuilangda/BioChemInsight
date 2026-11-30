import { useState } from 'react';
import harnessEditors from '../assets/harness-editors.webp';
import smallMolecule from '../assets/small-molecule-review.webp';
import { publicExamples } from '../publicExamples';
import { Screenshot, harness, smallMoleculeExample } from '../PublicLayout';
import './harness-guide.css';

const executable = '"$HOME/.local/share/biocheminsight-harness/bin/biocheminsight-harness"';
const endpoint = 'BIOCHEMINSIGHT_URL=https://www.biocheminsight.top';
const install = [
  'python3 -m venv "$HOME/.local/share/biocheminsight-harness"',
  '"$HOME/.local/share/biocheminsight-harness/bin/python" -m pip install \\',
  '  "git+https://github.com/dahuilangda/biocheminsight-harness.git"',
].join('\n');
const clients = {
  Codex: `codex mcp add biocheminsight-harness --env ${endpoint} -- \\\n  ${executable}\ncodex mcp list`,
  'Claude Code': `claude mcp add --transport stdio --scope user biocheminsight-harness --env ${endpoint} \\\n  -- ${executable}\nclaude mcp list`,
};
type Client = keyof typeof clients;

const checkPrompt = 'Call the BioChemInsight Harness deployment_status tool. Tell me whether the pipeline is connected.';
const runPrompt = [
  'Use BioChemInsight Harness to analyze ./sample.pdf.',
  'Extract the molecular structures and reported measurements across the PDF. Keep source pages and flag any unresolved evidence.',
  'Monitor the job and answer pending page-reading requests as they arrive. When it completes, download the results ZIP to this folder and give me the workbench review link.',
].join('\n\n');
const runPromptZh = [
  '用 BioChemInsight Harness 解析当前目录下的 ./sample.pdf。',
  '提取全文的分子结构和实验测量，保留原文页码，并标出无法确认的记录。',
  '持续查询任务进度，有页面判读请求就处理。完成后把结果 ZIP 下载到当前目录，并给我工作台的复核链接。',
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
  const [chinese, setChinese] = useState(false);

  return (
    <>
      <section id="harness">
        <div className="docs-harness-intro">
          <div>
            <h2>Use BioChemInsight from your coding agent</h2>
            <p>Give Codex or Claude Code a PDF in your working folder. The Harness submits the job, lets your agent review page evidence as needed, and brings back the results.</p>
            <a className="landing-button landing-primary" href={harness}>Harness on GitHub</a>
          </div>
          <img src={harnessEditors} width={1200} height={800} alt="" loading="lazy" decoding="async" />
        </div>

        <ol className="harness-flow" aria-label="Harness workflow">
          <li><strong>Install once</strong><span>Register the Harness in your agent.</span></li>
          <li><strong>Submit a PDF</strong><span>Ask for the records you need.</span></li>
          <li><strong>Review and export</strong><span>Open the result beside the source PDF.</span></li>
        </ol>

        <details lang="zh-CN">
          <summary>中文快速上手</summary>
          <ol>
            <li>
              在终端安装 Harness。需要 Python 3.11 或更新版本及 Git。
              <CopyBlock label="终端 · 安装 Harness" text={install} />
              安装完成后，按你使用的 Agent 选择下面一组命令，在终端运行。
              <CopyBlock label="终端 · 注册到 Codex" text={clients.Codex} />
              <CopyBlock label="终端 · 注册到 Claude Code" text={clients['Claude Code']} />
            </li>
            <li>重新打开 Agent，在聊天框发送「请调用 BioChemInsight Harness 的 deployment_status，检查 pipeline 是否连接成功」。看到 <code>pipeline: true</code> 就可以开始。</li>
            <li>下载下面的示例 PDF，保存成 <code>sample.pdf</code>，放进 Agent 打开的目录。切换到中文提示词并复制到聊天框，等待它返回 ZIP 和复核链接。</li>
          </ol>
        </details>

        <h3>Install and connect</h3>
        <p>Open a macOS or Linux terminal with Python 3.11 or later and Git. Run these commands once to install the Harness in its own Python environment.</p>
        <CopyBlock label="Terminal · Install" text={install} />
        <p>Choose the agent you already use and run its registration commands in the terminal.</p>
        <div className="harness-choice" role="group" aria-label="Coding agent">
          {(Object.keys(clients) as Client[]).map((name) => (
            <button key={name} type="button" aria-pressed={client === name} onClick={() => setClient(name)}>{name}</button>
          ))}
        </div>
        <CopyBlock label={`Terminal · ${client}`} text={clients[client]} />
        <p>Start a new agent session so it can load the MCP server. Paste this check into the agent’s chat. The connection is ready when the response shows <code>pipeline: true</code>.</p>
        <CopyBlock label="Agent chat · Test connection" text={checkPrompt} />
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
