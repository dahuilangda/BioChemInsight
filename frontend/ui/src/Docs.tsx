import { useLayoutEffect } from 'react';
import HarnessGuide from './components/HarnessGuide';
import markush from './assets/markush-review.webp';
import peptide from './assets/peptide-review.webp';
import review from './assets/parp-review.webp';
import workspaceExport from './assets/workspace-export.webp';
import workspaceImport from './assets/workspace-import.webp';
import reviewFilter from './assets/review-filter.webp';
import jobExecution from './assets/job-execution.webp';
import ExampleStructureEditor from './components/ExampleStructureEditor';
import antibody from './assets/antibody-review.webp';
import smallMolecule from './assets/small-molecule-review.webp';
import PublicLayout, {
  Screenshot, antibodyExample, antibodyPatent, example, markushExample, patent, peptideExample,
  peptidePatent, smallMoleculeExample, smallMoleculePaper, workbench,
} from './PublicLayout';
import './docs.css';

const sections = [
  { label: 'Workbench', links: [['upload', 'Import and extract'], ['job-progress', 'Track a job'], ['review', 'Review and edit'], ['review-table', 'Filter and arrange results'], ['workspace-archives', 'Workspace archives (.bci)']] },
  { label: 'Walkthroughs', links: [['markush', 'Markush assembly'], ['small-molecule', 'Small molecule'], ['antibody', 'Antibody'], ['peptide', 'Cyclic peptide'], ['example', 'PARP activity']] },
  { label: 'Coding agents', links: [['harness', 'Harness setup'], ['harness-run', 'Run a PDF'], ['harness-status', 'Resume an interrupted job']] },
];

export default function Docs() {
  useLayoutEffect(() => {
    const id = window.location.hash.slice(1);
    if (id) document.getElementById(id)?.scrollIntoView();
  }, []);

  return (
    <PublicLayout docs>
      <main className="landing-width docs-layout">
        <aside className="docs-sidebar">
          <nav aria-label="On this page">
            {sections.map(({ label, links }) => (
              <div className="docs-nav-group" key={label}>
                <p>{label}</p>
                {links.map(([id, title]) => <a key={id} href={`#${id}`}>{title}</a>)}
              </div>
            ))}
          </nav>
        </aside>
        <article className="docs-article">
          <header className="docs-title">
            <h1>Documentation</h1>
            <p>How to extract data from a PDF, check the results and save your work.</p>
            <div className="docs-entry">
              <a href="#upload"><strong>Workbench</strong><span>Start with a PDF or patent number.</span></a>
              <a href="#harness"><strong>Harness</strong><span>Set up Codex, Claude Code or WorkBuddy.</span></a>
            </div>
          </header>

          <section id="upload">
            <h2>Import and extract</h2>
            <ol>
              <li>Open <a href={workbench}>Workbench</a> and drop in a PDF. For a patent, you can also enter its publication number and click <strong>Fetch PDF</strong>.</li>
              <li>Click <strong>Start extraction</strong>. To work on specific pages, select them in <strong>Structures</strong> or <strong>Activity &amp; ADME</strong>.</li>
              <li>Follow the run in <strong>Jobs</strong>. When it finishes, open the result in <strong>Review</strong>. If a job fails, open it and click <strong>Resume</strong> to continue the same job.</li>
            </ol>
          </section>

          <section id="job-progress">
            <h2>Track a job</h2>
            <div className="docs-feature">
              <div>
                <p>In <strong>Jobs</strong>, expand <strong>Execution details</strong> on a document extraction. You can see the plan, what the job has found so far and how long each step took. Time estimates and token usage appear when available.</p>
                <p>If an agent job says <strong>Waiting</strong>, copy its task ID to <a href="#harness-status">continue the job</a>.</p>
              </div>
              <Screenshot src={jobExecution} width={460} height={744} title="Execution details" alt="An expanded job shows the extraction plan, elapsed time, record counts and step timings." />
            </div>
          </section>

          <section id="review">
            <h2>Review and edit</h2>
            <ol>
              <li>Click a source image or page link to open the PDF at the evidence. Check the compound ID and structure. For a measurement, check the endpoint, value and unit in the source table.</li>
              <li>To change a structure in a job you own, click the drawing or choose <strong>Edit structure</strong>. Make the correction in JSME and click <strong>Save structure</strong>.</li>
              <li>Use <strong>Export → Results ZIP</strong> for the result files. To keep your review settings, <a href="#workspace-archives">save a workspace archive</a>.</li>
            </ol>
            <ExampleStructureEditor />
            <p><strong>History</strong> shows saved edits. You can restore a version, a removed or added column, a record or an editable field. Workbench saves the restore as a new revision. Ctrl+Z undoes your last change and Ctrl+Shift+Z redoes it.</p>
          </section>

          <section id="review-table">
            <h2>Filter and arrange results</h2>
            <p>In <strong>Table</strong>, use <strong>Filter</strong> to narrow the results by compound ID or measurement. Use <strong>Sort</strong> and <strong>Group</strong> to arrange the rows, and <strong>Columns</strong> to choose which fields to show and in what order.</p>
            <Screenshot src={reviewFilter} width={721} height={410} title="Filter by compound ID" alt="The Filter panel shows Compound ID equals 1, with the matching row visible behind it." />
            <p>To keep the current view, <a href="#workspace-archives">export a .bci file</a>.</p>
          </section>

          <section id="workspace-archives">
            <h2>Workspace archives (.bci)</h2>
            <p><code>.bci</code> is the BioChemInsight workspace format. Use it to pick up a review with the same results, edit history and table view.</p>
            <figure className="docs-archive-map">
              <figcaption><code>.bci</code> workspace archive</figcaption>
              <dl>
                <div><dt>Workspace data</dt><dd>Results, revisions, filters, sort order and hidden columns</dd></div>
                <div><dt>Source evidence</dt><dd>Page locations and saved evidence crops</dd></div>
                <div><dt>Original PDF <span>Optional</span></dt><dd>Added by Workspace with PDF</dd></div>
              </dl>
            </figure>
            <p>Workbench checks the source PDF against the fingerprint stored in the archive.</p>
            <details>
              <summary>File structure</summary>
              <p><code>workspace.json</code> contains the format version and workspace data. Attachments in <code>evidence/</code> are named by content hash. The optional original document is stored as <code>source.pdf</code>.</p>
            </details>
            <ol className="docs-archive-steps">
              <li>
                <div>
                  <h3>Download the archive</h3>
                  <p>In <strong>Review</strong>, choose <strong>Export → Workspace (.bci)</strong> for a compact file. Choose <strong>Workspace with PDF</strong> to take the source document with you.</p>
                </div>
                <Screenshot src={workspaceExport} width={721} height={422} title="Export menu in Review" alt="The Export menu offers Workspace (.bci), Workspace with PDF, and Results ZIP." />
              </li>
              <li>
                <div>
                  <h3>Open it in Workbench</h3>
                  <p>Drop the <code>.bci</code> file into the <a href={workbench}>Workbench</a> source area, or use the file picker. If Workbench asks for the source PDF, upload the original and open the archive again.</p>
                </div>
                <Screenshot src={workspaceImport} width={686} height={455} title="Source area in Workbench" alt="Workbench displays a drop area labeled Drop a PDF or .bci here." />
              </li>
            </ol>
            <p>An import creates a completed job in <strong>Jobs</strong>. You can edit the copy you imported. Other users can open and download it.</p>
          </section>

          <section id="markush">
            <h2>Markush assembly</h2>
            <p>This example uses patent <a href={patent}>US20190062302A1</a>. Open compound <strong>17</strong> in <strong>Cards</strong> and look under <strong>Assembly sources</strong>.</p>
            <ol>
              <li>Click <strong>Scaffold</strong>, <strong>R5</strong> or <strong>R6</strong> to jump to the source. The table gives R5 as Me and shows R6 as a drawing.</li>
              <li>Check where R5 and R6 attach to the scaffold.</li>
            </ol>
            <p>For compound 18, the full drawing on PDF page 8 and the R6 fragment on page 14 differ at a ring nitrogen. You can see both structures in the result. The Table 1 measurements are linked to the page 14 assembly.</p>
            <p><a className="landing-button landing-primary" href={markushExample}>Open Markush result</a></p>
            <Screenshot src={markush} width={1640} height={1050} title="Compound 17 and its assembly sources" alt="Compound 17 is shown with its scaffold, R5 and R6 fragments and assembled structure next to the source page." />
          </section>

          <section id="small-molecule">
            <h2>Small-molecule structure and activity</h2>
            <ol>
              <li>Open the <a href={smallMoleculeExample}>tortozanthoxylamide result</a>. In compound 1, compare the extracted structure with the drawing on page 4.</li>
              <li>Expand the measurements to check the cell-cycle percentages on page 5 and the significance bound in Figure 4 on page 6.</li>
              <li>Check the selectivity index in the <a href={smallMoleculePaper}>paper</a>. The text gives 26.62 and Figure 3 gives 27.62. Both values link to their sources.</li>
            </ol>
            <Screenshot src={smallMolecule} title="Tortozanthoxylamide structure and measurements" alt="The source drawing for compound 1 is highlighted beside the extracted structure in Review." />
          </section>

          <section id="antibody">
            <h2>Antibody sequences and measurements</h2>
            <ol>
              <li>Open the <a href={antibodyExample}>trastuzumab result</a> and select a sequence. Check the chain role and follow its page links into the <a href={antibodyPatent}>patent</a>.</li>
              <li>Compare the figure with the sequence listing. Identical sequences share a record with links to each source.</li>
              <li>Scroll to the three sample measurements. Open page 11 or 12 to check the values and reference criteria in the tables.</li>
            </ol>
            <Screenshot src={antibody} title="Trastuzumab sequence evidence" alt="The heavy- and light-chain records appear beside the patent’s chain figures." />
          </section>

          <section id="peptide">
            <h2>Cyclic peptide</h2>
            <p>This run covers all 51 pages of <a href={peptidePatent}>US20200283483A1</a>. The AR372 record links Figure 22, Seq ID 15 and 28 measurements. The sequence listing and the example text disagree on the Hoc substitution. Both sources are linked.</p>
            <ol>
              <li>In <strong>Cards</strong>, find AR372 and click its source image to open Figure 22.</li>
              <li>Compare the drawing with the extracted structure. Use <strong>Sequence evidence</strong> to check the text, then switch to <strong>Table</strong> to compare measurements across compounds.</li>
            </ol>
            <p><a className="landing-button landing-primary" href={peptideExample}>Open cyclic peptide result</a></p>
            <Screenshot src={peptide} title="AR372 in Cards view" alt="The full patent shows the selected AR372 drawing beside its extracted structure, sequence and permeability values." />
          </section>

          <section id="example">
            <h2>PARP activity results</h2>
            <p>This run of <a href={patent}>US20190062302A1</a> contains 61 structures and 26 records from selected assays. The <a href={markushExample}>full patent run</a> covers the entire document.</p>
            <p><a className="landing-button landing-primary" href={example}>Open the PARP result</a></p>
            <ol>
              <li>In <strong>Cards</strong>, find <strong>OUL35</strong> and click its source image to highlight the drawing on page 1.</li>
              <li>Click the extracted structure to open a read-only view in JSME. To compare assays, switch to <strong>Table</strong> and pick the fields under <strong>Columns</strong>.</li>
            </ol>
            <Screenshot src={review} title="Cards and PDF evidence" alt="The OUL35 card shows the original diagram and extracted structure, with the diagram highlighted on patent page 1." />
          </section>

          <HarnessGuide />
        </article>
      </main>
    </PublicLayout>
  );
}
