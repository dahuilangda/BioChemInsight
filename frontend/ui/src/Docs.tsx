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
            <p>Extract structures, sequences and measurements from a PDF, then check each result against the original page.</p>
            <div className="docs-entry">
              <a href="#upload"><strong>Use the workbench</strong><span>Upload, review and export in your browser.</span></a>
              <a href="#harness"><strong>Use the Harness</strong><span>Run the same workflow from a coding agent.</span></a>
            </div>
          </header>

          <section id="upload">
            <h2>Import and extract</h2>
            <ol>
              <li>Open the <a href={workbench}>workbench</a>. Drop a PDF onto the upload area, or enter a patent publication number and select <strong>Fetch PDF</strong>.</li>
              <li>When the PDF preview is ready, select <strong>Start extraction</strong>. Use the <strong>Structures</strong> or <strong>Activity &amp; ADME</strong> step to work on selected pages.</li>
              <li>Open <strong>Jobs</strong> to follow progress or reopen a finished run. Go to <strong>Review</strong> to inspect the results.</li>
            </ol>
          </section>

          <section id="job-progress">
            <h2>Track a job</h2>
            <div className="docs-feature">
              <div>
                <p>Open <strong>Jobs → Execution details</strong> on a document extraction.</p>
                <ul>
                  <li><strong>Plan</strong> shows what the job will do.</li>
                  <li><strong>Elapsed time and counts</strong> show the work completed so far. Estimates and reported token usage appear when available.</li>
                  <li><strong>Step timings</strong> show how long each stage took.</li>
                </ul>
                <p>If an agent job is <strong>Waiting</strong>, use its task ID to <a href="#harness-status">continue answering outstanding review requests</a>.</p>
              </div>
              <Screenshot src={jobExecution} width={460} height={744} title="Plan, results and step timings" alt="An excerpt from Execution details shows the plan, elapsed time, record counts and three step timings." />
            </div>
          </section>

          <section id="review">
            <h2>Review and edit</h2>
            <ol>
              <li>Check the compound ID, structure and source page. For activity records, compare the endpoint, value and unit with the original table. Treat missing values as gaps in the extraction.</li>
              <li>On your own job, select the extracted structure or <strong>Edit structure</strong> to open JSME. Correct atoms, bonds or stereochemistry and select <strong>Save structure</strong>. Use the practice editor below to try the same controls.</li>
              <li>Select <strong>Export → Results ZIP</strong> to download result files, or <a href="#workspace-archives">save the review workspace</a> to reopen it later.</li>
            </ol>
            <ExampleStructureEditor />
            <p>In your own result, open <strong>History</strong> to inspect saved edits and restore an earlier version, record or field. The restore is saved as a new revision.</p>
          </section>

          <section id="review-table">
            <h2>Filter and arrange results</h2>
            <p>Switch to <strong>Table</strong> to compare records. Use <strong>Filters</strong> to combine conditions across compound IDs and measurement fields. <strong>Sort</strong> and <strong>Group</strong> organize the matching records. Use <strong>Columns</strong> to choose visible fields and arrange them.</p>
            <Screenshot src={reviewFilter} width={721} height={410} title="Compound filter in Table view" alt="The Filter panel shows a Compound ID condition beside the matching table row." />
            <p>Export a <a href="#workspace-archives">workspace archive</a> to reopen the same table view.</p>
          </section>

          <section id="workspace-archives">
            <h2>Workspace archives (.bci)</h2>
            <p>A <code>.bci</code> file is a versioned ZIP archive that reopens a saved review workspace in BioChemInsight. It keeps extraction results, source evidence, saved revisions and table settings such as filters, sorting and hidden columns together.</p>
            <figure className="docs-archive-map">
              <figcaption><code>.bci</code> workspace archive</figcaption>
              <dl>
                <div><dt>Workspace data</dt><dd>Results, saved revisions and table settings</dd></div>
                <div><dt>Source evidence</dt><dd>Page coordinates and any saved evidence crops</dd></div>
                <div><dt>Original PDF <span>Optional</span></dt><dd>Included when you choose Workspace with PDF</dd></div>
              </dl>
            </figure>
            <p>A compact archive records a fingerprint of the original PDF. Workbench uses it to verify that the PDF you reopen matches the archive.</p>
            <details>
              <summary>File structure</summary>
              <p><code>workspace.json</code> holds the format version and workspace data. When present, <code>evidence/</code> holds attachments named by their content hash. Archives exported with the original PDF include <code>source.pdf</code>.</p>
            </details>
            <ol className="docs-archive-steps">
              <li>
                <div>
                  <h3>Download the archive</h3>
                  <p>In <strong>Review</strong>, select <strong>Export → Workspace (.bci)</strong> to reuse the original PDF. Select <strong>Workspace with PDF</strong> to include the source.</p>
                </div>
                <Screenshot src={workspaceExport} width={721} height={422} title="Export menu in Review" alt="The Export menu offers Workspace (.bci), Workspace with PDF, and Results ZIP." />
              </li>
              <li>
                <div>
                  <h3>Open it in Workbench</h3>
                  <p>Drop the <code>.bci</code> file into the <a href={workbench}>Workbench</a> source area or select it in the file picker. For a compact archive whose source is missing, upload the original PDF first.</p>
                </div>
                <Screenshot src={workspaceImport} width={686} height={455} title="Source area in Workbench" alt="Workbench displays a drop area labeled Drop a PDF or .bci here." />
              </li>
            </ol>
            <p>A successful import opens a separate completed job in <strong>Jobs</strong>. The importer can edit it. Other users can open and download it.</p>
          </section>

          <section id="markush">
            <h2>Markush assembly</h2>
            <p>Open the assembled structures for <a href={patent}>US20190062302A1</a>. In <strong>Cards</strong>, find compound <strong>17</strong> under <strong>Assembly sources</strong>.</p>
            <ol>
              <li>Select <strong>Scaffold</strong>, <strong>R5</strong> or <strong>R6</strong> to open its source page. R5 is printed as Me in the table and R6 has a structure drawing.</li>
              <li>Check both attachment sites in the assembled structure before exporting.</li>
            </ol>
            <p>For compound 18, the full drawing on PDF page 8 and the R6 fragment on page 14 differ at a ring nitrogen. The result preserves both structures and links the Table 1 measurements to the page 14 assembly.</p>
            <p><a className="landing-button landing-primary" href={markushExample}>Open Markush result</a></p>
            <Screenshot src={markush} width={1640} height={1050} title="Markush scaffold, two substituents and assembled structure" alt="Compound 17 is shown with its scaffold, R5 and R6 fragments and assembled structure next to the source page." />
          </section>

          <section id="small-molecule">
            <h2>Small-molecule structure and activity</h2>
            <ol>
              <li>Open the <a href={smallMoleculeExample}>tortozanthoxylamide result</a> and select compound 1. Compare the original drawing with the extracted structure on page 4.</li>
              <li>Expand the measurement values. Page 5 reports the cell-cycle percentages, and Figure 4 on page 6 provides the significance bound.</li>
              <li>Check the selectivity index against the <a href={smallMoleculePaper}>paper</a>. The prose reports 26.62 and Figure 3 reports 27.62. The result retains both with their source locations.</li>
            </ol>
            <Screenshot src={smallMolecule} title="Tortozanthoxylamide structure and measurements" alt="The source drawing for compound 1 is highlighted beside the extracted structure in Review." />
          </section>

          <section id="antibody">
            <h2>Antibody sequences and measurements</h2>
            <ol>
              <li>Open the <a href={antibodyExample}>trastuzumab result</a>. Select a sequence record to see its chain role and source pages in the <a href={antibodyPatent}>patent</a>.</li>
              <li>Use the page links to compare the figure with the formal sequence listing. The extraction combines identical sequences and retains their evidence pages.</li>
              <li>Scroll to the measurement records to compare the three samples. Select page 11 or 12 to read the tables for the reported values and reference criteria.</li>
            </ol>
            <Screenshot src={antibody} title="Trastuzumab sequence evidence" alt="The heavy- and light-chain records appear beside the patent’s chain figures." />
          </section>

          <section id="peptide">
            <h2>Cyclic peptide</h2>
            <p>Harness reviewed all 51 pages of <a href={peptidePatent}>US20200283483A1</a>. AR372 links the drawing in Figure 22 to Seq ID 15 and 28 measurements. The sequence listing and the example text differ on its Hoc substitution, so both source pages remain available.</p>
            <ol>
              <li>Open <strong>Cards</strong>, find AR372 and select its source crop to locate Figure 22.</li>
              <li>Compare the extracted structure with the source drawing. Open a link under <strong>Sequence evidence</strong> to check the source text. Switch to <strong>Table</strong> to compare measurements across compounds.</li>
            </ol>
            <p><a className="landing-button landing-primary" href={peptideExample}>Open cyclic peptide result</a></p>
            <Screenshot src={peptide} title="AR372 in Cards view" alt="The full patent shows the selected AR372 drawing beside its extracted structure, sequence and permeability values." />
          </section>

          <section id="example">
            <h2>PARP activity results</h2>
            <p>This earlier run of <a href={patent}>US20190062302A1</a> contains 61 structures and 26 assay records. It covers selected assays. Use the <a href={markushExample}>full patent run</a> for document-wide results.</p>
            <p><a className="landing-button landing-primary" href={example}>Open the PARP result</a></p>
            <ol>
              <li>In <strong>Cards</strong>, find <strong>OUL35</strong>. Click the source image to highlight its location on page 1.</li>
              <li>Select the extracted structure to inspect it in JSME. The sample is read-only. Switch to <strong>Table</strong> to review records together and use <strong>Columns</strong> to choose the assay fields you need.</li>
            </ol>
            <Screenshot src={review} title="Cards and PDF evidence" alt="The OUL35 card shows the original diagram and extracted structure, with the diagram highlighted on patent page 1." />
          </section>

          <HarnessGuide />
        </article>
      </main>
    </PublicLayout>
  );
}
