import { useLayoutEffect } from 'react';
import ExampleEvidence from './components/ExampleEvidence';
import harnessEditors from './assets/harness-editors.webp';
import markush from './assets/markush-review.webp';
import peptide from './assets/peptide-review.webp';
import upload from './assets/parp-upload.webp';
import table from './assets/parp-table.webp';
import review from './assets/parp-review.webp';
import ExampleStructureEditor from './components/ExampleStructureEditor';
import antibody from './assets/antibody-review.webp';
import smallMolecule from './assets/small-molecule-review.webp';
import PublicLayout, {
  Screenshot, antibodyExample, antibodyPatent, example, harness, markushExample, patent, peptideExample,
  peptidePatent, smallMoleculeExample, smallMoleculePaper, workbench,
} from './PublicLayout';
import './docs.css';

const sections = [
  { label: 'Workbench', links: [['upload', 'Import and extract'], ['review', 'Review and export']] },
  { label: 'Walkthroughs', links: [['markush', 'Markush assembly'], ['small-molecule', 'Small molecule'], ['antibody', 'Antibody'], ['peptide', 'Cyclic peptide'], ['example', 'PARP activity']] },
  { label: 'Coding agents', links: [['harness', 'Harness setup'], ['harness-run', 'Run a PDF'], ['harness-status', 'Check job status']] },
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
            <Screenshot src={upload} title="Upload PDF" alt="The workbench shows a patent number field, Fetch PDF button and PDF drop area." />
          </section>

          <section id="review">
            <h2>Review and export</h2>
            <ol>
              <li>Check the compound ID, structure and source page. For activity records, compare the endpoint, value and unit with the original table. Treat missing values as gaps in the extraction.</li>
              <li>On your own job, select the extracted structure or <strong>Edit structure</strong> to open JSME. Correct atoms, bonds or stereochemistry and select <strong>Save structure</strong>. Use the practice editor below to try the same controls.</li>
              <li>Select <strong>Export</strong> in Review to download the results ZIP.</li>
            </ol>
            <ExampleStructureEditor />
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
            <figure className="docs-example-evidence">
              <ExampleEvidence />
              <figcaption className="landing-case-caption"><span>Match the extracted record to its source region.</span><a href={markush}>Full workbench screenshot <span aria-hidden="true">↗</span></a></figcaption>
            </figure>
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
              <li>Select the extracted structure to open it in JSME. The editor loads the saved coordinates where available. Switch to <strong>Table</strong> to review records together and use <strong>Columns</strong> to choose the assay fields you need.</li>
            </ol>
            <Screenshot src={review} title="Cards and PDF evidence" alt="The OUL35 card shows the original diagram and extracted structure, with the diagram highlighted on patent page 1." />
            <Screenshot src={table} title="Table view" alt="The patent PDF appears beside a table of compound IDs, source diagrams and extracted structures." />
          </section>

          <section id="harness">
            <div className="docs-harness-intro">
              <div>
                <h2>Set up the Harness</h2>
                <p>The Harness connects your coding agent to BioChemInsight over MCP. BioChemInsight processes the PDF and prepares page evidence. Your agent reads that evidence using the model in its current session.</p>
                <a className="landing-button landing-primary" href={harness}>Harness on GitHub</a>
              </div>
              <img src={harnessEditors} width={1200} height={800} alt="" loading="lazy" decoding="async" />
            </div>
            <ol>
              <li>Give your agent the <a href={harness}>Harness repository</a> and ask it to install and register <code>biocheminsight-harness</code> as an MCP server. If your client requires explicit configuration, follow the <a href={harness + '#manual-install-optional'}>manual setup</a>.</li>
              <li>Ask it to connect to <code>https://www.biocheminsight.top</code> and run <code>deployment_status</code>. If the tool is unavailable, check that your client loaded the MCP server.</li>
            </ol>
          </section>

          <section id="harness-run">
            <h2>Run a PDF from your agent</h2>
            <ol>
              <li>Give the agent the PDF path and tell it which structures, sequences or measurements to extract. Specify the records and units you want in the output.</li>
              <li>Keep the session active while the agent checks job status and answers page-reading requests. Requests arrive in batches, with an image when the agent needs to inspect a page or crop.</li>
              <li>Ask for the results archive and the workbench review link. Use the page references to check key values and investigate any flagged gaps.</li>
            </ol>
            <details>
              <summary>Tools for peptide and structure review</summary>
              <p>Use <code>assemble_peptide</code> and <code>decompose_peptide</code> for residue graphs and HELM. Use <code>render_structure</code> to draw a molecule with the workbench renderer. To retain a small molecule’s source layout, pass the Molfile with <code>preserve_source_pose</code>.</p>
            </details>
          </section>

          <section id="harness-status">
            <h2>Check job status</h2>
            <dl className="docs-status">
              <div><dt>Queued</dt><dd>Check your position and how many jobs are ahead. An estimated start time appears when the service has enough timing data.</dd></div>
              <div><dt>Running</dt><dd>Check progress and estimated time remaining when available.</dd></div>
              <div><dt>Awaiting perception</dt><dd>Ask the agent to read the pending requests and submit its answers. The job resumes after the answers are received.</dd></div>
              <div><dt>Completed</dt><dd>Download the archive or open the review link. Check any reported evidence gaps before using the data.</dd></div>
            </dl>
            <a href={harness + '/blob/main/WORKFLOW.md'}>Read the Harness workflow reference</a>
          </section>
        </article>
      </main>
    </PublicLayout>
  );
}
