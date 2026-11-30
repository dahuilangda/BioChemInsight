import { useLayoutEffect } from 'react';
import markush from './assets/markush-review.webp';
import peptide from './assets/peptide-review.webp';
import upload from './assets/parp-upload.webp';
import table from './assets/parp-table.webp';
import review from './assets/parp-review.webp';
import editor from './assets/parp-editor.webp';
import antibody from './assets/antibody-review.webp';
import smallMolecule from './assets/small-molecule-review.webp';
import PublicLayout, {
  Screenshot, antibodyExample, antibodyPatent, example, harness, markushExample, patent, peptideExample,
  peptidePatent, smallMoleculeExample, smallMoleculePaper, workbench,
} from './PublicLayout';
import './docs.css';

const sections = [
  ['upload', 'Import and extract'],
  ['markush', 'Markush assembly'],
  ['peptide', 'Cyclic peptide'],
  ['small-molecule', 'Small molecule'],
  ['antibody', 'Antibody'],
  ['example', 'PARP activity results'],
  ['review', 'Review and export'],
  ['harness', 'Set up the Harness'],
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
            {sections.map(([id, label]) => <a key={id} href={`#${id}`}>{label}</a>)}
          </nav>
        </aside>
        <article className="docs-article">
          <header className="docs-title">
            <h1>Documentation</h1>
            <p>Run a PDF in the workbench, check the extracted data, or connect BioChemInsight to your coding agent.</p>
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

          <section id="markush">
            <h2>Markush assembly</h2>
            <p>Open the assembled structures for <a href={patent}>US20190062302A1</a>. In <strong>Cards</strong>, find compound <strong>17</strong> under <strong>Assembly sources</strong>.</p>
            <ol>
              <li>Select <strong>Scaffold</strong>, <strong>R5</strong> or <strong>R6</strong> to open its source page. R5 is printed as Me in the table and R6 has a structure drawing.</li>
              <li>Check both attachment sites in the assembled structure before exporting.</li>
            </ol>
            <p>For compound 18, the full drawing on PDF page 8 and the R6 fragment on page 14 differ at a ring nitrogen. The result preserves both structures and links the Table 1 measurements to the page 14 assembly.</p>
            <p><a className="landing-button landing-primary" href={markushExample}>Open Markush result</a></p>
            <Screenshot src={markush} title="Markush scaffold, two substituents and assembled structure" alt="Compound 17 is shown with its scaffold, R5 and R6 fragments and assembled structure next to the source page." />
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

          <section id="small-molecule">
            <h2>Complete small molecule</h2>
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
            <Screenshot src={antibody} title="Trastuzumab sequence evidence" alt="The sequence and sample columns appear beside the patent’s chain figures." />
          </section>

          <section id="example">
            <h2>PARP activity results</h2>
            <p>The example uses <a href={patent}>US20190062302A1</a>, a 22-page patent application about PARP inhibitors. The run reported 61 structures and 26 assay records, with incomplete assay coverage.</p>
            <p><a className="landing-button landing-primary" href={example}>Open the PARP result</a></p>
            <ol>
              <li>In <strong>Cards</strong>, find <strong>OUL35</strong>. Click the source image to highlight its location on page 1.</li>
              <li>Open the extracted structure to enlarge the same drawing shown in the result. Drawings use the source coordinates when verified. Switch to <strong>Table</strong> to review records together and use <strong>Columns</strong> to choose the assay fields you need.</li>
            </ol>
            <Screenshot src={review} title="Cards and PDF evidence" alt="The OUL35 card shows the original diagram and extracted structure, with the diagram highlighted on patent page 1." />
            <Screenshot src={table} title="Table view" alt="The patent PDF appears beside a table of compound IDs, source diagrams and extracted structures." />
          </section>

          <section id="review">
            <h2>Review and export</h2>
            <ol>
              <li>Check the compound ID, structure and source page. For activity records, compare the endpoint, value and unit with the original table. Treat missing values as gaps in the extraction.</li>
              <li>On your own job, select <strong>Edit structure</strong> to correct atoms, bonds or stereochemistry, then select <strong>Save structure</strong>. On the shared example, close the editor without saving.</li>
              <li>Select <strong>Export</strong> in Review to download the results ZIP.</li>
            </ol>
            <Screenshot src={editor} title="Structure editor" alt="The JSME editor shows the editable OUL35 structure over the workbench." />
          </section>

          <section id="harness">
            <h2>Set up the Harness</h2>
            <p>The Harness lets an MCP-compatible coding agent run BioChemInsight with its existing model access and retrieve the results.</p>
            <ol>
              <li>Give your agent the <a href={harness}>Harness repository</a> and ask it to install and register <code>biocheminsight-harness</code> as an MCP server. Follow the <a href={harness + '#manual-install-optional'}>manual setup</a> if your client requires explicit configuration.</li>
              <li>Ask the agent to connect to <code>https://www.biocheminsight.top</code> and check the deployment connection.</li>
              <li>Give it a path to a local PDF and state what you want back. Ask the agent to keep polling the job and answer pending requests as they arrive.</li>
            </ol>
            <pre><code>{'Analyze ./patent.pdf. Extract compound structures and reported activity values. Include compound IDs, units, source pages, and gaps in the report. Return the workbench review link.'}</code></pre>
            <p>Use <code>assemble_peptide</code> or <code>decompose_peptide</code> to work with residue graphs and HELM. Use <code>render_structure</code> for the same drawing as the workbench. For a small molecule, pass the Molfile to retain the source pose.</p>
            <p><a href={harness + '/blob/main/WORKFLOW.md'}>Harness workflow reference</a></p>
          </section>
        </article>
      </main>
    </PublicLayout>
  );
}
