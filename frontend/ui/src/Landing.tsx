import markush from './assets/markush-review.webp';
import peptide from './assets/peptide-review.webp';
import antibody from './assets/antibody-review.webp';
import smallMolecule from './assets/small-molecule-review.webp';
import PublicLayout, {
  Screenshot, antibodyExample, antibodyPatent, harness, markushExample, patent, peptideExample, peptidePatent,
  smallMoleculeExample, smallMoleculePaper, workbench,
} from './PublicLayout';

export default function Landing() {
  return (
    <PublicLayout>
      <main>
        <section className="landing-hero landing-width" aria-labelledby="landing-title">
          <div className="landing-intro">
            <h1 id="landing-title">Extract chemical data from PDFs</h1>
            <p className="landing-lead">
              BioChemInsight extracts structures, peptide and antibody sequences, and experimental results from papers and patents.
              Review each record alongside the source PDF, then export your results.
            </p>
            <div className="landing-actions">
              <a className="landing-button landing-primary" href={workbench}>Open workbench</a>
              <a className="landing-button landing-secondary" href="/docs#harness">Try the Harness</a>
            </div>
            <p className="landing-access">No account required.</p>
          </div>
        </section>

        <section className="landing-review" aria-labelledby="landing-cases-title">
          <div className="landing-width landing-cases">
            <h2 id="landing-cases-title">Example results</h2>
            <div className="landing-case-grid">
              <article>
                <h3>Small molecule · Markush assembly</h3>
                <p>Review the scaffold, the R5 and R6 substituents, and the assembled structure for compound 17.</p>
                <Screenshot src={markush} title="Compound 17 · PARP inhibitors" alt="The Review card shows a scaffold, both substituents and the assembled compound, with R6 highlighted in the patent." detail={<a href={patent}>US20190062302A1</a>} />
                <div className="landing-actions">
                  <a className="landing-text-link" href={markushExample}>Open Markush result</a>
                  <a className="landing-text-link" href="/docs#markush">Walkthrough</a>
                </div>
              </article>
              <article>
                <h3>Small molecule · Tortozanthoxylamide</h3>
                <p>Compare compound 1 with its source drawing and review the reported activity and cell-cycle results.</p>
                <Screenshot src={smallMolecule} title="Tortozanthoxylamide · Compound 1" alt="The workbench highlights the source molecule beside the extracted structure and measured activity." detail={<a href={smallMoleculePaper}>Molbank M1070</a>} />
                <div className="landing-actions">
                  <a className="landing-text-link" href={smallMoleculeExample}>Open small-molecule result</a>
                  <a className="landing-text-link" href="/docs#small-molecule">Walkthrough</a>
                </div>
              </article>
              <article>
                <h3>Antibody · Trastuzumab</h3>
                <p>Review heavy- and light-chain sequences alongside 22 measured attributes for each of three sample records.</p>
                <Screenshot src={antibody} title="Trastuzumab · Chain sequences" alt="The workbench shows the extracted heavy chain beside the patent’s heavy- and light-chain figures." detail={<a href={antibodyPatent}>US20150104444A1</a>} />
                <div className="landing-actions">
                  <a className="landing-text-link" href={antibodyExample}>Open antibody result</a>
                  <a className="landing-text-link" href="/docs#antibody">Walkthrough</a>
                </div>
              </article>
              <article>
                <h3>Cyclic peptide · Cilengitide</h3>
                <p>Review the peptide sequence alongside its structure and the patent table. The sequence shows the ring closure, D-Phe and N-methylvaline.</p>
                <Screenshot src={peptide} title="Cilengitide · Table 1" alt="The workbench shows Cilengitide’s cyclic peptide sequence and reference structure beside its patent table." detail={<a href={peptidePatent}>US20200283483A1</a>} />
                <div className="landing-actions">
                  <a className="landing-text-link" href={peptideExample}>Open cyclic peptide result</a>
                  <a className="landing-text-link" href="/docs#peptide">Walkthrough</a>
                </div>
              </article>
            </div>
          </div>
        </section>

        <section id="harness" className="landing-harness landing-width" aria-labelledby="landing-harness-title">
          <div>
            <p className="landing-eyebrow">MCP integration</p>
            <h2 id="landing-harness-title">Run extractions from your coding agent</h2>
          </div>
          <div>
            <p>Use the Harness in Codex, Claude Code or another MCP client. Give it a PDF and tell it what to extract. Ask for a table or report with source pages, then open the job in the workbench for review.</p>
            <div className="landing-actions">
              <a className="landing-button landing-primary" href="/docs#harness">Set up the Harness</a>
              <a className="landing-button landing-secondary" href={harness}>Harness on GitHub</a>
            </div>
          </div>
        </section>
      </main>
    </PublicLayout>
  );
}
