import harnessEditors from './assets/harness-editors.webp';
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
            <div className="landing-case-list">
              <article>
                <div className="landing-case-copy">
                  <h3>Small molecule · Markush assembly</h3>
                  <p>Review the scaffold, the R5 and R6 substituents, and the assembled structure for compound 17.</p>
                  <div className="landing-actions">
                    <a className="landing-text-link" href={markushExample}>Open Markush result</a>
                    <a className="landing-text-link" href="/docs#markush">Walkthrough</a>
                  </div>
                </div>
                <Screenshot src={markush} title="Compound 17 · PARP inhibitors" alt="The Review card shows a scaffold, both substituents and the assembled compound, with R6 highlighted in the patent." detail={<a href={patent}>US20190062302A1</a>} />
              </article>
              <article>
                <div className="landing-case-copy">
                  <h3>Small molecule · Tortozanthoxylamide</h3>
                  <p>Compare compound 1 with its source drawing and review the reported activity and cell-cycle results.</p>
                  <div className="landing-actions">
                    <a className="landing-text-link" href={smallMoleculeExample}>Open small-molecule result</a>
                    <a className="landing-text-link" href="/docs#small-molecule">Walkthrough</a>
                  </div>
                </div>
                <Screenshot src={smallMolecule} title="Tortozanthoxylamide · Compound 1" alt="The workbench highlights the source molecule beside the extracted structure and measured activity." detail={<a href={smallMoleculePaper}>Molbank M1070</a>} />
              </article>
              <article>
                <div className="landing-case-copy">
                  <h3>Antibody · Trastuzumab</h3>
                  <p>Review heavy- and light-chain sequences alongside 22 measured attributes for each of three sample records.</p>
                  <div className="landing-actions">
                    <a className="landing-text-link" href={antibodyExample}>Open antibody result</a>
                    <a className="landing-text-link" href="/docs#antibody">Walkthrough</a>
                  </div>
                </div>
                <Screenshot src={antibody} title="Trastuzumab · Chain sequences" alt="The workbench lists Seq IDs, chain roles and sample measurements beside the patent page." detail={<a href={antibodyPatent}>US20150104444A1</a>} />
              </article>
              <article>
                <div className="landing-case-copy">
                  <h3>Cyclic peptide · Integrin ligands</h3>
                  <p>Compare the patent drawing, redrawn structure and sequence reference. Open AR372 to review its 28 permeability results.</p>
                  <div className="landing-actions">
                    <a className="landing-text-link" href={peptideExample}>Open cyclic peptide result</a>
                    <a className="landing-text-link" href="/docs#peptide">Walkthrough</a>
                  </div>
                </div>
                <Screenshot src={peptide} title="AR372 · Figure 22" alt="The workbench shows the AR372 source crop and extracted structure, Seq ID 15, and permeability results." detail={<a href={peptidePatent}>US20200283483A1</a>} />
              </article>
            </div>
          </div>
        </section>

        <section id="harness" className="landing-harness landing-width" aria-labelledby="landing-harness-title">
          <div className="landing-harness-copy">
            <h2 id="landing-harness-title">Extract PDFs from your coding agent</h2>
            <p>Connect BioChemInsight Harness to Codex, Claude Code or another MCP client. Give your agent a paper or patent and describe the structures, sequences or measurements you need.</p>
            <p>The agent can review source pages as the job runs. When it finishes, download the results with page references or open them in the workbench to verify individual records.</p>
            <div className="landing-actions">
              <a className="landing-button landing-primary" href="/docs#harness">Set up the Harness</a>
              <a className="landing-button landing-secondary" href={harness}>Harness on GitHub</a>
            </div>
          </div>
          <img className="landing-harness-art" src={harnessEditors} width={1200} height={800} alt="" loading="lazy" decoding="async" />
        </section>
      </main>
    </PublicLayout>
  );
}
