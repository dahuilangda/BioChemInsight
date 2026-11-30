import jsmeReview from './assets/jsme-review.webp';
import jsmeDetail from './assets/jsme-review-detail.webp';
import harnessEditors from './assets/harness-editors.webp';
import markush from './assets/markush-review.webp';
import markushDetail from './assets/markush-review-detail.webp';
import peptide from './assets/peptide-review.webp';
import peptideDetail from './assets/peptide-review-detail.webp';
import antibody from './assets/antibody-review.webp';
import antibodyDetail from './assets/antibody-review-detail.webp';
import smallMolecule from './assets/small-molecule-review.webp';
import smallMoleculeDetail from './assets/small-molecule-review-detail.webp';
import PublicLayout, {
  antibodyExample, antibodyPatent, harness, markushExample, patent, peptideExample, peptidePatent,
  smallMoleculeExample, smallMoleculePaper, workbench,
} from './PublicLayout';

const examples = [
  {
    id: 'markush',
    label: 'Markush assembly',
    title: 'A scaffold, two substituents',
    description: 'Trace compound 17 back to its shared scaffold and the R5 and R6 substituents. The result keeps each source crop beside the assembled molecule.',
    source: 'US20190062302A1',
    sourceUrl: patent,
    result: markushExample,
    image: markush,
    detail: { image: markushDetail, width: 700, height: 487 },
    width: 1640,
    height: 1050,
    caption: 'Compound 17 with R6 selected in the patent.',
    alt: 'The review card shows separate images for the scaffold and both substituents beside the assembled structure.',
  },
  {
    id: 'small-molecule',
    label: 'Small molecule',
    title: 'Tortozanthoxylamide',
    description: 'Compare the extracted molecule with the drawing in the paper, then review compound 1’s reported activity and cell-cycle measurements.',
    source: 'Molbank M1070',
    sourceUrl: smallMoleculePaper,
    result: smallMoleculeExample,
    image: smallMolecule,
    detail: { image: smallMoleculeDetail, width: 592, height: 619 },
    width: 1440,
    height: 920,
    caption: 'Compound 1 highlighted in the original figure.',
    alt: 'The review card shows the source drawing, extracted structure and experimental results for compound 1.',
  },
  {
    id: 'antibody',
    label: 'Antibody',
    title: 'Trastuzumab chain sequences',
    description: 'Read the heavy and light chains by Seq ID. The result also records 22 measured attributes for each of the three samples.',
    source: 'US20150104444A1',
    sourceUrl: antibodyPatent,
    result: antibodyExample,
    image: antibody,
    detail: { image: antibodyDetail, width: 590, height: 714 },
    width: 1440,
    height: 920,
    caption: 'Seq ID 1 and Seq ID 2 shown beside the patent.',
    alt: 'The workbench lists the heavy and light chains with their sequences and source pages.',
  },
  {
    id: 'peptide',
    label: 'Cyclic peptide',
    title: 'AR372 structure and sequence',
    description: 'Follow AR372 from the drawing in Figure 22 to Seq ID 15 and its 28 reported permeability measurements.',
    source: 'US20200283483A1',
    sourceUrl: peptidePatent,
    result: peptideExample,
    image: peptide,
    detail: { image: peptideDetail, width: 590, height: 729 },
    width: 1440,
    height: 920,
    caption: 'Source drawing and extracted structure for AR372.',
    alt: 'The review card shows AR372’s patent crop, extracted structure, sequence reference and permeability results.',
  },
  {
    id: 'structure-editor',
    label: 'Structure editing',
    title: 'Edit a structure in JSME',
    description: 'Open an extracted structure in the editor to correct atoms, bonds or stereochemistry. Check the PDF before saving the structure to your job.',
    source: null,
    sourceUrl: null,
    result: null,
    image: jsmeReview,
    detail: { image: jsmeDetail, width: 960, height: 680 },
    width: 1440,
    height: 920,
    caption: 'Compound 1 open in the workbench’s JSME editor.',
    alt: 'The JSME editor shows compound 1 on a drawing canvas with atom and bond tools, above the workbench results.',
  },
];

function ExampleScreenshot({ example }: { example: (typeof examples)[number] }) {
  const { title, image, detail, width, height, caption, alt } = example;
  return (
    <figure className="landing-case-figure">
      <picture>
        <source media="(max-width: 32rem)" srcSet={detail.image} width={detail.width} height={detail.height} />
        <img src={image} width={width} height={height} alt={alt} loading="lazy" decoding="async" />
      </picture>
      <figcaption className="landing-case-caption">
        <span>{caption}</span>
        <a href={image} aria-label={`View full-size screenshot: ${title}`}>Full size <span aria-hidden="true">↗</span></a>
      </figcaption>
    </figure>
  );
}

export default function Landing() {
  return (
    <PublicLayout>
      <main>
        <section className="landing-hero landing-width" aria-labelledby="landing-title">
          <div className="landing-intro">
            <h1 id="landing-title">Extract chemical data from papers and patents</h1>
            <p className="landing-lead">
              Turn PDF figures, sequence listings and tables into reviewable records.
              Compare structures, sequences and measurements with their source pages before exporting.
            </p>
            <div className="landing-actions">
              <a className="landing-button landing-primary" href={workbench}>Open workbench</a>
              <a className="landing-button landing-secondary" href="/docs#harness">Use with a coding agent</a>
            </div>
          </div>
        </section>

        <section className="landing-review" aria-labelledby="landing-cases-title">
          <div className="landing-width landing-cases">
            <div className="landing-cases-heading">
              <h2 id="landing-cases-title">Example results</h2>
              <nav aria-label="Jump to an example">
                {examples.map(({ id, label }) => <a key={id} href={`#example-${id}`}>{label}</a>)}
              </nav>
            </div>
            <div className="landing-case-list">
              {examples.map((example) => {
                const { id, label, title, description, source, sourceUrl, result } = example;
                return <article key={id} id={`example-${id}`} aria-labelledby={`example-title-${id}`}>
                  <div className="landing-case-copy">
                    <p className="landing-case-source">{label} {sourceUrl && <a href={sourceUrl}>{source}</a>}</p>
                    <h3 id={`example-title-${id}`}>{title}</h3>
                    <p className="landing-case-description">{description}</p>
                    <div className="landing-actions">
                      {result && <a className="landing-button landing-case-open" href={result} aria-label={`Open result: ${title}`}>Open result <span aria-hidden="true">↗</span></a>}
                      <a className="landing-case-guide" href={`/docs#${id === 'structure-editor' ? 'review' : id}`} aria-label={`Walkthrough: ${title}`}>Walkthrough</a>
                    </div>
                  </div>
                  <ExampleScreenshot example={example} />
                </article>;
              })}
            </div>
          </div>
        </section>

        <section id="harness" className="landing-harness landing-width" aria-labelledby="landing-harness-title">
          <div className="landing-harness-copy">
            <h2 id="landing-harness-title">Run PDF extraction from your coding agent</h2>
            <p>Connect the Harness to Codex, Claude Code or another MCP client. Give your agent a PDF and tell it which structures, sequences or measurements to extract.</p>
            <p>Download the results with page references or open the job in the workbench to review individual records against the PDF.</p>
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
