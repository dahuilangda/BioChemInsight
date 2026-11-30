import type { ReactNode } from 'react';
import './landing.css';

export const project = 'https://github.com/dahuilangda/BioChemInsight';
export const harness = 'https://github.com/dahuilangda/biocheminsight-harness';
export const workbench = '/workbench';
export const patent = 'https://patents.google.com/patent/US20190062302A1/en';
export const markushExample = '/workbench?pdf=3962467f66c24329976c664e11ca6a50&step=4&structureTask=2057157d480e442897052938a2b28d3f';
export const peptidePatent = 'https://patents.google.com/patent/US20200283483A1/en';
export const peptideExample = '/workbench?pdf=aeccb4fcece64be4af5a759c08dbbdb9&step=4&structureTask=7ea3a1e98d594529949eb160ebcaf03e';
export const peptideReference = 'https://pubchem.ncbi.nlm.nih.gov/compound/176873';
export const antibodyPatent = 'https://patents.google.com/patent/US20150104444A1/en';
export const smallMoleculePaper = 'https://doi.org/10.3390/M1070';
export const smallMoleculeExample = '/workbench?pdf=aaa2b5a982a14a2c91c85f74d7e8068d&step=4&structureTask=d6594d263eff4677be7fce0914aea07a';
export const antibodyExample = '/workbench?pdf=8e60ac81df2c4b74aa58e2a1a4db8223&step=4&fullPipelineTask=3ae46779e72e4b55906b34bba6c93974';
export const example = '/workbench?pdf=71d315677a5e4dd8b3d7e2b65001b3e6&step=4&fullPipelineTask=06091e24da9642b2a3ed86af488658fa';

export function Screenshot({ src, title, alt, detail, priority = false }: {
  src: string;
  title: string;
  alt: string;
  detail?: ReactNode;
  priority?: boolean;
}) {
  return (
    <figure className="landing-preview">
      <a href={src} aria-label={`View full-size screenshot: ${title}`}>
        <img src={src} width="1440" height="920" alt={alt} loading={priority ? 'eager' : 'lazy'} fetchPriority={priority ? 'high' : undefined} />
      </a>
      <figcaption><strong>{title}</strong>{detail && <span>{detail}</span>}</figcaption>
    </figure>
  );
}

export default function PublicLayout({ children, docs = false }: { children: ReactNode; docs?: boolean }) {
  return (
    <div className={docs ? 'landing landing--docs' : 'landing'} id="top">
      <header className="landing-header landing-width">
        <a className="landing-brand" href="/" aria-label="BioChemInsight home">
          <img src="/brand-mark.svg" width="30" height="30" alt="" />
          BioChemInsight
        </a>
        <nav aria-label="Main navigation">
          <a href="/docs" aria-current={docs ? 'page' : undefined}>Docs</a>
          <a href={docs ? '#harness' : '/docs#harness'}>Harness</a>
          <a href={project}>GitHub</a>
          <a className="landing-nav-workbench" href={workbench}>Workbench</a>
        </nav>
      </header>
      {children}
      <footer className="landing-footer landing-width">
        <a className="landing-brand" href="/">BioChemInsight</a>
        <nav aria-label="Project repositories">
          <a href={project}>BioChemInsight on GitHub</a>
          <a href={harness}>Harness on GitHub</a>
        </nav>
      </footer>
    </div>
  );
}
