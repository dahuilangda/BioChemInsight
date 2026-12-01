import { publicExampleHref } from './publicExamples';
import { useEffect, useRef, useState, type ReactNode } from 'react';
import './landing.css';

export const project = 'https://github.com/dahuilangda/BioChemInsight';
export const harness = 'https://github.com/dahuilangda/biocheminsight-harness';
export const workbench = '/workbench';
export const patent = 'https://patents.google.com/patent/US20190062302A1/en';
export const markushExample = publicExampleHref('markush');
export const peptidePatent = 'https://patents.google.com/patent/US20200283483A1/en';
export const peptideExample = publicExampleHref('peptide');
export const antibodyPatent = 'https://patents.google.com/patent/US20150104444A1/en';
export const smallMoleculePaper = 'https://doi.org/10.3390/M1070';
export const smallMoleculeExample = publicExampleHref('smallMolecule');
export const antibodyExample = publicExampleHref('antibody');
export const example = publicExampleHref('parp');

export function Screenshot({ src, title, alt, detail, priority = false, width = 1440, height = 920 }: {
  src: string;
  title: string;
  alt: string;
  detail?: ReactNode;
  priority?: boolean;
  width?: number;
  height?: number;
}) {
  return (
    <figure className="landing-preview">
      <a href={src} aria-label={`View full-size screenshot: ${title}`}>
        <img src={src} width={width} height={height} alt={alt} loading={priority ? 'eager' : 'lazy'} fetchPriority={priority ? 'high' : undefined} />
      </a>
      <figcaption><strong>{title}</strong>{detail && <span>{detail}</span>}</figcaption>
    </figure>
  );
}

export default function PublicLayout({ children, docs = false }: { children: ReactNode; docs?: boolean }) {
  const header = useRef<HTMLElement>(null);
  const [showTop, setShowTop] = useState(false);
  useEffect(() => {
    if (!header.current) return;
    const observer = new IntersectionObserver(([entry]) => setShowTop(!entry.isIntersecting));
    observer.observe(header.current);
    return () => observer.disconnect();
  }, []);

  function scrollToTop() {
    header.current?.querySelector('a')?.focus({ preventScroll: true });
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    window.scrollTo({ top: 0, behavior: reduceMotion ? 'instant' : 'smooth' });
  }

  return (
    <div className={docs ? 'landing landing--docs' : 'landing'} id="top">
      <header ref={header} className="landing-header landing-width">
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
        <div className="landing-footer-project">
          <a className="landing-brand" href="/">BioChemInsight</a>
          <p>Source code licensed under the <a href={project + '/blob/main/LICENSE'}>MIT License</a>.</p>
        </div>
        <nav aria-label="Project repositories">
          <a href={project}>BioChemInsight on GitHub</a>
          <a href={harness}>Harness on GitHub</a>
        </nav>
      </footer>
      {showTop && <button type="button" className="landing-back-top" aria-label="Back to top" title="Back to top" onClick={scrollToTop}>↑</button>}
    </div>
  );
}
