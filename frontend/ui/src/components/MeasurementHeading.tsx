import React from 'react';
import { createPortal } from 'react-dom';
import { useAssayContext } from '../utils/assayContext';

const showPage = (page: number) => window.dispatchEvent(new CustomEvent('bci:show-page', { detail: { page } }));

export default function MeasurementHeading({ name, rename, taskId }: { name: string; rename?: () => void; taskId?: string }) {
  const [anchor, setAnchor] = React.useState<DOMRect>();
  const button = React.useRef<HTMLButtonElement>(null);
  const panel = React.useRef<HTMLDivElement>(null);
  const { status, context } = useAssayContext(taskId);
  const description = context.find(item => item.column === name);
  const [subject, endpoint] = name.split(/\s+·\s+/);
  const acronym = subject.match(/\(([A-Z][A-Z0-9-]{1,9})\)/)?.[1];
  const shortEndpoint = endpoint?.replace(/^.*?\(([a-zA-Z][a-zA-Z0-9-]{1,9})\)\s+(?=\()/, '$1 ');
  const metric = shortEndpoint?.replace(/\s+in\s+.+?(\s+\([^()]+\))$/i, '$1')
    .replace(/\s+\(as printed per cell\)/i, '').replace(/^secretion of /i, '');
  const concise = metric ? [subject.length <= 18 ? subject : acronym, metric].filter(Boolean).join(' · ') : subject;
  const label = concise.length > 27 ? concise.slice(0, 24).trimEnd() + '…' : concise;
  const show = (target: Element) => setAnchor(target.getBoundingClientRect());
  React.useEffect(() => {
    if (!anchor) return;
    const inside = (node: EventTarget | null) => node instanceof Node
      && Boolean(button.current?.contains(node) || panel.current?.contains(node));
    const hide = () => setAnchor(undefined);
    const leave = (event: Event) => { if (!inside(event.target)) hide(); };
    const scroll = (event: Event) => { if (!panel.current?.contains(event.target as Node)) hide(); };
    const key = (event: KeyboardEvent) => {
      if (event.key === 'Escape') { event.preventDefault(); hide(); button.current?.focus(); }
    };
    document.addEventListener('pointerdown', leave);
    document.addEventListener('focusin', leave);
    window.addEventListener('scroll', scroll, true);
    document.addEventListener('keydown', key);
    return () => {
      document.removeEventListener('pointerdown', leave);
      document.removeEventListener('focusin', leave);
      window.removeEventListener('scroll', scroll, true);
      document.removeEventListener('keydown', key);
    };
  }, [anchor]);
  const below = anchor ? window.innerHeight - anchor.bottom : 0;
  const pages = [...new Set(description?.protocol_pages ?? [])].sort((a, b) => a - b);
  const pageLinks = (list: number[]) => list.map((page, index) => (
    <React.Fragment key={page}>{index > 0 && ', '}<button type="button" className="measurement-tooltip__page" onClick={() => showPage(page)}>p. {page}</button></React.Fragment>
  ));
  return <>
    {rename ? <button type="button" className="review-column-name" title="Rename column" onClick={rename}>{label}</button>
      : <span className="measurement-name">{label}</span>}
    <button ref={button} type="button" className="measurement-info" aria-label={`${name}: method and values`} aria-expanded={Boolean(anchor)}
      onFocus={event => show(event.currentTarget)} onMouseEnter={event => show(event.currentTarget)}
      onClick={event => { event.stopPropagation(); show(event.currentTarget); }}
      onKeyDown={event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); show(event.currentTarget); } }}>!</button>
    {anchor && createPortal(<div ref={panel} className="measurement-tooltip" role="dialog" aria-label={`${name}: method and values`}
      onMouseLeave={() => setAnchor(undefined)}
      style={{
        left: Math.max(8, Math.min(anchor.left - 16, window.innerWidth - 476)),
        ...(below >= 240 ? { top: anchor.bottom + 6, maxHeight: Math.min(560, below - 12) } : { bottom: window.innerHeight - anchor.top + 6, maxHeight: Math.min(560, anchor.top - 12) }),
      }}>
      <h4>{name}</h4>
      {status === 'loading' && <p className="measurement-tooltip__note">Reading how this assay is performed…</p>}
      {status === 'failed' && <p className="measurement-tooltip__note">The assay method could not be read for this document.</p>}
      {description && <>
        {description.assay_class !== 'Other' && <p className="measurement-tooltip__class">
          {description.assay_class} · {description.result_type}{description.unit && !description.result_type.endsWith(`(${description.unit})`) ? ` (${description.unit})` : ''}
        </p>}
        <h5>How it is measured</h5>
        {description.method || description.data_analysis
          ? <>{description.method && <p>{description.method}</p>}{description.data_analysis && <p>{description.data_analysis}</p>}
            {pages.length > 0 && <p className="measurement-tooltip__pages">Protocol on {pageLinks(pages)}</p>}</>
          : <p className="measurement-tooltip__note">Not described in this document.</p>}
        {description.value_meaning && <><h5>What the values mean</h5><p>{description.value_meaning}</p></>}
        {description.legend.length > 0 && <table className="measurement-tooltip__legend"><tbody>
          {description.legend.map(row => <tr key={row.symbol}><td>{row.symbol}</td><td>{row.meaning}</td></tr>)}
        </tbody></table>}
        {description.related_results.length > 0 && <>
          <h5>Also reported for this assay</h5>
          <ul className="measurement-tooltip__related">{description.related_results.map(item => (
            <li key={item.name}>{item.name} <span className="measurement-tooltip__pages">({pageLinks([item.page])})</span></li>))}
          </ul>
        </>}
        {description.assay_class !== 'Other' && description.standard_missing.length > 0 && <p className="measurement-tooltip__pages">
          Standard fields not reported: {description.standard_missing.join('; ')}.</p>}
        {description.evidence.length > 0 && <details className="measurement-tooltip__evidence"><summary>Source quotes</summary>
          {description.evidence.map((item, index) => <blockquote key={index}>{item.quote} <span className="measurement-tooltip__pages">({pageLinks([item.page])})</span></blockquote>)}
        </details>}
      </>}
    </div>, document.body)}
  </>;
}
