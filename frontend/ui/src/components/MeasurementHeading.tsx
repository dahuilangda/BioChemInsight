import React from 'react';
import { createPortal } from 'react-dom';

export default function MeasurementHeading({ name, rename }: { name: string; rename?: () => void }) {
  const [anchor, setAnchor] = React.useState<DOMRect>();
  const [subject, endpoint] = name.split(/\s+·\s+/);
  const acronym = subject.match(/\(([A-Z][A-Z0-9-]{1,9})\)/)?.[1];
  const shortEndpoint = endpoint?.replace(/^.*?\(([a-zA-Z][a-zA-Z0-9-]{1,9})\)\s+(?=\()/, '$1 ');
  const metric = shortEndpoint?.replace(/\s+in\s+.+?(\s+\([^()]+\))$/i, '$1')
    .replace(/\s+\(as printed per cell\)/i, '').replace(/^secretion of /i, '');
  const concise = metric ? [subject.length <= 18 ? subject : acronym, metric].filter(Boolean).join(' · ') : subject;
  const label = concise.length > 27 ? concise.slice(0, 24).trimEnd() + '…' : concise;
  const show = (event: React.SyntheticEvent<HTMLButtonElement>) => setAnchor(event.currentTarget.getBoundingClientRect());
  React.useEffect(() => {
    if (!anchor) return;
    const hide = () => setAnchor(undefined);
    window.addEventListener('scroll', hide, true);
    return () => window.removeEventListener('scroll', hide, true);
  }, [anchor]);
  return <>
    {rename ? <button type="button" className="review-column-name" title="Rename column" onClick={rename}>{label}</button>
      : <span className="measurement-name">{label}</span>}
    <button type="button" className="measurement-info" aria-label={name} onFocus={show} onMouseEnter={show}
      onClick={event => { event.stopPropagation(); show(event); }} onBlur={() => setAnchor(undefined)} onMouseLeave={() => setAnchor(undefined)}
      onKeyDown={event => { if (event.key === 'Escape') setAnchor(undefined); }}>!</button>
    {anchor && createPortal(<div className="measurement-tooltip" role="tooltip"
      style={{ top: Math.max(8, Math.min(window.innerHeight - 180, anchor.bottom + 8)), left: Math.max(8, Math.min(anchor.left - 16, window.innerWidth - 368)) }}>{name}</div>, document.body)}
  </>;
}
