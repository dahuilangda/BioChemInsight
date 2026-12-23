import React from 'react';

export default function ReviewValueInput({ value, label, disabled, onSave, onActivate }: {
  value: unknown; label: string; disabled?: boolean; onActivate?: () => void; onSave: (value: string) => void;
}) {
  const original = value == null ? '' : String(value);
  const [draft, setDraft] = React.useState(original);
  const canceled = React.useRef(false);
  React.useEffect(() => setDraft(original), [original]);
  const conflicting = /\[(?:p\.|source)/.test(original) && original.includes(';');
  const [editing, setEditing] = React.useState(false);
  if (disabled) return <span>{original || '—'}</span>;
  if (!editing) return <button type="button" aria-label={label} className="review-inline-value"
    onClick={event => { event.stopPropagation(); onActivate?.(); setEditing(true); }}>{original || '—'}</button>;
  return <input autoFocus onClick={event => event.stopPropagation()} className={`review-value-input${conflicting ? ' review-value-input--conflict' : ''}`} type="text" aria-label={label} title={conflicting ? `Conflicting source readings — check the PDF before correcting: ${original}` : 'Click to correct · Enter to save · Escape to cancel'}
    value={draft} disabled={disabled} placeholder="—" onChange={(event) => setDraft(event.target.value)}
    onFocus={() => { canceled.current = false; }}
    onBlur={() => { setEditing(false); if (!canceled.current && draft !== original) onSave(draft); }}
    onKeyDown={(event) => {
      if (event.nativeEvent.isComposing) return;
      if (event.key === 'Enter') { event.stopPropagation(); event.currentTarget.blur(); }
      if (event.key === 'Escape') { event.stopPropagation(); canceled.current = true; setDraft(original); event.currentTarget.blur(); }
    }} />;
}
