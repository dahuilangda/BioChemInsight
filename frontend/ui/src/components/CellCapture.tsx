import React from 'react';
import { extractPdfRegion, renderSmiles } from '../api/client';
import type { StructureRecord } from '../types';
import type { CellRegion, CellResult, CellTarget } from '../utils/cellCapture';

interface Props {
  pdfId: string;
  target?: CellTarget;
  region?: CellRegion;
  apply: (target: CellTarget, region: CellRegion, result: CellResult) => void;
  cancel: () => void;
}

async function readRegion(pdfId: string, region: CellRegion, kind: CellTarget['kind']): Promise<CellResult> {
  const payload = { page: region.page, ...region.rect };
  if (kind === 'text') {
    const { data } = await extractPdfRegion<{ text: string }>(pdfId, 'text', payload);
    return data;
  }
  const { data } = await extractPdfRegion<StructureRecord>(pdfId, 'recognize', payload);
  const image = await renderSmiles(String(data.SMILES), {
    width: 320, height: 150, molblock: String(data.MOLBLOCK || ''),
  });
  return { structure: data, image };
}

export default function CellCapture({ pdfId, target, region, apply, cancel }: Props) {
  const [result, setResult] = React.useState<CellResult>();
  const [error, setError] = React.useState('');
  const [attempt, setAttempt] = React.useState(0);
  const kind = target?.kind;
  const page = region?.page;
  const rect = region?.rect;
  const small = rect && (rect.w < .005 || rect.h < .005);
  const subject = kind === 'structure' ? 'structure' : 'value';

  React.useEffect(() => {
    if (!kind || !page || !rect || small) return;
    let active = true;
    const timer = window.setTimeout(async () => {
      try {
        const reading = await readRegion(pdfId, { page, rect }, kind);
        if (active) setResult(reading);
      } catch (cause) {
        if (active) setError(cause instanceof Error ? cause.message : 'Adjust the box and try again.');
      }
    }, 250);
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [pdfId, page, rect, kind, small, attempt]);

  const submit = () => {
    if (!target || !region || !result || ('text' in result && !result.text.trim())) return;
    try {
      apply(target, region, result);
      cancel();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Select the cell again.');
    }
  };

  const hint = !region ? (target ? 'Draw around one ' + subject + '.' : 'Draw around a structure or value.')
    : small ? 'Enlarge the box.' : !target ? 'Choose a structure column for a molecule or a text cell for a value.'
    : !result ? (kind === 'structure' ? 'Reading structure…' : 'Reading text…')
    : target.value ? (kind === 'text' ? 'Current value · ' + target.value : 'Replace existing structure?') : '';

  return <form className="cell-capture" onSubmit={event => { event.preventDefault(); submit(); }}>
    <div className="cell-capture__info" aria-live="polite">
      <strong>{target?.label || 'Fill from PDF'}</strong>
      {error ? <span role="alert">{error}</span> : hint}
    </div>
    {result && ('text' in result
      ? <input aria-label="Recognized text" value={result.text} onChange={event => setResult({ text: event.target.value })} />
      : <img src={result.image} alt="Recognized structure" />)}
    <div className="cell-capture__buttons">
      <button type="button" onClick={cancel}>Cancel</button>
      {error && !result && <button type="button" onClick={() => { setError(''); setAttempt(n => n + 1); }}>Retry</button>}
      {result && <button type="submit" title="Save to cell (Ctrl/⌘ Enter)" disabled={'text' in result && !result.text.trim()}>
        {target?.value ? 'Replace' : 'Apply'}
      </button>}
    </div>
  </form>;
}
