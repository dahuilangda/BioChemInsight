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
  busy: boolean;
  setBusy: (value: boolean) => void;
}

async function readRegion(pdfId: string, region: CellRegion, target: CellTarget): Promise<CellResult> {
  const payload = { page: region.page, ...region.rect };
  if (target.kind === 'text') {
    const { data } = await extractPdfRegion<{ text: string }>(pdfId, 'text', payload);
    return data;
  }
  const { data } = await extractPdfRegion<StructureRecord>(pdfId, 'recognize', payload);
  const image = await renderSmiles(String(data.SMILES), {
    width: 320, height: 150, molblock: String(data.MOLBLOCK || ''),
  });
  return { structure: data, image };
}

export default function CellCapture({ pdfId, target, region, apply, cancel, busy, setBusy }: Props) {
  const [result, setResult] = React.useState<CellResult>();
  const [error, setError] = React.useState('');
  const ready = target && region && region.rect.w >= .005 && region.rect.h >= .005;
  const submit = async () => {
    if (!target || !region || !ready || busy) return;
    setError('');
    try {
      if (result) {
        apply(target, region, result);
        cancel();
      } else {
        setBusy(true);
        setResult(await readRegion(pdfId, region, target));
      }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Adjust the selection and retry.');
    } finally {
      setBusy(false);
    }
  };
  const subject = target?.kind === 'structure' ? 'structure' : 'value';
  return <form className="cell-capture" onSubmit={event => { event.preventDefault(); void submit(); }}>
    <div className="cell-capture__info" aria-live="polite">
      <strong>{target?.label || 'Fill from PDF'}</strong>
      {error ? <span role="alert">{error}</span> : busy ? 'Reading selection…'
        : !target ? 'Choose a table cell.' : !region ? 'Draw a box around one ' + subject + '.'
        : result ? (target.value ? 'Replace existing ' + subject + '?' : 'Check the ' + subject + ' before saving.')
        : 'Adjust the box or recognize the ' + subject + '.'}
    </div>
    {result && ('text' in result
      ? <input aria-label="Recognized text" value={result.text} onChange={event => setResult({ text: event.target.value })} />
      : <img src={result.image} alt="Recognized structure" />)}
    {target && <button type="submit" disabled={!ready || busy || Boolean(result && 'text' in result && !result.text.trim())}>
      {result ? target.value ? 'Replace' : 'Apply' : 'Read ' + (target.kind === 'structure' ? 'structure' : 'text')}
    </button>}
    <button type="button" disabled={busy} onClick={cancel}>Cancel</button>
  </form>;
}
