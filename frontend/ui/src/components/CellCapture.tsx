import React from 'react';
import { extractPdfRegion, renderSmiles } from '../api/client';
import { draftBlock } from '../utils/reviewEvidence';
import type { StructureRecord } from '../types';
import type { CellRegion, CellResult, CellTarget } from '../utils/cellCapture';

interface Props {
  pdfId: string;
  target?: CellTarget;
  region?: CellRegion;
  apply: (target: CellTarget, region: CellRegion, result: CellResult) => void;
  cancel: () => void;
}

function CaptureProgress({ label }: { label: string }) {
  const [seconds, setSeconds] = React.useState(0);
  React.useEffect(() => {
    const start = performance.now();
    const timer = window.setInterval(() => setSeconds(Math.floor((performance.now() - start) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, []);

  return <span className="capture-progress">
    <span className="review-save-spinner" aria-hidden="true" />
    {label}
    {seconds > 0 && <span aria-hidden="true">{seconds}s</span>}
  </span>;
}

export default function CellCapture({ pdfId, target, region, apply, cancel }: Props) {
  const [result, setResult] = React.useState<CellResult>();
  const [error, setError] = React.useState('');
  const [reading, setReading] = React.useState('');
  const request = React.useRef<AbortController>();
  React.useEffect(() => () => request.current?.abort(), []);
  const draft = result && 'structure' in result && draftBlock(result.structure);
  const kind = target?.kind;
  const rect = region?.rect;
  const small = rect && (rect.w < .005 || rect.h < .005);
  const subject = kind === 'structure' ? 'structure' : 'value';

  const submit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!target || !region || small || reading) return;
    setError('');
    if (!result) {
      event.currentTarget.focus({ preventScroll: true });
      request.current = new AbortController();
      const { signal } = request.current;
      const payload = { page: region.page, ...region.rect };
      try {
        if (target.kind === 'text') {
          setReading('Reading text…');
          const { data } = await extractPdfRegion<{ text: string }>(pdfId, 'text', payload, signal);
          setResult(data);
        } else {
          setReading('Recognizing structure…');
          const { data } = await extractPdfRegion<StructureRecord>(pdfId, 'recognize', payload, signal);
          setReading('Rendering preview…');
          const block = draftBlock(data);
          const molblock = block || String(data.MOLBLOCK || '');
          const image = await renderSmiles(String(data.SMILES || ''), {
            width: 320, height: 150, molblock, draft: Boolean(block), preserveSourcePose: !block && Boolean(molblock), signal,
          });
          setResult({ structure: data, image });
        }
      } catch (cause) {
        if (!signal.aborted) setError(cause instanceof Error ? cause.message : 'Adjust the box and try again.');
      } finally {
        request.current = undefined;
        setReading('');
      }
      return;
    }
    if ('text' in result && !result.text.trim()) return;
    try {
      apply(target, region, result);
      cancel();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Select the cell again.');
    }
  };

  const hint = !region ? (target ? 'Draw around one ' + subject + '.' : 'Draw around a structure or value.')
    : small ? 'Enlarge the box.' : !target ? 'Choose a structure column for a molecule or a text cell for a value.'
    : reading ? <CaptureProgress label={reading} />
    : draft ? 'Needs correction'
    : result && target.value ? (kind === 'text' ? 'Current value · ' + target.value : 'Replace existing structure?') : '';

  return <form className="cell-capture" tabIndex={-1} onSubmit={submit}>
    <div className="cell-capture__info" aria-live="polite">
      <strong>{target?.label || 'Fill from PDF'}</strong>
      {error ? <span role="alert">{error}</span> : hint}
    </div>
    {result && ('text' in result
      ? <input aria-label="Recognized text" value={result.text} onChange={event => setResult({ text: event.target.value })} />
      : <img src={result.image} alt="Recognized structure" />)}
    <div className="cell-capture__buttons">
      {target && region && !small && !result && !reading && (
        <button type="submit" data-recognize title="Recognize selection (Enter)">{error ? 'Retry' : 'Recognize'}</button>
      )}
      <button type="button" onClick={cancel}>Cancel</button>
      {result && <button type="submit" title="Save to cell (Ctrl/⌘ Enter)" disabled={'text' in result && !result.text.trim()}>
        {draft ? target?.record.SMILES ? 'Edit before replacing' : 'Save draft' : target?.value ? 'Replace' : 'Apply'}
      </button>}
    </div>
  </form>;
}
