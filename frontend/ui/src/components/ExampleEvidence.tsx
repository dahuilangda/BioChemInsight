import { useState } from 'react';
import page4 from '../assets/markush-evidence-4.webp';
import page8 from '../assets/markush-evidence-8.webp';
import page14 from '../assets/markush-evidence-14.webp';
import sources from '../assets/markush-evidence.json';
import { normalizeEvidenceRect } from '../utils/pdfEvidence';
import './example-evidence.css';

const pageImages: Record<number, string> = { 4: page4, 8: page8, 14: page14 };

export default function ExampleEvidence() {
  const [selected, setSelected] = useState(sources[2]);
  const [loaded, setLoaded] = useState<number>();
  const [failed, setFailed] = useState<number>();
  const rect = normalizeEvidenceRect(selected.coordinates);

  return (
    <div className="example-evidence">
      <div className="example-evidence-records" role="group" aria-label="Example records">
        <p>Select a record to locate it in the PDF.</p>
        {sources.map((entry) => (
          <button type="button" key={entry.id} aria-pressed={entry.id === selected.id} onClick={() => setSelected(entry)}>
            <span><strong>{entry.label}</strong><small>{entry.evidence}</small></span>
            <span>Page {entry.page}</span>
          </button>
        ))}
      </div>
      <div className="example-evidence-view">
        <p role="status">{failed === selected.page ? `Could not load PDF page ${selected.page}` : `PDF page ${selected.page}`}</p>
        <div className="example-evidence-page">
          <img key={selected.id} src={pageImages[selected.page]} width={selected.width} height={selected.height}
            alt={`Patent PDF page ${selected.page}`} loading="lazy" decoding="async"
            onLoad={() => { setLoaded(selected.page); setFailed(undefined); }} onError={() => setFailed(selected.page)} />
          {rect && loaded === selected.page && failed !== selected.page && (
            <span className="example-evidence-box" role="img" aria-label={`Highlighted source for ${selected.evidence}`}
              style={{ left: `${rect.x * 100}%`, top: `${rect.y * 100}%`, width: `${rect.w * 100}%`, height: `${rect.h * 100}%` }} />
          )}
        </div>
      </div>
    </div>
  );
}
