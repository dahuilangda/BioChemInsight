import { useState } from 'react';

const fieldLabels: Record<string, string> = {
  assembly: 'Markush assembly',
  compound_id: 'Compound ID',
  coverage: 'Source coverage',
  identity_conflict: 'Chemical identity',
  independent_name: 'Independent name',
  measurement: 'Measurement',
  measurement_conflict: 'Conflicting measurements',
  measurement_discovery: 'Measurement coverage',
  measurement_ownership: 'Measurement attribution',
  ownership: 'Record attribution',
  peptide_structure: 'Peptide graph',
  result_records: 'Result tables',
  smiles: 'Molecular graph',
};

export interface EvidenceGap {
  gap_id: string;
  field?: string;
  row_index?: number;
  page?: number | string;
  reason: string;
  expected_subject?: string;
}

export interface EvidenceGapReport {
  coverage: { open_gaps: number; complete: boolean };
  gaps: EvidenceGap[];
}

export default function ReviewEvidenceGaps({ report, locate }: {
  report: EvidenceGapReport | null;
  locate: (gap: EvidenceGap) => void;
}) {
  const [field, setField] = useState('');
  if (!report) return <p>The review report is unavailable.</p>;

  const counts = new Map<string, number>();
  for (const gap of report.gaps) {
    const key = gap.field || 'other';
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const current = counts.has(field) ? field : '';
  const visible = current ? report.gaps.filter(gap => (gap.field || 'other') === current) : report.gaps;

  return (
    <div className="review-gap-content">
      {counts.size > 0 ? (
        <label>
          Evidence
          <select value={current} onChange={event => setField(event.currentTarget.value)}>
            <option value="">All ({report.gaps.length})</option>
            {Array.from(counts.entries(), ([key, count]) => (
              <option key={key} value={key}>{fieldLabels[key] || key.replaceAll('_', ' ')} ({count})</option>
            ))}
          </select>
        </label>
      ) : <p>No items need review.</p>}
      <ul aria-label="Evidence gaps">
        {visible.map((gap, index) => {
          const heading = [gap.page ? `Page ${gap.page}` : '', gap.expected_subject].filter(Boolean).join(' · ');
          const content = <>{heading && <strong>{heading}</strong>}{gap.reason}</>;
          return (
            <li key={`${gap.gap_id}:${index}`}>
              {gap.page || gap.row_index != null
                ? <button type="button" onClick={() => locate(gap)}>{content}</button>
                : <span>{content}</span>}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
