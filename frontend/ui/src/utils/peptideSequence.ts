import type { StructureRecord } from '../types';

export const peptideSequenceColumn = 'SEQUENCE_TEXT';
export const peptideSequenceLabel = 'Sequence';

export function peptideSequence(record: StructureRecord): string {
  if (record.SEQUENCE_REVIEW_SOURCE === 'user') return String(record.SEQUENCE_TEXT || '').trim();
  for (const value of [record.PEPTIDE_NOTATION, record[peptideSequenceColumn]]) {
    if (typeof value === 'string' && value.trim()) return value.trim();
  }
  return '';
}
