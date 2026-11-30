import type { StructureRecord } from '../types';

export const peptideSequenceColumn = 'SEQUENCE_TEXT';
export const peptideSequenceLabel = 'Peptide sequence';

export function peptideSequence(record: StructureRecord): string {
  for (const value of [record.PEPTIDE_NOTATION, record[peptideSequenceColumn]]) {
    if (typeof value === 'string' && value.trim()) return value.trim();
  }
  return '';
}
