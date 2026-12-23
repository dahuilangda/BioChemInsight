import { draftBlock } from './reviewEvidence';
import { measurementEdits } from './measurements';
import { peptideSequence, peptideSequenceColumn } from './peptideSequence';
import type { StructureRecord } from '../types';
import type { PdfTarget } from '../components/PdfPane';

export type CellRegion = Required<Pick<PdfTarget, 'page' | 'rect'>>;
export type CellTarget = {
  record: StructureRecord;
  key: string;
  label: string;
  kind: 'structure' | 'text';
  virtual: boolean;
  value: string;
};
export type CaptureSession = { target?: CellTarget };
export type CellResult = { structure: StructureRecord; image: string } | { text: string };

export function cellKind(key: string, record: StructureRecord, editable: boolean): CellTarget['kind'] | null {
  if (key === 'source' || key === 'structure' || key === 'smiles') {
    return record.STRUCTURE_TYPE === 'sequence_only' ? null : 'structure';
  }
  if (key.startsWith('assay:') || key === 'id' || key === 'sample') return 'text';
  if (editable && (key.startsWith('meta:') || ['seq-id', 'chain', 'sequence-label'].includes(key))) return 'text';
  return null;
}

export function captureIndex(rows: StructureRecord[], target: CellTarget): number {
  if (target.virtual) {
    if (rows.some(row => row.REVIEW_ASSAY_SOURCE === target.record.REVIEW_ASSAY_SOURCE)) return -1;
    return rows.length;
  }
  const id = target.record.RECORD_ID;
  if (!id) return rows.indexOf(target.record);
  return rows.findIndex(row => row.RECORD_ID === id && row.COMPOUND_ID === target.record.COMPOUND_ID);
}

export function cellSources(record: Record<string, unknown>): Record<string, CellRegion> {
  try {
    const sources = JSON.parse(String(record.USER_CELL_SOURCES || '{}'));
    if (sources && typeof sources === 'object' && !Array.isArray(sources)) return sources;
  } catch {
    return {};
  }
  return {};
}

export function editMeasurement(record: StructureRecord, column: string, value: string): StructureRecord {
  return {
    ...record, [column]: value,
    USER_MEASUREMENT_EDITS: JSON.stringify({ ...measurementEdits(record), [column]: value }),
    MEASUREMENT_REVIEW_SOURCE: 'user', MEASUREMENT_REVIEWED_AT: new Date().toISOString(),
  };
}

const textFields: Record<string, string> = {
  'seq-id': 'SEQUENCE_REF', chain: 'CHAIN_ROLE', 'sequence-label': 'USER_SOURCE_LABEL',
};

export function applyText(record: StructureRecord, key: string, text: string, region: CellRegion): StructureRecord {
  const value = text.trim();
  if (!value) throw new Error('Enter a value.');
  const next = { ...record, USER_CELL_SOURCES: JSON.stringify({ ...cellSources(record), [key]: region }) };
  if (key.startsWith('assay:')) return editMeasurement(next, key.slice(6), value);
  if (key === 'id' || key === 'sample') {
    return { ...next, COMPOUND_ID: value, ID_SOURCE: 'manual' };
  }
  if (key === 'meta:' + peptideSequenceColumn) {
    return { ...next, SEQUENCE_ORIGINAL: record.SEQUENCE_ORIGINAL ?? peptideSequence(record),
      SEQUENCE_REVIEW_SOURCE: 'user', SEQUENCE_TEXT: value, SEQUENCE_SMILES: '' };
  }
  const field = key.startsWith('meta:') ? key.slice(5) : textFields[key];
  if (!field) throw new Error('Select an editable field.');
  return { ...next, [field]: value };
}

export function attachStructure(original: StructureRecord, structure: StructureRecord, page: number): StructureRecord {
  const draft = draftBlock(structure);
  if (!structure.SMILES && !draft) throw new Error('No structure recognized. Adjust the box and retry.');
  if (structure.COMPOUND_ID && original.COMPOUND_ID && structure.COMPOUND_ID !== original.COMPOUND_ID) {
    throw new Error('The compound ID does not match this row.');
  }
  return {
    ...original, DRAFT_MOLBLOCK: '', STRUCTURE_RECOVERY_STATUS: '', STRUCTURE_IMAGE_POSE: '', Segment: '', Structure: '', PAGE_IMAGE_FILE: '', IMAGE_FILE: '', ...structure,
    RECORD_ID: original.RECORD_ID, COMPOUND_ID: original.COMPOUND_ID || structure.COMPOUND_ID,
    PAGE_NUM: page, RESULT_ONLY: 'false', STRUCTURE_TYPE: draft ? 'source_only' : 'complete_compound',
    IS_COMPLETE_COMPOUND: draft ? 'false' : 'true',
    STRUCTURE_REVIEW_SOURCE: 'user', MEASUREMENT_LINK_STATUS: 'user_linked',
    PREVIOUS_STRUCTURE_EVIDENCE: JSON.stringify({
      SMILES: original.SMILES, SEGMENT_FILE: original.SEGMENT_FILE, BOX_COORDS_FILE: original.BOX_COORDS_FILE,
    }),
  };
}
