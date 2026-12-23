import type { StructureRecord } from '../types';
import { formatCellValue } from './format';

interface ReviewEvidenceRow {
  record: StructureRecord;
  boxCoordsPath: string;
  segmentImage: string | null;
  structurePreviewKey: string;
  structurePreview: string | null;
  isMarkushAssembled: boolean;
}

export function draftBlock(record: StructureRecord): string {
  if (record.SMILES || record.SEQUENCE_SMILES || typeof record.DRAFT_MOLBLOCK !== 'string') return '';
  return record.DRAFT_MOLBLOCK.trimEnd();
}

export function saveStructure(record: StructureRecord, smiles: string, molblock: string): StructureRecord {
  const updated: StructureRecord = {
    ...record, SMILES: smiles, MOLBLOCK: molblock, STRUCTURE_REVIEW_SOURCE: 'user',
    USER_LOCKED_FIELDS: JSON.stringify(['SMILES', 'MOLBLOCK']),
  };
  if (draftBlock(record)) {
    delete updated.DRAFT_MOLBLOCK;
    updated.STRUCTURE_RECOVERY_STATUS = 'corrected';
    if (record.STRUCTURE_TYPE === 'source_only') {
      updated.STRUCTURE_TYPE = 'complete_compound';
      updated.IS_COMPLETE_COMPOUND = 'true';
    }
  }
  return updated;
}

export function isMolecularReviewRow(record: StructureRecord): boolean {
  return record.STRUCTURE_TYPE !== 'sequence_only' && String(record.RESULT_ONLY).toLowerCase() !== 'true';
}

export function sequenceSourceLabel(record: StructureRecord): string {
  return record.STRUCTURE_TYPE === 'sequence_only' ? formatCellValue(record.USER_SOURCE_LABEL ?? record.COMPOUND_ID).trim() : '';
}

export function structureIdentityIssue(record: StructureRecord): string | null {
  if (record.STRUCTURE_TYPE === 'complete_compound' && String(record.SMILES ?? '').includes('*')) {
    return 'Unresolved atom (*). Check the source drawing.';
  }
  return record.STRUCTURE_RECOVERY_STATUS === 'source_name_graph_conflict'
    ? 'The source drawing differs from the printed chemical name.'
    : null;
}

export function hasSourceStructure(row: ReviewEvidenceRow): boolean {
  return isMolecularReviewRow(row.record) && Boolean(
    row.isMarkushAssembled || row.boxCoordsPath || row.segmentImage ||
    formatCellValue(row.record.Segment || row.record.SEGMENT_FILE).trim(),
  );
}

export function hasExtractedStructure(row: ReviewEvidenceRow): boolean {
  if (row.record.STRUCTURE_TYPE === 'sequence_only') return Boolean(row.structurePreviewKey);
  return isMolecularReviewRow(row.record) && Boolean(
    draftBlock(row.record) || row.structurePreview || row.structurePreviewKey || formatCellValue(row.record.SMILES || row.record.NAME_STRUCTURE_CANDIDATE).trim(),
  );
}

export function structureReviewIssue(record: StructureRecord): string | null {
  if (draftBlock(record) || record.STRUCTURE_REVIEW_SOURCE === 'user') return null;
  if (record.STRUCTURE_CONFIDENCE_REVIEW === 'source_graph_rejected') {
    return 'The extracted graph disagrees with the source drawing.';
  }
  if (String(record.STRUCTURE_IMAGE_VERIFIED).toLowerCase() === 'true') return null;
  if (['partial', 'unresolved'].includes(String(record.PEPTIDE_GRAPH_STATUS))) {
    return 'The peptide structure could not be verified at residue level.';
  }
  return null;
}
