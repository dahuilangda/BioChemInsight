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

export function isMolecularReviewRow(record: StructureRecord): boolean {
  return record.STRUCTURE_TYPE !== 'sequence_only' && String(record.RESULT_ONLY).toLowerCase() !== 'true';
}

export function hasSourceStructure(row: ReviewEvidenceRow): boolean {
  return isMolecularReviewRow(row.record) && Boolean(
    row.isMarkushAssembled || row.boxCoordsPath || row.segmentImage ||
    formatCellValue(row.record.Segment || row.record.SEGMENT_FILE).trim(),
  );
}

export function hasExtractedStructure(row: ReviewEvidenceRow): boolean {
  return isMolecularReviewRow(row.record) && Boolean(
    row.structurePreview || row.structurePreviewKey || formatCellValue(row.record.SMILES || row.record.NAME_STRUCTURE_CANDIDATE).trim(),
  );
}
