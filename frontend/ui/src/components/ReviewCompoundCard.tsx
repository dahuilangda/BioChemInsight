import React from 'react';
import MeasurementHeading from './MeasurementHeading';
import SequenceReadings, { type SequenceGroup } from './SequenceReadings';
import DeleteRow from './DeleteRow';
import type { StructureRecord } from '../types';
import { formatCellValue } from '../utils/format';
import { peptideSequence, peptideSequenceLabel } from '../utils/peptideSequence';
import { hasExtractedStructure, hasSourceStructure, isMolecularReviewRow, sequenceSourceLabel, structureIdentityIssue, structureReviewIssue } from '../utils/reviewEvidence';
import { evidencePages } from '../utils/pdfEvidence';
import { measurementEdits } from '../utils/measurements';
import CompoundIdInput from './CompoundIdInput';
import ReviewValueInput from './ReviewValueInput';
import MarkushFragmentPreview, { markushFragmentSources } from './MarkushFragmentPreview';
import SourcePosePreview from './SourcePosePreview';

const PdfThumbnail = React.lazy(() => import('./PdfThumbnail'));

export interface CompoundCardRow {
  group?: SequenceGroup;
  index: number;
  record: StructureRecord;
  primaryPageNumber: number | null;
  boxCoordsPath: string;
  segmentImage: string | null;
  segmentSource: string;
  structurePreviewKey: string;
  structurePreview: string | null;
  isMarkushAssembled: boolean;
  scaffoldPageNumber: number | null;
  scaffoldBoxCoordsPath: string;
  displayedScaffoldImage: string | null;
  assayData: Record<string, unknown>;
  pagePreviewImage: string | null;
  pagePreviewSource: string;
}
interface SourceTarget { page: number; boxPath?: string }
interface Props {
  onToggleSequence: (index: number) => void;
  row: CompoundCardRow;
  pdfId?: string;
  active: boolean;
  canEdit: boolean;
  canOpenStructure: boolean;
  canEditValues: boolean;
  previewUnavailable: boolean;
  measurementColumns: readonly string[];
  artifactErrors: Readonly<Record<string, string>>;
  onLocate: (row: CompoundCardRow, source?: SourceTarget) => void;
  onSelect: (row: CompoundCardRow) => void;
  onSaveId: (index: number, value: string) => void;
  onSaveSequence: (index: number, field: string, value: string) => void;
  onLocateMeasurement: (row: CompoundCardRow, column: string) => void;
  onSaveMeasurement: (index: number, record: StructureRecord, column: string, value: string) => void;
  onEdit: (index: number) => void;
  onDelete: (index: number) => void;
  onOpenArtifact: (source: unknown, label?: string, options?: { rowIndex?: number | null }) => void;
  onRetryArtifact: (path: string) => void;
}
interface SourcePreviewProps {
  pdfId?: string;
  page: number | null;
  label: string;
  boxPath?: string;
  image?: string | null;
  path?: string;
}
const SourcePreview = React.memo(function SourcePreview({ pdfId, page, label, boxPath, image, path }: SourcePreviewProps) {
  if (!pdfId || !page) return image ? <img src={image} alt={label} loading="lazy" decoding="async" /> : null;
  return (
    <React.Suspense fallback={<span className="preview-loading" aria-label={`Loading ${label}`} />}>
      <PdfThumbnail pdfId={pdfId} page={page} boxPath={boxPath} label={label} fallback={image} fallbackPath={path} />
    </React.Suspense>
  );
});

function OpenIcon() {
  return <svg className="button-icon button-icon--small" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M14 4h6v6M20 4 10 14M20 14v6H4V4h6" /></svg>;
}
function reviewNotice(record: StructureRecord): string | null {
  if (record.SEQUENCE_STATUS === 'source_conflict') return 'The source gives different sequence notations for this label.';
  if (record.SEQUENCE_STATUS === 'unresolved') return 'Sequence needs review.';
  if (record.STRUCTURE_TYPE === 'sequence_only') return record.SEQUENCE_STATUS === 'incomplete' ? 'The full sequence could not be verified.' : null;
  const issue = structureReviewIssue(record) || structureIdentityIssue(record);
  if (issue) return issue;
  if (!record.SMILES && record.NAME_STRUCTURE_CANDIDATE) return 'Review the proposed structure.';
  if (!record.SMILES && String(record.RESULT_ONLY).toLowerCase() === 'true') return 'No linked structure.';
  if (record.MEASUREMENT_LINK_STATUS === 'identifier_unverified' || !formatCellValue(record.COMPOUND_ID)) return 'Verify the compound ID.';
  if (['needs_review', 'failed'].includes(String(record.LOCAL_EVIDENCE_STATUS))) return 'Review source evidence.';
  return null;
}

const ReviewCompoundCard = React.memo(function ReviewCompoundCard({
  row, pdfId, active, canEdit, canOpenStructure, canEditValues, previewUnavailable,
  measurementColumns, artifactErrors, onLocate, onSelect, onSaveId, onSaveMeasurement, onSaveSequence, onLocateMeasurement,
  onToggleSequence, onEdit, onDelete, onOpenArtifact, onRetryArtifact,
}: Props) {
  const { index, record, segmentImage, segmentSource, structurePreview, displayedScaffoldImage } = row;
  const compoundId = formatCellValue(record.COMPOUND_ID);
  const sequence = peptideSequence(record);
  const sequenceOnly = record.STRUCTURE_TYPE === 'sequence_only';
  const sequenceRef = formatCellValue(record.SEQUENCE_REF);
  const sourceLabel = sequenceSourceLabel(record);
  const sampleOnly = String(record.RESULT_ONLY).toLowerCase() === 'true' && !record.SMILES;
  const showSource = hasSourceStructure(row);
  const showExtracted = hasExtractedStructure(row);
  const sequencePages = evidencePages([{
    source_pages: sequenceOnly ? record.source_pages : undefined,
    SEQUENCE_EVIDENCE_PAGES: record.SEQUENCE_EVIDENCE_PAGES,
  }]).sort((left, right) => left - right);
  const fragments = markushFragmentSources(record.MARKUSH_FRAGMENT_SOURCES);
  const label = compoundId || formatCellValue(record.SEQUENCE_REF) || String(index + 1);
  const notice = row.group ? null : reviewNotice(record);
  const edits = React.useMemo(() => measurementEdits(record), [record]);
  const columns = React.useMemo(() => measurementColumns.filter(column => (
    column !== 'Source annotation' && (formatCellValue(row.assayData[column]) || Object.prototype.hasOwnProperty.call(edits, column))
  )), [measurementColumns, row.assayData, edits]);
  const originalPath = String(record.Segment || record.SEGMENT_FILE || '');
  const sourceError = originalPath ? artifactErrors[originalPath] : undefined;
  const select = () => onSelect(row);
  const handleClick = (event: React.MouseEvent<HTMLElement>) => {
    const target = event.target as Element;
    if (target.closest('button,a,summary')) return;
    if (!active || !target.closest('input,textarea,select,[contenteditable="true"]')) select();
  };
  const handleFocus = (event: React.FocusEvent<HTMLElement>) => {
    if ((event.target as Element).matches(".review-value-input")) return;
    if (!active && (event.target as Element).matches('input,textarea,select,[contenteditable="true"]')) select();
  };
  const handleKey = (event: React.KeyboardEvent<HTMLElement>) => {
    if (event.target === event.currentTarget && (event.key === 'Enter' || event.key === ' ')) {
      event.preventDefault(); select();
    }
  };
  const openSource = () => pdfId ? onLocate(row) : onOpenArtifact(segmentSource || segmentImage, `Source — ${label}`);
  const renderValues = (names: readonly string[]) => (
    <dl className="review-card__assays">
      {names.map(column => (
        <div key={column}>
          <dt><MeasurementHeading name={column} /></dt>
          <dd onClick={event => { event.stopPropagation(); onLocateMeasurement(row, column); }}><ReviewValueInput value={row.assayData[column]} label={`${column} for compound ${label}`} disabled={!canEditValues}
            onSave={value => onSaveMeasurement(index, record, column, value)} /></dd>
        </div>
      ))}
    </dl>
  );

  return (
    <article className={`review-card${active ? ' review-card--active' : ''}`} data-row-index={index} tabIndex={0}
      aria-label={sequenceOnly ? (sequenceRef ? `Seq ID ${sequenceRef}` : compoundId || 'Sequence') : `${sampleOnly ? 'Sample' : 'Compound'} ${label}`} aria-current={active ? 'true' : undefined}
      onFocusCapture={handleFocus} onClick={handleClick} onKeyDown={handleKey}>
      <div className="review-card__header">
        <div className="review-card__identity">
          <span className="review-card__eyebrow">{sequenceOnly ? (sequenceRef ? 'Seq ID' : 'Source label') : sampleOnly ? 'Sample' : 'Compound ID'}</span>
          {sequenceOnly ? <strong>{sequenceRef || compoundId || '—'}</strong> : sampleOnly ? <strong>{compoundId}</strong> : (
            <CompoundIdInput initialValue={compoundId} rowIndex={index} disabled={!canEdit} onSave={onSaveId} />
          )}
          {sequenceRef && sourceLabel && <span>{sourceLabel}</span>}
        </div>
        {canEdit && canEditValues && <DeleteRow onDelete={() => onDelete(index)} />}
        <button type="button" className="review-card__page review-card__page-button" disabled={!row.primaryPageNumber}
          aria-label={`Open source page ${row.primaryPageNumber || ''}`} onClick={() => onLocate(row)}>
          {row.primaryPageNumber ? `Page ${row.primaryPageNumber}` : 'No source page'} <OpenIcon />
        </button>
      </div>
      {notice && (!sampleOnly || sequenceOnly) && <p className="review-card__notice">{notice}</p>}
      {(showSource || showExtracted) && <div className={`review-card__images${showSource && showExtracted ? '' : ' review-card__images--single'}`}>
        {showSource && <figure className="review-card__figure">
          <figcaption className="review-card__figure-heading">{row.isMarkushAssembled ? 'Assembly sources' : 'Source evidence'}</figcaption>
          {segmentImage || pdfId && row.primaryPageNumber || row.isMarkushAssembled && (fragments.length || displayedScaffoldImage) ? (
            <>
              {row.isMarkushAssembled ? <div className="review-card__assembly-source">
                {(row.scaffoldPageNumber || displayedScaffoldImage) && (
                  <button type="button" className="review-card__image-surface" aria-label={`Locate scaffold for compound ${label}`}
                    onClick={() => {
                      if (pdfId && row.scaffoldPageNumber) onLocate(row, { page: row.scaffoldPageNumber, boxPath: row.scaffoldBoxCoordsPath || undefined });
                      else onOpenArtifact(displayedScaffoldImage, `Scaffold — ${label}`);
                    }}>
                    <SourcePreview pdfId={pdfId} page={row.scaffoldPageNumber} boxPath={row.scaffoldBoxCoordsPath || undefined}
                      image={displayedScaffoldImage} path={String(record.MARKUSH_SCAFFOLD_IMAGE_FILE || '')} label="Assembly scaffold source" />
                    <span className="review-card__source-kind">Scaffold</span>
                  </button>
                )}
                {fragments.map(source => (
                  <button key={source.ref} type="button" className="review-card__image-surface"
                    aria-label={`Locate ${source.position} fragment for compound ${label}`}
                    onClick={() => {
                      if (pdfId && source.page) onLocate(row, { page: source.page, boxPath: source.box_path });
                      else onOpenArtifact(source.image_path, `${source.position} fragment — ${label}`);
                    }}>
                    <MarkushFragmentPreview source={source} pdfId={pdfId} />
                    <span className="review-card__source-kind" title={source.source_text ? `Table text: ${source.source_text}` : undefined}>{source.position}{source.source_text ? ` · ${source.source_text}` : ''}</span>
                  </button>
                ))}
              </div> : (
                <button type="button" className="review-card__image-surface" title="Show source in PDF" aria-label={`Locate source for compound ${label}`} onClick={openSource}>
                  <SourcePreview pdfId={pdfId} page={row.primaryPageNumber} boxPath={row.boxCoordsPath || undefined}
                    image={segmentImage} path={segmentSource} label="Source structure" />
                </button>
              )}
              {!pdfId && <button type="button" className="review-card__enlarge" aria-label={`Enlarge original for compound ${label}`} title="Enlarge original" onClick={openSource}><OpenIcon /></button>}
            </>
          ) : !pdfId && row.pagePreviewImage && !originalPath ? (
            <button type="button" className="review-card__image-surface" onClick={() => onOpenArtifact(row.pagePreviewSource || row.pagePreviewImage, `Source — ${label}`, { rowIndex: index })}>
              <img src={row.pagePreviewImage} alt="Source page" loading="lazy" decoding="async" />
            </button>
          ) : (
            <button type="button" className="review-card__image-placeholder" disabled={!row.primaryPageNumber && !sourceError}
              onClick={() => sourceError ? onRetryArtifact(originalPath) : onLocate(row)}>
              {sourceError ? 'Retry source image' : originalPath ? 'Loading source…' : row.primaryPageNumber ? `View source page ${row.primaryPageNumber}` : 'Source unavailable'}
            </button>
          )}
        </figure>}
        {showExtracted && <figure className="review-card__figure">
          <figcaption className="review-card__figure-heading">Extracted structure</figcaption>
          <button type="button" className={`review-card__image-surface${structurePreview ? '' : ' review-card__image-surface--empty'}`}
            title={sequenceOnly ? 'Enlarge structure' : 'Open in JSME'}
            aria-label={`Open extracted structure for compound ${label}`} disabled={sequenceOnly ? !structurePreview : !canOpenStructure}
            onClick={() => sequenceOnly ? onOpenArtifact(structurePreview, 'Sequence-derived structure') : onEdit(index)}>
            {structurePreview ? <img src={structurePreview} alt="Extracted structure" loading="lazy" decoding="async" /> : (
              <span className="review-card__empty-structure"><span aria-hidden="true">＋</span>
                {record.SMILES || record.SEQUENCE_SMILES ? previewUnavailable ? 'Review structure' : 'Loading structure…' : record.NAME_STRUCTURE_CANDIDATE ? 'Review proposed structure' : 'Add structure'}
              </span>
            )}
          </button>
        </figure>}
      </div>}
      {segmentImage && segmentSource === record.SEGMENT_FILE &&
        <SourcePosePreview image={segmentImage} value={record.STRUCTURE_IMAGE_POSE} />}
      {row.isMarkushAssembled && displayedScaffoldImage && !segmentImage && !pdfId && (
        <details className="review-card__scaffold"><summary>Scaffold</summary>
          <button type="button" onClick={() => onOpenArtifact(displayedScaffoldImage, `Scaffold — ${label}`, { rowIndex: index })}>
            <img src={displayedScaffoldImage} alt="Scaffold" loading="lazy" decoding="async" />
          </button>
        </details>
      )}
      {(sequence || !sequenceOnly && sequenceRef) && (
        <dl className="review-card__sequence">
          {!sequenceOnly && sequenceRef && (
            <>
              <dt>Seq ID</dt>
              <dd>{sequenceRef}</dd>
            </>
          )}
          {row.group && <dd><SequenceReadings group={row.group} toggle={() => onToggleSequence(index)}
            locate={(source, page) => onLocate({ ...row, record: source }, { page })} /></dd>}
          {sequence && (!row.group || row.group.expanded) && <>
            <dt>{formatCellValue(record.CHAIN_ROLE) || peptideSequenceLabel}</dt>
            <dd>{sequenceOnly && canEditValues
              ? <ReviewValueInput value={sequence} label={`Sequence for ${label}`} onSave={value => onSaveSequence(index, 'SEQUENCE_TEXT', value)} />
              : sequence}</dd>
          </>}
          {!row.group && pdfId && sequencePages.length > 0 && (
            <>
              <dt className="review-card__sequence-sources">Sequence evidence</dt>
              <dd className="review-card__sequence-pages">
                {sequencePages.map(page => (
                  <button key={page} type="button" className="small-btn" onClick={() => onLocate(row, { page })}>
                    Page {page}
                  </button>
                ))}
              </dd>
            </>
          )}
        </dl>
      )}
      {record.ANNOTATION_TEXT && <details className="review-card__source-note"><summary>Original caption</summary><p>{formatCellValue(record.ANNOTATION_TEXT)}</p></details>}
      {columns.length > 0 && renderValues(columns.slice(0, 4))}
      {columns.length > 4 && <details className="review-card__more-values"><summary>+{columns.length - 4} values</summary>{renderValues(columns.slice(4))}</details>}
      {canEdit && isMolecularReviewRow(record) && <div className="review-card__actions">
        {isMolecularReviewRow(record) && <button type="button" className="small-btn" aria-label="Edit structure" onClick={() => onEdit(index)}>Edit structure</button>}
      </div>}
    </article>
  );
});

export default ReviewCompoundCard;
