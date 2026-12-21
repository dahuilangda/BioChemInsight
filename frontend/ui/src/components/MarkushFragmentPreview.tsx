import React from 'react';
import type { PdfTarget } from './PdfPane';
import { sourceRect } from '../utils/pdfEvidence';
import { fetchArtifact, renderSmiles } from '../api/client';

const PdfThumbnail = React.lazy(() => import('./PdfThumbnail'));

export interface MarkushFragmentSource {
  ref: string;
  position: string;
  page: number | null;
  box?: number[];
  box_path?: string;
  image_path?: string;
  source_text?: string;
  smiles?: string;
}

export function markushFragmentSources(value: unknown): MarkushFragmentSource[] {
  if (typeof value !== 'string' || !value) return [];
  try {
    const sources: MarkushFragmentSource[] = JSON.parse(value);
    return Array.isArray(sources) ? sources : [];
  } catch {
    return [];
  }
}

function MarkushFragmentPreview({ source, pdfId, region }: { source: MarkushFragmentSource; pdfId?: string; region?: PdfTarget['rect'] }) {
  const [image, setImage] = React.useState('');
  const [failed, setFailed] = React.useState(false);
  const usePdf = Boolean(pdfId && source.page && (region || source.box_path));
  const label = `${source.position} fragment`;
  React.useEffect(() => {
    if (usePdf || (!source.image_path && !source.smiles)) return;
    let active = true;
    setImage('');
    setFailed(false);
    const request = source.image_path
      ? fetchArtifact(source.image_path).then(artifact => `data:${artifact.mime_type};base64,${artifact.content}`)
      : renderSmiles(source.smiles!, { width: 240, height: 120 });
    request.then(value => { if (active) setImage(value); })
      .catch(() => { if (active) setFailed(true); });
    return () => { active = false; };
  }, [source.image_path, source.smiles, usePdf]);
  if (usePdf && pdfId && source.page) {
    return <React.Suspense fallback={<span className="preview-loading" />}>
      <PdfThumbnail pdfId={pdfId} page={source.page} boxPath={source.box_path} region={region} label={label} />
    </React.Suspense>;
  }
  if (image) return <img src={image} alt={label} decoding="async" />;
  return <span>{source.source_text || (failed || (!source.image_path && !source.smiles) ? 'Preview unavailable' : 'Loading…')}</span>;
}

export function AssemblySources({ record, pdfId, onLocate, onOpen }: {
  record: Record<string, unknown>;
  pdfId?: string;
  onLocate: (source: PdfTarget & { boxPath?: string }) => void;
  onOpen: (path: string, label: string) => void;
}) {
  const scaffoldPage = Number(record.MARKUSH_SCAFFOLD_PAGE);
  const sources = React.useMemo(() => {
    const scaffold: MarkushFragmentSource = {
      position: 'Scaffold', ref: String(record.MARKUSH_SCAFFOLD_REF ?? ''),
      page: scaffoldPage, image_path: String(record.MARKUSH_SCAFFOLD_IMAGE_FILE || ''),
      box_path: String(record.MARKUSH_SCAFFOLD_BOX_COORDS_FILE || ''),
    };
    return [scaffold, ...markushFragmentSources(record.MARKUSH_FRAGMENT_SOURCES)].map((source, index) => ({
      source, region: sourceRect(index === 0 ? record.MARKUSH_SCAFFOLD_REGION : source, Number(source.page)),
    }));
  }, [record, scaffoldPage]);
  return <div className="assembly-sources">
    {sources.map(({ source, region }, index) => {
      const page = Number(source.page);
      const canLocate = Boolean(pdfId && Number.isSafeInteger(page) && page > 0);
      const title = index === 0 ? 'Scaffold' : source.position + ' fragment';
      const label = canLocate ? title + ' · p.' + page : title;
      return <button type="button" key={index + ':' + source.ref} aria-label={label}
        title={canLocate && !region && !source.box_path ? label + ' · Page only' : label}
        disabled={!canLocate && !source.image_path}
        onClick={event => {
          event.stopPropagation();
          if (canLocate) onLocate({ page, rect: region, boxPath: source.box_path });
          else if (source.image_path) onOpen(source.image_path, title);
        }}>
        <MarkushFragmentPreview source={source} pdfId={pdfId} region={region} />
        <span>{source.position}{canLocate && <small>p.{page}</small>}</span>
      </button>;
    })}
  </div>;
}
