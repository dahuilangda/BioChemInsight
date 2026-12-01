import React from 'react';
import { fetchArtifact, renderSmiles } from '../api/client';

const PdfThumbnail = React.lazy(() => import('./PdfThumbnail'));

export interface MarkushFragmentSource {
  ref: string;
  position: string;
  page: number | null;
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

export default function MarkushFragmentPreview({ source, pdfId }: { source: MarkushFragmentSource; pdfId?: string }) {
  const [image, setImage] = React.useState('');
  const [failed, setFailed] = React.useState(false);
  const usePdf = Boolean(pdfId && source.page && source.box_path);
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
      <PdfThumbnail pdfId={pdfId} page={source.page} boxPath={source.box_path} label={label} />
    </React.Suspense>;
  }
  if (image) return <img src={image} alt={label} decoding="async" />;
  return <span>{source.source_text || (failed || (!source.image_path && !source.smiles) ? 'Preview unavailable' : 'Loading…')}</span>;
}
