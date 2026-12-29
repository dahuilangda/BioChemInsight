import React from 'react';
import { fetchArtifact, prepareJSMEMolblock, renderSmiles, validateCorrection } from '../api/client';
import {
  buildJSMEInitOptions,
  getJSMEMolfile,
  getJSMESmiles,
  loadJSME,
  type JsmeApplet,
} from '../utils/jsme';
import { trimWhitespace } from '../utils/trimWhitespace';
import { useStructureIssues } from '../utils/useStructureIssues';
import './structure-editor.css';

const SOURCE_SHARE = { min: 24, max: 66, key: 'bci:structure-editor:source-share', initial: 36 };
type ReferenceKey = 'source' | 'reference';
interface VisualSize { width: number; height: number }

const clampShare = (value: number) => Math.min(SOURCE_SHARE.max, Math.max(SOURCE_SHARE.min, Math.round(value)));

function readSourceShare() {
  try {
    const stored = JSON.parse(localStorage.getItem(SOURCE_SHARE.key) ?? String(SOURCE_SHARE.initial));
    return typeof stored === 'number' && Number.isFinite(stored)
      ? Math.min(SOURCE_SHARE.max, Math.max(SOURCE_SHARE.min, stored)) : SOURCE_SHARE.initial;
  } catch { return SOURCE_SHARE.initial; }
}

interface StructureEditorModalProps {
  open: boolean;
  initialSmiles: string;
  initialMolblock?: string;
  draft?: boolean;
  sourceImage?: string;
  segmentSource?: string;
  sourceReference?: React.ReactNode;
  extractedImage?: string;
  showExtractedReference?: boolean;
  proposalName?: string;
  referenceNote?: string;
  compoundLabel?: string;
  demo?: boolean;
  readOnly?: boolean;
  onCancel: () => void;
  onSave: (payload: { smiles: string; molblock?: string; image?: string }) => void;
}

function viewportBounds() {
  const margin = window.innerWidth <= 640 || window.innerHeight < 560 ? 8 : 24;
  const width = Math.max(1, window.innerWidth - margin * 2);
  const height = Math.max(1, window.innerHeight - margin * 2);
  return { margin, width, height, minWidth: Math.min(640, width), minHeight: Math.min(520, height) };
}

function initialPanelLayout() {
  const bounds = viewportBounds();
  const width = Math.min(1200, bounds.width);
  const height = Math.min(800, bounds.height);
  return {
    size: { width, height },
    position: {
      x: Math.max(bounds.margin, (window.innerWidth - width) / 2),
      y: Math.max(bounds.margin, (window.innerHeight - height) / 2),
    },
  };
}

const StructureEditorModal: React.FC<StructureEditorModalProps> = ({
  open,
  initialSmiles,
  initialMolblock,
  draft = false,
  sourceImage,
  segmentSource,
  sourceReference,
  extractedImage,
  showExtractedReference = false,
  proposalName,
  referenceNote,
  compoundLabel,
  demo = false,
  readOnly = false,
  onCancel,
  onSave,
}) => {
  const editorHostRef = React.useRef<HTMLDivElement | null>(null);
  const editorMountRef = React.useRef<HTMLDivElement | null>(null);
  const editorRef = React.useRef<JsmeApplet | null>(null);
  const dirtyRef = React.useRef(false);
  const [isLoading, setIsLoading] = React.useState(true);
  const [isSaving, setIsSaving] = React.useState(false);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const { issues, check, schedule, report, clear } = useStructureIssues(draft && !readOnly);
  const [renderedReference, setRenderedReference] = React.useState<{
    smiles: string; molblock?: string; image: string;
  } | null>(null);
  const [zoomed, setZoomed] = React.useState<{ label: string; image: string } | null>(null);
  const [sourceShare, setSourceShare] = React.useState(readSourceShare);
  const [trimmedSource, setTrimmedSource] = React.useState<string | undefined>(undefined);
  const [segmentImage, setSegmentImage] = React.useState<string | undefined>(undefined);
  const [segmentFailed, setSegmentFailed] = React.useState(false);
  const [trimmedReference, setTrimmedReference] = React.useState<string | undefined>(undefined);
  const [ratios, setRatios] = React.useState<Partial<Record<ReferenceKey, number>>>({});
  const [collapsed, setCollapsed] = React.useState<Partial<Record<ReferenceKey, boolean>>>({});
  const [visualSizes, setVisualSizes] = React.useState<Partial<Record<ReferenceKey, VisualSize>>>({});
  const originalBase = sourceImage ?? segmentImage;
  const originalImage = trimmedSource ?? originalBase;
  const rendered = showExtractedReference && Boolean(initialSmiles || initialMolblock)
    ? (renderedReference?.smiles === initialSmiles && renderedReference.molblock === initialMolblock
      ? renderedReference.image : undefined) || extractedImage
    : undefined;
  const referenceImage = trimmedReference;
  const hasReferences = Boolean(originalBase || sourceReference || proposalName || rendered);
  const [resizing, setResizing] = React.useState(false);
  const asideRef = React.useRef<HTMLElement | null>(null);
  const ratiosRef = React.useRef(ratios);
  ratiosRef.current = ratios;
  const workspaceRef = React.useRef<HTMLDivElement | null>(null);
  const zoomRef = React.useRef<HTMLDivElement | null>(null);
  const zoomTriggerRef = React.useRef<HTMLButtonElement | null>(null);
  const panelRef = React.useRef<HTMLDivElement | null>(null);
  const dragRef = React.useRef<{ offsetX: number; offsetY: number } | null>(null);
  const resizeRef = React.useRef<{
    pointerId: number;
    startWidth: number;
    startHeight: number;
    startX: number;
    startY: number;
  } | null>(null);
  const editorIdRef = React.useRef(`jsme-editor-modal-${Math.random().toString(36).slice(2)}`);
  const MIN_WIDTH = 640;
  const MIN_HEIGHT = 520;
  const [panelPosition, setPanelPosition] = React.useState(() => initialPanelLayout().position);
  const [panelSize, setPanelSize] = React.useState(() => initialPanelLayout().size);

  React.useLayoutEffect(() => {
    if (!open) return;
    const layout = initialPanelLayout();
    setPanelPosition(layout.position);
    setPanelSize(layout.size);
  }, [open]);

  React.useEffect(() => {
    if (!open || !showExtractedReference || (!initialSmiles && !initialMolblock)) return;
    let active = true;
    const options = { width: 800, height: 560, molblock: initialMolblock, draft, imageFormat: 'svg' as const };
    void renderSmiles(initialSmiles, { ...options, preserveSourcePose: Boolean(initialMolblock) })
      .catch(() => renderSmiles(initialSmiles, options))
      .then(image => {
        if (active) setRenderedReference({ smiles: initialSmiles, molblock: initialMolblock, image });
      })
      .catch(() => undefined);
    return () => { active = false; };
  }, [open, showExtractedReference, initialSmiles, initialMolblock, draft]);

  React.useEffect(() => {
    if (zoomed) zoomRef.current?.querySelector<HTMLButtonElement>('button')?.focus();
    else zoomTriggerRef.current?.focus({ preventScroll: true });
  }, [zoomed]);

  React.useEffect(() => {
    try { localStorage.setItem(SOURCE_SHARE.key, JSON.stringify(sourceShare)); } catch { return; }
  }, [sourceShare]);

  React.useEffect(() => {
    setSegmentImage(undefined);
    setSegmentFailed(false);
    if (!open || sourceImage || !segmentSource) return;
    let active = true;
    void fetchArtifact(segmentSource).then(artifact => {
      if (!active) return;
      if (artifact.mime_type.startsWith('image/')) {
        setSegmentImage(`data:${artifact.mime_type};base64,${artifact.content}`);
      } else setSegmentFailed(true);
    }).catch(() => { if (active) setSegmentFailed(true); });
    return () => { active = false; };
  }, [open, sourceImage, segmentSource]);

  React.useEffect(() => {
    setTrimmedSource(undefined);
    if (!open || !originalBase) return;
    let active = true;
    void trimWhitespace(originalBase).then(image => { if (active) setTrimmedSource(image); });
    return () => { active = false; };
  }, [open, originalBase]);

  React.useEffect(() => {
    setTrimmedReference(undefined);
    if (!open || !rendered) return;
    let active = true;
    void trimWhitespace(rendered).then(image => { if (active) setTrimmedReference(image); });
    return () => { active = false; };
  }, [open, rendered]);

  const fitReferences = React.useCallback(() => {
    const aside = asideRef.current;
    if (!aside) return;
    if (window.matchMedia('(max-width: 700px)').matches) { setVisualSizes({}); return; }
    const figures = [...aside.querySelectorAll<HTMLElement>('figure[data-reference]')]
      .filter(figure => !figure.dataset.collapsed);
    const entries = figures.map(figure => {
      const visual = figure.querySelector<HTMLElement>('.structure-editor__visual');
      const canvas = visual?.querySelector('canvas');
      const key = figure.dataset.reference as ReferenceKey;
      const ratio = ratiosRef.current[key] ?? (canvas?.width && canvas?.height ? canvas.width / canvas.height : undefined);
      const bounds = figure.getBoundingClientRect();
      return {
        key, ratio, width: bounds.width,
        chrome: bounds.height - (visual?.getBoundingClientRect().height ?? 0),
        height: ratio && visual ? bounds.width / ratio : 0,
      };
    });
    const style = getComputedStyle(aside);
    const available = aside.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)
      - Math.max(0, figures.length - 1) * (parseFloat(style.rowGap) || 0)
      - entries.reduce((sum, entry) => sum + entry.chrome, 0);
    const wanted = entries.reduce((sum, entry) => sum + entry.height, 0);
    const scale = wanted > available && wanted > 0 ? Math.max(0, available) / wanted : 1;
    const next: Partial<Record<ReferenceKey, VisualSize>> = Object.fromEntries(entries.map(entry => {
      const height = Math.floor(entry.height * scale);
      return [entry.key, { width: Math.min(entry.width, Math.floor(height * (entry.ratio ?? 1))), height }];
    }));
    setVisualSizes(previous => (Object.keys(next).length === Object.keys(previous).length
      && Object.entries(next).every(([key, size]) => {
        const current = previous[key as ReferenceKey];
        return current?.width === size.width && current.height === size.height;
      }) ? previous : next));
  }, []);

  React.useLayoutEffect(() => {
    fitReferences();
  }, [fitReferences, ratios, collapsed, sourceShare, originalImage, referenceImage, proposalName]);

  React.useEffect(() => {
    const aside = asideRef.current;
    if (!aside) return;
    const observer = new ResizeObserver(fitReferences);
    observer.observe(aside);
    aside.querySelectorAll('figure').forEach(figure => observer.observe(figure));
    return () => observer.disconnect();
  }, [fitReferences, hasReferences, collapsed, open]);

  const applyEditorSize = React.useCallback(() => {
    const host = editorHostRef.current;
    const mount = editorMountRef.current;
    const editor = editorRef.current;
    if (!host || !mount) return;

    const width = Math.max(1, Math.floor(host.clientWidth));
    const height = Math.max(1, Math.floor(host.clientHeight));
    mount.style.width = '100%';
    mount.style.height = '100%';
    if (!editor?.setSize) return;

    try {
      editor.setSize(width, height);
    } catch {
      try {
        editor.setSize(`${width}`, `${height}`);
      } catch {
        try {
          editor.setSize('100%', '100%');
        } catch {
          // JSME versions differ in setSize signatures.
        }
      }
    }
  }, []);

  React.useEffect(() => {
    if (!open) {
      setIsLoading(true);
      setErrorMessage(null);
      setZoomed(null);
      setCollapsed({});
      setRatios({});
      setVisualSizes({});
      setTrimmedReference(undefined);
      setSegmentFailed(false);
      dragRef.current = null;
      clear(null);
      return;
    }

    const mount = editorMountRef.current;
    if (!mount) return;

    let cancelled = false;
    mount.innerHTML = '';
    mount.id = editorIdRef.current;
    editorRef.current = null;
    setIsLoading(true);
    setErrorMessage(null);

    const boot = async () => {
      try {
        const JSApplet = await loadJSME();
        if (cancelled || !editorMountRef.current) return;

        editorMountRef.current.innerHTML = '';
        editorMountRef.current.id = editorIdRef.current;
        const smilesForMolblock = !initialMolblock && initialSmiles.includes('*') ? initialSmiles : '';
        const initialMolblockForEditor = demo ? initialMolblock : await prepareJSMEMolblock(initialMolblock ?? '', smilesForMolblock, { preserveSourcePose: draft }).catch(() => initialMolblock ?? '');
        if (cancelled || !editorMountRef.current) return;
        const editor = new JSApplet.JSME(
          editorIdRef.current,
          '100%',
          '100%',
          buildJSMEInitOptions(initialSmiles ?? '', initialMolblockForEditor),
        );
        const markDirty = () => {
          dirtyRef.current = true;
          setErrorMessage(null);
          schedule(editor);
        };
        editor.setCallBack?.('AfterStructureModified', markDirty);
        editor.setAfterStructureModifiedCallback?.(markDirty);
        editorRef.current = editor;
        dirtyRef.current = false;
        setIsLoading(false);
        window.requestAnimationFrame(applyEditorSize);
        check(editor);
      } catch (err) {
        if (cancelled) return;
        const message =
          err instanceof Error
            ? err.message
            : typeof err === 'string'
              ? err
            : 'Failed to initialize the structure editor.';
        setErrorMessage(message);
        setIsLoading(false);
      }
    };

    void boot();

    return () => {
      cancelled = true;
      editorRef.current = null;
      clear(null);
      if (mount) {
        mount.innerHTML = '';
      }
    };
  }, [applyEditorSize, check, clear, demo, draft, initialMolblock, initialSmiles, open, schedule]);

  React.useEffect(() => {
    if (!open) return;
    const handleResize = () => {
      const panel = panelRef.current;
      if (!panel) return;
      const rect = panel.getBoundingClientRect();
      const bounds = viewportBounds();
      const width = Math.min(rect.width, bounds.width);
      const height = Math.min(rect.height, bounds.height);
      setPanelSize((prev) => prev.width === width && prev.height === height ? prev : { width, height });
      setPanelPosition((prev) => {
        const clampedX = Math.min(Math.max(bounds.margin, prev.x), window.innerWidth - width - bounds.margin);
        const clampedY = Math.min(Math.max(bounds.margin, prev.y), window.innerHeight - height - bounds.margin);
        if (prev.x === clampedX && prev.y === clampedY) return prev;
        return { x: clampedX, y: clampedY };
      });
      applyEditorSize();
    };
    window.addEventListener('resize', handleResize);

    let resizeObserver: ResizeObserver | null = null;
    if (window.ResizeObserver && panelRef.current) {
      resizeObserver = new ResizeObserver(handleResize);
      resizeObserver.observe(panelRef.current);
    }
    let hostObserver: ResizeObserver | null = null;
    if (window.ResizeObserver && editorHostRef.current) {
      hostObserver = new ResizeObserver(applyEditorSize);
      hostObserver.observe(editorHostRef.current);
    }

    return () => {
      window.removeEventListener('resize', handleResize);
      resizeObserver?.disconnect();
      hostObserver?.disconnect();
    };
  }, [applyEditorSize, open]);

  const handlePanelPointerDown = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    const panel = panelRef.current;
    if (!panel || (event.target as HTMLElement).closest('button, input, select, textarea')) return;
    event.preventDefault();
    event.stopPropagation();
    const rect = panel.getBoundingClientRect();
    dragRef.current = { offsetX: event.clientX - rect.left, offsetY: event.clientY - rect.top };
    resizeRef.current = null;
    panel.setPointerCapture(event.pointerId);
  }, []);

  const handlePanelPointerMove = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    const resizeState = resizeRef.current;
    if (resizeState) {
      event.preventDefault();
      const viewportWidth = window.innerWidth;
      const viewportHeight = window.innerHeight;
      const deltaX = event.clientX - resizeState.startX;
      const deltaY = event.clientY - resizeState.startY;
      const proposedWidth = resizeState.startWidth + deltaX;
      const proposedHeight = resizeState.startHeight + deltaY;
      const bounds = viewportBounds();
      const maxWidth = Math.max(1, viewportWidth - panelPosition.x - bounds.margin);
      const maxHeight = Math.max(1, viewportHeight - panelPosition.y - bounds.margin);
      const width = Math.min(Math.max(bounds.minWidth, proposedWidth), maxWidth);
      const height = Math.min(Math.max(bounds.minHeight, proposedHeight), maxHeight);
      setPanelSize((prev) => (prev.width === width && prev.height === height ? prev : { width, height }));
      window.requestAnimationFrame(applyEditorSize);
      return;
    }

    if (!dragRef.current) return;
    event.preventDefault();
    const panel = panelRef.current;
    const { offsetX, offsetY } = dragRef.current;
    const width = panel?.offsetWidth ?? panelSize.width;
    const height = panel?.offsetHeight ?? panelSize.height;
    const viewportWidth = window.innerWidth;
    const viewportHeight = window.innerHeight;
    const rawX = event.clientX - offsetX;
    const rawY = event.clientY - offsetY;
    const { margin } = viewportBounds();
    const maxX = Math.max(margin, viewportWidth - width - margin);
    const maxY = Math.max(margin, viewportHeight - height - margin);
    const clampedX = Math.min(Math.max(margin, rawX), maxX);
    const clampedY = Math.min(Math.max(margin, rawY), maxY);
    setPanelPosition((prev) => (prev.x === clampedX && prev.y === clampedY ? prev : { x: clampedX, y: clampedY }));
  }, [MIN_HEIGHT, MIN_WIDTH, applyEditorSize, panelPosition.x, panelPosition.y, panelSize.height, panelSize.width]);

  const handlePanelPointerUp = React.useCallback((event: React.PointerEvent<HTMLDivElement>) => {
    const panel = panelRef.current;
    if (panel && panel.hasPointerCapture(event.pointerId)) {
      panel.releasePointerCapture(event.pointerId);
    }
    dragRef.current = null;
    resizeRef.current = null;
  }, []);

  const handleResizePointerDown = React.useCallback((event: React.PointerEvent<HTMLSpanElement>) => {
    const panel = panelRef.current;
    if (!panel) return;
    event.preventDefault();
    event.stopPropagation();
    const rect = panel.getBoundingClientRect();
    resizeRef.current = {
      pointerId: event.pointerId,
      startWidth: rect.width,
      startHeight: rect.height,
      startX: event.clientX,
      startY: event.clientY,
    };
    dragRef.current = null;
    panel.setPointerCapture(event.pointerId);
  }, []);

  const handleSave = React.useCallback(async () => {
    const editor = editorRef.current;
    if (!editor || readOnly) return;
    setIsSaving(true);
    setErrorMessage(null);
    try {
      const editorSmiles = getJSMESmiles(editor);
      const editorMolblock = getJSMEMolfile(editor);
      const smiles = editorSmiles;
      const molblock = (editorMolblock || '').trimEnd();
      if (!molblock) {
        setErrorMessage('Draw or import a structure before saving.');
        return;
      }
      if (!smiles) {
        setErrorMessage('Draw or import a structure before saving.');
        return;
      }
      if (draft) await validateCorrection(smiles, molblock);
      let image: string | undefined;
      if (!demo) {
        try {
          image = await renderSmiles(smiles, { width: 240, height: 180, molblock });
        } catch (renderError) {
          console.warn('Failed to render structure preview; SMILES will still be saved.', renderError);
        }
      }
      onSave({ smiles, molblock, image });
      dirtyRef.current = false;
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : typeof err === 'string'
            ? err
            : 'Unable to save the structure.';
      setErrorMessage(message);
      report(editor, err);
    } finally {
      setIsSaving(false);
    }
  }, [demo, draft, initialMolblock, initialSmiles, onSave, readOnly, report]);

  React.useEffect(() => {
    if (!open) return undefined;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (zoomed) setZoomed(null);
        else onCancel();
      }
      if (event.key === 'Tab') {
        const scope = zoomed ? zoomRef.current : panelRef.current;
        const controls = Array.from(scope?.querySelectorAll<HTMLElement>(
          'button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex="0"]',
        ) ?? []).filter((element) => element.getClientRects().length > 0);
        const first = controls[0];
        const last = controls[controls.length - 1];
        if (event.shiftKey && (document.activeElement === first || !scope?.contains(document.activeElement))) {
          event.preventDefault(); last?.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault(); first?.focus();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [open, onCancel, zoomed]);

  React.useEffect(() => {
    if (!open) return;
    const previousFocus = document.activeElement as HTMLElement | null;
    panelRef.current?.querySelector<HTMLButtonElement>('button')?.focus();
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = previousOverflow;
      previousFocus?.focus();
    };
  }, [open]);

  if (!open) return null;
  const enlarge = (label: string, image: string) => (event: React.MouseEvent<HTMLButtonElement>) => {
    zoomTriggerRef.current = event.currentTarget;
    setZoomed({ label, image });
  };
  const referenceLabel = draft ? 'Draft structure' : 'Extracted structure';
  const visualStyle = (key: ReferenceKey) => visualSizes[key];
  const rememberRatio = (key: ReferenceKey) => (event: React.SyntheticEvent<HTMLImageElement>) => {
    const { naturalWidth, naturalHeight } = event.currentTarget;
    const ratio = naturalHeight && naturalWidth ? naturalWidth / naturalHeight : undefined;
    setRatios(state => (state[key] === ratio ? state : { ...state, [key]: ratio }));
  };

  return (
    <div className="floating-layer floating-layer--structure" role="presentation">
      <button
        type="button"
        className="floating-layer__backdrop"
        aria-label="Close structure editor"
        onClick={onCancel}
      />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label={readOnly ? "Edit structure locally" : "Edit structure"}
        className="floating-panel floating-panel--structure"
        style={{ top: panelPosition.y, left: panelPosition.x, width: panelSize.width, height: panelSize.height }}
        onPointerMove={handlePanelPointerMove}
        onPointerUp={handlePanelPointerUp}
        onPointerCancel={handlePanelPointerUp}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="floating-panel__handle" onPointerDown={handlePanelPointerDown}>
          <div className="structure-editor__heading"><span className="floating-panel__title">{readOnly ? 'Edit structure locally' : 'Edit molecular structure'}</span><span className="structure-editor__subtitle">{compoundLabel ? `Compound ${compoundLabel} · ` : ""}JSME editor</span></div>
          <button
            type="button"
            className="floating-panel__close"
            aria-label="Close structure editor"
            onClick={(event) => {
              event.stopPropagation();
              onCancel();
            }}
          >
            ×
          </button>
        </div>
        <div className="floating-panel__body floating-panel__body--structure">
          <div ref={workspaceRef} className={`structure-editor__workspace${resizing ? ' structure-editor__workspace--resizing' : ''}`}
            style={{ '--source-share': `${sourceShare}%` } as React.CSSProperties}>
          {hasReferences && (
            <aside ref={asideRef} className="structure-editor__source" aria-label="Structure references">
              {(originalBase || sourceReference || proposalName) && (
                <figure data-reference="source" data-collapsed={collapsed.source || undefined}>
                  <figcaption><button type="button" className="structure-editor__caption" aria-expanded={!collapsed.source}
                    onClick={() => setCollapsed(state => ({ ...state, source: !state.source }))}>
                    {proposalName ? 'Source chemical name' : 'Original structure'}
                  </button></figcaption>
                  {originalImage
                    ? <button type="button" className="structure-editor__visual" style={visualStyle('source')} aria-label="Enlarge original structure" onClick={enlarge('Original structure', originalImage)}>
                        <img src={originalImage} alt="Original structure reference" onLoad={rememberRatio('source')} />
                      </button>
                    : segmentSource && !segmentFailed ? null
                    : sourceReference && <div className="structure-editor__visual structure-editor__visual--fallback" style={visualStyle('source')}>{sourceReference}</div>}
                  {proposalName && <p>{proposalName}</p>}
                </figure>
              )}
              {referenceImage && (
                <figure data-reference="reference" data-collapsed={collapsed.reference || undefined}>
                  <figcaption><button type="button" className="structure-editor__caption" aria-expanded={!collapsed.reference}
                    onClick={() => setCollapsed(state => ({ ...state, reference: !state.reference }))}>
                    {draft ? 'Draft · Needs correction' : 'Extracted 2D structure'}
                  </button></figcaption>
                  <button type="button" className="structure-editor__visual" style={visualStyle('reference')} aria-label={`Enlarge ${referenceLabel.toLowerCase()}`} onClick={enlarge(referenceLabel, referenceImage)}>
                    <img src={referenceImage} alt="Extracted 2D structure reference" onLoad={rememberRatio('reference')} />
                  </button>
                  {(referenceNote || initialSmiles.includes('*')) && <p>{referenceNote || 'Attachment points may be unresolved.'}</p>}
                </figure>
              )}
            </aside>
          )}
          {hasReferences && (
            <div className="structure-editor__divider" role="separator" tabIndex={0} aria-orientation="vertical" aria-label="Resize references"
              aria-valuemin={SOURCE_SHARE.min} aria-valuemax={SOURCE_SHARE.max} aria-valuenow={sourceShare}
              onPointerDown={event => {
                if (event.button !== 0) return;
                event.preventDefault();
                event.currentTarget.setPointerCapture(event.pointerId);
                setResizing(true);
              }}
              onPointerMove={event => {
                if (!resizing) return;
                const bounds = workspaceRef.current?.getBoundingClientRect();
                if (bounds?.width) setSourceShare(clampShare((event.clientX - bounds.left) / bounds.width * 100));
              }}
              onPointerUp={() => setResizing(false)} onPointerCancel={() => setResizing(false)}
              onDoubleClick={() => setSourceShare(SOURCE_SHARE.initial)}
              onKeyDown={event => {
                const next = { ArrowLeft: sourceShare - 2, ArrowRight: sourceShare + 2, Home: SOURCE_SHARE.initial }[event.key];
                if (next === undefined) return;
                event.preventDefault();
                setSourceShare(clampShare(next));
              }} />
          )}
          <div className="structure-editor">
            <div className="structure-editor__editor-wrapper">
              <div ref={editorHostRef} className="structure-editor__editor-host">
                <div ref={editorMountRef} className="structure-editor__jsme-mount" />
              </div>
              {isLoading && (
                <div className="structure-editor__overlay">
                  <div className="spinner" />
                  <span>Loading structure editor…</span>
                </div>
              )}
            </div>
            {(errorMessage || issues?.message) && (
              <div className="structure-editor__error" role="alert">{errorMessage || issues?.message}</div>
            )}
          </div>
          </div>
          <div className="floating-panel__footer">
            <span className={`structure-editor__hint${readOnly ? ' structure-editor__hint--readonly' : ''}`}>
              {readOnly ? 'Changes are discarded when you close this editor.' : demo ? 'Edits stay on this page until you refresh.' : draft ? 'Check the drawing against the source before saving.' : 'Save changes to this compound.'}
            </span>
            <span className="structure-editor__save" title={readOnly ? 'Saving requires write access.' : undefined}>
              <button className="primary" type="button" onClick={handleSave} disabled={readOnly || isSaving || isLoading}>
                {isSaving ? 'Saving…' : draft ? 'Save correction' : 'Save structure'}
              </button>
            </span>
            <button className="secondary" type="button" onClick={onCancel}>
              {readOnly ? 'Close' : 'Cancel'}
            </button>
          </div>
        </div>
        <span
          className="floating-panel__resize-handle"
          onPointerDown={handleResizePointerDown}
          aria-label="Resize structure editor"
          role="presentation"
        />
      </div>
      {zoomed && (
        <div ref={zoomRef} className="structure-editor__zoom" role="dialog" aria-modal="true" aria-label={zoomed.label}
          onClick={() => setZoomed(null)}>
          <img src={zoomed.image} alt={zoomed.label} onClick={event => event.stopPropagation()} />
          <button type="button" className="structure-editor__zoom-close" aria-label="Close enlarged view" onClick={() => setZoomed(null)}>×</button>
        </div>
      )}
    </div>
  );
};

export default StructureEditorModal;
