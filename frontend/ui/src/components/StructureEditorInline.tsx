import React from 'react';
import { prepareJSMEMolblock } from '../api/client';
import { loadJSME, type JsmeApplet } from '../utils/jsme';
import {
  collectJsmeStructure,
  createJsmeEditor,
  EDITOR_BOOT_FAILED_MESSAGE,
  errorText,
  resizeJsmeEditor,
  STRUCTURE_SAVE_FAILED_MESSAGE,
} from '../utils/jsmeEditor';
import { useStructureIssues } from '../utils/useStructureIssues';
import './structure-editor.css';

interface StructureEditorInlineProps {
  smiles: string;
  molblock?: string;
  draft?: boolean;
  disabled?: boolean;
  onSave: (payload: { smiles: string; molblock?: string; image?: string }) => void | Promise<void>;
  onReset?: () => void;
}

export interface StructureEditorInlineHandle {
  save: () => void;
  reset: () => void;
}

const StructureEditorInline = React.forwardRef<StructureEditorInlineHandle, StructureEditorInlineProps>(({
  smiles,
  molblock,
  draft = false,
  disabled = false,
  onSave,
  onReset,
}, ref) => {
  const hostRef = React.useRef<HTMLDivElement | null>(null);
  const mountRef = React.useRef<HTMLDivElement | null>(null);
  const editorRef = React.useRef<JsmeApplet | null>(null);
  const editorIdRef = React.useRef(`jsme-editor-inline-${Math.random().toString(36).slice(2)}`);
  const dirtyRef = React.useRef(false);
  const [isLoading, setIsLoading] = React.useState(true);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const { issues, report, clear } = useStructureIssues(draft && !disabled);
  const initialSmilesRef = React.useRef(smiles);
  const initialMolblockRef = React.useRef(molblock);
  const [editorVersion, setEditorVersion] = React.useState(0);

  const applyEditorSize = React.useCallback(() => {
    resizeJsmeEditor(hostRef.current, mountRef.current, editorRef.current);
  }, []);

  React.useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    let cancelled = false;
    mount.innerHTML = '';
    mount.id = editorIdRef.current;
    editorRef.current = null;
    setIsLoading(true);
    setErrorMessage(null);
    clear(null);

    const boot = async () => {
      try {
        const JSApplet = await loadJSME();
        if (cancelled || !mountRef.current) return;
        const initialMolblock = await prepareJSMEMolblock(
          initialMolblockRef.current || '', initialSmilesRef.current || '', { preserveSourcePose: draft },
        ).catch((err) => {
          console.warn('Molblock normalization failed; loading raw block.', err);
          return initialMolblockRef.current || '';
        });
        if (cancelled || !mountRef.current) return;
        const editor = createJsmeEditor(
          JSApplet, mountRef.current, editorIdRef.current, initialSmilesRef.current, initialMolblock, (current) => {
            dirtyRef.current = true;
            setErrorMessage(null);
            clear(current);
          },
        );
        editorRef.current = editor;
        dirtyRef.current = false;
        setIsLoading(false);
        window.requestAnimationFrame(applyEditorSize);
      } catch (err) {
        if (cancelled) return;
        setErrorMessage(errorText(err, EDITOR_BOOT_FAILED_MESSAGE));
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
  }, [applyEditorSize, clear, draft, editorVersion]);

  React.useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    const handleResize = () => applyEditorSize();
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', handleResize);
      return () => window.removeEventListener('resize', handleResize);
    }

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(host);
    return () => resizeObserver.disconnect();
  }, [applyEditorSize]);

  React.useEffect(() => {
    if (initialSmilesRef.current === smiles && initialMolblockRef.current === molblock) return;
    initialSmilesRef.current = smiles;
    initialMolblockRef.current = molblock;
    if (editorRef.current) {
      dirtyRef.current = false;
      setEditorVersion((version) => version + 1);
    }
  }, [molblock, smiles]);

  const handleReset = React.useCallback(() => {
    dirtyRef.current = false;
    setEditorVersion((version) => version + 1);
    onReset?.();
  }, [onReset]);

  const handleSave = React.useCallback(async () => {
    const editor = editorRef.current;
    if (disabled || !editor) return;
    setErrorMessage(null);
    try {
      const saved = await collectJsmeStructure(editor, draft, true);
      await Promise.resolve(onSave(saved));
      initialSmilesRef.current = saved.smiles;
      initialMolblockRef.current = saved.molblock;
      dirtyRef.current = false;
    } catch (err) {
      setErrorMessage(errorText(err, STRUCTURE_SAVE_FAILED_MESSAGE));
      report(editor, err);
    }
  }, [disabled, draft, onSave, report]);

  React.useImperativeHandle(ref, () => ({
    save: () => {
      void handleSave();
    },
    reset: handleReset,
  }), [handleReset, handleSave]);

  return (
    <div className="structure-editor structure-editor--inline">
      <div className="structure-editor__editor-wrapper structure-editor__editor-wrapper--inline">
        <div ref={hostRef} className="structure-editor__editor-host">
          <div ref={mountRef} className="structure-editor__jsme-mount" />
        </div>
        {isLoading && (
          <div className="structure-editor__overlay">
            <div className="spinner" />
            <span>Loading…</span>
          </div>
        )}
        {(errorMessage || issues?.message) && (
          <div className="structure-editor__error" role="alert">{errorMessage || issues?.message}</div>
        )}
      </div>
    </div>
  );
});

StructureEditorInline.displayName = 'StructureEditorInline';

export default StructureEditorInline;
