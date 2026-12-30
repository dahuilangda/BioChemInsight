import { renderSmiles, validateCorrection } from '../api/client';
import { buildJSMEInitOptions, getJSMEMolfile, getJSMESmiles, type JsmeApplet } from './jsme';

export const EMPTY_STRUCTURE_MESSAGE = 'Draw or import a structure before saving.';
export const EDITOR_BOOT_FAILED_MESSAGE = 'Failed to initialize the structure editor.';
export const STRUCTURE_SAVE_FAILED_MESSAGE = 'Unable to save the structure.';

export interface JsmeConstructor {
  JSME: new (containerId: string, width: string, height: string, options?: Record<string, unknown>) => JsmeApplet;
}

export function errorText(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : typeof error === 'string' ? error : fallback;
}

export function resizeJsmeEditor(host: HTMLElement | null, mount: HTMLElement | null, editor: JsmeApplet | null): void {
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
        return;
      }
    }
  }
}

export function createJsmeEditor(
  JSApplet: JsmeConstructor, mount: HTMLElement, id: string, smiles: string, molblock: string | undefined,
  onChange: (editor: JsmeApplet) => void,
): JsmeApplet {
  mount.innerHTML = '';
  mount.id = id;
  const editor = new JSApplet.JSME(id, '100%', '100%', buildJSMEInitOptions(smiles, molblock));
  const notify = () => onChange(editor);
  editor.setCallBack?.('AfterStructureModified', notify);
  editor.setAfterStructureModifiedCallback?.(notify);
  return editor;
}

export async function collectJsmeStructure(
  editor: JsmeApplet, draft: boolean, render: boolean,
): Promise<{ smiles: string; molblock: string; image?: string }> {
  const smiles = getJSMESmiles(editor);
  const molblock = getJSMEMolfile(editor);
  if (!smiles || !molblock) throw new Error(EMPTY_STRUCTURE_MESSAGE);
  if (draft) await validateCorrection(smiles, molblock);
  let image: string | undefined;
  if (render) {
    try {
      image = await renderSmiles(smiles, { width: 240, height: 180, molblock });
    } catch (renderError) {
      console.warn('Failed to render structure preview; SMILES will still be saved.', renderError);
    }
  }
  return { smiles, molblock, image };
}
