import { useCallback, useState } from 'react';
import { correctionFailure, type StructureIssues } from '../api/client';
import { setJSMEIssues, type JsmeApplet } from './jsme';

export function useStructureIssues(enabled: boolean) {
  const [issues, setIssues] = useState<StructureIssues | null>(null);

  const clear = useCallback((editor: JsmeApplet | null) => {
    setJSMEIssues(editor);
    setIssues(null);
  }, []);

  const report = useCallback((editor: JsmeApplet | null, error: unknown) => {
    if (!enabled) return;
    const failure = correctionFailure(error);
    if (!failure) return;
    setJSMEIssues(editor, failure);
    setIssues(failure);
  }, [enabled]);

  return { issues, report, clear };
}
