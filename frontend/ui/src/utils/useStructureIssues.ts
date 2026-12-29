import { useCallback, useEffect, useRef, useState } from 'react';
import { correctionFailure, validateCorrection, type StructureIssues } from '../api/client';
import { getJSMEMolfile, getJSMESmiles, setJSMEIssues, type JsmeApplet } from './jsme';

const RECHECK_DELAY = 500;

export function useStructureIssues(enabled: boolean) {
  const timer = useRef<number | undefined>(undefined);
  const request = useRef(0);
  const [issues, setIssues] = useState<StructureIssues | null>(null);

  const clear = useCallback((editor: JsmeApplet | null) => {
    window.clearTimeout(timer.current);
    request.current += 1;
    setJSMEIssues(editor);
    setIssues(null);
  }, []);

  const report = useCallback((editor: JsmeApplet | null, error: unknown) => {
    const failure = correctionFailure(error);
    if (!failure) return;
    setJSMEIssues(editor, failure);
    setIssues(failure);
  }, []);

  const check = useCallback((editor: JsmeApplet | null) => {
    clear(editor);
    const token = request.current;
    if (!enabled || !editor) return;
    const smiles = getJSMESmiles(editor);
    const molblock = getJSMEMolfile(editor);
    if (!smiles || !molblock) return;
    void validateCorrection(smiles, molblock).then(
      () => { if (token === request.current) setIssues(null); },
      (error) => { if (token === request.current) report(editor, error); },
    );
  }, [clear, enabled, report]);

  const schedule = useCallback((editor: JsmeApplet | null) => {
    clear(editor);
    timer.current = window.setTimeout(() => check(editor), RECHECK_DELAY);
  }, [check, clear]);

  useEffect(() => () => window.clearTimeout(timer.current), []);

  return { issues, check, schedule, report, clear };
}
