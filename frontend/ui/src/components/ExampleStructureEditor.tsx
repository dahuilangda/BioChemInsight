import { lazy, Suspense, useState } from 'react';
import screenshot from '../assets/jsme-review.webp';
import screenshotDetail from '../assets/jsme-review-detail.webp';
import compound from '../assets/jsme-example.json';

const StructureEditor = lazy(() => import('./StructureEditorModal'));

export default function ExampleStructureEditor() {
  const [open, setOpen] = useState(false);
  const [draft, setDraft] = useState<{ smiles: string; molblock?: string }>();

  return (
    <>
      <figure className="landing-case-visual public-editor">
        <button type="button" className="public-editor-trigger" aria-haspopup="dialog"
          aria-label="Edit compound 1 in JSME" onClick={() => setOpen(true)}>
          <picture>
            <source media="(max-width: 32rem)" srcSet={screenshotDetail} width={960} height={680} />
            <img src={screenshot} width={1440} height={920} loading="lazy" decoding="async"
              alt="Compound 1 open in the workbench’s JSME editor" />
          </picture>
          <span>{draft ? 'Continue editing' : 'Try editing in JSME'}</span>
        </button>
        <figcaption className="landing-case-caption">
          <span role="status">{draft ? 'Saved for this visit. Refresh to reset.' : 'Practice on a copy of compound 1.'}</span>
          <a href={screenshot} aria-label="View full-size screenshot of the JSME editor">Full size <span aria-hidden="true">↗</span></a>
        </figcaption>
      </figure>
      {open && (
        <Suspense fallback={<p role="status">Loading JSME…</p>}>
          <StructureEditor open demo compoundLabel="1" initialSmiles={(draft ?? compound).smiles}
            initialMolblock={(draft ?? compound).molblock} onCancel={() => setOpen(false)}
            onSave={({ smiles, molblock }) => { setDraft({ smiles, molblock }); setOpen(false); }} />
        </Suspense>
      )}
    </>
  );
}
