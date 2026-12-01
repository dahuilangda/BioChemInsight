import './polyfills';
import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import { redeemTaskReviewLink } from './api/client';
import './styles.css';
import './product-theme.css';
import './review-workspace.css';
import './resizable-split.css';
import './review-grid.css';

document.title = 'BioChemInsight Workbench';

const root = ReactDOM.createRoot(document.getElementById('root') as HTMLElement);
const fragment = new URLSearchParams(window.location.hash.slice(1));
const code = fragment.get('review');
const taskId = fragment.get('task');

if (code && taskId) {
  window.history.replaceState(window.history.state, '', `${window.location.pathname}${window.location.search}`);
  root.render(<main className="workbench-access" role="status">Opening task review…</main>);
  void redeemTaskReviewLink(taskId, code).then(() => {
    root.render(<App />);
  }).catch(() => {
    root.render(<main className="workbench-access" role="alert">
      <h1>Review link unavailable</h1>
      <p>Request a new Workbench link from the coding session that owns this task.</p>
    </main>);
  });
} else {
  root.render(<App />);
}

import './experience.css';
import './review-cards.css';
