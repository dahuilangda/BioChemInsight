import './polyfills';
import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './styles.css';
import './product-theme.css';
import './review-workspace.css';
import './resizable-split.css';
import './review-grid.css';

document.title = 'BioChemInsight Workbench';

const fragment = new URLSearchParams(window.location.hash.slice(1));
if (fragment.has('review') && fragment.has('task')) {
  window.history.replaceState(window.history.state, '', `${window.location.pathname}${window.location.search}`);
}
ReactDOM.createRoot(document.getElementById('root') as HTMLElement).render(<App />);

import './experience.css';
import './review-cards.css';
