import React from 'react';
import ReactDOM from 'react-dom/client';
import Docs from './Docs';
import Landing from './Landing';

const docs = /^\/docs\/?$/.test(window.location.pathname);
if (docs) document.title = 'Documentation | BioChemInsight';

ReactDOM.createRoot(document.getElementById('root') as HTMLElement).render(docs ? <Docs /> : <Landing />);
