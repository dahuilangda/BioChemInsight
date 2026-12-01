const { pathname, search, hash } = window.location;
const params = new URLSearchParams(search);
const legacyWorkbenchParams = [
  'pdf', 'step', 'mode', 'debug', 'structPages', 'assayPages', 'assayNames',
  'structureTask', 'assayTask', 'structureAddonTask', 'assayAddonTask',
  'autoDetectTask', 'fullPipelineTask',
];
const isHome = pathname === '/' || pathname === '/index.html';

if (isHome && legacyWorkbenchParams.some((key) => params.has(key))) {
  window.history.replaceState(window.history.state, '', `/workbench${search}${hash}`);
}

if (/^\/(?:index\.html|docs\/?)?$/.test(window.location.pathname)) {
  void import('./home');
} else {
  void import('./workbench');
}
