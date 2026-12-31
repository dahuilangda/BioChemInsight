const { chromium } = require('playwright');
const assert = require('assert/strict');
const sourcePdf = (() => {
  const content = 'BT /F1 20 Tf 40 745 Td (Patent source) Tj ET';
  const objects = ['<< /Type /Catalog /Pages 2 0 R >>', '<< /Type /Pages /Count 1 /Kids [3 0 R] >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>',
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`, '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>'];
  let pdf = '%PDF-1.4\n'; const offsets = [0];
  objects.forEach((object, index) => { offsets.push(Buffer.byteLength(pdf)); pdf += `${index + 1} 0 obj\n${object}\nendobj\n`; });
  const xref = Buffer.byteLength(pdf);
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  offsets.slice(1).forEach((offset) => { pdf += `${String(offset).padStart(10, '0')} 00000 n \n`; });
  return Buffer.from(pdf + `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`);
})();
const thumbnail = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l5sAAAAASUVORK5CYII=';
const stamp = '2026-12-31T02:00:00';
const stopped = (taskId, type, params) => ({ task_id: taskId, type, status: 'failed', progress: 0.16, message: type === 'full_pipeline' ? 'Full pipeline failed' : 'Structure extraction failed',
  error: 'Model request failed', pdf_id: 'stopped-pdf', params, can_manage: true, created_at: stamp, updated_at: stamp });
const settings = { pages: [], auto_detect_pages: true, structure_filter_strictness: 'strict', assemble_markush: false };
(async () => {
 const browser = await chromium.launch();
 const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
 const page = await context.newPage(); page.setDefaultTimeout(12000);
const errors = []; page.on('pageerror', error => errors.push(error.message));
 let tasks = {}; const posts = [];
 await page.route('**/api/**', async (route) => {
  const request = route.request(); const path = new URL(request.url()).pathname; if (!path.startsWith('/api/')) return route.continue();
  let json = {};
  if (path.endsWith('/file')) return route.fulfill({ contentType: 'application/pdf', body: sourcePdf });
  else if (request.method() === 'POST' && path.endsWith('/resume')) {
   posts.push(path); const id = path.split('/').at(-2);
   tasks[id] = { ...tasks[id], status: 'pending', progress: 0, message: 'Resume queued', error: null };
   json = tasks[id];
  } else if (request.method() === 'POST') { if (path.startsWith('/api/tasks')) posts.push(`${request.method()} ${path} ${request.postData() || ''}`); json = stopped('new-task', 'full_pipeline', {}); }
  else if (path === '/api/tasks') json = { tasks: Object.values(tasks), total_count: Object.keys(tasks).length, total_pages: 1, revision: 'resume' };
  else if (tasks[path.split('/').at(-1)]) json = tasks[path.split('/').at(-1)];
  else if (path === '/api/pdfs/stopped-pdf') json = { pdf_id: 'stopped-pdf', total_pages: 1, filename: 'Stopped.pdf' };
  else if (/\/pages\/\d+$/.test(path)) json = { page: 1, image: thumbnail, width: 600, height: 800 };
  else if (path === '/api/capabilities') json = { markush_assembly: { available: false }, task_email: { available: false } };
  await route.fulfill({ json });
 });
 const run = async (query, id, label, toast) => {
  posts.length = 0; tasks = { [id]: tasks[id] };
  await page.goto(`${process.env.WORKBENCH_URL || 'http://127.0.0.1:5174'}/?pdf=stopped-pdf&${query}&step=2`);
  await page.waitForLoadState('networkidle');
  await page.getByRole('button', { name: label, exact: true }).click();
  await page.getByRole('status').filter({ hasText: toast }).waitFor();
 };
 try {
  tasks = { 'stopped-pipeline': stopped('stopped-pipeline', 'full_pipeline', {}) };
  await run('fullPipelineTask=stopped-pipeline', 'stopped-pipeline', 'Resume job', 'Resuming the job.');
  assert.deepEqual(posts, ['/api/tasks/stopped-pipeline/resume']);
  await page.locator('.pipeline-chip').filter({ hasText: 'Pipeline' }).waitFor();

  tasks = { 'same-settings': stopped('same-settings', 'structure_extraction', settings) };
  await run('structureTask=same-settings', 'same-settings', 'Extract structures', 'Resuming the job.');
  assert.deepEqual(posts, ['/api/tasks/same-settings/resume']);

  tasks = { 'other-settings': stopped('other-settings', 'structure_extraction', { ...settings, assemble_markush: true }) };
  await run('structureTask=other-settings', 'other-settings', 'Extract structures', 'Structure extraction submitted.');
  assert.equal(posts.length, 1); assert.match(posts[0], /^POST \/api\/tasks\/structures /);
  assert.deepEqual(errors, []);
 } catch (error) {
  console.error(errors, posts, (await page.locator('body').innerText()).slice(0, 1200));
  throw error;
 } finally {
  await browser.close();
 }
})();
