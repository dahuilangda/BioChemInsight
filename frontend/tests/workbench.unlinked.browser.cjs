const { chromium } = require('playwright');
const assert = require('assert/strict');
const COLUMN = 'EC50 (nM)';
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
const figure = 'data:image/svg+xml;base64,' + Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="160" height="100"><path d="M20 70L60 30L100 70" stroke="#334155" fill="none"/></svg>').toString('base64');
const task = () => ({ task_id: 'unlinked-task', can_manage: true, type: 'full_pipeline', status: 'completed', pdf_id: 'unlinked-pdf', params: { records_revision: '0' } });
const structures = [{ RECORD_ID: 'record-1', COMPOUND_ID: '1', SUBJECT_ID: 's1', PAGE_NUM: 1, SMILES: 'CCO', SEGMENT_FILE: '/fixture.png' },
  { RECORD_ID: 'record-2', COMPOUND_ID: '2', SUBJECT_ID: 's2', PAGE_NUM: 1, SMILES: 'CCN', SEGMENT_FILE: '/fixture.png' }];
let assays = [{ COMPOUND_ID: '1', SUBJECT_ID: 's1', [COLUMN]: 'c', [`${COLUMN}__source_page`]: '97' },
  { COMPOUND_ID: '9', SUBJECT_ID: 'x', [COLUMN]: 'd', [`${COLUMN}__source_page`]: '97' }];
let matched = null;
(async () => {
 const browser = await chromium.launch();
 const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
 const page = await context.newPage(); page.setDefaultTimeout(12000);
 const errors = []; page.on('pageerror', error => errors.push(error.message));
 await page.route('**/api/**', async (route) => {
  const path = new URL(route.request().url()).pathname; if (!path.startsWith('/api/')) return route.continue();
  let json = {};
  if (path.endsWith('/file')) return route.fulfill({ contentType: 'application/pdf', body: sourcePdf });
  if (path === '/api/tasks/unlinked-task') json = task();
  else if (path.endsWith('/assays/match')) {
   matched = { pending: false, matched: ['9'], unmatched: [], structures_without_assay: ['2'] };
   assays = assays.map(row => row.COMPOUND_ID === '9' ? { ...row, SUBJECT_ID: 's2' } : row);
   json = matched;
  } else if (path.endsWith('/assays')) json = { records: assays };
  else if (path.endsWith('/structures')) json = { task: task(), records: structures, filtered_records: [] };
  else if (path === '/api/pdfs/unlinked-pdf') json = { pdf_id: 'unlinked-pdf', total_pages: 1, filename: 'Unlinked.pdf' };
  else if (/\/pages\/\d+$/.test(path)) json = { page: 1, image: thumbnail, width: 600, height: 800 };
  else if (path.includes('/previews/')) return route.fulfill({ contentType: 'image/png', body: Buffer.from(thumbnail, 'base64') });
  else if (path === '/api/chem/render-batch') json = { results: route.request().postDataJSON().items.map(item => ({ ...item, image: figure })) };
  else if (path === '/api/artifacts') json = { mime_type: 'image/svg+xml', content: figure.split(',')[1] };
  else if (path.endsWith('/sar')) json = { coverage: { open_gaps: 0, complete: true }, gaps: [], next_actions: [] };
  else if (path === '/api/tasks') json = { tasks: [task()], total_count: 1, total_pages: 1, revision: 'unlinked' };
  await route.fulfill({ json });
 });
 const flag = text => page.locator('.review-link-flag').filter({ hasText: text });
 try {
  await page.goto(`${process.env.WORKBENCH_URL || 'http://127.0.0.1:5174'}/?pdf=unlinked-pdf&fullPipelineTask=unlinked-task&step=4`);
  await page.getByRole('button', { name: 'Table', exact: true }).click();
  await page.locator('tbody tr[data-row-index]').nth(2).waitFor();
  assert.equal(await flag('No structure').count(), 1);
  assert.equal(await flag('No assay').count(), 1);
  assert.equal(await page.locator('tbody tr[data-row-index]').nth(2).locator('td[data-column="id"]').innerText(), '9\nNo structure');
  await page.getByRole('button', { name: 'More actions', exact: true }).click();
  await page.getByRole('button', { name: 'Match unmatched compounds', exact: true }).click();
  await page.getByRole('status').filter({ hasText: '1 matched · 1 without assay data.' }).waitFor();
  assert.deepEqual(matched.matched, ['9']);
  await page.locator('tbody tr[data-row-index]').nth(2).waitFor({ state: 'detached' });
  assert.equal(await flag('No structure').count(), 0);
  await page.screenshot({ path: process.env.UNLINKED_SCREENSHOT || '/tmp/bci-unlinked.png' });
  assert.deepEqual(errors, []);
 } catch (error) {
  console.error(errors, (await page.locator('body').innerText()).slice(0, 1200));
  throw error;
 } finally {
  await browser.close();
 }
})();
