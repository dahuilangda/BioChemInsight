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
let revision = 0;
const events = [];
const removed = record => JSON.parse(record.USER_REMOVED_MEASUREMENTS || '[]');
const isRemoved = rows => rows.length > 0 && rows.every(record => removed(record).includes(COLUMN));
let records = [{ RECORD_ID: 'record-1', COMPOUND_ID: '1', PAGE_NUM: 1, SMILES: 'CCO', SEGMENT_FILE: '/fixture.png' },
  { RECORD_ID: 'record-2', COMPOUND_ID: '2', PAGE_NUM: 1, SMILES: 'CCN', SEGMENT_FILE: '/fixture.png' }];
const task = () => ({ task_id: 'history-task', can_manage: true, type: 'full_pipeline', status: 'completed', pdf_id: 'history-pdf', params: { records_revision: String(revision) } });
const save = (rows, reason, columns) => {
  const before = records;
  records = rows; revision++;
  const changes = rows.flatMap((row, index) => JSON.stringify(row) === JSON.stringify(before[index]) ? [] : [{ record_id: row.RECORD_ID, compound_id: row.COMPOUND_ID,
    operation: 'update', fields: Object.keys({ ...before[index], ...row }).filter(key => JSON.stringify(before[index][key]) !== JSON.stringify(row[key])).map(key => ({ field: key, before: before[index][key], after: row[key] })) }]);
  events.push({ revision: String(revision), saved_at: '2026-12-31T10:00:00', reason, actor: { kind: 'browser_session', label: 'Browser test' }, changes, columns });
};
(async () => {
 const browser = await chromium.launch();
 const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
 const page = await context.newPage(); page.setDefaultTimeout(12000);
 const errors = []; page.on('pageerror', error => errors.push(error.message));
 const restores = [];
 await page.route('**/api/**', async (route) => {
  const request = route.request(), path = new URL(request.url()).pathname; if (!path.startsWith('/api/')) return route.continue();
  let json = {};
  if (path.endsWith('/file')) return route.fulfill({ contentType: 'application/pdf', body: sourcePdf });
  if (path === '/api/tasks/history-task') json = task();
  else if (path.endsWith('/assays')) json = { records: [{ COMPOUND_ID: '1', [COLUMN]: 'c', [`${COLUMN}__source_page`]: '1' }, { COMPOUND_ID: '2', [COLUMN]: 'd', [`${COLUMN}__source_page`]: '1' }] };
  else if (path.endsWith('/structures/history')) json = { revisions: events.map(event => ({ ...event })).reverse(), current_revision: String(revision) };
  else if (path.endsWith('/structures/restore')) {
   const body = request.postDataJSON(); restores.push(body);
   assert.equal(body.base_revision, String(revision));
   const visible = body.side === 'before';
   save(records.map(record => { const next = { ...record }; if (visible) { const left = removed(record).filter(name => name !== body.column && name !== COLUMN); if (left.length) next.USER_REMOVED_MEASUREMENTS = JSON.stringify(left); else delete next.USER_REMOVED_MEASUREMENTS; } else next.USER_REMOVED_MEASUREMENTS = JSON.stringify([...new Set([...removed(record), COLUMN])]); return next; }),
    `restore_${body.scope}`, visible ? { removed: [], added: [COLUMN] } : { removed: [COLUMN], added: [] });
   json = { task: task(), records, filtered_records: [] };
  } else if (path.endsWith('/structures')) {
   if (request.method() === 'PUT') { const body = request.postDataJSON(); assert.equal(body.base_revision, String(revision)); save(body.records, 'user_edit', isRemoved(body.records) && !isRemoved(records) ? { removed: [COLUMN], added: [] } : { removed: [], added: [] }); }
   json = { task: task(), records, filtered_records: [] };
  } else if (path === '/api/pdfs/history-pdf') json = { pdf_id: 'history-pdf', total_pages: 1, filename: 'History.pdf' };
  else if (/\/pages\/\d+$/.test(path)) json = { page: 1, image: thumbnail, width: 600, height: 800 };
  else if (path.includes('/previews/')) return route.fulfill({ contentType: 'image/png', body: Buffer.from(thumbnail, 'base64') });
  else if (path === '/api/chem/render-batch') json = { results: request.postDataJSON().items.map(item => ({ ...item, image: figure })) };
  else if (path === '/api/artifacts') json = { mime_type: 'image/svg+xml', content: figure.split(',')[1] };
  else if (path.endsWith('/sar')) json = { coverage: { open_gaps: 0, complete: true }, gaps: [], next_actions: [] };
  else if (path === '/api/tasks') json = { tasks: [task()], total_count: 1, total_pages: 1, revision: 'history' };
  await route.fulfill({ json });
 });
 const header = () => page.locator(`th[data-column="assay:${COLUMN}"]`);
 const saved = async count => { for (let n = 0; n < 100 && revision < count; n++) await page.waitForTimeout(100); assert.equal(revision, count); };
 try {
  await page.goto(`${process.env.WORKBENCH_URL || 'http://127.0.0.1:5174'}/?pdf=history-pdf&fullPipelineTask=history-task&step=4`);
  await page.getByRole('button', { name: 'Table', exact: true }).click();
  await page.locator('tbody tr[data-row-index]').first().waitFor();
  await header().waitFor();
  await page.getByRole('button', { name: `Remove measurement ${COLUMN}`, exact: true }).click();
  await saved(1);
  await header().waitFor({ state: 'detached' });
  await page.locator('[data-review-command="history"]').click();
  const popover = page.locator('.review-history-popover'); await popover.waitFor();
  await popover.locator('.audit-column').filter({ hasText: `Removed column ${COLUMN}` }).waitFor();
  assert.equal(await popover.locator('.audit-column strong').innerText(), COLUMN);
  assert.equal(await popover.getByText('Source / review updated').count(), 0);
  assert.equal(await popover.getByRole('button', { name: 'Restore record' }).count(), 0);
  await popover.getByRole('button', { name: 'Restore column', exact: true }).click();
  await popover.getByRole('status').filter({ hasText: `Restore column ${COLUMN}?` }).waitFor();
  await popover.getByRole('button', { name: 'Confirm restore', exact: true }).click();
  await saved(2);
  await popover.waitFor({ state: 'detached' });
  await header().waitFor();
  assert.equal(restores.length, 1);
  assert.equal(restores[0].scope, 'column'); assert.equal(restores[0].column, COLUMN); assert.equal(restores[0].side, 'before');
  await page.getByRole('button', { name: `Remove measurement ${COLUMN}`, exact: true }).click();
  await saved(3);
  await page.getByRole('status').filter({ hasText: `Removed column ${COLUMN}.` }).getByRole('button', { name: 'Undo', exact: true }).click();
  await saved(4);
  await header().waitFor();
  assert.equal(restores[1].scope, 'event'); assert.equal(restores[1].side, 'before');
  await page.getByRole('button', { name: `Remove measurement ${COLUMN}`, exact: true }).click();
  await saved(5);
  await header().waitFor({ state: 'detached' });
  await page.keyboard.press('Control+z');
  await saved(6);
  await header().waitFor();
  await page.keyboard.press('Control+Shift+Z');
  await saved(7);
  await header().waitFor({ state: 'detached' });
  await page.keyboard.press('Control+z');
  await saved(8);
  await header().waitFor();
  assert.deepEqual(restores.slice(2).map(body => [body.scope, body.side, body.revision]), [['event', 'before', '5'], ['event', 'after', '5'], ['event', 'before', '5']]);
  await page.getByRole('button', { name: 'Got it', exact: true }).click();
  await page.locator('[data-review-command="history"]').click();
  await popover.waitFor();
  assert.equal(await popover.locator('.audit-column').first().innerText(), `Added column ${COLUMN}\nRemove column`);
  await popover.getByLabel('Filter history by change').selectOption('column_removed');
  assert.equal(await popover.locator('.audit-column').count(), 4);
  await popover.getByLabel('Search edit history').fill('nothing-matches');
  await popover.getByText('No changes match these filters.').waitFor();
  await popover.getByLabel('Search edit history').fill(COLUMN);
  assert.equal(await popover.locator('.audit-column').count(), 4);
  await popover.getByLabel('Filter history by change').selectOption('update');
  await popover.getByText('No changes match these filters.').waitFor();
  await popover.getByLabel('Filter history by change').selectOption('');
  await page.screenshot({ path: process.env.HISTORY_SCREENSHOT || '/tmp/bci-history.png' });
  assert.deepEqual(errors, []);
 } catch (error) {
  console.error(errors, (await page.locator('body').innerText()).slice(0, 1200));
  throw error;
 } finally {
  await browser.close();
 }
})();
