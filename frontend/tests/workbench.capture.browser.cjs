const { chromium } = require('playwright');
const assert = require('assert/strict');
function makePdf(pageCount = 8, paddingPerPage = 0) {
  const objects = [];
  const fontId = 3 + pageCount * 2;
  objects.push('<< /Type /Catalog /Pages 2 0 R >>');
  objects.push(`<< /Type /Pages /Count ${pageCount} /Kids [${Array.from({ length: pageCount }, (_, index) => `${3 + index} 0 R`).join(' ')}] >>`);
  for (let index = 0; index < pageCount; index++) {
    const contentId = 3 + pageCount + index;
    objects.push(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 800] /Resources << /Font << /F1 ${fontId} 0 R >> >> /Contents ${contentId} 0 R >>`);
  }
  for (let index = 0; index < pageCount; index++) {
    const content = `BT /F1 20 Tf 40 745 Td (Patent source - page ${index + 1}) Tj ET\n0.4 w 100 80 180 120 re S\n100 420 180 120 re S\n${paddingPerPage ? '%' + 'x'.repeat(paddingPerPage) + '\n' : ''}`;
    objects.push(`<< /Length ${Buffer.byteLength(content)} >>\nstream\n${content}endstream`);
  }
  objects.push('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>');
  let pdf = '%PDF-1.4\n'; const offsets = [0];
  objects.forEach((object, index) => { offsets.push(Buffer.byteLength(pdf)); pdf += `${index + 1} 0 obj\n${object}\nendobj\n`; });
  const xref = Buffer.byteLength(pdf);
  pdf += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  offsets.slice(1).forEach((offset) => { pdf += `${String(offset).padStart(10, '0')} 00000 n \n`; });
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(pdf);
}
const thumbnail = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l5sAAAAASUVORK5CYII=';
const sourcePdf = makePdf(3);
const figure = 'data:image/svg+xml;base64,' + Buffer.from('<svg xmlns="http://www.w3.org/2000/svg" width="160" height="100"><path d="M20 70L60 30L100 70" stroke="#334155" fill="none"/></svg>').toString('base64');
let canManage = true;
let revision = 0;
let records = [{ RECORD_ID: 'record-A', COMPOUND_ID: 'A', PAGE_NUM: 1, SMILES: 'CCO', SEGMENT_FILE: '/fixture.png' }];
records.push({ RECORD_ID: 'record-26', COMPOUND_ID: '26', RESULT_ONLY: 'true', PAGE_NUM: 1,
  BIOACTIVITY_OBSERVATIONS: JSON.stringify([{ subject_id: '26', column: 'EC50 (nM)', value: 'c' }]) });
let recognitionResult = { SMILES: 'CC', SEGMENT_FILE: '/fixture.png', COMPOUND_ID: '' };
let validationCount = 0;
const operations = [];
const recognition = Promise.withResolvers();
const preview = Promise.withResolvers();
(async () => {
 const browser = await chromium.launch();
 const context = await browser.newContext({ viewport: { width: 1600, height: 1000 } });
 const page = await context.newPage(); page.setDefaultTimeout(12000);
 const errors = []; page.on('pageerror', (error) => errors.push(error.message));
 await page.route('**/api/**', async (route) => {
  const url = new URL(route.request().url()), path = url.pathname; if (!path.startsWith('/api/')) return route.continue();
  if (path.endsWith('/file')) return route.fulfill({ contentType: 'application/pdf', body: sourcePdf });
  let json = {};
  const task = { task_id: 'grid', can_manage: canManage, type: 'full_pipeline', status: 'completed', pdf_id: 'grid-pdf', params: { records_revision: String(revision) } };
  if (path.includes('/regions/')) {
    operations.push(path.split('/').pop());
    await recognition.promise;
    json = operations.at(-1) === 'text' ? { text: '+++' } : recognitionResult;
  } else if (path === '/api/chem/validate-correction') {
    const { smiles, molblock } = route.request().postDataJSON();
    assert.ok(smiles);
    assert.match(molblock, /V2000/);
    if (++validationCount === 1) return route.fulfill({ status: 422, json: { detail: 'Check bond orders' } });
    return route.fulfill({ status: 204 });
  } else if (path === '/api/chem/render') {
    if (operations.length) await preview.promise;
    json = { image: figure };
  }
  else if (path === '/api/tasks/grid') json = task;
  else if (path.endsWith('/assays')) json = { records: [{
   COMPOUND_ID: '27', 'EC50 (nM)': 'b', 'EC50 (nM)__structure_id_supported': 'false',
   'EC50 (nM)__source_page': '1',
   'EC50 (nM)__source_cell': JSON.stringify({ page: 1, row: 'R2', column: 'C1', box: [.4, .3, .6, .35] }),
  }] };
  else if (path.endsWith('/structures')) {
   if (route.request().method() === 'PUT') { const body = route.request().postDataJSON(); assert.equal(body.base_revision, String(revision)); records = body.records; revision++; }
   json = { task: { ...task, params: { records_revision: String(revision) } }, records, filtered_records: [] };
  } else if (path === '/api/pdfs/grid-pdf') json = { pdf_id: 'grid-pdf', total_pages: 3, filename: 'Grid.pdf' };
  else if (/\/pages\/\d+$/.test(path)) json = { page: Number(path.split('/').pop()), image: thumbnail, width:600, height:800 };
  else if (path.includes('/previews/')) return route.fulfill({contentType:'image/png',body:Buffer.from(thumbnail,'base64')});
  else if (path === '/api/chem/render-batch') json = { results: route.request().postDataJSON().items.map((item) => ({ ...item, image: figure })) };
  else if (path === '/api/artifacts' && url.searchParams.get('path') === '/box.json') {
    const region = { page: 1, page_width: 600, page_height: 800, box: [120, 560, 480, 720] };
    await new Promise(resolve => setTimeout(resolve, 100));
    json = { mime_type: 'application/json', content: Buffer.from(JSON.stringify(region)).toString('base64') };
  }
  else if (path === '/api/artifacts') json = { mime_type: 'image/svg+xml', content: figure.split(',')[1] };
  else if (path.endsWith('/sar')) json = { coverage: {open_gaps:0,complete:true}, gaps:[], next_actions:[] };
  else if (path === '/api/tasks') json = { tasks: [task], total_count:1, total_pages:1, revision:'grid' };
  await route.fulfill({json});
 });
 const open = async () => { await page.goto(`${process.env.WORKBENCH_URL || 'http://127.0.0.1:5174'}/?pdf=grid-pdf&fullPipelineTask=grid&step=4`); await page.getByRole('button',{name:'Table',exact:true}).click(); await page.locator('tbody tr[data-row-index]').first().waitFor(); };
 const saved = async count => {
   for (let n = 0; n < 100 && revision < count; n++) await page.waitForTimeout(100);
   assert.equal(revision, count);
 };
 const draw = async () => {
   const box = await page.locator('.pdf-region-layer').first().boundingBox();
   await page.mouse.move(box.x + 60, box.y + 100);
   await page.mouse.down();
   await page.mouse.move(box.x + 210, box.y + 190, { steps: 6 });
   await page.mouse.up();
 };
 const button = name => page.getByRole('button', { name, exact: true });
 const menu = name => page.getByRole('menuitem', { name });
 try {
   await open();
   await page.locator('.pdf-pane__paper canvas').first().waitFor();
   const canvas = page.locator('.pdf-pane__paper canvas').first();
   const missing = page.locator('tr[data-row-index="1"]');
   const source = missing.locator('td[data-column="source"]');
   assert.equal(await source.getByRole('button').count(), 0);
   await source.click();
   assert.equal(await page.locator('.cell-capture').count(), 0);
   await canvas.click({ button: 'right', position: { x: 95, y: 130 } });
   await menu('Draw box').click();
   const adjacent = missing.locator('td[data-column="structure"]');
   await adjacent.hover();
   assert.equal(await adjacent.evaluate(el => getComputedStyle(el).outlineStyle), 'none');
   assert.equal(await page.locator('td[aria-selected="true"]').count(), 1);
   assert.equal(await missing.locator('td[aria-selected="true"]').getAttribute('data-column'), 'source');
   assert.equal(await page.locator('.cell-capture strong').innerText(), 'Compound 26 · Source structure');
   await page.keyboard.press('Escape');
   await page.locator('.cell-capture').waitFor({ state: 'hidden' });
   await open();
   await canvas.click({ button: 'right', position: { x: 95, y: 130 } });
   assert.equal(await page.getByRole('menuitem').first().innerText(), 'Draw box');
   await menu('Draw box').click();
   await page.locator('.pdf-region-layer').first().waitFor();
   await draw();
   assert.equal(await source.getByRole('button').count(), 0);
   await source.click();
   const recognize = button('Recognize');
   await recognize.waitFor();
   const handle = await page.locator('[data-region-handle="se"]').boundingBox();
   await page.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2);
   await page.mouse.down();
   await page.mouse.move(handle.x + 35, handle.y + 20, { steps: 4 });
   await page.mouse.up();
   await recognize.waitFor();
   assert.ok((await page.locator('.pdf-region-box').boundingBox()).width > 170);
   assert.deepEqual(operations, []);
   await recognize.click();
   const progress = page.locator('.capture-progress');
   await progress.filter({ hasText: 'Recognizing structure…' }).waitFor();
   assert.equal(await button('Recognize').count(), 0);
   recognition.resolve();
   await progress.filter({ hasText: 'Rendering preview…' }).waitFor();
   preview.resolve();
   await button('Apply').waitFor();
   assert.equal(await progress.count(), 0);
   const target = page.locator('tr[data-row-index="1"] td[data-column="source"][aria-selected="true"]');
   await target.waitFor();
   const header = page.locator('th[data-column="source"]');
   const bounds = await target.boundingBox();
   const divider = await header.locator('.review-column-resizer').evaluate(el => {
     const line = getComputedStyle(el, '::after');
     return el.getBoundingClientRect().right - parseFloat(line.right) - parseFloat(line.width) / 2;
   });
   assert.ok(Math.abs(divider - bounds.x - bounds.width) <= 1);
   assert.equal(await page.locator('.cell-capture strong').innerText(), 'Compound 26 · Source structure');
   const panel = await page.locator('.region-actions').boundingBox();
   const selection = await page.locator('.pdf-region-box').boundingBox();
   assert.ok(panel.y >= selection.y + selection.height && panel.y <= selection.y + selection.height + 14);
   await button('Apply').click();
   await saved(1);
   assert.equal(records.length, 2);
   assert.equal(records[1].SMILES, 'CC');
   assert.equal(records[1].COMPOUND_ID, '26');
   assert.equal(records[1].RESULT_ONLY, 'false');
   assert.equal(JSON.parse(records[1].BIOACTIVITY_OBSERVATIONS)[0].value, 'c');
   const paper = page.locator('.pdf-pane__paper').first();
   await paper.click({ button: 'right', position: { x: 90, y: 110 } });
   await menu('Draw box').click();
   await draw();
   await page.locator('tbody tr[data-row-index="1"] td[data-column^="assay:"]').first().click();
   await recognize.click();
   const input = page.getByLabel('Recognized text');
   assert.equal(await input.inputValue(), '+++');
   await input.fill('++');
   await button('Replace').click();
   await saved(2);
   assert.equal(JSON.parse(records[1].USER_MEASUREMENT_EDITS)['EC50 (nM)'], '++');
   assert.deepEqual(operations, ['recognize', 'text']);
   const row = page.locator('tbody tr').filter({ hasText: '27' }).last();
   await row.locator('td[data-column^="assay:"]').first().click();
   const highlight = page.getByLabel('Selected source region');
   await highlight.waitFor();
   assert.equal(await highlight.evaluate(el => el.style.top), '30%');
   assert.equal(await highlight.evaluate(el => el.style.left), '40%');
   await row.locator('td[data-column="structure"]').click();
   await paper.click({ button: 'right', position: { x: 75, y: 150 } });
   await menu('Draw box').click();
   assert.equal(await page.locator('.cell-capture strong').innerText(), 'Compound 27 · Extracted structure');
   await draw();
   await recognize.waitFor();
   await page.keyboard.press('Enter');
   await button('Apply').click();
   await saved(3);
   assert.equal(records.length, 3);
   assert.equal(records[2].COMPOUND_ID, '27');
   assert.equal(records[2].SMILES, 'CC');
   await open();
   assert.equal(await page.locator('tbody tr[data-row-index]').count(), 3);
   assert.equal(await page.locator('tr[data-row-index="2"] td[data-column^="assay:"]').first().innerText(), 'b');
   const cell = page.locator('tr[data-row-index="2"] td[data-column^="assay:"]').first();
   await page.locator(".pdf-pane__paper canvas").first().waitFor();
   await cell.scrollIntoViewIfNeeded();
   await cell.click({ button: 'right' });
   await menu('Fill from PDF').click();
   await draw();
   await recognize.click();
   await input.waitFor();
   await page.locator('.cell-capture').getByRole('button', { name: 'Cancel' }).click();
   assert.equal(await cell.innerText(), 'b');
   assert.equal(revision, 3);
   const empty = page.locator('tr[data-row-index="0"] td[data-column^="assay:"]').first();
   await empty.hover();
   await empty.locator('.capture-value').click();
   const area = await page.locator('.pdf-pane__viewport').boundingBox();
   const layer = await page.locator('.pdf-region-layer').first().boundingBox();
   const x = Math.min(layer.x + layer.width, area.x + area.width) - 30;
   const y = Math.min(layer.y + layer.height, area.y + area.height) - 30;
   await page.mouse.move(x - 110, y - 60);
   await page.mouse.down();
   await page.mouse.move(x, y, { steps: 6 });
   await page.mouse.up();
   await recognize.click();
   await input.waitFor();
   const edge = await page.locator('.region-actions').boundingBox();
   assert.ok(edge.x >= area.x && edge.x + edge.width <= area.x + area.width);
   assert.ok(edge.y >= area.y && edge.y + edge.height <= y - 60);
   await input.fill('123');
   const count = operations.length;
   await cell.click();
   assert.equal(await input.inputValue(), '123');
   assert.ok((await page.locator('.cell-capture strong').innerText()).includes('27'));
   await button('Replace').click();
   await saved(4);
   const afterSave = await page.locator('.pdf-region-layer').count();
   assert.equal(afterSave, 0);
   assert.equal((await paper.boundingBox()).y, layer.y);
   assert.equal(operations.length, count);
   assert.equal(JSON.parse(records[2].USER_MEASUREMENT_EDITS)['EC50 (nM)'], '123');
   assert.equal(records[0].USER_MEASUREMENT_EDITS, undefined);
   await empty.hover();
   await empty.locator('.capture-value').click();
   await page.mouse.move(x, y - 100);
   await page.mouse.down();
   await page.mouse.move(x - 160, y - 180, { steps: 5 });
   await page.mouse.up();
   await recognize.click();
   await input.waitFor();
   const floating = page.locator('.region-actions');
   const before = await floating.boundingBox();
   assert.ok(before.y + before.height < y - 180);
   await page.locator('.pdf-pane__viewport').evaluate(view => view.scrollBy(0, 60));
   await page.waitForFunction(top => document.querySelector('.region-actions').getBoundingClientRect().top < top - 50, before.y);
   await page.keyboard.press('Escape');
   await floating.waitFor({state: 'hidden'});
   assert.equal(revision, 4);
   const block = `Draft
  Workbench

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2990    0.7500    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    2.5980    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
M  END`;
   recognitionResult = { SMILES: '', MOLBLOCK: '', DRAFT_MOLBLOCK: block, SEGMENT_FILE: '/draft.png',
     STRUCTURE_TYPE: 'source_only', STRUCTURE_RECOVERY_STATUS: 'needs_correction' };
   records.push({ RECORD_ID: 'record-28', COMPOUND_ID: '28', RESULT_ONLY: 'true', PAGE_NUM: 1 });
   await open();
   const captureStructure = async (index) => {
     await canvas.waitFor();
     await page.locator(`tr[data-row-index="${index}"] td[data-column="structure"]`).click({button:'right'});
     await menu('Fill from PDF').click();
     await draw();
     await recognize.click();
   };
   await captureStructure(0);
   await button('Edit before replacing').click();
   await page.getByRole('dialog').getByLabel('Close structure editor').click();
   assert.equal(records[0].SMILES, 'CCO');
   assert.equal(revision, 4);
   await captureStructure(3);
   await button('Save draft').click();
   await saved(5);
   await page.getByRole('dialog').getByLabel('Close structure editor').click();
   assert.equal(records[3].DRAFT_MOLBLOCK, block);
   assert.equal(records[3].SMILES, '');
   assert.equal(records[3].SEGMENT_FILE, '/draft.png');
   await open();
   const draft = page.locator('button[data-draft="true"]');
   await draft.locator('img[alt="Draft structure"]').waitFor();
   await draft.click();
   const saveCorrection = button('Save correction');
   await saveCorrection.click();
   await page.getByText('Check bond orders', { exact: false }).waitFor();
   assert.equal(revision, 5);
   await saveCorrection.click();
   await saved(6);
   assert.equal(validationCount, 2);
   assert.equal(records[3].DRAFT_MOLBLOCK, undefined);
   assert.ok(['CCO', 'OCC'].includes(records[3].SMILES));
   assert.equal(records[3].STRUCTURE_TYPE, 'complete_compound');
   assert.equal(records[3].STRUCTURE_RECOVERY_STATUS, 'corrected');
   assert.equal(records[3].SEGMENT_FILE, '/draft.png');
   await open();
   assert.equal(await draft.count(), 0);
   records = [{
     RECORD_ID: 'record-1001', COMPOUND_ID: '1001', RESULT_ONLY: 'true', PAGE_NUM: 1,
     BIOACTIVITY_OBSERVATIONS: JSON.stringify([{ subject_id: '1001', column: 'EC50 (nM)', value: '0.0042',
       page: 1, source_cell: { page: 1, row: 'R1', column: 'C1', box: [.4, .2, .6, .25] } }]),
   }];
   await open();
   const samples = page.locator('tbody td[data-column="sample"]');
   const sampleOrder = () => samples.allInnerTexts();
   const editSample = page.locator('td[data-column="sample"] input');
   await samples.first().dblclick();
   await editSample.fill('cancel');
   await editSample.press('Escape');
   assert.deepEqual(await sampleOrder(), ['1001', '27']);
   await samples.first().click({ button: 'right' });
   await menu('Edit cell').click();
   await editSample.fill('001-A');
   await editSample.press('Enter');
   await saved(7);
   assert.equal(records[0].USER_ORIGINAL_SAMPLE_ID, '1001');
   assert.equal(JSON.parse(records[0].BIOACTIVITY_OBSERVATIONS)[0].subject_id, '1001');
   await open();
   const assay = page.locator('tbody td[data-column^="assay:"]');
   assert.equal(await assay.first().innerText(), '0.0042');
   await assay.first().click();
   await highlight.waitFor();
   assert.equal(await highlight.evaluate(el => el.style.top), '20%');
   const insert = async (cell, side) => {
     await cell.click({ button: 'right' });
     await menu('Insert row ' + side).click();
     return page.getByRole('textbox', { name: 'New Sample' });
   };
   const canceled = await insert(samples.first(), 'above');
   await canceled.press('Escape');
   assert.equal(await samples.count(), 2);
   const above = await insert(samples.last(), 'above');
   await above.fill('1002');
   await above.press('Enter');
   await saved(8);
   assert.deepEqual(await sampleOrder(), ['001-A', '1002', '27']);
   const below = await insert(assay.last(), 'below');
   await below.fill('1004');
   await below.press('Enter');
   await saved(9);
   await open();
   assert.deepEqual(await sampleOrder(), ['001-A', '1002', '27', '1004']);
   await samples.nth(2).locator('button').click();
   await editSample.fill('1003');
   await editSample.press('Enter');
   await saved(10);
   await open();
   assert.deepEqual(await sampleOrder(), ['001-A', '1002', '1003', '1004']);
   assert.equal(await assay.nth(2).innerText(), 'b');
   await assay.nth(2).click();
   await highlight.waitFor();
   assert.equal(await highlight.evaluate(el => el.style.top), '30%');
   assert.equal(new Set(records.map(record => record.RECORD_ID)).size, 4);
   assert.equal(records.filter(record => record.SOURCE === 'manual').length, 2);
   for (const record of records.filter(record => record.SOURCE === 'manual')) {
     assert.equal(record.BIOACTIVITY_OBSERVATIONS, undefined);
     assert.equal(record.PAGE_NUM, undefined);
     assert.equal(record.REVIEW_ASSAY_SOURCE, undefined);
   }
   const recordHeader = key => page.locator(`th[data-column="${key}"]`);
   for (const key of ['page', 'sample']) {
     await recordHeader(key).click({ button: 'right' });
     await menu('Hide column').click();
     await recordHeader(key).waitFor({ state: 'detached' });
     assert.equal(await page.locator(`td[data-column="${key}"]`).count(), 0);
   }
   await open();
   assert.equal(await recordHeader('page').count(), 0);
   const handleFirst = button('Move compound 001-A');
   await handleFirst.press('Alt+ArrowDown');
   assert.equal(await assay.nth(1).innerText(), '0.0042');
   await handleFirst.press('Alt+ArrowUp');
   assert.equal(await assay.first().innerText(), '0.0042');
   assert.equal(await samples.count(), 0);
   const temporary = await insert(assay.first(), 'below');
   await temporary.press('Escape');
   assert.equal(await recordHeader('sample').count(), 0);
   await button('Columns').click();
   for (const name of ['Page', 'Sample']) {
     await page.getByRole('checkbox', { name, exact: true }).check();
   }
   await page.keyboard.press('Escape');
   assert.deepEqual(await sampleOrder(), ['001-A', '1002', '1003', '1004']);
   await recordHeader('page').waitFor();
   const viewport = page.locator('.pdf-pane__viewport');
   const position = () => viewport.evaluate(el => [el.scrollTop, el.scrollLeft]);
   const pageAt = number => page.locator(`.pdf-pane[data-page="${number}"]`).waitFor();
   const back = button('Back in PDF');
   const forward = button('Forward in PDF');
   await canvas.waitFor();
   await button('Zoom in').click();
   await viewport.evaluate(el => el.scrollTo({ top: el.querySelector('[data-pdf-page="3"]').offsetTop + 112, left: 40 }));
   await pageAt(3);
   const origin = await position();
   assert.equal(origin[1], 40);
   await assay.first().click();
   await pageAt(1);
   await highlight.waitFor();
   await button('Fit page width').click();
   const destination = await position();
   const pageNumber = page.getByRole('textbox', { name: 'PDF page', exact: true });
   await pageNumber.focus();
   await page.keyboard.press('Alt+ArrowLeft');
   assert.equal(await pageNumber.inputValue(), '1');
   await pageNumber.blur();
   assert.deepEqual(await position(), destination);
   await page.keyboard.press('Alt+ArrowLeft');
   await pageAt(3);
   assert.deepEqual(await position(), origin);
   assert.equal(await highlight.count(), 0);
   await page.keyboard.press('Alt+ArrowRight');
   await pageAt(1);
   assert.deepEqual(await position(), destination);
   assert.equal(await highlight.evaluate(el => el.style.top), '20%');
   await back.click();
   await pageAt(3);
   assert.deepEqual(await position(), origin);
   await forward.click();
   await pageAt(1);
   await viewport.evaluate(el => el.scrollTop = 95);
   await assay.first().click();
   await back.click();
   assert.equal((await position())[0], 95);
   await assay.first().click();
   assert.equal(await forward.isDisabled(), true);
   records[0].BOX_COORDS_FILE = '/box.json';
   canManage = false;
   await open();
   await samples.first().click({ button: 'right' });
   await menu('Copy cell').waitFor();
   assert.equal(await menu('Edit cell').count(), 0);
   assert.equal(await menu('Insert row').count(), 0);
   await page.keyboard.press('Escape');
   await canvas.waitFor();
   await button('Next PDF page').click();
   await pageAt(2);
   const beforeBox = await position();
   await page.locator('tbody .review-page-link').first().click();
   await highlight.waitFor();
   assert.equal(await highlight.evaluate(el => el.style.top), '70%');
   await back.click();
   await pageAt(2);
   assert.deepEqual(await position(), beforeBox);
   assert.equal(await back.isDisabled(), true);
   assert.deepEqual(errors, []);
 } catch (error) {
   console.error(errors, (await page.locator('body').innerText()).slice(0, 900));
   throw error;
 } finally {
   await browser.close();
 }
})();
