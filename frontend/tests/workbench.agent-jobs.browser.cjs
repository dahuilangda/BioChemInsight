const { chromium } = require('playwright');
const assert = require('node:assert/strict');

async function check(page) {
  let connected = false;
  let session = false;
  const id = '307e386dc76d58d9';
  const code = 'BCI-' + 'a'.repeat(24);
  const job = {
    task_id: 'from-harness', filename: 'Agent document.pdf', type: 'full_pipeline',
    status: 'running', progress: 0.3, can_manage: false, private: true,
    updated_at: new Date().toISOString(), created_at: new Date().toISOString(), params: {},
  };
  await page.route(url => url.pathname.startsWith('/api/'), async route => {
    const request = route.request();
    const { pathname } = new URL(request.url());
    const method = request.method();
    if (pathname === '/api/task-sessions') {
      session = true;
      return route.fulfill({ status: 204 });
    }
    if (pathname === '/api/tasks') {
      return route.fulfill({ json: {
        tasks: connected ? [job] : [], revision: String(connected), total_count: Number(connected),
        running_count: Number(connected), pending_count: 0, total_pages: 1, page: 1, page_size: 20,
      } });
    }
    if (pathname.startsWith('/api/task-sessions/connections')) {
      if (method === 'POST') {
        assert.ok(session);
        assert.equal(request.headers()['x-task-session'], 'workbench');
        if (request.postDataJSON().code !== code) {
          return route.fulfill({ status: 404, json: { detail: 'Expired pairing code' } });
        }
        connected = true;
      }
      if (method === 'DELETE') {
        assert.equal(pathname, '/api/task-sessions/connections/' + id);
        connected = false;
      }
      return route.fulfill({ json: connected ? [id] : [] });
    }
    return route.fulfill({ json: {} });
  });

  await page.goto((process.env.WORKBENCH_URL || 'http://127.0.0.1:3000') + '/workbench');
  await page.locator('.jobs-button').click();
  const dialog = page.getByRole('dialog', { name: 'Agent jobs' });
  const agent = page.getByRole('button', { name: 'Agent jobs' });
  await agent.click();
  const input = dialog.getByLabel('Pairing code');
  await input.fill('BCI-' + 'b'.repeat(24));
  await input.press('Enter');
  await dialog.getByRole('alert').waitFor();
  await input.fill(code);
  await dialog.getByRole('button', { name: 'Connect', exact: true }).click();
  await dialog.getByText(id).waitFor();
  const row = page.locator('.jobs-table tbody tr').filter({ hasText: job.filename });
  await row.waitFor();
  assert.equal(await row.locator('[title="Cancel job"]').count(), 0);
  assert.ok(!page.url().includes(code));
  await dialog.getByRole('button', { name: 'Disconnect ' + id }).press('Escape');
  await dialog.waitFor({ state: 'hidden' });
  await agent.click();
  await dialog.getByRole('button', { name: 'Disconnect ' + id }).click();
  await row.waitFor({ state: 'detached' });
  assert.equal(connected, false);
}

(async () => {
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(10000);
    await check(page);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
