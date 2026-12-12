// Run with node tests/dashboard-browser.cjs after installing Playwright Chromium.
// The real dashboard runs inside an isolated browser with no live endpoints.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const root = path.resolve(__dirname, '../src/oram/web/static');
const origin = 'http://127.0.0.1:19841';

async function testDashboard(browser, width) {
  const page = await browser.newPage({viewport: {width, height: 680}, reducedMotion: 'reduce'});
  page.setDefaultTimeout(3500);
  const calls = [], errors = [];
  page.on('pageerror', e => errors.push(e.stack));
  await page.route('**/*', async route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== origin) return route.abort();
    const file = url.pathname === '/' ? 'index.html' : url.pathname.split('/').pop();
    if (['index.html', 'style.css', 'app.js', 'logo-oram.png'].includes(file))
      return route.fulfill({path: path.join(root, file)});
    if (request.method() === 'POST') calls.push([url.pathname, request.postDataJSON()]);
    return route.fulfill({json: {status: 'ok', message: 'ok', devices: [], engines: [], job_id: 'j1',
      recording: url.pathname === '/api/record'}});
  });
  await page.addInitScript(() => {
    window.commands = [];
    window.WebSocket = class {
      static OPEN = 1;
      constructor() { window.socket = this; this.readyState = 1; }
      send(data) { window.commands.push(JSON.parse(data)); }
    };
  });
  const layers = Array.from({length: 4}, (_, index) => ({
    slot: index + 1, state: index ? 'empty' : 'active', duration: index ? 0 : 2,
    waveform: index ? [] : [0.1, 0.5, 0.2, 0.1], waveform_revision: index + 1, effects: [],
    volume: 1, pan: 0, loop_enabled: false, loop_start_pct: 0, loop_end_pct: 100,
  }));
  const data = {selected_layer: 0, audio_running: true, input_available: true, recording: false, layers,
    jobs: [{job_id: 'j1', provider: 'mock', description: 'bell', state: 'rendering', source: 1, target: 2}],
    log_events: [{id: 'x', message: 'same error'}, {id: 'y', message: 'same error'}]};
  const send = state => page.evaluate(s => window.socket.onmessage({data: JSON.stringify(s)}), state);
  try {
    await page.goto(origin);
    await page.evaluate(() => window.socket.onopen());
    await send(data);
    const button = name => page.getByRole('button', {name, exact: true});
    await button('Edit L1').press('Enter');
    const start = page.locator('#take-start');
    assert.equal(await start.evaluate(el => el === document.activeElement), true);
    await start.fill('0.25');
    await page.locator('#take-end').fill('1.50');
    await page.locator('#take-zoom').selectOption('4');
    const wave = page.locator('#layer-0 .waveform-shell');
    assert(await wave.evaluate(el => el.offsetWidth >= el.parentElement.offsetWidth * 3.9));
    await Promise.all([page.waitForRequest('**/api/loop-region'), button('Apply loop').press('Enter')]);
    assert.deepEqual(calls.at(-1), ['/api/loop-region', {target: 1, enabled: true, start_pct: 12.5, end_pct: 75}]);
    await start.press('Escape');
    assert(await start.isHidden());
    await button('Overdub L1').click();
    assert.equal(await page.evaluate(() => window.commands.at(-1).text), 'overdub layer 1');
    await send({...data, recording: true, selected_layer: 3, recording_seconds: 7.2,
      layers: [{...layers[0], state: 'recording'}, ...layers.slice(1)]});
    assert(await page.locator('#layer-3').isVisible());
    assert.equal(await page.locator('#take-clock').textContent(), '0:07');
    await Promise.all([page.waitForRequest('**/api/stop'), button('Stop L1').click()]);
    await send({...data, selected_layer: 3});
    await Promise.all([page.waitForRequest('**/api/record'), button('Record L4').click()]);
    assert.equal(calls.at(-1)[1].target, 4);
    await Promise.all([page.waitForRequest('**/api/jobs/j1/cancel'), page.locator('#generation-jobs button').click()]);
    await page.locator('#btn-theme-toggle').click();
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
    await send({...data, input_available: false});
    assert(await button('Record L1').isDisabled());
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true, 'page overflow');
    await page.evaluate(() => window.socket.onclose({code: 1006}));
    assert.match(await page.locator('#take-status').textContent(), /Offline/);
    await page.locator('#cmd-input').fill('save session');
    assert.equal(await page.locator('#cmd-input').inputValue(), 'save session');
    assert.deepEqual(errors, []);
    console.log('Dashboard interactions passed at width', width);
  } finally {
    if (errors.length) console.error(errors[0]);
    await page.close();
  }
}

(async () => {
  const browser = await chromium.launch();
  try {
    for (const width of [1040, 760, 390]) await testDashboard(browser, width);
  } finally { await browser.close(); }
})().catch(err => { console.error(err); process.exitCode = 1; });
