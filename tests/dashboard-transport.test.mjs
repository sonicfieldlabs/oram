// Run the real dashboard handlers with synthetic events and no network.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const script = new vm.Script(readFileSync(new URL('../src/oram/web/static/app.js', import.meta.url), 'utf8'),
  { filename: 'app.js' });

function element() {
  const listeners = new Map();
  return {
    value: '', children: [], style: {}, dataset: {},
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    setAttribute() {}, setPointerCapture() {}, querySelector: () => null, querySelectorAll: () => [],
    appendChild(child) { this.children.push(child); },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    emit(type, event) {
      assert.ok(listeners.has(type), 'missing handler for ' + type);
      for (const fn of listeners.get(type)) fn(event);
    },
  };
}

function dashboard(mode, strips = []) {
  const actions = [];
  const elements = new Map();
  function byId(id) {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  }
  const document = {
    ...element(), body: element(), documentElement: element(), createElement: element,
    getElementById: byId, querySelectorAll: selector => selector === '.vol-strip' ? strips : [], querySelector: () => null,
  };
  let socket;
  class Socket {
    constructor() { socket = this; }
    static OPEN = 1;
    readyState = Socket.OPEN;
    send(data) { actions.push(JSON.parse(data)); }
  }
  byId('runtime-mode-selector').value = mode;
  const window = element();
  script.runInNewContext({
    document, window, navigator: {}, location: { search: '' }, URLSearchParams,
    WebSocket: Socket, performance, setTimeout: () => 1, clearTimeout() {},
    async fetch(url, options) {
      if (options?.method === 'POST') actions.push({ url, body: JSON.parse(options.body) });
      return { status: 200, json: async () => null };
    },
  });
  return { actions, document, byId, socket, window };
}

for (const mode of ['api', 'local']) {
  for (const submit of ['Enter', 'button']) {
    test(`U1: ${mode} ${submit} sends Stop to transport`, () => {
      const { actions, byId } = dashboard(mode);
      byId('cmd-input').value = 'stop';
      if (submit === 'Enter') byId('cmd-input').emit('keydown', { key: 'Enter' });
      else byId('btn-submit-command').emit('click', {});
      assert.deepEqual(actions, [{ url: '/api/stop', body: {} }]);
    });
  }
}

test('U2: K silences existing layers without resetting the session', () => {
  const { document, actions } = dashboard('local');
  document.emit('keydown', { key: 'k' });
  assert.deepEqual(actions, [{ url: '/api/silence', body: {} }]);
});

test('K in a text field leaves the session alone', () => {
  const { document, actions } = dashboard('local');
  document.activeElement = { tagName: 'INPUT' };
  document.emit('keydown', { key: 'k' });
  assert.deepEqual(actions, []);
});

for (const mode of ['local', 'api']) {
  test(mode + ' keeps sound descriptions out of the command parser', () => {
    const { byId, actions } = dashboard(mode);
    byId('prompt-mode').value = 'sound';
    byId('cmd-input').value = 'stop motion rain';
    byId('btn-submit-command').emit('click', {});
    assert.equal(actions.length, 1);
    assert.equal(actions[0].url, mode === 'local' ? '/api/stable-audio/render?wait=false' : '/api/generate/text?wait=false');
    assert.equal(actions[0].body.prompt, 'stop motion rain');
    assert.equal(actions[0].body.provider, mode === 'local' ? 'local' : 'auto');
  });
}

test('a command retains its source and local constraint, and keeps a rejected draft', async () => {
  const { byId, actions, socket } = dashboard('local');
  const draft = 'generate from layer 1';
  byId('cmd-input').value = draft;
  byId('btn-submit-command').emit('click', {});
  assert.deepEqual(actions, [{ type: 'command', text: draft, provider: 'local' }]);
  socket.onmessage({ data: JSON.stringify({ type: 'command_result', status: 'error', message: 'empty' }) });
  await Promise.resolve();
  assert.equal(byId('cmd-input').value, draft);
  byId('btn-submit-command').emit('click', {});
  socket.onmessage({ data: JSON.stringify({ type: 'command_result', status: 'ok', message: 'queued' }) });
  await Promise.resolve();
  assert.equal(byId('cmd-input').value, '');
});

test('silence keeps the session and reset requires confirmation', () => {
  const { byId, actions, window } = dashboard('local');
  byId('btn-kill').emit('click', {});
  window.confirm = () => false;
  byId('btn-reset-session').emit('click', {});
  assert.deepEqual(actions, [{ url: '/api/silence', body: {} }]);
  window.confirm = () => true;
  byId('btn-reset-session').emit('click', {});
  assert.equal(actions[1].url, '/api/reset');
});

test('FLAC selection removes 32-bit PCM and restores the option for WAV', () => {
  const { byId } = dashboard('local');
  const depth = byId('sel-bit-depth');
  depth.options = [{ value: '32' }];
  depth.value = '32';
  byId('sel-format').value = 'flac';
  byId('sel-format').emit('change', {});
  assert.equal(depth.value, '24');
  assert.equal(depth.options[0].disabled, true);
  byId('sel-format').value = 'wav';
  byId('sel-format').emit('change', {});
  assert.equal(depth.options[0].disabled, false);
});

test('an unanswered Save cannot block typed Stop or keyboard Silence', () => {
  const { byId, actions, document } = dashboard('local');
  const field = byId('cmd-input');
  field.value = 'save';
  field.emit('keydown', { key: 'Enter' });
  field.value = 'stop';
  field.emit('input', {});
  assert.equal(byId('btn-submit-command').disabled, false);
  field.emit('keydown', { key: 'Enter' });
  document.emit('keydown', { key: 'k' });
  assert.deepEqual(actions, [
    { type: 'command', text: 'save', provider: 'local' },
    { url: '/api/stop', body: {} },
    { url: '/api/silence', body: {} },
  ]);
});

test('Fader key repeats share one gesture and consecutive drags stay distinct', () => {
  const strip = element();
  strip.dataset = { target: '1', value: '100' };
  const { actions } = dashboard('local', [strip]);
  for (const repeat of [false, true, false]) {
    strip.emit('keydown', { key: 'ArrowUp', repeat, preventDefault() {} });
  }
  for (let id = 1; id <= 2; id++) {
    strip.emit('pointerdown', { pointerId: id, clientY: 40, preventDefault() {} });
    strip.emit('pointermove', { clientY: 60 });
    strip.emit('pointerup', {});
  }
  assert.equal(actions.length, 5);
  assert.ok(actions.every(action => action.type === 'fader' && action.gesture));
  assert.equal(actions[0].gesture, actions[1].gesture);
  assert.equal(new Set(actions.map(action => action.gesture)).size, 4);
});

test('a slow master save disables restart and reports the published path once', () => {
  const { actions, socket, byId } = dashboard('local');
  const button = byId('btn-master-rec');
  const status = master_writer => socket.onmessage({ data: JSON.stringify({ master_recording: false, master_writer }) });
  status({ finishing: true, path: '' });
  assert.equal(button.disabled, true);
  button.emit('click', {});
  assert.deepEqual(actions, []);
  for (let i = 0; i < 3; i++) status({ finishing: false, path: '/mix/late.wav' });
  assert.equal(button.disabled, false);
  const log = byId('log-lines').children.map(line => line.children[2].textContent);
  assert.equal(log.filter(text => text.includes('/mix/late.wav')).length, 1);
});

test('generation jobs show source and destination, cancel by id and keep distinct log events', () => {
  const { actions, socket, byId } = dashboard('local');
  const message = 'same prefix '.repeat(10);
  const data = JSON.stringify({
    jobs: [{ job_id: 'abc', source: 2, target: 3, state: 'rendering' }],
    log_events: [{ id: 'a', message }, { id: 'b', message }],
  });
  socket.onmessage({ data });
  socket.onmessage({ data });
  const button = byId('generation-jobs').children[0];
  assert.match(button.textContent, /from L2 → L3/);
  button.emit('click', {});
  assert.equal(actions[0].url, '/api/jobs/abc/cancel');
  assert.equal(byId('log-lines').children.filter(line => line.children[2].textContent === message).length, 2);
});

test('meter packets leave the controls alone and hidden tabs resume at the newest time', () => {
  const { byId, document, socket } = dashboard('api');
  const timer = element();
  byId('btn-master-rec').querySelector = q => q === '.master-rec-timer' ? timer : null;
  const send = data => socket.onmessage({ data: JSON.stringify(data) });
  send({ master_recording: true, layers: [], can_undo: true });
  byId('btn-undo').disabled = true;
  const tick = seconds => send({ type: 'meters', layers: [], master_recording_seconds: seconds });
  tick(21);
  assert.match(timer.textContent, /21/);
  assert.equal(byId('btn-undo').disabled, true);
  document.hidden = true;
  tick(42);
  assert.match(timer.textContent, /21/);
  document.hidden = false;
  document.emit('visibilitychange', {});
  assert.match(timer.textContent, /42/);
});

const transportCases = JSON.parse(readFileSync(new URL('fixtures/transport.json', import.meta.url), 'utf8'));
for (const entry of transportCases) {
  test('shared transport: ' + entry.text, () => {
    const { actions, byId } = dashboard('local');
    byId('cmd-input').value = entry.text;
    byId('btn-submit-command').emit('click', {});
    assert.deepEqual(actions, [{url: entry.action === 'kill_audio' ? '/api/silence' : '/api/stop', body: {}}]);
  });
}

test('C5: apiGet sends Bearer token and loadDevices survives 401/error payloads', async () => {
  const fetches = [];
  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  };
  const document = {
    ...element(), body: element(), documentElement: element(), createElement: element,
    getElementById: byId, querySelectorAll: () => [], querySelector: () => null,
  };
  class Socket {
    static OPEN = 1;
    readyState = Socket.OPEN;
    send() {}
  }
  byId('runtime-mode-selector').value = 'local';
  const window = element();
  script.runInNewContext({
    document, window, navigator: {}, location: { search: '?token=topsecret' }, URLSearchParams,
    WebSocket: Socket, performance, setTimeout: () => 1, clearTimeout() {},
    async fetch(url, options) {
      fetches.push({ url, headers: options?.headers || {} });
      if (url === '/api/devices') {
        return { ok: false, status: 401, json: async () => ({ error: 'unauthorized' }) };
      }
      return { ok: true, status: 200, json: async () => ({ engines: [] }) };
    },
  });
  await new Promise(r => setImmediate(r));
  const devFetch = fetches.find(f => f.url === '/api/devices');
  const engFetch = fetches.find(f => f.url === '/api/engines');
  assert.equal(devFetch?.headers?.Authorization, 'Bearer topsecret');
  assert.equal(engFetch?.headers?.Authorization, 'Bearer topsecret');
  const logTexts = byId('log-lines').children.map(line => line.children[2]?.textContent || '');
  assert.ok(logTexts.some(t => t.includes('auth failed')), '401 should be logged without crashing');
});

test('C7: structural layer diff skips playhead-only redraws and uses translateX compositor transform', () => {
  const { byId, socket } = dashboard('local');
  const durEl = element();
  const tagEl = element();
  const playhead = element();
  const shell = element();
  shell.querySelector = q => q === '.playhead' ? playhead : null;
  const row0 = byId('layer-0');
  row0.querySelector = q => {
    if (q === '.waveform-shell') return shell;
    if (q === '.layer-dur') return durEl;
    if (q === '.layer-state-tag') return tagEl;
    return null;
  };
  const makeLayer = (playheadPct, outputLevel) => ({
    id: 'l1', slot: 1, state: 'active', duration: 2.5, muted: false, solo: false,
    volume: 1, pan: 0, waveform: [0.1, 0.2], waveform_revision: 1,
    playhead_pct: playheadPct, output_level: outputLevel,
  });
  socket.onmessage({ data: JSON.stringify({ selected_layer: 0, layers: [makeLayer(10, 0.1)] }) });
  assert.equal(durEl.textContent, '2.5s');
  assert.equal(playhead.style.transform, 'translateX(10%)');

  // Sentinel to prove renderLayer does NOT rewrite .layer-dur when only playhead_pct/output_level changed
  durEl.textContent = 'UNCHANGED';
  socket.onmessage({ data: JSON.stringify({ selected_layer: 0, layers: [makeLayer(25, 0.4)] }) });
  assert.equal(durEl.textContent, 'UNCHANGED');
  assert.equal(playhead.style.transform, 'translateX(25%)');
});

test('C7: mixer panel updates from queueMeters without spawning setInterval', () => {
  let intervalCalls = 0;
  const elements = new Map();
  const byId = id => {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  };
  const mixerPanel = byId('mixer-panel');
  let mixerHidden = true;
  mixerPanel.classList = {
    add(c) { if (c === 'hidden') mixerHidden = true; },
    remove(c) { if (c === 'hidden') mixerHidden = false; },
    toggle() {},
    contains: c => c === 'hidden' ? mixerHidden : false,
  };
  let socket;
  class Socket {
    constructor() { socket = this; }
    static OPEN = 1;
    readyState = Socket.OPEN;
    send() {}
  }
  const document = {
    ...element(), body: element(), documentElement: element(), createElement: element,
    getElementById: byId, querySelectorAll: () => [], querySelector: () => null,
  };
  byId('runtime-mode-selector').value = 'local';
  const window = element();
  script.runInNewContext({
    document, window, navigator: {}, location: { search: '' }, URLSearchParams,
    WebSocket: Socket, performance,
    setTimeout: () => 1, clearTimeout() {},
    setInterval() { intervalCalls++; return 1; }, clearInterval() {},
    async fetch() { return { ok: true, status: 200, json: async () => null }; },
  });
  socket.onmessage({ data: JSON.stringify({
    selected_layer: 0,
    layers: [{ id: 'l1', slot: 1, state: 'active', duration: 2, volume: 1, pan: 0, output_level: 0.5 }],
  }) });
  byId('btn-mixer').emit('click', {});
  assert.equal(intervalCalls, 0, 'mixer must be driven by queueMeters, not setInterval');
});
