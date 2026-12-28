/* app.js — ORAM dashboard controller */

(function () {
  'use strict';

  // ── websocket ──
  let ws = null;
  // The server processes commands on a socket in order, including shortcuts.
  const commandReplies = [];
  let state = {};
  const _urlParams = new URLSearchParams(location.search);
  const _authToken = _urlParams.get('token')
    || (document.querySelector('meta[name="oram-token"]') || {}).content
    || '';

  let retryDelay = 500;
  let connection = 0;
  function connect() {
    connection++;
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const tokenQuery = _authToken ? `&token=${encodeURIComponent(_authToken)}` : '';
    ws = new WebSocket(`${proto}//${location.host}/ws?meters=1${tokenQuery}`);

    ws.onopen = () => {
      retryDelay = 500;
      document.getElementById('take-status').textContent = 'Connected · syncing…';
      waveformCache.clear();
      waveformPending.clear();
      invalidateWaveforms();
      addLog('connected', 'system', '⚡');
    };

    ws.onclose = (evt) => {
      document.getElementById('take-status').textContent = 'Offline · reconnecting…';
      for (const reply of commandReplies.splice(0)) reply(false);
      if (evt.code === 4001) {
        addLog('auth failed — set ?token= in URL', 'error', '✕');
        return;
      }
      addLog('disconnected — reconnecting…', 'error', '✕');
      setTimeout(connect, retryDelay);
      retryDelay = Math.min(retryDelay * 2, 15000);
    };

    ws.onmessage = (evt) => {
      const data = JSON.parse(evt.data);
      if (data.type === 'command_result') {
        commandReplies.shift()?.(data.status === 'ok');
        addLog(data.message, data.status === 'error' ? 'error' : 'system',
               data.status === 'error' ? '✕' : '→');
      } else if (data.type === 'listen_result' || data.type === 'generate_result') {
        addLog(data.message, 'listen', '👂');
      } else if (data.type === 'meters') {
        if (!state.layers) return;
        const {type, layers, ...levels} = data;
        Object.assign(state, levels);
        for (const meter of layers) {
          const layer = state.layers[meter.slot - 1];
          if (layer?.slot === meter.slot) Object.assign(layer, meter);
        }
        queueMeters();
      } else if (data.type) {
        // any other typed frame is a notification, not a full state snapshot —
        // never assign it to `state` (it would blank the UI)
      } else {
        const previous = state;
        state = data;
        if (!document.hidden) render(state, previous);
      }
    };
  }

  function generationChoice() {
    if (localStableAudioEnabled()) return { provider: 'local' };
    const option = selectedEngineOption();
    return { provider: option?.dataset.provider || 'auto', model: option?.value || 'auto' };
  }

  function transportEndpoint(text) {
    const command = text.trim().toLowerCase().replace(/[.!?]+$/, '').trim().replace(/\s+/g, ' ');
    if (/^stop(?:\s+(?:it|that|the take|recording|overdub))?$/.test(command)) return '/api/stop';
    if (/^(kill|silence|stop all)(?:\s+(?:audio|sounds?|all))?$/.test(command)) return '/api/silence';
    return null;
  }

  function sendCommand(text, reply = () => {}) {
    if (!text.trim()) return;
    const endpoint = transportEndpoint(text);
    // A save or analysis ahead of us can occupy the socket. Never queue
    // transport behind its acknowledgement.
    if (endpoint) {
      apiPost(endpoint).then(res => {
        reply(res?.status === 'ok');
        if (res) addLog(res.message, res.status === 'ok' ? 'system' : 'error');
      });
      return;
    }
    const payload = { text, ...generationChoice() };
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'command', ...payload }));
      commandReplies.push(reply);
      addLog(text, 'system', '›');
    } else {
      // A disconnected state feed need not prevent a transport command.
      apiPost('/api/command', payload).then(res => {
        reply(res?.status === 'ok');
        if (res) addLog(res.message, res.status === 'ok' ? 'system' : 'error');
      });
    }
  }

  // live mixer moves: throttled per layer and parameter while dragging, then
  // flushed on release. The server applies them directly and folds one drag
  // into a single undo step.
  let lastCaptureWarning = '';
  let lastMasterPath = '';
  const _faders = {};
  let gestureNumber = 0;
  const faderSession = Math.random().toString(36).slice(2);
  const newGesture = () => faderSession + '-' + (++gestureNumber);
  function sendFader(layer, param, value, flush, gesture) {
    const key = param + ':' + layer;
    const entry = _faders[key] || (_faders[key] = { last: 0, timer: null, value: 0 });
    entry.value = Number(value);
    entry.gesture = gesture || entry.gesture || newGesture();
    const send = () => {
      entry.timer = null;
      entry.last = performance.now();
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ type: 'fader', layer: Number(layer), param: param, value: entry.value, gesture: entry.gesture }));
      }
    };
    if (flush) {
      clearTimeout(entry.timer);
      send();
      entry.gesture = null;
      return;
    }
    if (entry.timer) return;
    entry.timer = setTimeout(send, Math.max(0, 50 - (performance.now() - entry.last)));
  }

  async function apiPost(endpoint, body = {}) {
    try {
      const headers = { 'Content-Type': 'application/json' };
      if (globalThis.crypto?.randomUUID) headers['Idempotency-Key'] = globalThis.crypto.randomUUID();
      if (_authToken) headers['Authorization'] = 'Bearer ' + _authToken;
      const res = await fetch(endpoint, {
        method: 'POST',
        headers,
        body: JSON.stringify(body),
      });
      if (res.status === 401) {
        addLog('auth failed — set ?token= in URL', 'error', '✕');
        return null;
      }
      return await res.json();
    } catch (e) {
      addLog('api error: ' + e.message, 'error', '✕');
      return null;
    }
  }

  async function apiGet(endpoint) {
    try {
      const headers = {};
      if (_authToken) headers['Authorization'] = 'Bearer ' + _authToken;
      const res = await fetch(endpoint, { headers });
      if (res.status === 401) {
        addLog('auth failed — set ?token= in URL', 'error', '✕');
        return null;
      }
      if (res.ok === false || (typeof res.status === 'number' && (res.status < 200 || res.status >= 300))) {
        return null;
      }
      return await res.json();
    } catch (e) {
      return null;
    }
  }

  async function apiGetDevices() {
    return apiGet('/api/devices');
  }

  async function apiGetEngines() {
    return apiGet('/api/engines');
  }

  async function apiUploadLayer(target, file) {
    try {
      const headers = {};
      if (_authToken) headers['Authorization'] = 'Bearer ' + _authToken;
      if (file.type) headers['Content-Type'] = file.type;
      const qs = new URLSearchParams({
        target: String(target),
        filename: file.name || 'uploaded.wav',
      });
      const res = await fetch(`/api/upload-layer?${qs.toString()}`, {
        method: 'POST',
        headers,
        body: file,
      });
      if (res.status === 401) {
        addLog('auth failed — set ?token= in URL', 'error', '✕');
        return null;
      }
      return await res.json();
    } catch (e) {
      addLog('upload error: ' + e.message, 'error', '✕');
      return null;
    }
  }

  // ── time formatting ──
  function timeNow() {
    const d = new Date();
    return d.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
  }

  function formatElapsed(seconds) {
    const total = Math.max(0, Math.floor(Number(seconds) || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
    return `${m}:${String(s).padStart(2, '0')}`;
  }

  // ── hint bar ──
  const hintText = document.getElementById('hint-text');
  const defaultHint = 'hover over a button for details';

  function setupHints() {
    document.addEventListener('mouseover', (e) => {
      const el = e.target.closest('[data-hint]');
      if (el) {
        hintText.textContent = el.dataset.hint;
        hintText.classList.add('active');
      }
    });

    document.addEventListener('mouseout', (e) => {
      const el = e.target.closest('[data-hint]');
      if (el) {
        // only reset if we're not entering another hinted element
        const related = e.relatedTarget ? e.relatedTarget.closest('[data-hint]') : null;
        if (!related) {
          hintText.textContent = defaultHint;
          hintText.classList.remove('active');
        }
      }
    });
  }

  // ── rendering ──
  const meterDotIn = document.getElementById('meter-dot-in');
  const meterDotOut = document.getElementById('meter-dot-out');
  const btnRecord = document.getElementById('btn-record');
  const btnUndo = document.getElementById('btn-undo');
  const btnRedo = document.getElementById('btn-redo');

  let smoothedIn = 0;
  let smoothedOut = 0;
  const waveformCache = new Map();
  const waveformPending = new Map();
  const WAVEFORM_CACHE_CAP = 32;

  function localStableAudioEnabled() {
    const modeSel = document.getElementById('runtime-mode-selector');
    return modeSel && modeSel.value === 'local';
  }

  function selectedEngineOption() {
    const engineSel = document.getElementById('engine-selector');
    if (!engineSel) return null;
    return engineSel.options?.[engineSel.selectedIndex] || null;
  }

  function selectedApiEngineReady() {
    const opt = selectedEngineOption();
    if (!opt || opt.value === 'auto') return true;
    if (opt.dataset.available === 'true') return true;
    const label = opt.textContent.replace(/\s*\[key needed\]\s*$/, '');
    addLog(`${label} needs an API key before it can generate`, 'error', '✕');
    return false;
  }

  function stableAudioModeRequiresSource(mode) {
    return mode === 'morph' || mode === 'continue' || mode === 'inpaint' || mode === 'latent';
  }

  function stableAudioSourceMode(mode) {
    return stableAudioModeRequiresSource(mode) ? mode : 'morph';
  }

  function fieldValue(id, fallback = '') {
    const el = document.getElementById(id);
    return el && el.value !== '' ? el.value : fallback;
  }

  function numericField(id, fallback) {
    const raw = fieldValue(id, '');
    const value = raw === '' ? fallback : Number(raw);
    return Number.isFinite(value) ? value : fallback;
  }

  function stableAudioPrompt(fallbackLayer) {
    const text = (document.getElementById('cmd-input')?.value || '').trim();
    if (text && fieldValue('prompt-mode') === 'sound') return text;
    return fallbackLayer
      ? `transform layer ${fallbackLayer} into a complementary texture`
      : 'detailed experimental sound texture, no speech';
  }

  function stableAudioPayload(layerNum, promptOverride, options = {}) {
    const requestedMode = options.mode || fieldValue('sa3-mode', 'generate');
    const mode = options.forceSource ? stableAudioSourceMode(requestedMode) : requestedMode;
    const sourceLayer = options.forceSource || stableAudioModeRequiresSource(mode) ? layerNum : null;
    let duration = numericField('sa3-duration', 8);
    if (mode === 'inpaint' && sourceLayer) {
      const sourceDuration = Number(state.layers?.[sourceLayer - 1]?.duration);
      if (Number.isFinite(sourceDuration) && sourceDuration > duration) {
        duration = sourceDuration;
      }
    }
    const seedRaw = fieldValue('sa3-seed', '');
    const seed = seedRaw === '' ? null : Number(seedRaw);
    let inpaintRanges = Array.isArray(options.inpaintRanges) ? options.inpaintRanges : [];
    if (!inpaintRanges.length && mode === 'inpaint' && sourceLayer) {
      const layer = state.layers?.[sourceLayer - 1];
      inpaintRanges = (layer?.inpaint_regions || [])
        .map(r => ({ start: r.start_seconds, end: r.end_seconds }))
        .filter(r => Number.isFinite(r.start) && Number.isFinite(r.end) && r.end > r.start);
    }
    return {
      prompt: promptOverride || stableAudioPrompt(sourceLayer),
      mode,
      duration,
      provider: 'local',
      model: 'stable-audio-3-local',
      decoder: 'auto',
      local_provider: fieldValue('sa3-provider', 'stable_audio_mlx'),
      local_model: fieldValue('sa3-model', 'medium-mlx'),
      service_url: fieldValue('sa3-service-url', 'http://127.0.0.1:8765'),
      source_layer: sourceLayer,
      target_layer: 'first_empty',
      assign_layer: true,
      tags: ['stable-audio', `mode:${mode}`, sourceLayer ? 'workflow:audio-to-audio' : 'workflow:text-to-audio'],
      negative_prompt: 'voice, speech, vocals',
      seed: Number.isFinite(seed) ? seed : null,
      steps: numericField('sa3-steps', 8),
      cfg_scale: numericField('sa3-cfg', 1),
      noise_depth: mode === 'morph' ? numericField('sa3-noise', 0.55) : null,
      inpaint_ranges: inpaintRanges,
      variation_count: 1,
    };
  }

  async function renderLocalStableAudio(layerNum, promptOverride, options = {}) {
    const payload = stableAudioPayload(layerNum, promptOverride, options);
    const workflow = payload.source_layer ? 'audio-to-audio' : 'text-to-audio';
    const origin = payload.source_layer ? ` from layer ${payload.source_layer}` : '';
    addLog(`local render ${workflow} ${payload.mode}${origin}…`, 'generated', '✦');
    const res = await apiPost('/api/stable-audio/render?wait=false', payload);
    if (res && res.status === 'ok') {
      addLog('Queued' + origin, 'generated', '✦');
      return true;
    }
    addLog('local render failed: ' + (res?.message || 'unknown error'), 'error', '✕');
    return false;
  }

  function updateLayerBadge(layerIndex) {
    const badge = document.getElementById('header-layer-indicator');
    if (!badge) return;
    const idx = Number.isFinite(layerIndex) ? Math.max(0, Math.min(3, layerIndex)) : 0;
    badge.textContent = String(idx + 1);
    badge.dataset.layer = String(idx);
  }

  function linearToDb(linear) {
    if (linear <= 0.00001) return -Infinity;
    return 20 * Math.log10(linear);
  }

  function formatDb(db) {
    if (!isFinite(db)) return '-∞';
    return db.toFixed(1);
  }

  let displayedJobs = '';
  function renderJobs(jobs) {
    const group = document.getElementById('generation-jobs');
    if (!group) return;
    const active = jobs.filter(j => !j.terminal);
    const next = JSON.stringify(active);
    if (displayedJobs === next) return;
    displayedJobs = next;
    group.textContent = '';
    for (const job of active) {
      const button = document.createElement('button');
      const source = job.source ? ' from L' + job.source : '';
      const target = job.target && !job.detached ? ' → L' + job.target : ' → library';
      const label = (job.provider ? job.provider + ' · ' : '') + (job.state === 'rendering' && job.provider_state || job.state) + source + target;
      button.textContent = label + ' ×';
      button.title = job.description + ' · ' + job.provider + ' · Cancel placement. The provider may keep running.';
      button.setAttribute('aria-label', 'Cancel ' + label + ' · ' + job.description);
      button.addEventListener('click', async () => {
        button.disabled = true;
        const reply = await apiPost('/api/jobs/' + encodeURIComponent(job.job_id) + '/cancel');
        if (!reply?.job_id) button.disabled = false;
        if (reply?.message) addLog(reply.message, 'system');
      });
      group.appendChild(button);
    }
  }

  let meterPending = false;
  function queueMeters() {
    if (document.hidden || meterPending) return;
    const paint = () => {
      meterPending = false;
      if (document.hidden) return;
      renderLevels(state);
      if (state.recording) updateTakeClock(state);
      if (state.master_recording) updateMasterRecordButton(true, state.master_recording_seconds || 0);
      state.layers?.forEach((layer, i) => paintCursor(i, layer));
      updateMixerLive();
    };
    meterPending = true;
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(paint);
    else paint();
  }

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && state.layers) render(state);
  });

  function renderLevels(s) {
    // meters — smoothed with pro ballistics
    const rawIn = s.input_level || 0;
    const rawOut = s.output_level || 0;

    smoothedIn = rawIn > smoothedIn ? rawIn * 0.8 + smoothedIn * 0.2 : rawIn * 0.25 + smoothedIn * 0.75;
    smoothedOut = rawOut > smoothedOut ? rawOut * 0.8 + smoothedOut * 0.2 : rawOut * 0.25 + smoothedOut * 0.75;

    const inDb = linearToDb(smoothedIn);
    const outDb = linearToDb(smoothedOut);

    // meter dots — classify level into off/low/mid/hot
    function dotClass(db) {
      if (db <= -60) return 'meter-dot';
      if (db > -3) return 'meter-dot level-hot';
      if (db > -18) return 'meter-dot level-mid';
      return 'meter-dot level-low';
    }
    if (meterDotIn) meterDotIn.className = dotClass(inDb) + ' meter-dot-in';
    if (meterDotOut) meterDotOut.className = dotClass(outDb) + ' meter-dot-out';
  }

  const _layerDomCache = new Map();
  function getLayerRefs(index) {
    let refs = _layerDomCache.get(index);
    const row = refs?.row || document.getElementById('layer-' + index);
    if (!row) return null;
    if (!refs || refs.row !== row) {
      const shell = row.querySelector('.waveform-shell');
      refs = {
        row,
        shell,
        playhead: shell?.querySelector('.playhead') || null,
        canvas: row.querySelector('.waveform-canvas'),
        durEl: row.querySelector('.layer-dur'),
        tagEl: row.querySelector('.layer-state-tag'),
        loopReadout: row.querySelector('.loop-readout-inline'),
        chipContainer: row.querySelector('.effect-chips'),
        cornerTl: row.querySelector('.corner-tl'),
        reverseBtn: row.querySelector('.corner-tl2'),
        volStrip: row.querySelector('.vol-strip'),
        loopSelection: shell?.querySelector('.loop-selection') || null,
        readout: shell?.querySelector('.loop-readout') || null,
      };
      _layerDomCache.set(index, refs);
    }
    return refs;
  }

  function layerStructuralEqual(a, b) {
    if (a === b) return true;
    if (!a || !b) return false;
    const skipRevisionWaveform = a.waveform_revision != null && a.waveform_revision === b.waveform_revision;
    const keysA = Object.keys(a);
    const keysB = Object.keys(b);
    for (let i = 0; i < keysA.length; i++) {
      const key = keysA[i];
      if (key === 'playhead_pct' || key === 'output_level') continue;
      if (skipRevisionWaveform && key === 'waveform') continue;
      const va = a[key];
      const vb = b[key];
      if (va === vb) continue;
      if (va && vb && typeof va === 'object' && typeof vb === 'object') {
        if (JSON.stringify(va) !== JSON.stringify(vb)) return false;
      } else {
        return false;
      }
    }
    for (let i = 0; i < keysB.length; i++) {
      const key = keysB[i];
      if (key === 'playhead_pct' || key === 'output_level') continue;
      if (skipRevisionWaveform && key === 'waveform') continue;
      if (!(key in a)) return false;
    }
    return true;
  }

  function paintCursor(i, layer) {
    const refs = getLayerRefs(i);
    if (refs?.shell) renderPlayhead(refs.shell, layer, refs.playhead);
  }

  function renderPlayhead(shell, layer, cachedPlayhead) {
    // DOM playhead — compositor-only translateX, skips transition on transport wraps
    const playhead = cachedPlayhead || shell.querySelector('.playhead');
    if (playhead) {
      const newPct = visualPlayheadPct(layer);
      const isPlaying = layer.state !== 'empty' && newPct > 0;
      shell.classList.toggle('has-audio', isPlaying);
      shell.classList.toggle('reverse-playback', !!layer.playback_reverse);
      const oldPct = parseFloat(playhead.dataset.pct || '0');
      const wasReverse = playhead.dataset.reverse === 'true';
      const reverseChanged = wasReverse !== !!layer.playback_reverse;
      const crossedWrap = layer.playback_reverse
        ? newPct > oldPct + 1.5
        : newPct < oldPct - 1.5;
      const transform = `translateX(${newPct}%)`;
      // A loop wrap, seek/reset, or reverse toggle should not animate through the audio.
      if (reverseChanged || Math.abs(newPct - oldPct) > 8 || crossedWrap) {
        shell.classList.add('playhead-jump');
        playhead.style.transform = transform;
        // Keep transition suppression through paint without a layout read.
        if (typeof requestAnimationFrame === 'function') {
          requestAnimationFrame(() => requestAnimationFrame(() => shell.classList.remove('playhead-jump')));
        } else {
          shell.classList.remove('playhead-jump');
        }
      } else {
        playhead.style.transform = transform;
      }
      playhead.dataset.pct = String(newPct);
      playhead.dataset.reverse = String(!!layer.playback_reverse);
    }
  }

  function render(s, previous) {
    // update sa3 service url setting from server config
    const sa3ServiceUrlInput = document.getElementById('sa3-service-url');
    if (sa3ServiceUrlInput && s.stable_audio_service_url && !sa3ServiceUrlInput._userEdited) {
      if (sa3ServiceUrlInput.value !== s.stable_audio_service_url) {
        sa3ServiceUrlInput.value = s.stable_audio_service_url;
      }
    }

    // auto-mode indicator — sync with server state
    const btnAutoMode = document.getElementById('btn-auto-mode');
    if (btnAutoMode) {
      btnAutoMode.classList.toggle('active', !!s.auto_listen);
      btnAutoMode.setAttribute('aria-pressed', String(!!s.auto_listen));
    }

    // record button
    btnRecord.classList.toggle('active', !!s.recording);
    if (btnUndo) {
      btnUndo.disabled = !s.can_undo;
      btnUndo.classList.toggle('available', !!s.can_undo);
      btnUndo.setAttribute('data-hint', s.can_undo ? `undo ${s.undo_label || 'last audio edit'} (⌘Z)` : 'nothing to undo');
    }
    if (btnRedo) {
      btnRedo.disabled = !s.can_redo;
      btnRedo.classList.toggle('available', !!s.can_redo);
      btnRedo.setAttribute('data-hint', s.can_redo ? `redo ${s.redo_label || 'last undone edit'} (⇧⌘Z)` : 'nothing to redo');
    }
    const writer = s.master_writer;
    updateMasterRecordButton(!!s.master_recording, s.master_recording_seconds || 0, writer?.finishing);
    if (writer?.path) showMasterExport(writer.path);
    const warning = [s.capture_error, writer?.error,
      writer?.partial_path && ('Partial recording → ' + writer.partial_path),
      writer?.dropped_frames && (writer.dropped_frames + ' missing master frames')
    ].filter(Boolean).join(' · ');
    if (warning && warning !== lastCaptureWarning) addLog(warning, 'error', '!');
    lastCaptureWarning = warning;
    const path = document.getElementById('master-path');
    path.textContent = warning || writer?.path || '';
    path.hidden = !path.textContent;

    // prompt module
    const promptFrame = document.getElementById('prompt-frame');
    if (promptFrame) promptFrame.classList.toggle('recording', !!s.recording);
    const selIdx = s.selected_layer != null ? s.selected_layer : 0;
    updateLayerBadge(selIdx);
    updateTake(s);

    renderLevels(s);

    // layers
    if (s.layers) {
      s.layers.forEach((layer, i) => {
        const before = previous?.layers?.[i];
        if (before && (i === s.selected_layer) === (i === previous.selected_layer) &&
            layerStructuralEqual(before, layer)) {
          paintCursor(i, layer);
          return;
        }
        renderLayer(i, layer, s.selected_layer);
      });

      // auto-reveal layer 4 if it has content
      if (s.layers.length > 3 && (selIdx === 3 || s.layers[3].state !== 'empty')) {
        const extraLayer = document.getElementById('layer-3');
        const addBtn = document.getElementById('btn-add-layer');
        if (extraLayer && !extraLayer.classList.contains('layer-revealed')) {
          extraLayer.style.display = '';
          extraLayer.classList.add('layer-revealed');
          if (addBtn) addBtn.classList.add('layer-added');
        }
      }
    }

    updateMixerLive();

    // server log sync
    syncServerLog(s.log_events || s.log || []);
    renderJobs(s.jobs || []);
  }

  // log dedup — §3.4: LRU Map capped at 200
  const _seenServerMsgs = new Map();
  const _SEEN_CAP = 200;

  function syncServerLog(serverLog) {
    serverLog.forEach(event => {
      const msg = event.message || event;
      const key = event.id || msg;
      if (_seenServerMsgs.has(key)) return;
      _seenServerMsgs.set(key, true);
      // evict oldest when cap reached
      if (_seenServerMsgs.size > _SEEN_CAP) {
        const oldest = _seenServerMsgs.keys().next().value;
        _seenServerMsgs.delete(oldest);
      }

      const cls = classifyLog(msg);
      addLogDirect(msg, cls.type, cls.icon, event.time);
    });
  }

  function classifyLog(msg) {
    const m = msg.toLowerCase();
    if (m.includes('oram hears:')) return { type: 'listen', icon: '👂' };
    if (m.includes('engine:') || m.includes('prompt:')) return { type: 'agent', icon: '✎' };
    if (m.includes('generated') && m.includes('→')) return { type: 'generated', icon: '✦' };
    if (m.includes('exported')) return { type: 'export', icon: '↓' };
    if (m.includes('error') || m.includes('failed')) return { type: 'error', icon: '✕' };
    if (m.includes('listening') || m.includes('analyzing')) return { type: 'listen', icon: '◉' };
    if (m.includes('recording started') || m.includes('recorded layer')) return { type: 'record', icon: '●' };
    if (m.includes('cleared')) return { type: 'system', icon: '⌫' };
    if (m.includes('gateway:') || m.includes('audio:') || m.includes('llm:')) return { type: 'system', icon: '◆' };
    if (m.includes('ready')) return { type: 'system', icon: '▸' };
    if (m.includes('settings:') || m.includes('found')) return { type: 'system', icon: '⚙' };
    if (m.includes('auto-generate') || m.includes('generating')) return { type: 'generated', icon: '✦' };
    return { type: 'system', icon: '·' };
  }

  function renderLayer(index, layer, selectedIndex) {
    const refs = getLayerRefs(index);
    if (!refs) return;
    const { row, shell, playhead, canvas, durEl, tagEl, loopReadout, chipContainer, cornerTl, reverseBtn, volStrip, loopSelection, readout } = refs;

    row.classList.toggle('selected', index === selectedIndex);
    row.classList.toggle('recording', layer.state === 'recording');
    row.classList.toggle('stable-local', localStableAudioEnabled());

    // (mode tag and mode-btn removed in v3.1 — per-layer mode controls dropped)

    // duration
    if (durEl) durEl.textContent = layer.duration > 0 ? layer.duration.toFixed(1) + 's' : '';

    // state tag — only show non-default states (mute/solo are shown on the number button)
    if (tagEl) {
      let stateText = '';
      if (layer.state === 'recording') stateText = 'rec';
      else if (layer.muted) stateText = 'muted';
      else if (layer.solo) stateText = 'solo';
      else if (layer.one_shot) stateText = layer.playback_ended ? 'ended' : 'hit';
      else if (layer.is_generated) stateText = 'gen d' + (layer.generation_depth || 0);
      tagEl.textContent = stateText;
      tagEl.className = 'layer-state-tag ' + (layer.is_generated ? 'generated' : (stateText || 'idle'));
    }

    // loop readout
    if (loopReadout) {
      if (layer.loop_enabled && layer.state !== 'empty') {
        const s = (layer.loop_start_seconds || 0).toFixed(2);
        const e = (layer.loop_end_seconds || 0).toFixed(2);
        loopReadout.textContent = s + '–' + e;
      } else {
        loopReadout.textContent = '';
      }
    }

    // effect chips
    if (chipContainer && layer.effects) {
      chipContainer.textContent = '';
      layer.effects.forEach(fx => {
        const chip = document.createElement('span');
        chip.className = 'effect-chip';
        chip.textContent = fx;
        chipContainer.appendChild(chip);
      });
    }

    // tooltip
    const infoParts = [];
    if (layer.parent_layer_id) infoParts.push('← ' + layer.parent_layer_id.slice(-4));
    if (layer.effects && layer.effects.length > 0) infoParts.push(layer.effects.join(' · '));
    row.title = infoParts.join('  ') || '';

    // mute/solo/empty states reflected on the top-left corner (layer identity)
    if (cornerTl) {
      cornerTl.classList.toggle('muted', !!layer.muted);
      cornerTl.classList.toggle('solo', !!layer.solo);
      cornerTl.classList.toggle('is-empty', layer.state === 'empty');
      cornerTl.setAttribute('aria-pressed', !!layer.muted);
    }
    if (reverseBtn) {
      reverseBtn.classList.toggle('active', !!layer.playback_reverse);
      reverseBtn.classList.toggle('is-empty', layer.state === 'empty');
      reverseBtn.setAttribute('aria-pressed', String(!!layer.playback_reverse));
    }

    // volume strip — vertical fill column (skip updates while dragging OR during post-drag cooldown)
    if (volStrip && !volStrip._dragging && !volStrip._cooldown) {
      const rawVol = Math.round(volumeToStripPos(layerVolume(layer)));
      volStrip.dataset.value = rawVol;
      updateVolStripVisual(volStrip);
    }

    // loop selection overlay — non-destructive, persists when loop is active
    if (shell) {
      const isEmpty = layer.state === 'empty';
      shell.classList.toggle('empty', isEmpty);

      // Check optimistic loop state
      let loopEnabled = !!layer.loop_enabled && !isEmpty;
      let startPct = layer.loop_start_pct || 0;
      let endPct = layer.loop_end_pct || 100;

      if (shell._optimisticLoop) {
        if (Date.now() - shell._optimisticLoop.timestamp < 1000) {
          // If the server state has updated and now matches the optimistic state, clear the lock
          const matches = (!!layer.loop_enabled === shell._optimisticLoop.enabled) &&
            (!shell._optimisticLoop.enabled || (
              Math.abs((layer.loop_start_pct || 0) - shell._optimisticLoop.startPct) < 1 &&
              Math.abs((layer.loop_end_pct || 100) - shell._optimisticLoop.endPct) < 1
            ));
          if (matches) {
            delete shell._optimisticLoop;
          } else {
            // Use optimistic state
            loopEnabled = shell._optimisticLoop.enabled && !isEmpty;
            startPct = shell._optimisticLoop.startPct;
            endPct = shell._optimisticLoop.endPct;
          }
        } else {
          // Timeout reached, discard optimistic lock
          delete shell._optimisticLoop;
        }
      }

      shell.classList.toggle('loop-active', loopEnabled);

      // skip while user is dragging — UI handles its own overlay
      if (!shell._selecting) {
        if (loopSelection) {
          if (!isEmpty && loopEnabled) {
            const left = Math.max(0, Math.min(100, startPct));
            const right = Math.max(0, Math.min(100, endPct));
            loopSelection.style.left = left + '%';
            loopSelection.style.width = Math.max(0, right - left) + '%';
          } else {
            loopSelection.style.width = '0';
          }
        }
      }
      syncLoopFadeVisuals(shell, layer, loopEnabled);
      syncInpaintVisuals(shell, layer);
      if (readout) {
        if (!isEmpty && loopEnabled) {
          const dur = layer.duration || 0;
          const sSec = (startPct / 100) * dur;
          const eSec = (endPct / 100) * dur;
          readout.textContent = sSec.toFixed(2) + '–' + eSec.toFixed(2);
        } else {
          readout.textContent = '';
        }
      }

      renderPlayhead(shell, layer, playhead);
    }

    // waveform — playhead is now a DOM overlay, so canvas redraws only on real changes
    const cachedWaveform = getCachedWaveform(layer, canvas);
    drawWaveform(canvas, layer, cachedWaveform);
    ensureWaveform(layer, canvas);
  }

  function desiredWaveformPoints(canvas) {
    const rect = canvas?.parentElement?.getBoundingClientRect();
    const cssW = rect?.width || 320;
    const dpr = window.devicePixelRatio || 1;
    return Math.max(256, Math.min(1024, Math.round(cssW * dpr)));
  }

  function waveformCacheKey(layer, points) {
    return `${layer.id}:${layer.waveform_revision}:${points}`;
  }

  function trimWaveformCache() {
    while (waveformCache.size > WAVEFORM_CACHE_CAP) {
      waveformCache.delete(waveformCache.keys().next().value);
    }
  }

  function getCachedWaveform(layer, canvas) {
    if (!layer || layer.state === 'empty' || !canvas) return null;
    const points = desiredWaveformPoints(canvas);
    return waveformCache.get(waveformCacheKey(layer, points)) || null;
  }

  async function ensureWaveform(layer, canvas) {
    if (!layer || layer.state === 'empty' || !canvas) return;
    const points = desiredWaveformPoints(canvas);
    const key = waveformCacheKey(layer, points);
    if (waveformCache.has(key) || waveformPending.has(key)) return;

    const generation = connection;
    const request = apiPost('/api/waveform', { target: layer.slot, points })
      .then(data => {
        if (generation !== connection) return;
        waveformPending.delete(key);
        const latest = state.layers?.[layer.slot - 1];
        if (!data || data.error || !latest || data.revision !== latest.waveform_revision ||
            waveformCacheKey(latest, points) !== key) return;
        waveformCache.set(key, data);
        trimWaveformCache();
        drawWaveform(canvas, latest, data);
      })
      .catch(() => {
        if (generation === connection) waveformPending.delete(key);
      });
    waveformPending.set(key, request);
  }

  function invalidateWaveforms() {
    document.querySelectorAll('.waveform-canvas').forEach(canvas => {
      canvas._waveformCache = '';
    });
  }

  function drawWaveform(canvas, layer, hdData) {
    if (!canvas) return;
    const data = layer.waveform || [];
    const layerState = layer.state;
    const isGenerated = layer.is_generated;
    const isMuted = layer.muted;
    const loopEnabled = layer.loop_enabled;
    const loopStartPct = layer.loop_start_pct;
    const loopEndPct = layer.loop_end_pct;
    const fadeEnvelope = loopFadeEnvelope(layer, canvas?.closest('.waveform-shell'));

    const ctx = canvas.getContext('2d');
    const rect = canvas.parentElement ? canvas.parentElement.getBoundingClientRect() : canvas.getBoundingClientRect();
    const cssW = Math.round(rect.width) || 320;
    const cssH = Math.round(rect.height) || 48;
    const dpr = window.devicePixelRatio || 1;
    const themeKey = document.documentElement.getAttribute('data-theme') || 'dark';

    // playhead is rendered as a DOM overlay (not the canvas), so the cache key
    // depends only on waveform appearance — we skip redraws unless a real change happened.
    const dataKey = (data && data.length > 0) ? data.join(',') : '';
    const hdKey = hdData ? `${hdData.revision}:${hdData.points}` : 'preview';
    const fadeKey = fadeEnvelope
      ? `${fadeEnvelope.start}:${fadeEnvelope.end}:${fadeEnvelope.fadeIn}:${fadeEnvelope.fadeOut}`
      : 'no-fade';
    const stateKey = `${layerState}|${isGenerated}|${isMuted}|${loopEnabled}|${loopStartPct}|${loopEndPct}|${fadeKey}`;
    const cacheKey = `${cssW}x${cssH}|${themeKey}|${hdKey}|${dataKey}|${stateKey}`;
    if (canvas._waveformCache === cacheKey) {
      return;
    }
    canvas._waveformCache = cacheKey;

    if (canvas.width !== cssW * dpr || canvas.height !== cssH * dpr) {
      canvas.width = cssW * dpr;
      canvas.height = cssH * dpr;
      canvas.style.width = cssW + 'px';
      canvas.style.height = cssH + 'px';
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const w = cssW;
    const h = cssH;
    const cs = getComputedStyle(document.documentElement);

    if (!data || data.length === 0 || data.every(v => v === 0)) {
      ctx.strokeStyle = cs.getPropertyValue('--border').trim() || '#303030';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();
      ctx.setLineDash([]);
      return;
    }

    // loop region shading
    if (loopEnabled && loopStartPct != null && loopEndPct != null) {
      const lx1 = (loopStartPct / 100) * w;
      const lx2 = (loopEndPct / 100) * w;
      ctx.fillStyle = cs.getPropertyValue('--loop-region').trim() || 'rgba(200,200,200,0.12)';
      ctx.fillRect(lx1, 0, lx2 - lx1, h);
    }

    let color = cs.getPropertyValue('--waveform').trim() || '#666666';
    if (layerState === 'active' && !isMuted) color = cs.getPropertyValue('--waveform-active').trim() || '#d4d4d4';
    if (layerState === 'muted' || isMuted) color = cs.getPropertyValue('--waveform-muted').trim() || '#303030';
    if (isGenerated) color = cs.getPropertyValue('--waveform-generated').trim() || '#bababa';

    ctx.strokeStyle = cs.getPropertyValue('--border').trim() || '#303030';
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    for (let i = 1; i < 4; i++) {
      const x = (i / 4) * w;
      ctx.globalAlpha = 0.18;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    if (hdData && hdData.peaks && hdData.peaks.length > 0) {
      const peaks = hdData.peaks;
      const maxAbs = Math.max(0.001, ...peaks.flat().map(v => Math.abs(v)));
      const amp = (h / 2 - 3) / maxAbs;
      const step = w / Math.max(1, peaks.length - 1);
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.92;
      ctx.lineWidth = Math.max(1, 1 / dpr);
      ctx.beginPath();
      peaks.forEach((pair, i) => {
        const x = i * step;
        const pct = (i / Math.max(1, peaks.length - 1)) * 100;
        const gain = fadeGainAtPct(pct, fadeEnvelope);
        const yMin = h / 2 - pair[1] * amp * gain;
        const yMax = h / 2 - pair[0] * amp * gain;
        ctx.moveTo(x, yMin);
        ctx.lineTo(x, yMax);
      });
      ctx.stroke();
    } else {
      const barW = w / data.length;
      const maxVal = Math.max(...data, 0.001);
      data.forEach((val, i) => {
        const pct = (i / Math.max(1, data.length - 1)) * 100;
        const gain = fadeGainAtPct(pct, fadeEnvelope);
        const norm = (val / maxVal) * gain;
        const barH = Math.max(1, norm * (h - 4));
        const x = i * barW;
        const yTop = (h - barH) / 2;

        ctx.fillStyle = color;
        ctx.globalAlpha = 0.3 + norm * 0.7;
        ctx.fillRect(x + 0.5, yTop, Math.max(1, barW - 1), barH);
      });
    }

    drawFadeRamps(ctx, fadeEnvelope, w, h, cs);

    ctx.globalAlpha = 1;
    // playhead lives in a separate DOM element (.playhead) for smooth CSS interpolation
  }

  function clampPct(value, fallback = 0) {
    const num = Number.isFinite(Number(value)) ? Number(value) : fallback;
    return Math.max(0, Math.min(100, num));
  }

  function loopFadeEnvelope(layer, shell) {
    if (!layer || layer.state === 'empty' || !layer.loop_enabled) return null;
    const start = clampPct(layer.loop_start_pct, 0);
    const end = Math.max(start, clampPct(layer.loop_end_pct, 100));
    const loopLen = Math.max(0, end - start);
    if (loopLen <= 0) return null;

    let fadeIn = Math.max(0, Math.min(loopLen, Number(layer.loop_fade_in_pct || 0)));
    let fadeOut = Math.max(0, Math.min(loopLen, Number(layer.loop_fade_out_pct || 0)));
    if (shell?._optimisticFades && Date.now() - shell._optimisticFades.timestamp < 1200) {
      fadeIn = Math.max(0, Math.min(loopLen, Number(shell._optimisticFades.fadeInPct ?? fadeIn)));
      fadeOut = Math.max(0, Math.min(loopLen, Number(shell._optimisticFades.fadeOutPct ?? fadeOut)));
    }
    if (fadeIn <= 0 && fadeOut <= 0) return null;
    return { start, end, fadeIn, fadeOut };
  }

  function fadeGainAtPct(pct, envelope) {
    if (!envelope) return 1;
    if (pct < envelope.start || pct > envelope.end) return 1;
    let gain = 1;
    if (envelope.fadeIn > 0 && pct < envelope.start + envelope.fadeIn) {
      gain = Math.min(gain, Math.max(0, (pct - envelope.start) / envelope.fadeIn));
    }
    if (envelope.fadeOut > 0 && pct > envelope.end - envelope.fadeOut) {
      gain = Math.min(gain, Math.max(0, (envelope.end - pct) / envelope.fadeOut));
    }
    return gain;
  }

  function drawFadeRamps(ctx, envelope, w, h, cs) {
    if (!envelope) return;
    const top = 5;
    const bottom = h - 5;
    const fadeInColor = cs.getPropertyValue('--loop-start').trim() || '#c8c8c8';
    const fadeOutColor = cs.getPropertyValue('--loop-end').trim() || '#909090';
    ctx.save();
    ctx.globalAlpha = 0.82;
    ctx.lineWidth = 1.4;
    ctx.setLineDash([]);
    if (envelope.fadeIn > 0) {
      ctx.strokeStyle = fadeInColor;
      ctx.beginPath();
      ctx.moveTo((envelope.start / 100) * w, bottom);
      ctx.lineTo(((envelope.start + envelope.fadeIn) / 100) * w, top);
      ctx.stroke();
    }
    if (envelope.fadeOut > 0) {
      ctx.strokeStyle = fadeOutColor;
      ctx.beginPath();
      ctx.moveTo(((envelope.end - envelope.fadeOut) / 100) * w, top);
      ctx.lineTo((envelope.end / 100) * w, bottom);
      ctx.stroke();
    }
    ctx.restore();
  }

  function visualPlayheadPct(layer) {
    const raw = clampPct(layer?.playhead_pct || 0);
    if (!layer?.playback_reverse) return raw;
    if (layer.loop_enabled) {
      const start = clampPct(layer.loop_start_pct, 0);
      const end = Math.max(start, clampPct(layer.loop_end_pct, 100));
      if (raw >= start && raw <= end) {
        return clampPct(start + end - raw);
      }
    }
    return clampPct(100 - raw);
  }

  // ── log ──
  function addLog(msg, type, icon) {
    addLogDirect(msg, type || 'system', icon || '·');
  }

  function addLogDirect(msg, type, icon, stamp) {
    const logEl = document.getElementById('log-lines');
    const div = document.createElement('div');
    div.className = 'log-line ' + (type || 'system');

    const timeSpan = document.createElement('span');
    timeSpan.className = 'log-time';
    const ts = stamp ? new Date(stamp * 1000).toLocaleTimeString('en-US', {hour12: false}) : timeNow();
    timeSpan.textContent = ts;

    const iconSpan = document.createElement('span');
    iconSpan.className = 'log-icon';
    iconSpan.textContent = icon || '·';

    const textSpan = document.createElement('span');
    textSpan.className = 'log-text';
    textSpan.textContent = msg;

    div.appendChild(timeSpan);
    div.appendChild(iconSpan);
    div.appendChild(textSpan);
    logEl.appendChild(div);

    while (logEl.children.length > 40) logEl.removeChild(logEl.firstChild);
    logEl.scrollTop = logEl.scrollHeight;

    // mirror the latest event onto the collapsed status line
    updateLogStatus(ts, icon || '·', msg, type || 'system');
  }

  function updateLogStatus(ts, icon, msg, type) {
    const sBtn = document.getElementById('log-status');
    const sTime = document.getElementById('log-status-time');
    const sIcon = document.getElementById('log-status-icon');
    const sText = document.getElementById('log-status-text');
    if (!sBtn || !sText) return;
    if (sTime) sTime.textContent = ts;
    if (sIcon) sIcon.textContent = icon;
    sText.textContent = msg;
    // reset type classes, add the current one
    sBtn.classList.remove('type-system', 'type-agent', 'type-listen', 'type-generated', 'type-error', 'type-record', 'type-export');
    sBtn.classList.add('type-' + type);
  }

  // ── events ──

  function syncDepthChoices() {
    const depth = document.getElementById('sel-bit-depth');
    const flac = document.getElementById('sel-format').value === 'flac';
    for (const option of depth.options || []) {
      if (option.value === '32') option.disabled = flac;
    }
    if (flac && depth.value === '32') depth.value = '24';
  }
  document.getElementById('sel-format').addEventListener('change', syncDepthChoices);

  // command input
  const cmdInput = document.getElementById('cmd-input');
  const promptMode = document.getElementById('prompt-mode');
  const btnSubmit = document.getElementById('btn-submit-command');
  const pendingPrompts = new Set();

  function submissionKey() {
    if (promptMode.value === 'sound') return 'sound';
    return transportEndpoint(cmdInput.value) || 'command';
  }

  function updatePrompt() {
    const sound = promptMode.value === 'sound';
    const pending = pendingPrompts.has(submissionKey());
    const choice = generationChoice();
    document.getElementById('prompt-provider').textContent = choice.provider === 'auto' ? 'API / auto' : choice.provider;
    cmdInput.placeholder = sound ? 'describe a sound…' : 'type a command…';
    cmdInput.setAttribute('aria-label', sound ? 'Sound description' : 'Command');
    btnSubmit.setAttribute('aria-label', sound ? 'Generate sound' : 'Send command');
    btnSubmit.disabled = pending;
    btnSubmit.textContent = pending ? '…' : '↵';
  }

  async function submitPrompt() {
    const mode = promptMode.value;
    const draft = cmdInput.value;
    const text = draft.trim();
    const key = submissionKey();
    if (!text || pendingPrompts.has(key)) return;
    pendingPrompts.add(key);
    updatePrompt();
    let ok = false;
    try {
      if (mode !== 'sound') {
        ok = await new Promise(resolve => sendCommand(text, resolve));
      } else if (localStableAudioEnabled()) {
        ok = await renderLocalStableAudio((state.selected_layer || 0) + 1, text, { mode: 'generate' });
      } else if (selectedApiEngineReady()) {
        const res = await apiPost('/api/generate/text?wait=false', { prompt: text, ...generationChoice() });
        ok = res?.status === 'ok';
        if (res) addLog(res.message || 'generation failed', ok ? 'generated' : 'error');
      }
      if (ok && promptMode.value === mode && cmdInput.value === draft) cmdInput.value = '';
    } finally {
      pendingPrompts.delete(key);
      updatePrompt();
    }
  }

  promptMode.addEventListener('change', updatePrompt);
  cmdInput.addEventListener('input', updatePrompt);
  updatePrompt();
  cmdInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.isComposing) submitPrompt();
  });
  btnSubmit.addEventListener('click', submitPrompt);

  // auto-mode toggle button
  const btnAutoMode = document.getElementById('btn-auto-mode');
  if (btnAutoMode) {
    btnAutoMode.addEventListener('click', async () => {
      const res = await apiPost('/api/auto-listen');
      if (res && res.status === 'ok') {
        const isOn = res.auto_listen;
        btnAutoMode.classList.toggle('active', isOn);
        btnAutoMode.setAttribute('aria-pressed', String(isOn));
        addLog('auto mode: ' + (isOn ? 'on — timed takes will generate locally' : 'off'), 'system', '⚙');
      }
    });
  }

  // theme icon toggle — single button cycles dark ↔ light
  const btnThemeToggle = document.getElementById('btn-theme-toggle');
  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    if (btnThemeToggle) {
      btnThemeToggle.textContent = theme === 'light' ? '☼' : '☾';
      btnThemeToggle.setAttribute('aria-pressed', theme === 'light');
    }
    try { localStorage.setItem('oram-theme', theme); } catch (_) {}
    invalidateWaveforms();
  }
  // restore on load
  try {
    const savedTheme = localStorage.getItem('oram-theme');
    if (savedTheme === 'light' || savedTheme === 'dark') applyTheme(savedTheme);
    else applyTheme('dark');
  } catch (_) { applyTheme('dark'); }
  if (btnThemeToggle) {
    btnThemeToggle.addEventListener('click', () => {
      const cur = document.documentElement.getAttribute('data-theme') || 'dark';
      applyTheme(cur === 'dark' ? 'light' : 'dark');
    });
  }

  // ORAM title → about modal
  const aboutOverlay = document.getElementById('about-overlay');
  const aboutClose = document.getElementById('about-close');
  const oramTitle = document.getElementById('oram-title');
  function openAbout() {
    if (!aboutOverlay) return;
    aboutOverlay.classList.remove('hidden');
    aboutOverlay.setAttribute('aria-hidden', 'false');
  }
  function closeAbout() {
    if (!aboutOverlay) return;
    aboutOverlay.classList.add('hidden');
    aboutOverlay.setAttribute('aria-hidden', 'true');
  }
  if (oramTitle) oramTitle.addEventListener('click', openAbout);
  if (aboutClose) aboutClose.addEventListener('click', closeAbout);
  if (aboutOverlay) {
    aboutOverlay.addEventListener('click', (e) => {
      if (e.target === aboutOverlay) closeAbout();
    });
  }

  // ── settings panel ──
  const settingsPanel = document.getElementById('settings-panel');
  const btnSettings = document.getElementById('btn-settings');
  const settingsClose = document.getElementById('settings-close');

  if (btnSettings) {
    btnSettings.addEventListener('click', async () => {
      const isHidden = settingsPanel.classList.contains('hidden');
      settingsPanel.classList.toggle('hidden');
      if (isHidden) {
        await loadDevices();
      }
    });
  }
  if (settingsClose) {
    settingsClose.addEventListener('click', () => {
      settingsPanel.classList.add('hidden');
    });
  }

  async function rescanDevices() {
    const result = await apiPost('/api/devices/rescan');
    if (result && result.message) addLog(result.message, result.status === 'error' ? 'error' : 'system', '›');
    if (settingsPanel && !settingsPanel.classList.contains('hidden')) await loadDevices();
  }
  const btnRescan = document.getElementById('btn-rescan-devices');
  if (btnRescan) btnRescan.addEventListener('click', rescanDevices);
  // hot-plug: the browser sees the same hardware change the server needs to
  // pick up; the server ignores repeats from several clients
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    let deviceChangeTimer = null;
    navigator.mediaDevices.addEventListener('devicechange', () => {
      clearTimeout(deviceChangeTimer);
      deviceChangeTimer = setTimeout(rescanDevices, 1000);
    });
  }

  async function loadDevices() {
    const data = await apiGetDevices();
    if (!data || !Array.isArray(data.devices)) return;

    const inputDevices = data.devices.filter(d => d.is_input);
    const outputDevices = data.devices.filter(d => d.is_output);
    populateDeviceSelect({
      select: document.getElementById('sel-input-device'),
      devices: inputDevices,
      currentId: data.current_input,
      defaultId: data.default_input,
      emptyLabel: 'system default input',
      direction: 'input',
    });
    populateDeviceSelect({
      select: document.getElementById('sel-output-device'),
      devices: outputDevices,
      currentId: data.current_output,
      defaultId: data.default_output,
      emptyLabel: 'system default output',
      direction: 'output',
    });

    const srSel = document.getElementById('sel-sample-rate');
    if (srSel && data.current_sample_rate) {
      srSel.value = data.current_sample_rate.toString();
    }
    const bitDepthSel = document.getElementById('sel-bit-depth');
    if (bitDepthSel && data.current_bit_depth) {
      bitDepthSel.value = data.current_bit_depth.toString();
    }
    const formatSel = document.getElementById('sel-format');
    if (formatSel && data.current_format) {
      formatSel.value = data.current_format.toString();
    }

    syncDepthChoices();
    addLog(`${inputDevices.length} input / ${outputDevices.length} output device(s) available`, 'system', '⚙');
  }

  function populateDeviceSelect({ select, devices, currentId, defaultId, emptyLabel, direction }) {
    if (!select) return;
    select.innerHTML = '';

    const defaultOpt = document.createElement('option');
    defaultOpt.value = '';
    defaultOpt.textContent = emptyLabel;
    select.appendChild(defaultOpt);

    devices.forEach(dev => {
      const opt = document.createElement('option');
      opt.value = dev.id;
      const channels = direction === 'input' ? dev.max_input_channels : dev.max_output_channels;
      const defaultMarker = dev.id === defaultId ? ' · default' : '';
      opt.textContent = `${dev.name} (${channels} ch · ${Math.round(dev.default_samplerate)} Hz${defaultMarker})`;
      if (dev.id === currentId || (currentId === null && dev.id === defaultId)) {
        opt.selected = true;
      }
      select.appendChild(opt);
    });
  }

  function selectedDeviceValue(id) {
    const el = document.getElementById(id);
    if (!el || el.value === '') return null;
    const value = parseInt(el.value, 10);
    return Number.isNaN(value) ? null : value;
  }

  // apply settings
  const btnApply = document.getElementById('btn-apply-settings');
  if (btnApply) {
    btnApply.addEventListener('click', async () => {
      const settings = {
        input_device: selectedDeviceValue('sel-input-device'),
        output_device: selectedDeviceValue('sel-output-device'),
        sample_rate: parseInt(document.getElementById('sel-sample-rate').value),
        bit_depth: parseInt(document.getElementById('sel-bit-depth').value),
        rec_format: document.getElementById('sel-format').value,
      };
      const res = await apiPost('/api/settings', settings);
      if (res && res.changes) {
        res.changes.forEach(c => addLog(c, 'system', '⚙'));
      }
    });
  }

  // optimistic layer selection — update UI instantly before server confirms
  function _optimisticSelectLayer(layerIndex) {
    // update header badge
    updateLayerBadge(layerIndex);

    // update row highlights
    document.querySelectorAll('.layer-row').forEach((row, i) => {
      row.classList.toggle('selected', i === layerIndex);
    });

    // update local state so subsequent clicks reference the right layer
    if (state) state.selected_layer = layerIndex;
    updateTake(state);
  }

  // layer controls (delegation)
  document.getElementById('layers').addEventListener('click', (e) => {
    const btn = e.target.closest('[data-action]');
    if (btn) {
      const action = btn.dataset.action;
      const target = parseInt(btn.dataset.target);

      switch (action) {
        case 'select': {
          // shift+click solos (alt-path to right-click)
          if (e.shiftKey) {
            apiPost('/api/command', { text: 'solo layer ' + target });
            break;
          }
          // click cycles: not-selected → select; already-selected → toggle mute
          // (only mute once we've received initial state and the layer has audio)
          const hasState = Array.isArray(state.layers);
          const currentSelected = hasState ? (state.selected_layer || 0) + 1 : null;
          const tgtLayer = hasState ? state.layers[target - 1] : null;
          const isAlreadySelected = currentSelected === target;
          const hasAudio = tgtLayer && tgtLayer.state !== 'empty';
          if (isAlreadySelected && hasAudio) {
            apiPost('/api/command', { text: 'mute layer ' + target });
          } else {
            // optimistic UI update for header badge
            _optimisticSelectLayer(target - 1);
            apiPost('/api/command', { text: 'select layer ' + target });
          }
          break;
        }
        case 'export':
          exportLayer(target);
          break;
        case 'clear':
          clearLayer(target);
          break;
        case 'auto-gen':
          autoGenerate(target);
          break;
        case 'inpaint-gen':
          inpaintGenerate(target);
          break;
        case 'playback-reverse':
          togglePlaybackReverse(target);
          break;
        case 'upload':
          openLayerUpload(target);
          break;
      }
      return;
    }

    // click on empty space of a layer row should select it
    const row = e.target.closest('.layer-row');
    const isVolStrip = e.target.closest('.vol-strip');
    const isCorner = e.target.closest('.corner');
    if (row && !isVolStrip && !isCorner) {
      const layerIndex = parseInt(row.dataset.layer);
      const targetNum = layerIndex + 1;
      // optimistic UI update for header badge
      _optimisticSelectLayer(layerIndex);
      apiPost('/api/command', { text: 'select layer ' + targetNum });
    }
  });

  const uploadInput = document.getElementById('layer-upload-input');
  let pendingUploadTarget = 1;

  function openLayerUpload(target) {
    pendingUploadTarget = target;
    if (!uploadInput) return;
    uploadInput.value = '';
    uploadInput.click();
  }

  async function uploadFileToLayer(target, file) {
    if (!file) return;
    addLog(`uploading ${file.name || 'audio'} → layer ${target}…`, 'system', '↑');
    const res = await apiUploadLayer(target, file);
    if (res && res.status === 'ok') {
      _optimisticSelectLayer(target - 1);
      addLog(`layer ${target} ← ${res.filename || file.name} (${res.duration || '?'}s)`, 'system', '↑');
      return;
    }
    addLog('upload failed: ' + (res?.message || 'unknown error'), 'error', '✕');
  }

  if (uploadInput) {
    uploadInput.addEventListener('change', () => {
      const file = uploadInput.files && uploadInput.files[0];
      uploadFileToLayer(pendingUploadTarget, file);
    });
  }

  const layersEl = document.getElementById('layers');
  if (layersEl) {
    layersEl.addEventListener('dragover', (e) => {
      const row = e.target.closest('.layer-row');
      if (!row) return;
      e.preventDefault();
      row.classList.add('drag-over');
      e.dataTransfer.dropEffect = 'copy';
    });

    layersEl.addEventListener('dragleave', (e) => {
      const row = e.target.closest('.layer-row');
      if (!row || row.contains(e.relatedTarget)) return;
      row.classList.remove('drag-over');
    });

    layersEl.addEventListener('drop', (e) => {
      const row = e.target.closest('.layer-row');
      if (!row) return;
      e.preventDefault();
      row.classList.remove('drag-over');
      const file = e.dataTransfer.files && e.dataTransfer.files[0];
      const target = parseInt(row.dataset.layer) + 1;
      uploadFileToLayer(target, file);
    });
  }

  // right-click on TL corner → toggle solo
  document.getElementById('layers').addEventListener('contextmenu', (e) => {
    const btn = e.target.closest('.corner-tl[data-action="select"]');
    if (!btn) return;
    e.preventDefault();
    const target = parseInt(btn.dataset.target);
    apiPost('/api/command', { text: 'solo layer ' + target });
  });

  // ── auto-generate: use this layer as the source and reserve a free destination ──
  async function autoGenerate(layerNum) {
    const btn = document.querySelector(`[data-action="auto-gen"][data-target="${layerNum}"]`);
    if (btn) btn.classList.add('generating');

    if (localStableAudioEnabled()) {
      await renderLocalStableAudio(layerNum, undefined, { forceSource: true });
      if (btn) btn.classList.remove('generating');
      return;
    }

    const engineSel = document.getElementById('engine-selector');
    const selectedEngine = engineSel ? engineSel.value : 'auto';
    if (!selectedApiEngineReady()) {
      if (btn) btn.classList.remove('generating');
      return;
    }

    const res = await apiPost('/api/generate', {
      target: layerNum,
      route: 'hybrid',
      engine: selectedEngine,
      provider: generationChoice().provider,
    });

    if (btn) btn.classList.remove('generating');

    if (res && res.status === 'ok') {
      addLog('Queued from L' + layerNum, 'generated', '✦');
    } else {
      addLog('generate failed: ' + (res?.message || 'unknown error'), 'error', '✕');
    }
  }

  async function inpaintGenerate(layerNum) {
    if (!localStableAudioEnabled()) {
      addLog('inpaint is available in local Stable Audio mode', 'error', '✕');
      return;
    }
    const layer = state.layers?.[layerNum - 1];
    const ranges = (layer?.inpaint_regions || [])
      .map(r => ({ start: r.start_seconds, end: r.end_seconds }))
      .filter(r => Number.isFinite(r.start) && Number.isFinite(r.end) && r.end > r.start);
    if (!ranges.length) {
      addLog('right-drag on the waveform to mark an inpaint region first', 'error', '✕');
      return;
    }
    const btn = document.querySelector(`[data-action="inpaint-gen"][data-target="${layerNum}"]`);
    if (btn) btn.classList.add('generating');
    const ok = await renderLocalStableAudio(layerNum, undefined, {
      forceSource: true,
      mode: 'inpaint',
      inpaintRanges: ranges,
    });
    if (btn) btn.classList.remove('generating');
    if (ok) addLog(`inpaint clone requested from layer ${layerNum}`, 'generated', '◒');
  }

  async function togglePlaybackReverse(layerNum) {
    const layer = state.layers?.[layerNum - 1];
    const enabled = !(layer?.playback_reverse);
    const btn = document.querySelector(`[data-action="playback-reverse"][data-target="${layerNum}"]`);
    btn?.classList.toggle('active', enabled);
    const res = await apiPost('/api/playback-reverse', { target: layerNum, enabled });
    if (res && res.status === 'ok') {
      addLog(`reverse playback ${res.enabled ? 'on' : 'off'} → layer ${layerNum}`, 'system', '↶');
    } else {
      btn?.classList.toggle('active', !enabled);
      addLog('reverse playback failed: ' + (res?.message || 'unknown'), 'error', '✕');
    }
  }

  // ── clear layer (confirmed) ──
  async function clearLayer(layerNum) {
    addLog('clearing layer ' + layerNum + '…', 'system', '⌫');
    const res = await apiPost('/api/clear-layer', { target: layerNum });
    if (res && res.status === 'ok') {
      addLog('layer ' + layerNum + ' cleared', 'system', '⌫');
    } else {
      addLog('clear failed: ' + (res?.message || 'unknown'), 'error', '✕');
    }
  }

  // ── export layer ──
  async function exportLayer(layerNum) {
    addLog('exporting layer ' + layerNum + '…', 'export', '↓');
    const res = await apiPost('/api/export-layer', { target: layerNum });
    if (res && res.status === 'ok') {
      addLog('layer ' + layerNum + ' → ' + (res.filename || 'exported'), 'export', '↓');
    } else {
      addLog('export: ' + (res?.message || 'failed'), 'error', '✕');
    }
  }

  // ── volume strips — vertical column with exponential curve ──

  // exponential curve: knob position 0-200 → volume 0-200%
  // gives much more resolution at low volumes for quiet layers
  // pos 0 → vol 0 (true mute), pos ~136 → vol 1.0 (unity), pos 200 → vol 2.0
  function stripPosToVolume(pos) {
    if (pos <= 0) return 0;              // true mute at zero
    const norm = pos / 200;              // 0..1
    const curved = Math.pow(norm, 1.8);  // exponential — low end gets ~3× more resolution
    return curved * 2;                   // 0..2 range
  }

  // inverse: volume (0-2) → strip position (0-200)
  function volumeToStripPos(vol) {
    if (vol <= 0) return 0;
    const norm = vol / 2;                // 0..1
    const uncurved = Math.pow(norm, 1 / 1.8);
    return Math.round(uncurved * 200);
  }

  function layerVolume(layer) {
    const vol = Number(layer?.volume);
    return Number.isFinite(vol) ? Math.max(0, Math.min(2, vol)) : 1;
  }

  function stripValue(strip, fallback = 100) {
    const val = parseInt(strip?.dataset?.value ?? '', 10);
    return Number.isFinite(val) ? Math.max(0, Math.min(200, val)) : fallback;
  }

  function formatVolume(vol) {
    const clamped = Math.max(0, Math.min(2, vol));
    return clamped < 0.1 ? clamped.toFixed(3) : clamped.toFixed(2);
  }

  function volumeLabel(vol) {
    if (vol <= 0) return 'mute';
    if (vol < 0.01) return Math.max(0.1, Math.round(vol * 1000) / 10) + '%';
    return Math.round(vol * 100) + '%';
  }

  function updateVolStripVisual(strip) {
    const val = stripValue(strip);
    const pct = Math.max(0, Math.min(100, (val / 200) * 100));
    const fill = strip.querySelector('.vol-strip-fill');
    if (fill) fill.style.height = pct + '%';
    const vol = stripPosToVolume(val);
    strip.classList.toggle('hot', vol > 1.1);
    strip.classList.toggle('silent', vol <= 0);
    strip.setAttribute('aria-valuenow', String(val));
    strip.setAttribute('aria-valuetext', formatVolume(vol) + '×');
    strip.dataset.display = volumeLabel(vol);
  }

  function commitStripValue(strip, gesture) {
    const val = stripValue(strip);
    sendFader(strip.dataset.target, 'volume', formatVolume(stripPosToVolume(val)), true, gesture);
  }

  document.querySelectorAll('.vol-strip').forEach(strip => {
    updateVolStripVisual(strip);

    let startY = 0;
    let startVal = 100;
    let showValueTimer = null;

    function showFloatingValue() {
      strip.dataset.showValue = '1';
      clearTimeout(showValueTimer);
      showValueTimer = setTimeout(() => { delete strip.dataset.showValue; }, 900);
    }

    let longPressTimer = null;
    let didLongPress = false;

    function startCooldown() {
      strip._cooldown = true;
      setTimeout(() => { strip._cooldown = false; }, 500);
    }

    strip.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      strip._dragging = true;
      didLongPress = false;
      strip.classList.add('dragging');
      startY = e.clientY;
      startVal = stripValue(strip);
      strip.setPointerCapture(e.pointerId);
      showFloatingValue();

      // long-press → expanded volume overlay
      longPressTimer = setTimeout(() => {
        didLongPress = true;
        strip._dragging = false;
        strip.classList.remove('dragging');
        try { strip.releasePointerCapture(e.pointerId); } catch (_) {}
        openExpandedVolume(strip);
      }, 400);
    });

    strip.addEventListener('pointermove', (e) => {
      if (!strip._dragging) return;
      // cancel long-press if user moves significantly
      if (longPressTimer && Math.abs(e.clientY - startY) > 4) {
        clearTimeout(longPressTimer);
        longPressTimer = null;
      }
      const dy = startY - e.clientY;                   // up = increase
      const sensitivity = e.shiftKey ? 0.5 : 1.6;
      const newVal = Math.max(0, Math.min(200, Math.round(startVal + dy * sensitivity)));
      strip.dataset.value = newVal;
      updateVolStripVisual(strip);
      strip.dataset.showValue = '1';
      sendFader(strip.dataset.target, 'volume', formatVolume(stripPosToVolume(newVal)));
    });

    strip.addEventListener('pointerup', () => {
      clearTimeout(longPressTimer);
      longPressTimer = null;
      if (didLongPress) { didLongPress = false; return; }
      if (!strip._dragging) return;
      strip._dragging = false;
      strip.classList.remove('dragging');
      commitStripValue(strip);
      startCooldown();  // prevent server bounce-back
      showFloatingValue();
    });

    strip.addEventListener('lostpointercapture', () => {
      clearTimeout(longPressTimer);
      longPressTimer = null;
      if (strip._dragging) {
        strip._dragging = false;
        strip.classList.remove('dragging');
        commitStripValue(strip);
        startCooldown();
      }
    });

    strip.addEventListener('wheel', (e) => {
      e.preventDefault();
      const step = e.shiftKey ? 1 : 4;
      const delta = e.deltaY < 0 ? step : -step;
      const cur = stripValue(strip);
      const newVal = Math.max(0, Math.min(200, cur + delta));
      strip.dataset.value = newVal;
      updateVolStripVisual(strip);
      commitStripValue(strip);
      showFloatingValue();
    }, { passive: false });

    strip.addEventListener('dblclick', () => {
      // reset to unity (1.0×), which sits at the curved position, not 100
      strip.dataset.value = volumeToStripPos(1.0);
      updateVolStripVisual(strip);
      commitStripValue(strip);
      showFloatingValue();
    });

    strip.addEventListener('keydown', (e) => {
      const step = e.shiftKey ? 1 : 5;
      const cur = stripValue(strip);
      let newVal = cur;
      if (e.key === 'ArrowUp' || e.key === 'ArrowRight') { newVal = Math.min(200, cur + step); e.preventDefault(); }
      else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') { newVal = Math.max(0, cur - step); e.preventDefault(); }
      else if (e.key === 'Home') { newVal = 0; e.preventDefault(); }
      else if (e.key === 'End') { newVal = 200; e.preventDefault(); }
      else return;
      strip.dataset.value = newVal;
      updateVolStripVisual(strip);
      if (!e.repeat || !strip._gesture) strip._gesture = newGesture();
      commitStripValue(strip, strip._gesture);
      showFloatingValue();
    });
  });

  // ── loop fades + region selection ──
  async function commitLoopRegion(target, startPct, endPct, enabled) {
    const shell = document.querySelector(`.waveform-shell[data-target="${target}"]`);
    if (shell) {
      shell._optimisticLoop = {
        startPct: startPct !== null ? startPct : 0,
        endPct: endPct !== null ? endPct : 100,
        enabled,
        timestamp: Date.now()
      };
    }
    const body = { target: parseInt(target), enabled };
    if (startPct != null) body.start_pct = startPct;
    if (endPct != null) body.end_pct = endPct;
    const res = await apiPost('/api/loop-region', body);
    if (res && res.status === 'error') {
      addLog(res.message || 'loop region rejected', 'error', '✕');
      if (shell) {
        delete shell._optimisticLoop;
      }
    }
    return res;
  }

  async function commitLoopFades(target, fadeInPct, fadeOutPct) {
    const shell = document.querySelector(`.waveform-shell[data-target="${target}"]`);
    if (shell) {
      shell._optimisticFades = {
        fadeInPct: fadeInPct ?? shell._optimisticFades?.fadeInPct,
        fadeOutPct: fadeOutPct ?? shell._optimisticFades?.fadeOutPct,
        revision: takeKey(state.layers?.[Number(target) - 1]),
        timestamp: Date.now(),
      };
    }
    const body = { target: parseInt(target) };
    if (fadeInPct != null) body.fade_in_pct = fadeInPct;
    if (fadeOutPct != null) body.fade_out_pct = fadeOutPct;
    // Preserve the order of quick keyboard changes while the state feed catches up.
    const send = () => apiPost('/api/loop-fades', body);
    const pending = shell?._fadeWrite;
    const request = pending ? pending.then(send, send) : send();
    if (shell) shell._fadeWrite = request;
    const res = await request;
    if (shell?._fadeWrite === request) delete shell._fadeWrite;
    if (res && res.status === 'error') {
      addLog(res.message || 'loop fade rejected', 'error', '✕');
      if (shell) delete shell._optimisticFades;
    }
    return res;
  }

  async function commitInpaintRegions(target, regions) {
    const shell = document.querySelector(`.waveform-shell[data-target="${target}"]`);
    const clean = (regions || [])
      .map(r => ({
        start_pct: Math.max(0, Math.min(100, Math.min(r.start_pct, r.end_pct))),
        end_pct: Math.max(0, Math.min(100, Math.max(r.start_pct, r.end_pct))),
      }))
      .filter(r => r.end_pct - r.start_pct >= 0.1);
    if (shell) {
      shell._optimisticInpaint = clean;
      shell._optimisticInpaintTimestamp = Date.now();
    }
    const res = await apiPost('/api/inpaint-regions', {
      target: parseInt(target),
      regions: clean,
    });
    if (res && res.status === 'error') {
      addLog(res.message || 'inpaint region rejected', 'error', '✕');
      if (shell) delete shell._optimisticInpaint;
    }
    return res;
  }

  function layerInpaintRegionsPct(layer) {
    return (layer?.inpaint_regions || [])
      .map(r => ({ start_pct: r.start_pct || 0, end_pct: r.end_pct || 0 }))
      .filter(r => r.end_pct > r.start_pct);
  }

  function syncInpaintVisuals(shell, layer) {
    const container = shell?.querySelector('.inpaint-regions');
    if (!container) return;
    let regions = layerInpaintRegionsPct(layer);
    if (shell._optimisticInpaint && Date.now() - (shell._optimisticInpaintTimestamp || 0) < 1200) {
      regions = shell._optimisticInpaint;
    } else {
      delete shell._optimisticInpaint;
    }
    if (shell._inpaintDraft) {
      regions = regions.concat([shell._inpaintDraft]);
    }
    container.innerHTML = '';
    regions.forEach(region => {
      const lo = Math.max(0, Math.min(100, Math.min(region.start_pct, region.end_pct)));
      const hi = Math.max(0, Math.min(100, Math.max(region.start_pct, region.end_pct)));
      if (hi - lo < 0.1) return;
      const div = document.createElement('div');
      div.className = 'inpaint-region';
      div.style.left = lo + '%';
      div.style.width = (hi - lo) + '%';
      container.appendChild(div);
    });
    shell.classList.toggle('has-inpaint', regions.length > 0);
  }

  function syncLoopFadeVisuals(shell, layer, loopEnabled) {
    const fadeIn = shell?.querySelector('.loop-fade-in');
    const fadeOut = shell?.querySelector('.loop-fade-out');
    const handleIn = shell?.querySelector('.fade-in-handle');
    const handleOut = shell?.querySelector('.fade-out-handle');
    if (!fadeIn || !fadeOut || !handleIn || !handleOut) return;

    if (!loopEnabled || !layer || layer.state === 'empty') {
      [fadeIn, fadeOut, handleIn, handleOut].forEach(el => el.classList.add('hidden'));
      return;
    }

    const start = Math.max(0, Math.min(100, layer.loop_start_pct || 0));
    const end = Math.max(start, Math.min(100, layer.loop_end_pct || 100));
    const loopLen = Math.max(0, end - start);
    let fadeInPct = Math.max(0, Math.min(loopLen, layer.loop_fade_in_pct || 0));
    let fadeOutPct = Math.max(0, Math.min(loopLen, layer.loop_fade_out_pct || 0));
    if (shell._optimisticFades && Date.now() - shell._optimisticFades.timestamp < 1200) {
      fadeInPct = Math.max(0, Math.min(loopLen, shell._optimisticFades.fadeInPct ?? fadeInPct));
      fadeOutPct = Math.max(0, Math.min(loopLen, shell._optimisticFades.fadeOutPct ?? fadeOutPct));
    } else {
      delete shell._optimisticFades;
    }

    const fadeInEdge = start + fadeInPct;
    const fadeOutEdge = end - fadeOutPct;
    fadeIn.style.left = start + '%';
    fadeIn.style.width = fadeInPct + '%';
    fadeOut.style.left = fadeOutEdge + '%';
    fadeOut.style.width = fadeOutPct + '%';
    handleIn.style.left = fadeInEdge + '%';
    handleOut.style.left = fadeOutEdge + '%';
    [fadeIn, fadeOut, handleIn, handleOut].forEach(el => el.classList.remove('hidden'));
  }

  // drag horizontally to set a loop region; right-drag marks Stable Audio inpaint regions.
  const DRAG_THRESHOLD_PX = 4;
  document.querySelectorAll('.waveform-shell').forEach(shell => {
    const target = shell.dataset.target;
    const overlay = shell.querySelector('.loop-selection');
    const fadeHandles = shell.querySelectorAll('.fade-handle');

    function pctFromEvent(e) {
      const rect = shell.getBoundingClientRect();
      return Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
    }
    function setOverlay(startPct, endPct) {
      if (!overlay) return;
      const lo = Math.min(startPct, endPct);
      const hi = Math.max(startPct, endPct);
      overlay.style.left = lo + '%';
      overlay.style.width = Math.max(0, hi - lo) + '%';
    }

    let startX = 0;
    let startPct = 0;
    let currentPct = 0;
    let didDrag = false;
    let inpaintStartPct = 0;
    let inpaintCurrentPct = 0;
    let didInpaintDrag = false;

    const row = shell.closest('.layer-row');

    function selectTargetLayer() {
      const targetNum = parseInt(target);
      const currentSelected = (state.selected_layer || 0) + 1;
      if (targetNum !== currentSelected) {
        apiPost('/api/command', { text: 'select layer ' + targetNum });
      }
    }

    function currentLayer() {
      return state.layers ? state.layers[parseInt(target) - 1] : null;
    }

    function startInpaintSelection(e) {
      if (!localStableAudioEnabled()) return;
      const layer = currentLayer();
      if (!layer || layer.state === 'empty') return;
      e.preventDefault();
      selectTargetLayer();
      shell._inpaintSelecting = true;
      didInpaintDrag = false;
      startX = e.clientX;
      inpaintStartPct = pctFromEvent(e);
      inpaintCurrentPct = inpaintStartPct;
      shell.setPointerCapture(e.pointerId);
    }

    shell.addEventListener('pointerdown', (e) => {
      // skip if the drag started on a corner button (those are their own actions)
      if (e.target.closest && e.target.closest('.corner')) return;
      if (e.target.closest && e.target.closest('.fade-handle')) return;
      // ignore if layer is empty
      const layer = currentLayer();
      if (!layer || layer.state === 'empty') return;
      if (e.button === 2) {
        startInpaintSelection(e);
        return;
      }
      if (e.button !== 0) return;
      e.preventDefault();

      // auto-select this layer if not already selected (drag-to-loop implies focus)
      selectTargetLayer();

      shell._selecting = true;
      didDrag = false;
      startX = e.clientX;
      startPct = pctFromEvent(e);
      currentPct = startPct;
      shell.setPointerCapture(e.pointerId);
    });

    shell.addEventListener('pointermove', (e) => {
      if (shell._inpaintSelecting) {
        const dx = Math.abs(e.clientX - startX);
        if (!didInpaintDrag && dx > DRAG_THRESHOLD_PX) {
          didInpaintDrag = true;
          shell.classList.add('selecting-inpaint');
          row?.classList.add('dragging-loop');
        }
        if (didInpaintDrag) {
          inpaintCurrentPct = pctFromEvent(e);
          shell._inpaintDraft = {
            start_pct: Math.min(inpaintStartPct, inpaintCurrentPct),
            end_pct: Math.max(inpaintStartPct, inpaintCurrentPct),
          };
          syncInpaintVisuals(shell, currentLayer());
        }
        return;
      }
      if (!shell._selecting) return;
      const dx = Math.abs(e.clientX - startX);
      if (!didDrag && dx > DRAG_THRESHOLD_PX) {
        didDrag = true;
        shell.classList.add('selecting');
        row?.classList.add('dragging-loop');
      }
      if (didDrag) {
        currentPct = pctFromEvent(e);
        setOverlay(startPct, currentPct);
      }
    });

    function finalizeInpaint() {
      if (!shell._inpaintSelecting) return false;
      shell._inpaintSelecting = false;
      shell.classList.remove('selecting-inpaint');
      row?.classList.remove('dragging-loop');
      const layer = currentLayer();
      if (didInpaintDrag) {
        const lo = Math.min(inpaintStartPct, inpaintCurrentPct);
        const hi = Math.max(inpaintStartPct, inpaintCurrentPct);
        if (hi - lo >= 1) {
          const existing = shell._optimisticInpaint || layerInpaintRegionsPct(layer);
          const regions = existing.concat([{ start_pct: lo, end_pct: hi }]);
          shell._optimisticInpaint = regions;
          shell._optimisticInpaintTimestamp = Date.now();
          commitInpaintRegions(target, regions);
        }
      } else {
        const existing = shell._optimisticInpaint || layerInpaintRegionsPct(layer);
        commitInpaintRegions(target, []);
        if (existing.length) addLog(`inpaint selections reset on layer ${target}`, 'system', '⌫');
      }
      delete shell._inpaintDraft;
      syncInpaintVisuals(shell, layer);
      return true;
    }

    function finalizeLoop() {
      if (!shell._selecting) return;
      shell._selecting = false;
      shell.classList.remove('selecting');
      row?.classList.remove('dragging-loop');
      if (didDrag) {
        const lo = Math.min(startPct, currentPct);
        const hi = Math.max(startPct, currentPct);
        if (hi - lo >= 1) {
          // optimistic UI — keep the overlay visible while the server confirms
          shell.classList.add('loop-active');
          commitLoopRegion(target, lo, hi, true);
        } else {
          // negligible drag — treat as tap
          const layer = currentLayer();
          if (layer && layer.loop_enabled) {
            shell.classList.remove('loop-active');
            commitLoopRegion(target, 0, 100, false);
            setOverlay(0, 0);
          }
        }
      } else {
        // tap on the waveform — if a loop is active, clear it; full audio plays
        const layer = currentLayer();
        if (layer && layer.loop_enabled) {
          shell.classList.remove('loop-active');
          commitLoopRegion(target, 0, 100, false);
          setOverlay(0, 0);
        }
      }
    }

    shell.addEventListener('pointerup', () => {
      if (finalizeInpaint()) return;
      finalizeLoop();
    });
    shell.addEventListener('lostpointercapture', () => {
      if (shell._selecting) {
        shell._selecting = false;
        shell.classList.remove('selecting');
        row?.classList.remove('dragging-loop');
      }
      if (shell._inpaintSelecting) {
        finalizeInpaint();
      }
    });

    shell.addEventListener('contextmenu', (e) => {
      if (!e.target.closest('.corner')) e.preventDefault();
    });

    fadeHandles.forEach(handle => {
      handle.addEventListener('keydown', e => {
        if (!['ArrowLeft', 'ArrowRight', 'Home'].includes(e.key)) return;
        const layer = currentLayer();
        if (!layer?.loop_enabled || layer.state === 'empty') return;
        e.preventDefault();
        e.stopPropagation();
        const left = handle.dataset.fade === 'in';
        const revision = takeKey(layer);
        const pending = shell._optimisticFades;
        const base = left ? layer.loop_fade_in_pct : layer.loop_fade_out_pct;
        const value = pending?.revision === revision && Date.now() - pending.timestamp < 1200
          ? (left ? pending.fadeInPct : pending.fadeOutPct) ?? base ?? 0 : base || 0;
        const delta = (e.key === 'ArrowRight') === left ? 1 : -1;
        const next = e.key === 'Home' ? 0 : Math.max(0, Math.min(100, value + delta * (e.shiftKey ? 1 : 0.1)));
        commitLoopFades(target, left ? next : null, left ? null : next);
      });
      handle.addEventListener('pointerdown', (e) => {
        const layer = currentLayer();
        if (!layer || !layer.loop_enabled || layer.state === 'empty') return;
        e.preventDefault();
        e.stopPropagation();
        selectTargetLayer();
        const kind = handle.dataset.fade;
        shell._fadeDrag = {
          kind,
          pointerId: e.pointerId,
          fadeInPct: layer.loop_fade_in_pct || 0,
          fadeOutPct: layer.loop_fade_out_pct || 0,
        };
        handle.setPointerCapture(e.pointerId);
        row?.classList.add('dragging-fade');
      });

      handle.addEventListener('pointermove', (e) => {
        if (!shell._fadeDrag) return;
        e.preventDefault();
        const layer = currentLayer();
        if (!layer) return;
        const start = Math.max(0, Math.min(100, layer.loop_start_pct || 0));
        const end = Math.max(start, Math.min(100, layer.loop_end_pct || 100));
        const loopLen = Math.max(0, end - start);
        const pct = pctFromEvent(e);
        if (shell._fadeDrag.kind === 'in') {
          shell._fadeDrag.fadeInPct = Math.max(0, Math.min(loopLen, pct - start));
        } else {
          shell._fadeDrag.fadeOutPct = Math.max(0, Math.min(loopLen, end - pct));
        }
        shell._optimisticFades = {
          fadeInPct: shell._fadeDrag.fadeInPct,
          fadeOutPct: shell._fadeDrag.fadeOutPct,
          timestamp: Date.now(),
        };
        syncLoopFadeVisuals(shell, layer, true);
        redrawWaveformForShell(shell, layer);
      });

      function finishFadeDrag() {
        const drag = shell._fadeDrag;
        if (!drag) return;
        row?.classList.remove('dragging-fade');
        delete shell._fadeDrag;
        commitLoopFades(target, drag.fadeInPct, drag.fadeOutPct);
      }

      handle.addEventListener('pointerup', finishFadeDrag);
      handle.addEventListener('lostpointercapture', finishFadeDrag);
    });
  });

  function redrawWaveformForShell(shell, layer) {
    const canvas = shell?.querySelector('.waveform-canvas');
    if (!canvas || !layer) return;
    canvas._waveformCache = '';
    drawWaveform(canvas, layer, getCachedWaveform(layer, canvas));
  }

  const take = name => document.getElementById('take-' + name);
  const selectedSlot = () => (state.selected_layer ?? 0) + 1;
  const selectedTake = () => state.layers?.[selectedSlot() - 1];
  let editorRevision = '';
  let panDraft = null;
  const takeKey = layer => [layer?.take_id, layer?.audio_id, layer?.waveform_revision].join('|');
  function updateTakeClock(s) {
    take('clock').textContent = formatElapsed(s.recording ? s.recording_seconds : 0);
  }
  function setZoom() {
    const zoom = take('tools').hidden ? 1 : Number(take('zoom').value) || 1;
    document.querySelectorAll('.waveform-shell').forEach(shell => {
      const active = Number(shell.dataset.target) === selectedSlot();
      const width = (active ? 100 * zoom : 100) + '%';
      if (shell.style.width === width) return;
      shell.parentElement.classList.toggle('zoomed', active && zoom > 1);
      shell.style.width = width;
      const layer = state.layers?.[Number(shell.dataset.target) - 1];
      if (layer) {
        redrawWaveformForShell(shell, layer);
        ensureWaveform(layer, shell.querySelector('canvas'));
      }
    });
  }
  function readSelection() {
    const layer = selectedTake();
    if (!layer) return;
    const duration = layer.duration;
    const step = Number(take('step').value) || 0.01;
    const value = name => Math.round(Number(take(name).value) / step) * step;
    const start = value('start');
    const end = Math.min(duration, value('end'));
    const valid = take('start').value !== '' && take('end').value !== '' &&
      start >= 0 && end > start && Number(take('end').value) <= duration + 0.0005;
    take('apply').disabled = !valid;
    take('length').textContent = valid ? (end - start).toFixed(3) + ' s' : 'Check range';
    if (valid) return [100 * start / duration, 100 * end / duration];
  }
  function updateTake(s) {
    const layer = s.layers?.[s.selected_layer ?? 0];
    const slot = (s.selected_layer ?? 0) + 1;
    const active = s.layers?.find(row => row.state === 'recording')?.slot || slot;
    const ready = s.audio_running !== false && s.input_available !== false;
    const editable = layer?.duration > 0 && layer.state !== 'recording';
    take('slot').textContent = 'L' + slot + (layer?.muted ? ' muted' : layer?.solo ? ' solo' : ' selected');
    take('toggle').textContent = s.recording_finishing ? 'Finishing L' + active :
      s.recording ? 'Stop L' + active : 'Record L' + slot;
    take('toggle').disabled = btnRecord.disabled = !!s.recording_finishing || (!s.recording && !ready);
    take('toggle').classList.toggle('active', !!s.recording);
    updateTakeClock(s);
    take('overdub').textContent = 'Overdub L' + slot;
    take('overdub').disabled = document.getElementById('btn-overdub').disabled = !!s.recording || !ready || !editable;
    take('retrigger').hidden = !layer?.one_shot;
    take('retrigger').disabled = !editable;
    take('status').textContent = (ws?.readyState === WebSocket.OPEN ? 'Connected' : 'Offline')
      + (ready ? ' · input ready · ' : ' · input unavailable · ') + generationChoice().provider;
    take('edit').disabled = !editable;
    if (!editable) take('tools').hidden = true;
    take('edit').textContent = take('tools').hidden ? 'Edit L' + slot : 'Close edit';
    take('edit').setAttribute('aria-expanded', String(!take('tools').hidden));
    const revision = [slot, layer?.audio_id, layer?.waveform_revision, layer?.loop_enabled,
      layer?.loop_start_pct, layer?.loop_end_pct, editable].join('|');
    if (editorRevision !== revision) {
      editorRevision = revision;
      if (editable) {
        take('start').value = (layer.loop_enabled ? layer.loop_start_seconds || 0 : 0).toFixed(3);
        take('end').value = (layer.loop_enabled ? layer.loop_end_seconds || layer.duration : layer.duration).toFixed(3);
        readSelection();
      }
      setZoom();
    }
    if (panDraft && (panDraft.slot !== slot || panDraft.key !== takeKey(layer))) {
      panDraft = null;
      take('pan').blur();
    }
    if (!panDraft) take('pan').value = (layer?.pan || 0).toFixed(2);
    take('unity').textContent = 'Gain ' + (layer?.volume ?? 1).toFixed(2) + ' · Unity';
  }
  function selectSlot(slot) {
    _optimisticSelectLayer(slot - 1);
    sendCommand('select layer ' + slot);
  }
  function overdubSelected() {
    if (!take('overdub').disabled) sendCommand('overdub layer ' + selectedSlot());
  }
  take('toggle').addEventListener('click', () => state.recording ? stopRecording() : startRecording());
  take('overdub').addEventListener('click', overdubSelected);
  take('retrigger').addEventListener('click', () => sendCommand('retrigger layer ' + selectedSlot()));
  take('edit').addEventListener('click', () => {
    take('tools').hidden = !take('tools').hidden;
    updateTake(state);
    setZoom();
    if (!take('tools').hidden) take('start').focus();
  });
  take('tools').addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      e.stopPropagation();
      take('tools').hidden = true;
      updateTake(state);
      setZoom();
      take('edit').focus();
    }
  });
  for (const field of ['start', 'end']) take(field).addEventListener('input', readSelection);
  take('step').addEventListener('change', () => {
    take('start').step = take('end').step = take('step').value;
    readSelection();
  });
  take('apply').addEventListener('click', () => {
    const range = readSelection();
    if (range) commitLoopRegion(selectedSlot(), range[0], range[1], true);
  });
  take('full').addEventListener('click', () => {
    editorRevision = '';
    commitLoopRegion(selectedSlot(), 0, 100, false);
  });
  take('zoom').addEventListener('change', setZoom);
  take('pan').addEventListener('focus', () => {
    panDraft = {slot: selectedSlot(), key: takeKey(selectedTake())};
  });
  take('pan').addEventListener('change', () => {
    if (!panDraft || panDraft.slot !== selectedSlot() || panDraft.key !== takeKey(selectedTake())) return;
    const value = Math.max(-1, Math.min(1, Number(take('pan').value)));
    if (Number.isFinite(value)) sendFader(panDraft.slot, 'pan', value, true);
    take('pan').value = value.toFixed(2);
  });
  take('pan').addEventListener('blur', () => { panDraft = null; });
  take('center').addEventListener('click', () => sendFader(selectedSlot(), 'pan', 0, true));
  take('unity').addEventListener('click', () => sendFader(selectedSlot(), 'volume', 1, true));

  async function startRecording() {
    if (state.recording || take('toggle').disabled || state.input_available === false) return;
    state.recording = true;
    btnRecord?.classList.add('active');
    updateTake(state);
    const res = await apiPost('/api/record', { target: selectedSlot(), duration: null });
    if (res && res.status === 'ok' && res.recording) {
      addLog(res.message || 'recording started', 'record', '●');
      return;
    }
    state.recording = false;
    btnRecord?.classList.remove('active');
    updateTake(state);
    addLog('record failed: ' + (res?.message || 'unknown'), 'error', '✕');
  }

  async function stopRecording() {
    const res = await apiPost('/api/stop');
    if (res && res.status === 'ok') {
      state.recording = false;
      btnRecord?.classList.remove('active');
      updateTake(state);
      addLog(res.message || 'recording stopped', 'system', '⏹');
    } else {
      addLog('stop failed: ' + (res?.message || 'unknown'), 'error', '✕');
    }
  }

  // transport buttons
  document.getElementById('btn-record').addEventListener('click', async () => {
    if (state.recording) await stopRecording();
    else await startRecording();
  });

  async function performUndo() {
    const res = await apiPost('/api/undo');
    if (!res) return;
    addLog(res.message || 'undo', res.status === 'ok' ? 'system' : 'error', '↶');
    if (res.status === 'ok') {
      state.can_undo = !!res.can_undo;
      state.can_redo = !!res.can_redo;
    }
  }

  async function performRedo() {
    const res = await apiPost('/api/redo');
    if (!res) return;
    addLog(res.message || 'redo', res.status === 'ok' ? 'system' : 'error', '↷');
    if (res.status === 'ok') {
      state.can_undo = !!res.can_undo;
      state.can_redo = !!res.can_redo;
    }
  }

  btnUndo?.addEventListener('click', performUndo);
  btnRedo?.addEventListener('click', performRedo);

  async function resetSession() {
    if (!window.confirm('Reset the session and clear all layers?')) return;
    const res = await apiPost('/api/reset');
    if (res) addLog(res.message, res.status === 'ok' ? 'system' : 'error', '⊘');
  }

  document.getElementById('btn-kill').addEventListener('click', () => sendCommand('kill audio'));
  document.getElementById('btn-reset-session').addEventListener('click', resetSession);

  function showMasterExport(path) {
    if (!path || path === lastMasterPath) return;
    lastMasterPath = path;
    addLog('master recording exported → ' + path, 'export', '↓');
  }

  function updateMasterRecordButton(isRecording, seconds = 0, finishing = false) {
    const btn = document.getElementById('btn-master-rec');
    if (!btn) return;
    const icon = btn.querySelector('.master-rec-icon');
    const timer = btn.querySelector('.master-rec-timer');
    btn.classList.toggle('active', !!isRecording);
    btn.classList.toggle('recording', !!isRecording);
    btn.disabled = finishing;
    btn.setAttribute('aria-label', finishing ? 'Saving master output' :
      isRecording ? 'Stop master recording' : 'Record master output');
    btn.setAttribute('aria-busy', String(finishing));
    btn.setAttribute('aria-pressed', String(!!isRecording));
    btn.setAttribute(
      'data-hint',
      finishing ? 'saving master recording…' :
        isRecording ? 'stop master recording and export WAV' : 'record master bus — click to start/stop a timed WAV capture'
    );
    if (icon) icon.textContent = finishing ? '…' : isRecording ? '■' : '●';
    if (timer) {
      timer.textContent = formatElapsed(seconds);
      timer.classList.toggle('visible', !!isRecording);
    }
  }

  async function startMasterRecording() {
    if (state.master_recording || state.master_writer?.finishing) return;
    state.master_recording = true;
    updateMasterRecordButton(true, 0);
    addLog('master recording started…', 'record', '●');
    const res = await apiPost('/api/master-record', { action: 'start' });
    if (res && res.status === 'ok' && res.recording) {
      addLog('master recording active', 'record', '●');
      return;
    }
    state.master_recording = false;
    updateMasterRecordButton(false, 0);
    addLog('master record failed: ' + (res?.message || 'unknown'), 'error', '✕');
  }

  async function stopMasterRecording() {
    addLog('stopping master recording…', 'record', '■');
    const res = await apiPost('/api/master-record', { action: 'stop' });
    state.master_recording = false;
    updateMasterRecordButton(false, 0, res?.finishing);
    if (res?.finishing) {
      addLog('saving master recording…', 'system');
    } else if (res?.status === 'ok' && res.path) {
      showMasterExport(res.path);
    } else {
      addLog('master stop failed: ' + (res?.message || 'unknown'), 'error', '✕');
    }
  }

  // master record — start/stop a timed master-bus capture
  const btnMasterRec = document.getElementById('btn-master-rec');
  btnMasterRec.addEventListener('click', async () => {
    if (state.master_recording) await stopMasterRecording();
    else await startMasterRecording();
  });

  // master export
  const btnMasterExport = document.getElementById('btn-master-export');
  if (btnMasterExport) {
    btnMasterExport.addEventListener('click', async () => {
      addLog('exporting master mix…', 'export', '⬡');
      const res = await apiPost('/api/export-master');
      if (res && res.status === 'ok') {
        addLog('master exported → ' + (res.path || 'mix.wav'), 'generated', '✦');
      } else {
        addLog('export failed: ' + (res?.message || 'unknown'), 'error', '✕');
      }
    });
  }

  // add layer (+) — reveals the hidden 4th layer
  const btnAddLayer = document.getElementById('btn-add-layer');
  if (btnAddLayer) {
    btnAddLayer.addEventListener('click', () => {
      const extraLayer = document.getElementById('layer-3');
      if (extraLayer && !extraLayer.classList.contains('layer-revealed')) {
        extraLayer.style.display = '';
        extraLayer.classList.add('layer-revealed');
        btnAddLayer.classList.add('layer-added');
        addLog('layer 4 added', 'system', '+');
      }
    });
  }

  // other transport — DSP effects moved to fx-palette popover
  document.getElementById('btn-overdub').addEventListener('click', overdubSelected);

  const fxPalette = document.getElementById('fx-palette');
  const btnFx = document.getElementById('btn-fx');

  const mixerPanel = document.getElementById('mixer-panel');
  const btnMixer = document.getElementById('btn-mixer');

  function closeAllPalettes() {
    fxPalette?.classList.add('hidden');
    mixerPanel?.classList.add('hidden');
    btnFx?.setAttribute('aria-expanded', 'false');
    btnMixer?.setAttribute('aria-expanded', 'false');
  }

  // summon button → directly listen to what's sounding and generate
  document.getElementById('btn-summon').addEventListener('click', async () => {
    const sel = (state.selected_layer || 0) + 1;
    const btn = document.getElementById('btn-summon');
    if (btn) btn.classList.add('generating');

    if (localStableAudioEnabled()) {
      await renderLocalStableAudio(sel, undefined, { forceSource: true });
      if (btn) btn.classList.remove('generating');
      return;
    }

    const engineSel = document.getElementById('engine-selector');
    const selectedEngine = engineSel ? engineSel.value : 'auto';
    if (!selectedApiEngineReady()) {
      if (btn) btn.classList.remove('generating');
      return;
    }

    const res = await apiPost('/api/generate', {
      target: sel,
      route: 'hybrid',
      engine: selectedEngine,
      provider: generationChoice().provider,
    });

    if (btn) btn.classList.remove('generating');
    if (res && res.status === 'ok') {
      addLog(`Queued from L${sel}`, 'generated', '✦');
    } else {
      addLog('summon failed: ' + (res?.message || 'unknown error'), 'error', '✕');
    }
  });

  // fx palette — DSP effects popover
  if (btnFx && fxPalette) {
    btnFx.addEventListener('click', () => {
      const willOpen = fxPalette.classList.contains('hidden');
      closeAllPalettes();
      if (willOpen) {
        fxPalette.classList.remove('hidden');
        btnFx.setAttribute('aria-expanded', 'true');
      }
    });
    document.getElementById('fx-palette-close')?.addEventListener('click', () => {
      fxPalette.classList.add('hidden');
      btnFx.setAttribute('aria-expanded', 'false');
    });
    fxPalette.querySelectorAll('.fx-chip-btn').forEach(chip => {
      chip.addEventListener('click', () => {
        const cmd = chip.dataset.cmd;
        if (cmd) sendCommand(cmd);
      });
    });
    // click outside to close
    document.addEventListener('click', (e) => {
      if (fxPalette.classList.contains('hidden')) return;
      if (e.target.closest('#fx-palette') || e.target.closest('#btn-fx')) return;
      fxPalette.classList.add('hidden');
      btnFx.setAttribute('aria-expanded', 'false');
    });
  }

  // ── mixer panel — slide toggle ──
  if (btnMixer && mixerPanel) {
    btnMixer.addEventListener('click', () => {
      const willOpen = mixerPanel.classList.contains('hidden');
      closeAllPalettes();
      if (willOpen) {
        mixerPanel.classList.remove('hidden');
        btnMixer.setAttribute('aria-expanded', 'true');
        renderMixerChannels();
      }
    });
    document.getElementById('mixer-panel-close')?.addEventListener('click', () => {
      mixerPanel.classList.add('hidden');
      btnMixer.setAttribute('aria-expanded', 'false');
    });
    document.addEventListener('click', (e) => {
      if (mixerPanel.classList.contains('hidden')) return;
      if (e.target.closest('#mixer-panel') || e.target.closest('#btn-mixer')) return;
      mixerPanel.classList.add('hidden');
      btnMixer.setAttribute('aria-expanded', 'false');
    });
  }

  // ── mixer channel rendering ──
  function renderMixerChannels() {
    const container = document.getElementById('mixer-channels');
    if (!container || !state.layers) return;

    container.innerHTML = '';
    state.layers.forEach((layer, i) => {
      const ch = document.createElement('div');
      ch.className = 'mixer-channel' +
        (i === state.selected_layer ? ' selected' : '') +
        (layer.muted ? ' muted' : '');
      ch.dataset.index = i;

      // label
      const label = document.createElement('div');
      label.className = 'mixer-ch-label';
      label.textContent = String(i + 1);
      ch.appendChild(label);

      // fader + meter row
      const faderRow = document.createElement('div');
      faderRow.className = 'mixer-fader-row';

      // meter
      const meter = document.createElement('div');
      meter.className = 'mixer-meter';
      const meterFill = document.createElement('div');
      meterFill.className = 'mixer-meter-fill';
      meter.appendChild(meterFill);
      meter.dataset.layerIndex = i;
      faderRow.appendChild(meter);

      // fader
      const fader = document.createElement('div');
      fader.className = 'mixer-fader-wrap';
      fader.dataset.target = String(i + 1);
      const fill = document.createElement('div');
      fill.className = 'mixer-fader-fill';
      const unity = document.createElement('div');
      unity.className = 'mixer-fader-unity';
      fader.appendChild(fill);
      fader.appendChild(unity);
      const vol = layerVolume(layer);
      const pos = volumeToStripPos(vol);
      const pct = Math.max(0, Math.min(100, (pos / 200) * 100));
      fill.style.height = pct + '%';
      fader.classList.toggle('hot', vol > 1.1);
      faderRow.appendChild(fader);

      ch.appendChild(faderRow);

      // dB readout
      const dbLabel = document.createElement('div');
      dbLabel.className = 'mixer-fader-db';
      dbLabel.textContent = volumeLabel(vol);
      ch.appendChild(dbLabel);

      // pan track
      const panWrap = document.createElement('div');
      panWrap.className = 'mixer-pan-wrap';
      const panLbl = document.createElement('span');
      panLbl.className = 'mixer-pan-label';
      panLbl.textContent = 'P';
      const panTrack = document.createElement('div');
      panTrack.className = 'mixer-pan-track';
      panTrack.dataset.target = String(i + 1);
      const panThumb = document.createElement('div');
      panThumb.className = 'mixer-pan-thumb';
      const pan = layer.pan != null ? layer.pan : 0;
      panThumb.style.left = ((pan + 1) / 2 * 100) + '%';
      panTrack.appendChild(panThumb);
      panWrap.appendChild(panLbl);
      panWrap.appendChild(panTrack);
      ch.appendChild(panWrap);

      // mute / solo buttons
      const btnRow = document.createElement('div');
      btnRow.className = 'mixer-btn-row';
      const muteBtn = document.createElement('button');
      muteBtn.className = 'mixer-btn mixer-mute-btn' + (layer.muted ? ' on' : '');
      muteBtn.textContent = 'M';
      muteBtn.dataset.target = String(i + 1);
      const soloBtn = document.createElement('button');
      soloBtn.className = 'mixer-btn mixer-solo-btn' + (layer.solo ? ' on' : '');
      soloBtn.textContent = 'S';
      soloBtn.dataset.target = String(i + 1);
      btnRow.appendChild(muteBtn);
      btnRow.appendChild(soloBtn);
      ch.appendChild(btnRow);

      container.appendChild(ch);

      // fader drag
      setupMixerFader(fader, fill, dbLabel, i + 1);

      // pan drag
      setupMixerPan(panTrack, panThumb, i + 1);

      // mute/solo clicks
      muteBtn.addEventListener('click', () => {
        sendCommand('mute layer ' + muteBtn.dataset.target);
      });
      soloBtn.addEventListener('click', () => {
        sendCommand('solo layer ' + soloBtn.dataset.target);
      });
    });

    updateMixerLive();
  }

  function updateMixerLive() {
    if (document.hidden) return;
    if (!mixerPanel || mixerPanel.classList.contains('hidden')) {
      return;
    }
    if (!state.layers) return;

    const channels = document.querySelectorAll('.mixer-channel');
    state.layers.forEach((layer, i) => {
      const ch = channels[i];
      if (!ch) return;
      ch.classList.toggle('selected', i === state.selected_layer);
      ch.classList.toggle('muted', !!layer.muted);

      // update meter
      const meterFill = ch.querySelector('.mixer-meter-fill');
      if (meterFill) {
        const level = Math.max(0, Math.min(1, layer.output_level || 0));
        const db = level > 0.00001 ? 20 * Math.log10(level) : -Infinity;
        const meterPct = Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
        meterFill.style.height = meterPct + '%';
        meterFill.className = 'mixer-meter-fill' +
          (db > -3 ? ' clip' : db > -18 ? ' hot' : '');
      }

      // update fader (if not dragging)
      const fader = ch.querySelector('.mixer-fader-wrap');
      if (fader && !fader._dragging && !fader._cooldown) {
        const vol = layerVolume(layer);
        fader.setAttribute("aria-valuenow", String(Math.round(vol * 100)));
        const pos = volumeToStripPos(vol);
        const pct = Math.max(0, Math.min(100, (pos / 200) * 100));
        const fill = fader.querySelector('.mixer-fader-fill');
        if (fill) fill.style.height = pct + '%';
        fader.classList.toggle('hot', vol > 1.1);
        const dbLabel = ch.querySelector('.mixer-fader-db');
        if (dbLabel) dbLabel.textContent = volumeLabel(vol);
      }

      // update mute/solo states
      const muteBtn = ch.querySelector('.mixer-mute-btn');
      const soloBtn = ch.querySelector('.mixer-solo-btn');
      if (muteBtn) muteBtn.classList.toggle('on', !!layer.muted);
      if (soloBtn) soloBtn.classList.toggle('on', !!layer.solo);

      // update pan
      const panThumb = ch.querySelector('.mixer-pan-thumb');
      const panTrack = ch.querySelector('.mixer-pan-track');
      if (panThumb && panTrack && !panTrack._dragging) {
        const pan = layer.pan != null ? layer.pan : 0;
        panTrack.setAttribute("aria-valuenow", String(pan));
        panThumb.style.left = ((pan + 1) / 2 * 100) + '%';
      }
    });
  }

  function keyboardSlider(control, name, min, max, step, current, apply) {
    control.tabIndex = 0;
    control.setAttribute('role', 'slider');
    control.setAttribute('aria-label', name);
    control.setAttribute('aria-valuemin', min);
    control.setAttribute('aria-valuemax', max);
    control.setAttribute('aria-valuenow', current());
    control.addEventListener('keydown', event => {
      const value = current();
      const next = {ArrowUp: value + step, ArrowRight: value + step,
        ArrowDown: value - step, ArrowLeft: value - step, Home: min, End: max}[event.key];
      if (next === undefined) return;
      event.preventDefault();
      if (!event.repeat || !control._gesture) control._gesture = newGesture();
      apply(Math.min(max, Math.max(min, next)), control._gesture);
    });
  }

  function setupMixerFader(fader, fill, dbLabel, target) {
    keyboardSlider(fader, 'Layer ' + target + ' volume', 0, 200, 1,
      () => Math.round(layerVolume(state.layers?.[target - 1]) * 100),
      (value, gesture) => sendFader(target, 'volume', formatVolume(value / 100), true, gesture));
    let startY = 0, startVal = 0;

    function startCooldown() {
      fader._cooldown = true;
      setTimeout(() => { fader._cooldown = false; }, 500);
    }

    fader.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      fader._dragging = true;
      startY = e.clientY;
      const layerData = state.layers?.[target - 1];
      startVal = volumeToStripPos(layerVolume(layerData));
      fader.setPointerCapture(e.pointerId);
    });

    fader.addEventListener('pointermove', (e) => {
      if (!fader._dragging) return;
      const dy = startY - e.clientY;
      const sensitivity = e.shiftKey ? 0.5 : 1.2;
      const newVal = Math.max(0, Math.min(200, Math.round(startVal + dy * sensitivity)));
      const pct = Math.max(0, Math.min(100, (newVal / 200) * 100));
      fill.style.height = pct + '%';
      fader.classList.toggle('hot', stripPosToVolume(newVal) > 1.1);
      const vol = stripPosToVolume(newVal);
      dbLabel.textContent = volumeLabel(vol);
      fader._currentVal = newVal;
      sendFader(target, 'volume', formatVolume(vol));
    });

    fader.addEventListener('pointerup', () => {
      if (!fader._dragging) return;
      fader._dragging = false;
      if (fader._currentVal != null) {
        sendFader(target, 'volume', formatVolume(stripPosToVolume(fader._currentVal)), true);
        startCooldown();
        // sync the corresponding layer vol-strip
        const strip = document.querySelector(`.vol-strip[data-target="${target}"]`);
        if (strip) {
          strip.dataset.value = fader._currentVal;
          strip._cooldown = true;
          setTimeout(() => { strip._cooldown = false; }, 500);
          updateVolStripVisual(strip);
        }
      }
    });

    fader.addEventListener('lostpointercapture', () => {
      if (fader._dragging) {
        fader._dragging = false;
        if (fader._currentVal != null) {
          sendFader(target, 'volume', formatVolume(stripPosToVolume(fader._currentVal)), true);
          startCooldown();
        }
      }
    });
  }

  function setupMixerPan(track, thumb, target) {
    keyboardSlider(track, 'Layer ' + target + ' pan', -1, 1, 0.05,
      () => Number(state.layers?.[target - 1]?.pan || 0),
      (value, gesture) => sendFader(target, 'pan', value.toFixed(2), true, gesture));
    let dragging = false;

    function updatePan(clientX) {
      const rect = track.getBoundingClientRect();
      const pct = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
      const pan = (pct * 2 - 1).toFixed(2);
      thumb.style.left = (pct * 100) + '%';
      return pan;
    }

    track.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragging = true;
      track._dragging = true;
      track.setPointerCapture(e.pointerId);
      track._lastPan = updatePan(e.clientX);
    });

    track.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      track._lastPan = updatePan(e.clientX);
      sendFader(target, 'pan', track._lastPan);
    });

    track.addEventListener('pointerup', (e) => {
      if (!dragging) return;
      dragging = false;
      track._dragging = false;
      sendFader(target, 'pan', updatePan(e.clientX), true);
    });

    track.addEventListener('lostpointercapture', () => {
      if (dragging) sendFader(target, 'pan', track._lastPan, true);
      dragging = false;
      track._dragging = false;
    });
  }

  // ── expanded volume overlay ──
  function openExpandedVolume(strip) {
    const target = strip.dataset.target;
    const layerIndex = parseInt(target) - 1;
    const layer = state.layers?.[layerIndex];
    if (!layer) return;

    const overlay = document.createElement('div');
    overlay.className = 'vol-expanded-overlay';
    overlay.id = 'vol-expanded-overlay';

    const card = document.createElement('div');
    card.className = 'vol-expanded-card';

    // label
    const label = document.createElement('div');
    label.className = 'vol-expanded-label';
    label.textContent = 'layer ' + target;
    card.appendChild(label);

    // fader
    const fader = document.createElement('div');
    fader.className = 'vol-expanded-fader';
    const fill = document.createElement('div');
    fill.className = 'vol-strip-fill';
    const unityLine = document.createElement('div');
    unityLine.className = 'vol-strip-unity';
    fader.appendChild(fill);
    fader.appendChild(unityLine);
    card.appendChild(fader);

    // value display
    const valueEl = document.createElement('div');
    valueEl.className = 'vol-expanded-value';
    card.appendChild(valueEl);

    // mute button
    const muteBtn = document.createElement('button');
    muteBtn.className = 'vol-expanded-mute' + (layer.muted ? ' on' : '');
    muteBtn.textContent = layer.muted ? 'unmute' : 'mute';
    muteBtn.addEventListener('click', () => {
      sendCommand('mute layer ' + target);
      muteBtn.classList.toggle('on');
      muteBtn.textContent = muteBtn.classList.contains('on') ? 'unmute' : 'mute';
    });
    card.appendChild(muteBtn);

    overlay.appendChild(card);
    document.body.appendChild(overlay);

    // sync initial value from strip
    let currentVal = stripValue(strip);

    function updateVisual() {
      const pct = Math.max(0, Math.min(100, (currentVal / 200) * 100));
      fill.style.height = pct + '%';
      const vol = stripPosToVolume(currentVal);
      valueEl.textContent = volumeLabel(vol);
    }
    updateVisual();

    // fader drag
    let startY = 0, startFaderVal = 0;
    let isDragging = false;

    fader.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      isDragging = true;
      startY = e.clientY;
      startFaderVal = currentVal;
      fader.setPointerCapture(e.pointerId);
    });

    fader.addEventListener('pointermove', (e) => {
      if (!isDragging) return;
      const dy = startY - e.clientY;
      const sensitivity = e.shiftKey ? 0.3 : 0.8;
      currentVal = Math.max(0, Math.min(200, Math.round(startFaderVal + dy * sensitivity)));
      updateVisual();
      sendFader(target, 'volume', formatVolume(stripPosToVolume(currentVal)));
    });

    function finishExpandedDrag() {
      if (!isDragging) return;
      isDragging = false;
      sendFader(target, 'volume', formatVolume(stripPosToVolume(currentVal)), true);
      // sync back to layer strip
      strip.dataset.value = currentVal;
      strip._cooldown = true;
      setTimeout(() => { strip._cooldown = false; }, 500);
      updateVolStripVisual(strip);
    }
    fader.addEventListener('pointerup', finishExpandedDrag);
    fader.addEventListener('lostpointercapture', finishExpandedDrag);

    // single teardown path so the document keydown listener is always
    // removed, whether the overlay closes via backdrop click or Escape
    function closeOverlay() {
      finishExpandedDrag();
      document.removeEventListener('keydown', onEsc);
      overlay.remove();
    }

    // close on overlay click
    overlay.addEventListener('click', (e) => {
      if (e.target === overlay) closeOverlay();
    });

    // close on escape
    function onEsc(e) {
      if (e.key === 'Escape') closeOverlay();
    }
    document.addEventListener('keydown', onEsc);
  }


  const logPanel = document.getElementById('log-panel');
  const logStatusBtn = document.getElementById('log-status');
  if (logStatusBtn && logPanel) {
    logStatusBtn.addEventListener('click', () => {
      const isCollapsed = logPanel.classList.contains('collapsed');
      logPanel.classList.toggle('collapsed', !isCollapsed);
      logPanel.classList.toggle('expanded', isCollapsed);
      logStatusBtn.setAttribute('aria-expanded', String(isCollapsed));
      if (isCollapsed) {
        // scroll to bottom on open
        const lines = document.getElementById('log-lines');
        if (lines) lines.scrollTop = lines.scrollHeight;
      }
    });
  }

  // keyboard shortcuts — §4.3 extended
  document.addEventListener('keydown', (e) => {
    if (document.activeElement === cmdInput) return;
    // don't intercept when palette is open
    if (!paletteOverlay.classList.contains('hidden') && document.activeElement === paletteInput) return;
    const activeTag = document.activeElement?.tagName;
    const isTextEditing = document.activeElement?.isContentEditable
      || activeTag === 'INPUT'
      || activeTag === 'TEXTAREA'
      || activeTag === 'SELECT';

    // cmd/ctrl combos
    if (e.metaKey || e.ctrlKey) {
      // (text-editing guard handled per-branch below)
      if (!isTextEditing && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) performRedo();
        else performUndo();
        return;
      }
      if (!isTextEditing && e.key.toLowerCase() === 'y') {
        e.preventDefault();
        performRedo();
        return;
      }
      if (e.key === 's') { e.preventDefault(); sendCommand('save session'); return; }
      if (e.key === 'e') { e.preventDefault(); apiPost('/api/export-master'); addLog('exporting mix…', 'export', '◉'); return; }
      return; // don't process other cmd combos
    }

    // single-key shortcuts must never fire while typing in a field/select
    // (settings inputs, SA3 fields, engine selectors, …)
    if (isTextEditing || e.repeat) return;

    switch (e.key) {
      case 'r':
        if (state.recording) stopRecording();
        else startRecording();
        break;
      case 'R': sendCommand('reverse'); break; // shift-R = reverse
      case 'o': overdubSelected(); break;
      case '1': selectSlot(1); break;
      case '2': selectSlot(2); break;
      case '3': selectSlot(3); break;
      case '4': selectSlot(4); break;
      case '[': {
        const cur = state.selected_layer || 0;
        const prev = Math.max(0, cur - 1) + 1;
        selectSlot(prev);
        break;
      }
      case ']': {
        const cur = state.selected_layer || 0;
        const next = Math.min((state.layers?.length || 4) - 1, cur + 1) + 1;
        selectSlot(next);
        break;
      }
      case 'm': sendCommand('mute'); break;
      case 'u':
        // unmute all in one command (server iterates active layers)
        sendCommand('unmute all');
        addLog('unmuted all layers', 'system', '♪');
        break;
      case 'k':
        sendCommand('kill audio');
        break;
      case 'g': {
        const sel = (state.selected_layer || 0) + 1;
        autoGenerate(sel);
        break;
      }
      case 'l': {
        // listen: analyze the selected layer through the default route
        const sel = (state.selected_layer || 0) + 1;
        apiPost('/api/listen', { target: sel, route: 'hybrid', provider: generationChoice().provider });
        addLog('listening to layer ' + sel + '…', 'listen', '👂');
        break;
      }
      case 'A': {
        // shift-A toggles auto-generate mode (moved off 'l')
        const autoBtn = document.getElementById('btn-auto-mode');
        if (autoBtn) autoBtn.click();
        break;
      }
      case '?':
      case 'h':
        openPalette();
        break;
      case 'Escape':
        if (state.recording) stopRecording();
        settingsPanel.classList.add('hidden');
        if (fxPalette) {
          fxPalette.classList.add('hidden');
          btnFx?.setAttribute('aria-expanded', 'false');
        }
        if (aboutOverlay && !aboutOverlay.classList.contains('hidden')) closeAbout();
        closePalette();
        break;
      case '/': e.preventDefault(); cmdInput.focus(); break;
    }
  });

  // ── init ──
  connect();
  setupHints();
  addLog('ORAM dashboard initialized', 'system', '▸');

  // pre-load devices
  loadDevices();

  // pre-load engines
  loadEngines();

  // ── engine selector ──
  const engineSelector = document.getElementById('engine-selector');
  const runtimeModeSelector = document.getElementById('runtime-mode-selector');
  const stableAudioPanel = document.getElementById('stable-audio-panel');

  function syncRuntimeModeControls() {
    const local = localStableAudioEnabled();
    if (stableAudioPanel) stableAudioPanel.classList.toggle('hidden', !local);
    if (engineSelector) engineSelector.disabled = local;
    updatePrompt();
    document.body.classList.toggle('stable-audio-local', !!local);
    if (state.layers) render(state);
  }

  if (runtimeModeSelector) {
    runtimeModeSelector.addEventListener('change', () => {
      syncRuntimeModeControls();
      addLog(`runtime → ${runtimeModeSelector.value === 'local' ? 'local' : 'API / auto'}`, 'system', '⚙');
    });
    syncRuntimeModeControls();
  }

  async function loadEngines() {
    const data = await apiGetEngines();
    if (!data || !Array.isArray(data.engines)) return;

    engineSelector.innerHTML = '';
    const selectableEngines = data.engines.filter(e =>
      e.capabilities.includes('text_to_sound_effect') ||
      e.capabilities.includes('text_to_music') ||
      e.capabilities.includes('audio_to_audio')
    );
    const selectableAvailable = selectableEngines.filter(e => e.available).length;

    // auto option
    const autoOpt = document.createElement('option');
    autoOpt.value = 'auto';
    autoOpt.textContent = '⚡ auto (' + selectableAvailable + ' engines)';
    engineSelector.appendChild(autoOpt);

    // group engines by provider
    const byProvider = {};
    selectableEngines.forEach(e => {
      if (!byProvider[e.provider]) byProvider[e.provider] = [];
      byProvider[e.provider].push(e);
    });

    const providerIcons = {
      elevenlabs: '◈',
      fal: '◉',
      stability: '◆',
      huggingface: '◇',
      replicate: '▣',
      local: '▸',
    };

    Object.entries(byProvider).forEach(([provider, engines]) => {
      const group = document.createElement('optgroup');
      const icon = providerIcons[provider] || '·';
      group.label = icon + ' ' + provider;
      engines.forEach(engine => {
        const opt = document.createElement('option');
        opt.value = engine.id;
        opt.dataset.provider = engine.provider;
        const needsKey = engine.requires_api_key && !engine.available;
        const avail = needsKey ? ' [key needed]' : (engine.available ? '' : ' [offline]');
        const caps = engine.capabilities.map(c => c.replace('text_to_', '').replace('audio_', '')).join(', ');
        opt.textContent = engine.label + avail;
        opt.title = caps + ' · ' + engine.latency_profile + ' · $' + engine.cost_per_second + '/s';
        opt.dataset.available = engine.available ? 'true' : 'false';
        opt.dataset.requiresApiKey = engine.requires_api_key ? 'true' : 'false';
        opt.disabled = !engine.available && !needsKey;
        group.appendChild(opt);
      });
      engineSelector.appendChild(group);
    });

    addLog(`${selectableAvailable}/${selectableEngines.length} generation engines available`, 'system', '⚙');
  }

  if (engineSelector) {
    engineSelector.addEventListener('change', () => {
      updatePrompt();
      const val = engineSelector.value;
      const opt = engineSelector.options[engineSelector.selectedIndex];
      const label = opt ? opt.textContent : val;
      addLog(`engine → ${label}`, 'system', '⚙');
    });
  }

  const modeSelector = document.getElementById('sa3-mode');
  function updateStableControls() {
    const noise = document.getElementById('sa3-noise');
    const mock = fieldValue('sa3-provider', '') === 'mock';
    for (const id of ['sa3-model', 'sa3-steps', 'sa3-cfg']) {
      const field = document.getElementById(id);
      field.disabled = mock;
      field.title = mock ? 'Mock generates test tones without model inference' : '';
    }
    noise.disabled = mock || ['inpaint', 'continue'].includes(modeSelector.value);
    noise.title = 'Noise depth applies to morphing from a layer';
  }
  modeSelector.addEventListener('change', updateStableControls);
  document.getElementById('sa3-provider').addEventListener('change', updateStableControls);
  updateStableControls();
  const sa3ServiceUrlInputForListen = document.getElementById('sa3-service-url');
  if (sa3ServiceUrlInputForListen) {
    sa3ServiceUrlInputForListen.addEventListener('input', () => {
      sa3ServiceUrlInputForListen._userEdited = true;
    });
  }

  // ═══════════════════════════════════════════════════════════════
  // resize → re-render waveforms with fresh DPR/size
  // ═══════════════════════════════════════════════════════════════
  window.addEventListener('resize', () => {
    invalidateWaveforms();
    if (state.layers) render(state);
  });

  // ═══════════════════════════════════════════════════════════════
  // COMMAND PALETTE (§4.1.3) — ⌘K / Ctrl+K
  // ═══════════════════════════════════════════════════════════════

  const PALETTE_COMMANDS = [
    // transport
    { group: 'transport', label: 'Record', icon: '⏺', shortcut: 'r', action: () => startRecording() },
    { group: 'transport', label: 'Stop', icon: '⏹', action: () => stopRecording() },
    { group: 'transport', label: 'Undo', icon: '↶', shortcut: '⌘Z', action: () => performUndo() },
    { group: 'transport', label: 'Redo', icon: '↷', shortcut: '⇧⌘Z', action: () => performRedo() },
    { group: 'transport', label: 'Master Record Start/Stop', icon: '●', action: () => { if (state.master_recording) stopMasterRecording(); else startMasterRecording(); } },
    { group: 'transport', label: 'Overdub', icon: '⊕', shortcut: 'o', action: () => overdubSelected() },
    { group: 'transport', label: 'Silence audio', icon: '⊘', shortcut: 'k', action: () => sendCommand('kill audio') },
    { group: 'transport', label: 'Reset session…', icon: '↺', action: resetSession },
    // layers
    { group: 'layers', label: 'Select Layer 1', icon: 'L1', shortcut: '1', action: () => selectSlot(1) },
    { group: 'layers', label: 'Select Layer 2', icon: 'L2', shortcut: '2', action: () => selectSlot(2) },
    { group: 'layers', label: 'Select Layer 3', icon: 'L3', shortcut: '3', action: () => selectSlot(3) },
    { group: 'layers', label: 'Select Layer 4', icon: 'L4', shortcut: '4', action: () => selectSlot(4) },
    { group: 'layers', label: 'Mute Selected', icon: 'M', shortcut: 'm', action: () => sendCommand('mute') },
    { group: 'layers', label: 'Clear Selected', icon: '⌫', action: () => { const t = (state.selected_layer || 0) + 1; clearLayer(t); } },
    // dsp
    { group: 'dsp', label: 'Reverse', icon: '↺', action: () => sendCommand('reverse') },
    { group: 'dsp', label: 'Reverse Playback Selected', icon: '↶', action: () => togglePlaybackReverse((state.selected_layer || 0) + 1) },
    { group: 'dsp', label: 'Slower (Half Speed)', icon: '½', action: () => sendCommand('make it slower') },
    { group: 'dsp', label: 'Faster (Double Speed)', icon: '2×', action: () => sendCommand('make it faster') },
    { group: 'dsp', label: 'Darken (Low-pass)', icon: '◐', action: () => sendCommand('make it darker') },
    { group: 'dsp', label: 'Thin (High-pass)', icon: '◑', action: () => sendCommand('make it thinner') },
    { group: 'dsp', label: 'Granulate', icon: '░', action: () => sendCommand('granulate softly') },
    { group: 'dsp', label: 'Reverb Wash', icon: '≋', action: () => sendCommand('wash it in reverb') },
    { group: 'dsp', label: 'Delay / Echo', icon: '⋯', action: () => sendCommand('add delay') },
    { group: 'dsp', label: 'Chorus', icon: '◊', action: () => sendCommand('add chorus') },
    { group: 'dsp', label: 'Flanger', icon: '⌇', action: () => sendCommand('flanger') },
    { group: 'dsp', label: 'Phaser', icon: '∿', action: () => sendCommand('phaser') },
    { group: 'dsp', label: 'Distortion', icon: '◢', action: () => sendCommand('distort it') },
    { group: 'dsp', label: 'Bitcrush', icon: '▦', action: () => sendCommand('bitcrush') },
    { group: 'dsp', label: 'Stutter', icon: '⋮⋮', action: () => sendCommand('stutter') },
    { group: 'dsp', label: 'Normalize', icon: '▁▇', action: () => sendCommand('normalize') },
    { group: 'dsp', label: 'Near', icon: '◎', action: () => sendCommand('bring it closer') },
    { group: 'dsp', label: 'Spatial Far', icon: '↠', action: () => sendCommand('make it far away') },
    { group: 'dsp', label: 'Widen', icon: '↔', action: () => sendCommand('make it wider') },
    { group: 'dsp', label: 'Stretch Breathe', icon: '≈', action: () => sendCommand('stretch until it breathes') },
    // agent
    { group: 'agent', label: 'Listen (Analyze Layer)', icon: '👂', shortcut: 'l', action: () => { const sel = (state.selected_layer || 0) + 1; apiPost('/api/listen', { target: sel, route: 'hybrid', provider: generationChoice().provider }); } },
    { group: 'agent', label: 'Toggle Auto Mode', icon: '⚙', shortcut: '⇧A', action: () => { const autoBtn = document.getElementById('btn-auto-mode'); if (autoBtn) autoBtn.click(); } },
    { group: 'agent', label: 'Auto-Generate', icon: '✦', shortcut: 'g', action: () => { const sel = (state.selected_layer || 0) + 1; autoGenerate(sel); } },
    { group: 'agent', label: 'Summon (Listen + Generate)', icon: '✦', action: () => { document.getElementById('btn-summon')?.click(); } },
    // session
    { group: 'session', label: 'Save Session', icon: '⬡', action: () => sendCommand('save session') },
    { group: 'session', label: 'Export Mix', icon: '◉', action: () => apiPost('/api/export-master') },
    // loop
    { group: 'loop', label: 'Enable Loop Selected', icon: '⟳', action: () => commitLoopRegion((state.selected_layer || 0) + 1, null, null, true) },
    { group: 'loop', label: 'Reset Loop Selected', icon: '⟲', action: () => commitLoopRegion((state.selected_layer || 0) + 1, 0, 100, false) },
    { group: 'loop', label: 'Set Looper Mode', icon: 'L', action: () => apiPost('/api/set-layer-mode', { mode: 'looper' }) },
    // themes
    { group: 'theme', label: 'Theme: Dark', icon: '◆', action: () => applyTheme('dark') },
    { group: 'theme', label: 'Theme: Light', icon: '◇', action: () => applyTheme('light') },
    // focus
    { group: 'nav', label: 'Focus Prompt', icon: '/', shortcut: '/', action: () => cmdInput.focus() },
  ];

  const paletteOverlay = document.getElementById('cmd-palette-overlay');
  const paletteInput = document.getElementById('palette-input');
  const paletteResults = document.getElementById('palette-results');
  const paletteMatchCount = document.getElementById('palette-match-count');
  let paletteActive = -1;

  function openPalette() {
    paletteOverlay.classList.remove('hidden');
    paletteInput.value = '';
    paletteActive = -1;
    renderPalette('');
    setTimeout(() => paletteInput.focus(), 50);
  }

  function closePalette() {
    paletteOverlay.classList.add('hidden');
    paletteInput.blur();
  }

  function fuzzyMatch(query, label) {
    const q = query.toLowerCase();
    const l = label.toLowerCase();
    if (!q) return true;
    let qi = 0;
    for (let li = 0; li < l.length && qi < q.length; li++) {
      if (l[li] === q[qi]) qi++;
    }
    return qi === q.length;
  }

  function renderPalette(query) {
    const filtered = PALETTE_COMMANDS.filter(c => fuzzyMatch(query, c.label));
    paletteResults.innerHTML = '';
    paletteMatchCount.textContent = filtered.length + ' command' + (filtered.length !== 1 ? 's' : '');

    let lastGroup = '';
    filtered.forEach((cmd, i) => {
      if (cmd.group !== lastGroup) {
        lastGroup = cmd.group;
        const groupEl = document.createElement('div');
        groupEl.className = 'palette-group-label';
        groupEl.textContent = cmd.group;
        paletteResults.appendChild(groupEl);
      }

      const item = document.createElement('div');
      item.className = 'palette-item' + (i === paletteActive ? ' active' : '');
      item.dataset.index = i;

      const iconEl = document.createElement('span');
      iconEl.className = 'pi-icon';
      iconEl.textContent = cmd.icon;

      const labelEl = document.createElement('span');
      labelEl.className = 'pi-label';
      labelEl.textContent = cmd.label;

      item.appendChild(iconEl);
      item.appendChild(labelEl);

      if (cmd.shortcut) {
        const shortcutEl = document.createElement('span');
        shortcutEl.className = 'pi-shortcut';
        shortcutEl.textContent = cmd.shortcut;
        item.appendChild(shortcutEl);
      }

      item.addEventListener('click', () => {
        cmd.action();
        closePalette();
      });
      item.addEventListener('mouseenter', () => {
        paletteActive = i;
        updatePaletteActive(filtered);
      });

      paletteResults.appendChild(item);
    });
  }

  function updatePaletteActive(filtered) {
    const items = paletteResults.querySelectorAll('.palette-item');
    items.forEach((el, i) => {
      el.classList.toggle('active', i === paletteActive);
    });
    // scroll active into view
    const active = paletteResults.querySelector('.palette-item.active');
    if (active) active.scrollIntoView({ block: 'nearest' });
  }

  paletteInput.addEventListener('input', () => {
    paletteActive = -1;
    renderPalette(paletteInput.value);
  });

  paletteInput.addEventListener('keydown', (e) => {
    const filtered = PALETTE_COMMANDS.filter(c => fuzzyMatch(paletteInput.value, c.label));

    if (e.key === 'ArrowDown') {
      e.preventDefault();
      paletteActive = Math.min(paletteActive + 1, filtered.length - 1);
      updatePaletteActive(filtered);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      paletteActive = Math.max(paletteActive - 1, 0);
      updatePaletteActive(filtered);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (paletteActive >= 0 && paletteActive < filtered.length) {
        filtered[paletteActive].action();
        closePalette();
      } else if (filtered.length === 1) {
        filtered[0].action();
        closePalette();
      } else if (paletteInput.value.trim()) {
        // free-form command
        sendCommand(paletteInput.value.trim());
        closePalette();
      }
    } else if (e.key === 'Escape') {
      closePalette();
    }
  });

  paletteOverlay.addEventListener('click', (e) => {
    if (e.target === paletteOverlay) closePalette();
  });

  // ⌘K / Ctrl+K to open palette
  document.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'k') {
      e.preventDefault();
      if (paletteOverlay.classList.contains('hidden')) {
        openPalette();
      } else {
        closePalette();
      }
    }
  });

})();
