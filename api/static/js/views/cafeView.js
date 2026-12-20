// static/js/views/cafeView.js
// Café coordinator. Owns the ONE cafeEngine instance and the state shared by
// the shell and the four side-panel tabs (runs, models, activeRunUuid,
// activeTab, selectedPlanterSlot, activeStreamUnsub).
//
// Everything is injected (api, engine factory, storage) so the contract tests
// can drive the real coordinator with fakes. This file has no DOM access at all:
// the shell (cafeShell.js) and tabs subscribe to it with on(topic, fn).
//
// Topics: runs, models, activeRun, tab, planter, status, hover, station,
//         prefs, pending, stream, error, paused (canvas), hidden (café off-screen)

import * as realApi from '../api.js';
import { createCafeEngine as realCreateEngine } from '../cafe/cafeEngine.js';
import { normalizeRuns, isTerminalStatus } from './cafePanel/panelLogic.js';

export const PREFS_KEY = 'kissaten_cafe_prefs_v1';
const SPRITE_KEY = 'kissaten_cafe_sprite_v1'; // sessionStorage only
export const CAFE_TABS = ['chat', 'previous', 'models', 'settings'];
export const DEFAULT_PREFS = Object.freeze({
  glow: true, chatLinks: false, ssaa: 'full', ssaaSoftness: 1, resolution: 1, pixelEdge: 1, styleOutline: 0, styleLight: 0, styleGrade: 0, styleSurface: 0, density: 1, season: 'momiji', coat: 'orange', style: 'loaf',
});
// Anti-aliasing pref: 'off' | 'bg' (2× background only) | 'full' (2× whole frame) | 'pixel' (1× look, soft pixel edges). Older builds stored a
// boolean (true = full, false = off); ssaaSoftness is 0..1 (1 = full box resolve, 0 = crisp pick).
const SSAA_MODES = ['off', 'bg', 'full', 'pixel'];
export const normalizeSsaa = (v) => (v === false ? 'off' : SSAA_MODES.includes(v) ? v : 'full');
export const normalizeSoftness = (v) => (v == null || !Number.isFinite(Number(v)) ? 1 : Math.min(1, Math.max(0, Number(v))));
// Resolution pref: pixels per logical café pixel (1 | 2 | 4). Canvas size on screen never changes.
export const RESOLUTIONS = [1, 2, 4];
export const normalizeResolution = (v) => {
  const n = Number(v);
  return RESOLUTIONS.includes(n) ? n : 1;
};
export const normalizePixelEdge = (v) => (v == null || !Number.isFinite(Number(v)) ? 1 : Math.min(1, Math.max(0, Number(v))));
const normalizeUnit = (v) => (v == null || !Number.isFinite(Number(v)) ? 0 : Math.min(1, Math.max(0, Number(v))));
const normalizePrefs = (p) => ({
  ...p, ssaa: normalizeSsaa(p.ssaa), ssaaSoftness: normalizeSoftness(p.ssaaSoftness), resolution: normalizeResolution(p.resolution),
  pixelEdge: normalizePixelEdge(p.pixelEdge),
  styleOutline: normalizeUnit(p.styleOutline), styleLight: normalizeUnit(p.styleLight), styleGrade: normalizeUnit(p.styleGrade), styleSurface: normalizeUnit(p.styleSurface), density: Number(p.density) === 2 ? 2 : 1,
});
const TERMINAL_EVENT_TYPES = new Set(['complete', 'clarification', 'truncated', 'error']);

const safeStore = (kind) => {
  try { return globalThis[kind] || null; } catch { return null; }
};

export function createCafeCoordinator({
  api = realApi,
  createCafeEngine = realCreateEngine,
  storage = safeStore('localStorage'),
  sessionStore = safeStore('sessionStorage'),
  runsLimit = 50,
} = {}) {
  // ── state ────────────────────────────────────────────────────────────
  let engine = null;
  let mountCount = 0;
  let initPromise = null;
  let paused = false;
  let runs = [];
  let models = [];
  let activeRunUuid = null;
  let activeTab = 'chat';
  let selectedPlanterSlot = null;
  let pendingLinks = [];          // linked_run_uuids queued for a brand-new chat
  let chatTab = null;             // registered by chatTab.js: { onStreamEvent(evt) }
  let prefs = loadPrefs();

  // Strict SSE guard: streamToken increases on EVERY close/open; a callback is
  // honoured only while its captured token still equals the current one.
  let streamToken = 0;
  let activeStreamUnsub = null;
  const seenLines = new Map();    // runUuid -> non-terminal lines already processed (replay skip)

  let modelPoll = null;
  const startModelPoll = () => {
    if (modelPoll) return;
    modelPoll = setInterval(() => { refreshModels().catch(() => {}); }, 15000);
    if (modelPoll && typeof modelPoll.unref === 'function') modelPoll.unref();   // Node (tests) only
  };
  const stopModelPoll = () => { if (modelPoll) { clearInterval(modelPoll); modelPoll = null; } };

  const listeners = new Map();
  const on = (topic, fn) => {
    if (!listeners.has(topic)) listeners.set(topic, new Set());
    listeners.get(topic).add(fn);
    return () => listeners.get(topic)?.delete(fn);
  };
  const emit = (topic, payload) => {
    (listeners.get(topic) || []).forEach((fn) => { try { fn(payload); } catch (err) { console.error(`cafeView listener (${topic})`, err); } });
  };

  // ── prefs ────────────────────────────────────────────────────────────
  function loadPrefs() {
    try {
      const raw = storage && storage.getItem(PREFS_KEY);
      return normalizePrefs({ ...DEFAULT_PREFS, ...(raw ? JSON.parse(raw) : {}) });
    } catch { return { ...DEFAULT_PREFS }; }
  }
  function savePrefs() {
    try { storage && storage.setItem(PREFS_KEY, JSON.stringify(prefs)); } catch { /* quota / private mode */ }
  }
  function applyPrefs() {
    if (!engine) return;
    // ssaa: 'off' | 'bg' | 'full' (legacy stored booleans still work); ssaaSoftness: 0..1; outScale: 1 | 2 | 4
    engine.setOptions({ glow: prefs.glow, chatLinks: prefs.chatLinks, ssaa: prefs.ssaa, ssaaSoftness: prefs.ssaaSoftness, outScale: prefs.resolution, pixelEdge: prefs.pixelEdge,
      styleOutline: prefs.styleOutline, styleLight: prefs.styleLight, styleGrade: prefs.styleGrade, styleSurface: prefs.styleSurface, density: prefs.density, season: prefs.season });
    engine.setCatAppearance({ coat: prefs.coat, style: prefs.style });
    const sprite = loadSprite();
    if (sprite) engine.setCatAppearance({ customSprite: sprite });
  }
  function setPrefs(patch) {
    prefs = normalizePrefs({ ...prefs, ...patch });
    savePrefs();
    applyPrefs();
    emit('prefs', prefs);
  }
  function loadSprite() {
    try { const raw = sessionStore && sessionStore.getItem(SPRITE_KEY); return raw ? JSON.parse(raw) : null; } catch { return null; }
  }
  function setCustomSprite(sprite) {
    try {
      if (sprite) sessionStore && sessionStore.setItem(SPRITE_KEY, JSON.stringify(sprite));
      else sessionStore && sessionStore.removeItem(SPRITE_KEY);
    } catch { /* session-only; fine if it doesn't stick */ }
    engine && engine.setCatAppearance({ customSprite: sprite || null });
    emit('prefs', prefs);
  }

  // ── data ─────────────────────────────────────────────────────────────
  async function refreshRuns() {
    runs = normalizeRuns(await api.listRuns(runsLimit));
    engine && engine.setChats(runs, activeRunUuid);
    emit('runs', runs);
    return runs;
  }
  async function refreshModels() {
    const res = await api.listModels();
    models = Array.isArray(res) ? res : [];
    engine && engine.setModels(models);
    emit('models', models);
    return models;
  }
  const refreshAll = () => Promise.allSettled([refreshRuns(), refreshModels()]).then((rs) => {
    rs.forEach((r) => { if (r.status === 'rejected') emit('error', r.reason); });
    return rs;
  });
  /** Tabs call this after Load/Unload so the planters match without a refetch. */
  function setModels(updated) {
    models = Array.isArray(updated) ? updated : models;
    engine && engine.setModels(models);
    emit('models', models);
  }

  // ── SSE guard ────────────────────────────────────────────────────────
  function closeStream() {
    streamToken += 1;                                   // invalidate in-flight callbacks first
    const unsub = activeStreamUnsub;
    activeStreamUnsub = null;
    if (unsub) { try { unsub(); } catch { /* already closed */ } }
  }

  function openStream(runUuid) {
    closeStream();                                      // never two streams
    const token = streamToken;
    let skip = seenLines.get(runUuid) || 0;             // stream.py replays the whole log on connect
    activeStreamUnsub = api.subscribeRunStream(runUuid, {
      onEvent: (parsed, raw) => {
        if (token !== streamToken) return;              // stale: a newer select/pause/unmount happened
        const evt = parsed != null ? parsed : raw;
        const type = parsed && typeof parsed.type === 'string' ? parsed.type.toLowerCase() : null;
        const terminal = !!type && TERMINAL_EVENT_TYPES.has(type);
        if (!terminal) {
          if (skip > 0) { skip -= 1; return; }          // already shown before pause/reselect
          seenLines.set(runUuid, (seenLines.get(runUuid) || 0) + 1);
        }
        engine && engine.onStageEvent(evt);
        chatTab && chatTab.onStreamEvent && chatTab.onStreamEvent(evt);
        emit('stream', evt);
        if (terminal) refreshRuns().catch((err) => emit('error', err));
      },
      onError: (err) => { if (token === streamToken) emit('error', err); },
    });
  }

  function shouldStream(runUuid) {
    const run = runs.find((r) => r.run_uuid === runUuid);
    return !!run && !!run.status && !isTerminalStatus(run.status);
  }

  // ── selection ────────────────────────────────────────────────────────
  /** Select a chat. opts.stream forces a subscription (a run we just started). */
  function selectRun(runUuid, opts = {}) {
    closeStream();                                      // spec: unsubscribe BEFORE anything else
    activeRunUuid = runUuid || null;
    engine && engine.setChats(runs, activeRunUuid);
    emit('activeRun', activeRunUuid);
    if (activeRunUuid && (opts.stream || shouldStream(activeRunUuid))) openStream(activeRunUuid);
  }
  function newChat() {
    pendingLinks = [];
    emit('pending', pendingLinks);
    selectRun(null);
    setTab('chat');
  }

  function setTab(tab) {
    if (!CAFE_TABS.includes(tab) || tab === activeTab) return;
    activeTab = tab;
    emit('tab', tab);
  }
  function applyRouteParams({ run = null, tab = null } = {}) {
    if (tab) setTab(tab);
    if (run && run !== activeRunUuid) { setTab('chat'); selectRun(run); }
  }

  // ── actions the tabs call ────────────────────────────────────────────
  async function startChat(payload) {
    const body = { ...payload };
    if (pendingLinks.length) body.linked_run_uuids = [...pendingLinks];
    const res = await api.startRun(body);
    pendingLinks = [];
    emit('pending', pendingLinks);
    await refreshRuns().catch((err) => emit('error', err));
    selectRun(res.run_uuid, { stream: true });
    return res;
  }
  async function sendFollowUp(runUuid, message, o = {}) {
    seenLines.delete(runUuid);                          // a new turn: don't skip its fresh lines
    const res = await api.sendChatMessage(
      runUuid, message, !!o.replan, o.profile || null, null, !!o.useSearch, o.humanInTheLoop !== false);
    await refreshRuns().catch((err) => emit('error', err));
    selectRun(runUuid, { stream: true });
    return res;
  }
  async function answerClarification(runUuid, answer) {
    const res = await api.clarifyRun(runUuid, answer);
    await refreshRuns().catch((err) => emit('error', err));
    selectRun(runUuid, { stream: true });
    return res;
  }
  async function retryTruncated(runUuid, cap) {
    const res = await api.retryTruncated(runUuid, cap);
    await refreshRuns().catch((err) => emit('error', err));
    selectRun(runUuid, { stream: true });
    return res;
  }
  async function branch(runUuid, { prompt, turn_seq = null, pipeline = null, linked_run_uuids = [] }) {
    const res = await api.branchRun(runUuid, { prompt, turn_seq, pipeline, linked_run_uuids });
    await refreshRuns().catch((err) => emit('error', err));
    setTab('chat');
    selectRun(res.run_uuid, { stream: true });
    return res;
  }
  async function addLink(runUuid, targetUuid, turnSeq = null) {
    const res = await api.addChatLink(runUuid, { target_run_uuid: targetUuid, turn_seq: turnSeq, link_type: 'manual' });
    await refreshRuns().catch((err) => emit('error', err));
    return res;
  }
  async function removeLink(runUuid, targetUuid) {
    const res = await api.removeChatLink(runUuid, targetUuid);
    await refreshRuns().catch((err) => emit('error', err));
    return res;
  }
  function queueLink(uuid) {
    if (uuid && !pendingLinks.includes(uuid)) { pendingLinks = [...pendingLinks, uuid]; emit('pending', pendingLinks); }
  }
  function unqueueLink(uuid) {
    pendingLinks = pendingLinks.filter((u) => u !== uuid);
    emit('pending', pendingLinks);
  }
  /** Walk the barista to the garden when a model card is focused. */
  function focusPlanter(slotIndex) {
    selectedPlanterSlot = slotIndex;
    emit('planter', { slotIndex });
    if (engine && slotIndex != null) engine.goToStation(4, `Roji Garden: planter #${slotIndex + 1}`);
  }

  // ── lifecycle ────────────────────────────────────────────────────────
  /** Mount the engine ONCE for the life of the page. Safe to call again (returns the same promise). */
  function init(canvasHost) {
    if (initPromise) return initPromise;
    engine = createCafeEngine();
    mountCount += 1;
    engine.mount(canvasHost, {
      onClickPlanter: (p) => {
        selectedPlanterSlot = p.slotIndex;
        setTab('models');
        emit('planter', p);
      },
      onClickChat: ({ runUuid }) => {
        setTab('chat');
        selectRun(runUuid);
      },
      onClickStation: (s) => emit('station', s),
      onHoverChange: (tip) => emit('hover', tip),
      onStatusChange: (msg) => emit('status', msg),
    });
    applyPrefs();
    initPromise = refreshAll();
    return initPromise;
  }

  /** Café route entered: unpause, refresh in the background, re-attach the live stream if needed. */
  function resume() {
    paused = false;
    engine && engine.setPaused(false);
    startModelPoll();
    emit('paused', false);
    emit('hidden', false);
    refreshAll().then(() => {
      if (!paused && activeRunUuid && !activeStreamUnsub && shouldStream(activeRunUuid)) openStream(activeRunUuid);
    });
  }
  /** Utility route entered, or user pressed Pause: halt RAF (bake stays warm) and drop the stream. */
  function pause() {
    paused = true;
    engine && engine.setPaused(true);
    closeStream();
    stopModelPoll();
    emit('paused', true);
    emit('hidden', true);                              // café is off-screen: tabs drop duplicate-id markup
  }
  /** Manual Pause button: halts the canvas only; the stream (and chat updates) keep running. */
  function setCanvasPaused(p) {
    engine && engine.setPaused(!!p);
    emit('paused', !!p);
  }
  function unmount() {
    closeStream();
    stopModelPoll();
    engine && engine.unmount();
    engine = null; initPromise = null;
  }

  const getState = () => ({
    mounted: !!engine, mountCount, paused, runs, models, activeRunUuid, activeTab,
    selectedPlanterSlot, pendingLinks, prefs, streamToken, hasStream: !!activeStreamUnsub,
  });

  return {
    on, init, resume, pause, setCanvasPaused, unmount, getState, applyRouteParams,
    selectRun, newChat, setTab, startChat, sendFollowUp, answerClarification, retryTruncated,
    branch, addLink, removeLink, queueLink, unqueueLink, focusPlanter,
    refreshRuns, refreshModels, setModels, setPrefs, setCustomSprite, loadSprite,
    registerChatTab: (tab) => { chatTab = tab; },
    getPrefs: () => prefs,
    getRuns: () => runs,
    getModels: () => models,
    getActiveRun: () => runs.find((r) => r.run_uuid === activeRunUuid) || null,
  };
}

// Singleton used by the app. No side effects until init() is called.
const cafeView = createCafeCoordinator();
export default cafeView;