/*
 * Kissaten Café UI — contract tests (Bot 3).
 *
 *   node --test tests/test_cafe_ui_contract.mjs
 *
 * Zero npm dependencies. Loads the REAL api.js, cafeView.js (coordinator),
 * routing.js and panelLogic.js; fakes only fetch, EventSource and cafeEngine.
 * Run from the package root so the ../static/js paths resolve.
 *
 * ── END-TO-END SMOKE CHECKLIST (manual, before merge) ─────────────────────
 *  [ ] Start the backend, open  #/  → 80/20 Kissaten layout loads and the
 *      "Chat Links" chip is NOT pressed (chatLinks defaults to false).
 *  [ ] Send a prompt → the barista cat visits stations; on a model_swap it
 *      waters the matching Roji planter; the status strip follows along.
 *  [ ] Branch the run (header "Branch Chat" or a message's "Branch") → the new
 *      chat has an EMPTY history, shows a linked-artifact pill, and a dotted
 *      arc joins the two seated mini cats when either is selected.
 *  [ ] Click "Pipeline Editor" → café pauses cleanly (canvas stays on screen
 *      behind nothing; no flicker). Click "← Back to Kissaten Café" → instant
 *      resume, NO duplicate stage lines in the chat or repeated cat walks.
 *  [ ] Click a planter → Models tab opens with that card highlighted; click an
 *      empty planter → "available model slot" notice. With >10 models the
 *      "Showing 10 of N" notice appears and models #11+ are still listed.
 *  [ ] While a model load is running every Load/Unload button is disabled.
 *  [ ] Browser devtools → Network: exactly ONE open /stream/<uuid> at a time
 *      while switching chats rapidly in the Previous tab.
 */
import test from 'node:test';
import assert from 'node:assert/strict';

// ── environment shims (api.js reads localStorage lazily) ───────────────────
const memStore = () => {
  const m = new Map();
  return {
    getItem: (k) => (m.has(k) ? m.get(k) : null),
    setItem: (k, v) => { m.set(k, String(v)); },
    removeItem: (k) => { m.delete(k); },
    _map: m,
  };
};
globalThis.localStorage = memStore();
globalThis.sessionStorage = memStore();
const BASE = 'http://localhost:8000';

const api = await import('../static/js/api.js');
const { createCafeCoordinator, PREFS_KEY, DEFAULT_PREFS } = await import('../static/js/views/cafeView.js');
const { parseHash, createRouteController } = await import('../static/js/routing.js');
const logic = await import('../static/js/views/cafePanel/panelLogic.js');

// ── fakes ───────────────────────────────────────────────────────────────────
function mockFetch(respond = () => ({})) {
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    calls.push({ url, method: init.method || 'GET', body: init.body ? JSON.parse(init.body) : undefined });
    return { ok: true, status: 200, statusText: 'OK', json: async () => respond(url, init) };
  };
  return calls;
}

class FakeEventSource {
  static instances = [];
  static log = [];
  static reset() { FakeEventSource.instances = []; FakeEventSource.log = []; }
  constructor(url) {
    this.url = url; this.closed = false; this.listeners = {};
    FakeEventSource.instances.push(this);
    FakeEventSource.log.push(`open:${url}`);
  }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  close() { if (!this.closed) { this.closed = true; FakeEventSource.log.push(`close:${this.url}`); } }
  // Deliberately works even after close(): a misbehaving browser/mock must not break the guard.
  push(obj) { this.onmessage && this.onmessage({ data: JSON.stringify(obj) }); }
}
globalThis.EventSource = FakeEventSource;

function fakeEngine() {
  const calls = [];
  const rec = (name) => (...args) => { calls.push([name, ...args]); };
  const e = {
    calls,
    named: (n) => calls.filter((c) => c[0] === n),
    mount: rec('mount'), unmount: rec('unmount'), setPaused: rec('setPaused'), setModels: rec('setModels'),
    setChats: rec('setChats'), onStageEvent: rec('onStageEvent'), setOptions: rec('setOptions'),
    setCatAppearance: rec('setCatAppearance'), goToStation: rec('goToStation'), getState: () => ({}),
  };
  return e;
}

const RUNS = [
  { run_uuid: 'A', status: 'running', title: 'Chat A' },
  { run_uuid: 'B', status: 'running', title: 'Chat B' },
  { run_uuid: 'C', status: 'complete', title: 'Chat C' },
];
const tick = (ms = 15) => new Promise((r) => setTimeout(r, ms));

function makeCoordinator({ apiOverrides = {}, engine = fakeEngine() } = {}) {
  const fakeApi = {
    ...api,
    listRuns: async () => RUNS,
    listModels: async () => [],
    ...apiOverrides,
  };
  let factoryCalls = 0;
  const coord = createCafeCoordinator({
    api: fakeApi,
    createCafeEngine: () => { factoryCalls += 1; return engine; },
    storage: memStore(),
    sessionStore: memStore(),
  });
  return { coord, engine, factoryCalls: () => factoryCalls };
}

// ───────────────────────────────────────────────────────────────────────────
// 1. API payload contract (shared context §3.2)
// ───────────────────────────────────────────────────────────────────────────
test('API payload contract: startRun, branchRun, addChatLink, removeChatLink', async () => {
  const calls = mockFetch((url) => ({ ok: true, url }));

  await api.startRun({
    prompt: 'hello', linked_run_uuids: ['L1', 'L2'], branch_from_run_uuid: 'P', branch_from_turn_seq: 2,
  });
  assert.deepEqual(calls.at(-1), {
    url: `${BASE}/run`, method: 'POST',
    body: { prompt: 'hello', linked_run_uuids: ['L1', 'L2'], branch_from_run_uuid: 'P', branch_from_turn_seq: 2 },
  });

  await api.startRun({ prompt: 'plain' });   // backward compatible: new fields simply absent
  assert.deepEqual(calls.at(-1).body, { prompt: 'plain' });

  await api.branchRun('SRC', { prompt: 'fork' });
  assert.deepEqual(calls.at(-1), {
    url: `${BASE}/run/SRC/branch`, method: 'POST',
    body: { prompt: 'fork', turn_seq: null, pipeline: null, linked_run_uuids: [] },
  });
  await api.branchRun('SRC', { prompt: 'fork', turn_seq: 3, pipeline: 'mine', linked_run_uuids: ['X'] });
  assert.deepEqual(calls.at(-1).body, { prompt: 'fork', turn_seq: 3, pipeline: 'mine', linked_run_uuids: ['X'] });

  await api.addChatLink('A', { target_run_uuid: 'B' });
  assert.deepEqual(calls.at(-1), {
    url: `${BASE}/chat/A/links`, method: 'POST',
    body: { target_run_uuid: 'B', turn_seq: null, link_type: 'manual' },
  });
  await api.addChatLink('A', { target_run_uuid: 'B', turn_seq: 2, link_type: 'branch' });
  assert.deepEqual(calls.at(-1).body, { target_run_uuid: 'B', turn_seq: 2, link_type: 'branch' });

  await api.removeChatLink('A', 'B');
  assert.deepEqual(calls.at(-1), { url: `${BASE}/chat/A/links/B`, method: 'DELETE', body: undefined });
});

// ───────────────────────────────────────────────────────────────────────────
// 2. SSE single-subscription guard
// ───────────────────────────────────────────────────────────────────────────
test('SSE guard: selectRun(A) -> selectRun(B) closes A before opening B; stale A events are ignored', async (t) => {
  FakeEventSource.reset();
  const { coord, engine } = makeCoordinator();
  t.after(() => coord.unmount());
  await coord.init({});

  coord.selectRun('A');
  coord.selectRun('B');

  assert.deepEqual(FakeEventSource.log, [
    `open:${BASE}/stream/A`, `close:${BASE}/stream/A`, `open:${BASE}/stream/B`,
  ]);
  const [esA, esB] = FakeEventSource.instances;

  esA.push({ stage: 'plan', model: 'stale' });           // late event from the closed stream
  assert.equal(engine.named('onStageEvent').length, 0, 'stale event must not reach cafeEngine');

  esB.push({ stage: 'draft', model: 'fresh' });
  assert.equal(engine.named('onStageEvent').length, 1);
  assert.equal(engine.named('onStageEvent')[0][1].model, 'fresh');
});

test('SSE guard: the token check holds even when the transport ignores close()', async (t) => {
  const handlersByRun = {};
  const rogueApi = { subscribeRunStream: (uuid, h) => { handlersByRun[uuid] = h; return () => {}; } };
  const { coord, engine } = makeCoordinator({ apiOverrides: rogueApi });
  t.after(() => coord.unmount());
  await coord.init({});

  coord.selectRun('A');
  coord.selectRun('B');
  handlersByRun.A.onEvent({ stage: 'plan' }, '{"stage":"plan"}');
  assert.equal(engine.named('onStageEvent').length, 0);
  handlersByRun.B.onEvent({ stage: 'plan' }, '{"stage":"plan"}');
  assert.equal(engine.named('onStageEvent').length, 1);

  coord.pause();                                          // pause also invalidates the live stream
  handlersByRun.B.onEvent({ stage: 'draft' }, '{"stage":"draft"}');
  assert.equal(engine.named('onStageEvent').length, 1);
});

test('SSE guard: a terminal event is delivered, then the stream closes (no auto-reconnect replay)', async (t) => {
  FakeEventSource.reset();
  const { coord, engine } = makeCoordinator();
  t.after(() => coord.unmount());
  await coord.init({});
  coord.selectRun('A');
  FakeEventSource.instances[0].push({ type: 'complete', status: 'complete' });
  assert.equal(engine.named('onStageEvent').length, 1);
  assert.ok(FakeEventSource.instances[0].closed);
});

test('resume re-attaches the live stream without duplicating lines already shown', async (t) => {
  FakeEventSource.reset();
  const { coord, engine } = makeCoordinator();
  t.after(() => coord.unmount());
  await coord.init({});
  coord.selectRun('A');
  FakeEventSource.instances[0].push({ stage: 'classify' });
  FakeEventSource.instances[0].push({ stage: 'plan' });
  assert.equal(engine.named('onStageEvent').length, 2);

  coord.pause();
  coord.resume();
  await tick();
  assert.equal(FakeEventSource.instances.length, 2, 'one new subscription after resume');
  const replay = FakeEventSource.instances[1];
  replay.push({ stage: 'classify' });                     // server replays the whole log...
  replay.push({ stage: 'plan' });
  assert.equal(engine.named('onStageEvent').length, 2, 'replayed lines are skipped');
  replay.push({ stage: 'draft' });                        // ...then new work arrives
  assert.equal(engine.named('onStageEvent').length, 3);
});

// ───────────────────────────────────────────────────────────────────────────
// 3. Option A route pause / resume
// ───────────────────────────────────────────────────────────────────────────
test('Option A routing: #/cafe -> #/pipelines -> #/cafe pauses then resumes; engine mounts once', async (t) => {
  const { coord, engine, factoryCalls } = makeCoordinator();
  t.after(() => coord.unmount());
  await coord.init({});

  const shown = [];
  const lifecycle = [];
  const controller = createRouteController({
    cafe: coord,
    ui: {
      showCafe: () => shown.push('cafe'),
      showUtility: (title) => shown.push(`utility:${title}`),
      getUtilityRoot: () => ({ id: 'utility-view-root' }),
    },
    views: {
      runs: { mount: () => lifecycle.push('runs.mount'), unmount: () => lifecycle.push('runs.unmount') },
      pipelines: {
        mount: (root, params) => lifecycle.push(`pipelines.mount:${JSON.stringify(params)}`),
        unmount: () => lifecycle.push('pipelines.unmount'),
      },
    },
  });

  controller.handle('#/cafe');
  controller.handle('#/pipelines');
  controller.handle('#/cafe');

  assert.deepEqual(engine.named('setPaused').map((c) => c[1]), [false, true, false]);
  assert.equal(engine.named('mount').length, 1, 'cafeEngine.mount() exactly once');
  assert.equal(factoryCalls(), 1, 'one engine instance for the page');
  assert.equal(engine.named('unmount').length, 0, 'navigation never unmounts the engine');
  assert.deepEqual(shown, ['cafe', 'utility:Pipeline editor', 'cafe']);
  assert.deepEqual(lifecycle, ['pipelines.mount:{}', 'pipelines.unmount']);
});

test('route table: Option A routes, legacy aliases and chat deep links', () => {
  assert.deepEqual(parseHash(''), { kind: 'cafe', view: null, title: 'Kissaten Café', params: { run: null, tab: null } });
  assert.equal(parseHash('#/').kind, 'cafe');
  assert.deepEqual(parseHash('#/cafe?run=abc&tab=models').params, { run: 'abc', tab: 'models' });
  assert.equal(parseHash('#/cafe?tab=bogus').params.tab, null);
  assert.deepEqual(parseHash('#/runs/abc').params, { run: 'abc', tab: null });
  assert.equal(parseHash('#/runs/abc').kind, 'cafe');
  assert.deepEqual(parseHash('#/runs/abc/inspect'), {
    kind: 'utility', view: 'runDetail', title: 'Run inspector', params: { runUuid: 'abc' },
  });
  assert.equal(parseHash('#/pipelines').view, 'pipelines');
  assert.deepEqual(parseHash('#/pipelines/my%20flow').params, { name: 'my flow' });
  assert.deepEqual(parseHash('#/pipelines/new').params, { name: null });
  assert.equal(parseHash('#/lessons').view, 'lessons');
  for (const legacy of ['runs', 'models', 'settings']) assert.equal(parseHash(`#/${legacy}`).view, legacy);
  assert.equal(parseHash('#/nonsense').kind, 'cafe');
});

test('route params select the chat and tab without remounting', async (t) => {
  FakeEventSource.reset();
  const { coord, engine } = makeCoordinator();
  t.after(() => coord.unmount());
  await coord.init({});
  await tick();
  coord.applyRouteParams({ run: 'C', tab: 'models' });
  const s = coord.getState();
  assert.equal(s.activeRunUuid, 'C');
  assert.equal(s.activeTab, 'chat');                      // opening a chat wins over the tab hint
  assert.equal(engine.named('mount').length, 1);
});

// ───────────────────────────────────────────────────────────────────────────
// 4. 10-model garden cap notice + single-GPU busy lock
// ───────────────────────────────────────────────────────────────────────────
const makeModels = (n) => Array.from({ length: n }, (_, i) => ({
  id: `m${i + 1}`, name: i === 3 ? null : `Model ${i + 1}`,
  status: i === 0 ? 'loaded' : 'unloaded', is_hot: i === 0, roles: i === 0 ? ['plan', 'draft'] : [],
}));

test('modelsTab: 12 models -> "Showing 10 of 12" notice, #11+ still listed, busy locks every button', () => {
  const view = logic.buildModelsView(makeModels(12), { busy: true });
  assert.equal(view.notice, 'Showing 10 of 12 configured models in Roji Garden');
  const html = logic.renderModelsHtml(view);

  assert.ok(html.includes('Showing 10 of 12 configured models in Roji Garden'));
  assert.equal((html.match(/data-model-card=/g) || []).length, 12, 'no model becomes unreachable');
  assert.equal((html.match(/planter-badge/g) || []).length, 10, 'only the first 10 get planter badges');
  assert.ok(html.includes('Planter #1<') && html.includes('Planter #10<') && !html.includes('Planter #11'));
  assert.ok(html.includes('data-model-card="m11"') && html.includes('data-model-card="m12"'));

  const buttons = html.match(/<button[^>]*data-(?:load|unload)="[^"]*"[^>]*>/g) || [];
  assert.equal(buttons.length, 24);
  assert.ok(buttons.every((b) => /\sdisabled(\s|>)/.test(b)), 'busy: every Load/Unload is disabled');
});

test('modelsTab: idle state enables only the valid action per model; no notice at <=10 models', () => {
  const idle = logic.buildModelsView(makeModels(12), { busy: false });
  const [hot, cold] = idle.cards;
  assert.equal(hot.loadDisabled, true);
  assert.equal(hot.unloadDisabled, false);
  assert.equal(cold.loadDisabled, false);
  assert.equal(cold.unloadDisabled, true);
  assert.equal(logic.buildModelsView(makeModels(10)).notice, null);
  assert.equal(logic.renderModelsHtml(logic.buildModelsView(makeModels(3))).includes('Showing 10 of'), false);
  assert.equal(logic.buildModelsView(makeModels(3)).emptySlots, 7);
  // name may be null (models.py): falls back to the id
  assert.equal(logic.modelName(makeModels(4)[3]), 'm4');
});

test('modelsTab: clicking an empty planter explains the available slot', () => {
  const view = logic.buildModelsView(makeModels(3), { selectedSlot: 6 });
  assert.equal(view.selectedEmptySlot, 6);
  assert.ok(logic.renderModelsHtml(view).includes('Planter #7 is an available model slot'));
});

// ───────────────────────────────────────────────────────────────────────────
// 5. Defensive data handling + prefs
// ───────────────────────────────────────────────────────────────────────────
test('runs without linked_runs never crash; counts and turn_seq helpers', () => {
  assert.deepEqual(logic.linkedRunsOf({ run_uuid: 'x' }), []);
  assert.deepEqual(logic.linkedRunsOf(null), []);
  const runs = logic.normalizeRuns([{ run_uuid: 'a' }, { nope: 1 }, { run_uuid: 'b', parent_run_uuid: 'a', linked_runs: [{ run_uuid: 'a', link_type: 'branch' }] }]);
  assert.equal(runs.length, 2);
  assert.ok(runs.every((r) => Array.isArray(r.linked_runs)));
  assert.deepEqual(logic.runCounts(runs[0], runs), { links: 0, branches: 1, parent: null });

  const msgs = [
    { role: 'user', seq: 0 }, { role: 'assistant', seq: 1 },
    { role: 'user', seq: 2 }, { role: 'assistant', seq: 3 },
    { role: 'user', seq: 4 }, { role: 'assistant', seq: 5 },
  ];
  assert.equal(logic.turnSeqForMessage(msgs, 1), 1);       // original run's output
  assert.equal(logic.turnSeqForMessage(msgs, 3), 2);       // first follow-up = turns/2
  assert.equal(logic.turnSeqForMessage(msgs, 5), null);    // newest answer = latest artifacts
  assert.equal(logic.turnSeqForMessage(msgs, 0), undefined);
});

test('café prefs: chatLinks defaults to false, persisted under kissaten_cafe_prefs_v1 and pushed to the engine', async (t) => {
  assert.equal(PREFS_KEY, 'kissaten_cafe_prefs_v1');
  assert.equal(DEFAULT_PREFS.chatLinks, false);
  const { coord, engine } = makeCoordinator();
  t.after(() => coord.unmount());
  await coord.init({});

  assert.equal(engine.named('setOptions')[0][1].chatLinks, false, 'applied right after mount');
  coord.setPrefs({ chatLinks: true, coat: 'calico' });
  assert.equal(engine.named('setOptions').at(-1)[1].chatLinks, true);
  assert.equal(engine.named('setCatAppearance').at(-1)[1].coat, 'calico');
});

test('draft chat: queued links ride along on startChat as linked_run_uuids', async (t) => {
  FakeEventSource.reset();
  let sent = null;
  const { coord } = makeCoordinator({
    apiOverrides: { startRun: async (p) => { sent = p; return { run_uuid: 'NEW' }; } },
  });
  t.after(() => coord.unmount());
  await coord.init({});
  coord.queueLink('A');
  coord.queueLink('A');                                    // de-duplicated
  coord.queueLink('B');
  await coord.startChat({ prompt: 'hi' });
  assert.deepEqual(sent, { prompt: 'hi', linked_run_uuids: ['A', 'B'] });
  assert.equal(coord.getState().activeRunUuid, 'NEW');
  assert.deepEqual(coord.getState().pendingLinks, []);
  assert.equal(FakeEventSource.log.at(-1), `open:${BASE}/stream/NEW`, 'a run we just started is streamed');
});