import { icon } from '../icons.js';
import { escapeHtml, titleCase, statusColor } from '../format.js';
import { toastError, toastSuccess } from '../toast.js';
import { emptyState, loadingRow } from '../components/card.js';
import { setUltraAmbient } from '../ambient.js';
import {
  getRun, getChat, sendChatMessage, clarifyRun, retryTruncated, cancelRun,
  streamUrl, ApiError,
} from '../api.js';

import { buildExchanges } from './runDetail/turns.js';
import { computeEffectiveMemory, computeEffectiveMemoryForLive } from './runDetail/stageStatus.js';
import { renderNodeRail, wireNodeRail } from './runDetail/nodeRail.js';
import {
  renderMessageList, renderComposer, wireMessageList, wireComposer, resetChatPanelState,
} from './runDetail/chatPanel.js';
import {
  renderCodeTabs, wireCodeTabs, renderArtifactsPanel, wireArtifactsPanel,
  getArtifactsPanelState, getSelectedCodeTab, setSelectedCodeTab, resetCodePanelState,
} from './runDetail/codePanel.js';
import { createScrubberState, mountScrubber } from './runDetail/scrubber.js';

// runDetail.js — the orchestrator. Thin by design: every panel above
// owns its own rendering, state, and DOM-wiring; this file's job is
// exactly four things the panels can't do for themselves —
//
//   1. The mount/unmount lifecycle the router depends on (unchanged
//      signature from the old runDetail.js, so nothing else needs to
//      change to pick this up).
//   2. Fetching GET /run + GET /chat and turning them into the
//      Exchange[] array every panel consumes (turns.js's buildExchanges),
//      rebuilding it whenever either source changes.
//   3. The SSE stream — including the live-stages handoff nodeRail.js
//      was built to expect for whichever exchange is currently in flight.
//   4. The two BLOCKING states nodeRail/chatPanel/codePanel/scrubber
//      don't handle themselves: clarification and truncation. These
//      halt the entire run until answered, so leaving them out isn't a
//      trimmed feature, it's a correctness gap — a run that hits either
//      state would otherwise show a permanently-disabled composer with
//      no way to explain why or unblock it. Attachments (add/exclude/
//      include) are NOT included here — unlike clarify/truncate they
//      don't block anything, and are a big enough surface (file upload,
//      per-attachment rows) to warrant their own pass rather than being
//      folded in as an afterthought. That's a deliberate scope cut, not
//      an oversight: the run page works fully without it, just without
//      attachment management.

const TERMINAL_STATUSES = ['complete', 'unresolvable', 'error', 'cancelled', 'interrupted'];
const LESSON_POLL_MS = 5000;

// ── Module-level state — mirrors the old file's shape closely so the
// data.* field names below read the same way to anyone who knew the
// original. ──
let root = null;
let runUuid = null;
let es = null;
let lessonPollTimer = null;
let chatLoadSeq = 0;

let data = {
  status: null, stages: [], artifacts: {}, iterations: {},
  chatArtifacts: {}, turnIterations: {}, turnStages: {},
  clarification: null, truncation: null, mode: null, profile: null,
  justAnsweredClarification: false, lastAnsweredQuestion: null,
};
let chat = { messages: [], loaded: false };
let exchanges = [];              // rebuilt by rebuildExchanges() whenever data/chat change
let liveStages = [];             // reset on every openStream() call; see module header point 3
let selectedExchangeIndex = 0;   // mirrors scrubberState.selectedIndex — kept in sync, see selectExchange()
let hasExplicitSelection = false; // false until the user (or the scrubber) actually picks an exchange —
                                   // see rebuildExchanges()'s comment for why this matters
let scrubberState = createScrubberState(1);
let scrubberCtl = null;          // mountScrubber's handle — the scrubber DOM is built once and patched, see renderScrubber()
let selectedNode = null;         // { exchange: number, node: number } — a node click in the rail; only applies while that exchange is selected
let railCollapsed = false;       // rail shows one dot per stage instead of full cards
let unwireRail = null;           // cleanup for wireNodeRail's delegated listeners (see renderNodeRailPanel)
let clarifySubmitting = false;
let truncationRetrySubmitting = false;
let truncationPreviewOpen = false;
let chatInitialScrollDone = false; // first non-empty draw always jumps to the newest message

// ── Mount / unmount ──────────────────────────────────────────────────

export function mount(el, { runUuid: uuid }) {
  root = el;
  runUuid = uuid;
  data = {
    status: null, stages: [], artifacts: {}, iterations: {},
    chatArtifacts: {}, turnIterations: {}, turnStages: {},
    clarification: null, truncation: null, mode: null, profile: null,
    justAnsweredClarification: false, lastAnsweredQuestion: null,
  };
  chat = { messages: [], loaded: false };
  exchanges = [];
  liveStages = [];
  selectedExchangeIndex = 0;
  hasExplicitSelection = false;
  scrubberState = createScrubberState(1);
  if (scrubberCtl) scrubberCtl.destroy();
  scrubberCtl = null;
  selectedNode = null;
  if (unwireRail) unwireRail();
  unwireRail = null;
  // (railCollapsed deliberately survives across runs — it's a layout preference, not run data)
  // chatLoadSeq deliberately NOT reset here — it must keep increasing
  // across mounts, otherwise a slow loadChat() from the PREVIOUS run can
  // share a sequence number with this mount's first call and overwrite
  // it with the wrong run's messages.
  clarifySubmitting = false;
  truncationRetrySubmitting = false;
  truncationPreviewOpen = false;
  chatInitialScrollDone = false;
  resetChatPanelState();
  resetCodePanelState();

  renderSkeleton();
  loadInitial();
  startLessonPolling();
}

export function unmount() {
  closeStream();
  stopLessonPolling();
  if (scrubberCtl) scrubberCtl.destroy(); // removes the window keydown listener + the body-level tooltip
  scrubberCtl = null;
  if (unwireRail) unwireRail();
  unwireRail = null;
  setUltraAmbient(false);
  root = null;
  runUuid = null;
}

function startLessonPolling() {
  stopLessonPolling();
  lessonPollTimer = setInterval(() => {
    if (!root || !runUuid) return;
    loadChat();
  }, LESSON_POLL_MS);
}
function stopLessonPolling() {
  clearInterval(lessonPollTimer);
  lessonPollTimer = null;
}
function closeStream() {
  if (es) { es.close(); es = null; }
}

// ── Data loading ─────────────────────────────────────────────────────

/** True if the view was unmounted, or re-mounted onto a different run, since `uuid` was captured. */
function isStale(uuid) {
  return !root || runUuid !== uuid;
}

async function loadInitial() {
  const uuid = runUuid;
  try {
    const r = await getRun(uuid);
    if (isStale(uuid)) return;
    applyRunDetail(r);
    rebuildExchanges();
    renderAll();
    openStream();
    await loadChat();
  } catch (err) {
    if (isStale(uuid)) return;
    const body = document.getElementById('run-body');
    if (body) body.innerHTML = emptyState({
      iconName: 'alertTriangle',
      title: "Couldn't load this run",
      sub: err instanceof ApiError ? err.message : 'It may not exist, or the API base URL is wrong.',
    });
  }
}

// Same out-of-order guard as the original — see its own comment there
// for the exact race (rapid clarify rounds, ~5 independent triggers all
// calling loadChat() with nothing serializing which resolves last).
async function loadChat() {
  const mySeq = ++chatLoadSeq;
  const uuid = runUuid;
  try {
    const c = await getChat(uuid);
    if (mySeq !== chatLoadSeq || isStale(uuid)) return;
    chat.messages = c.messages || [];
    chat.loaded = true;
    const priorExchangeCount = exchanges.length;
    const priorSelectedIndex = selectedExchangeIndex;
    rebuildExchanges();
    renderChatPanel();
    renderScrubber();
    // rebuildExchanges() can both grow the exchange count (a new chat
    // message just arrived) and move the selection (see its own comment
    // on tracking "latest" until the user picks something). Only refresh
    // the rail/code panel when one of those actually changed, not on
    // every call — this runs on every 5s lesson poll tick too, and an
    // unconditional re-render here would reset rail hover/pulse state
    // and the artifacts viewer's scroll position for no reason on ticks
    // where nothing about the exchanges themselves moved.
    if (exchanges.length !== priorExchangeCount || selectedExchangeIndex !== priorSelectedIndex) {
      renderNodeRailPanel();
      renderCodePanel();
    }
  } catch {
    if (mySeq !== chatLoadSeq || isStale(uuid)) return;
    chat.loaded = true;
    renderChatPanel();
  }
}

function applyRunDetail(r) {
  data.status = r.status;
  data.stages = r.stages || [];
  data.artifacts = r.artifacts || {};
  data.chatArtifacts = r.chat_artifacts || {};
  data.iterations = r.iterations || {};
  data.turnIterations = r.turn_iterations || {};
  data.turnStages = r.turn_stages || {}; // see runs.py's patched get_run

  // Same stale-clarification guard as the original applyRunDetail — see
  // that function's comment for the full race it closes (a slow SSE
  // reconnect or periodic refresh landing between "user answered" and
  // "server actually reports it," re-showing an already-answered question).
  const incomingQuestion = r.clarification && r.clarification.question;
  const isStaleSameQuestion =
    data.justAnsweredClarification &&
    r.status === 'waiting_for_clarification' &&
    (!incomingQuestion || incomingQuestion === data.lastAnsweredQuestion);

  if (isStaleSameQuestion) {
    data.clarification = null;
  } else {
    data.justAnsweredClarification = false;
    data.clarification = r.clarification || null;
  }
  data.truncation = r.truncation || null;

  if (r.artifacts && r.artifacts.run) {
    data.mode = r.artifacts.run.mode || data.mode;
    data.profile = r.artifacts.run.profile || data.profile;
  }
  setUltraAmbient(data.profile === 'ultra' || isUltraRun());
}

function isUltraRun() {
  return data.stages.some((s) => s.stage === 'model_swap') || data.profile === 'ultra';
}

/**
 * Re-derive the Exchange[] array from the latest data/chat, and keep
 * every panel's selection state valid against the new length — e.g. a
 * deleted message can shrink exchanges, and a stale selectedIndex would
 * otherwise point past the end or land on the wrong exchange.
 *
 * Until the user (or the scrubber) has explicitly picked an exchange,
 * selection tracks the LATEST one as new turns arrive — matching
 * scrubber.js's own createScrubberState default (`exchangeCount - 1`).
 * That default can't be applied at mount() time (exchanges doesn't exist
 * yet), so it has to be re-applied here on every rebuild instead of
 * merely clamping the old index — otherwise a fresh mount would stay
 * pinned at index 0 forever, never following the conversation to its
 * newest turn the way the scrubber was designed to.
 */
function rebuildExchanges() {
  // turns.js's buildExchanges expects the raw API response's snake_case
  // field names (run.turn_stages, run.chat_artifacts, run.turn_iterations)
  // — data's own fields are deliberately camelCase, mirroring the old
  // file's data.chatArtifacts/data.turnIterations convention, so this
  // small adapter bridges the two rather than renaming data's fields
  // throughout the whole orchestrator just for this one call.
  exchanges = buildExchanges({
    stages: data.stages,
    artifacts: data.artifacts,
    iterations: data.iterations,
    chat_artifacts: data.chatArtifacts,
    turn_iterations: data.turnIterations,
    turn_stages: data.turnStages,
  }, chat);
  if (!hasExplicitSelection) {
    selectedExchangeIndex = exchanges.length - 1;
  } else if (selectedExchangeIndex >= exchanges.length) {
    selectedExchangeIndex = exchanges.length - 1;
  }
  scrubberState.selectedIndex = Math.max(0, Math.min(selectedExchangeIndex, exchanges.length - 1));
  selectedExchangeIndex = scrubberState.selectedIndex;
}

function selectedExchange() {
  return exchanges[selectedExchangeIndex] || exchanges[0];
}

function isSelectedExchangeLive() {
  return selectedExchangeIndex === exchanges.length - 1 && !TERMINAL_STATUSES.includes(data.status);
}

// ── SSE ──────────────────────────────────────────────────────────────

function openStream() {
  closeStream();
  // Guard against being called after unmount (e.g. an in-flight
  // clarify/retry submit resolving late) — would otherwise open an
  // EventSource nothing ever closes.
  if (!root || !runUuid) return;
  if (TERMINAL_STATUSES.includes(data.status)) return;

  // Reconnecting replays stages.log from the start (per the API
  // contract), so the live buffer resets on every (re)connection —
  // exactly like the original's data.stages reset, just renamed since
  // liveStages is now an overlay on top of exchanges rather than the
  // only copy of stage history.
  liveStages = [];
  renderNodeRailPanel();

  es = new EventSource(streamUrl(runUuid));
  es.onmessage = (evt) => {
    let payload;
    try { payload = JSON.parse(evt.data); } catch { return; }

    if (payload.type === 'clarification') {
      // Same replay-dedup guard as the original — see openStream()'s
      // comment there for why the raw event can't be trusted as-is.
      if (payload.question === data.lastAnsweredQuestion) return;
      data.justAnsweredClarification = false;
      data.status = 'waiting_for_clarification';
      data.clarification = { question: payload.question };
      renderStatusBadge();
      renderClarification();
      renderChatPanel(); // input-gating depends on status
      closeStream();
      loadChat();
      return;
    }
    if (payload.type === 'truncated') {
      data.status = 'waiting_for_truncation_retry';
      data.truncation = {
        stage: payload.stage, node: payload.node, cap: payload.cap,
        tokens_out: payload.tokens_out, thinking_block: payload.thinking_block,
        partial_answer: payload.partial_answer,
      };
      renderStatusBadge();
      renderTruncation();
      renderChatPanel();
      closeStream();
      loadChat();
      return;
    }
    if (payload.type === 'complete') {
      data.status = payload.status;
      closeStream();
      renderStatusBadge();
      refreshArtifacts();
      loadChat();
      return;
    }
    if (payload.type === 'error') {
      toastError(payload.message || 'Stream error.');
      return;
    }
    // A stage-log entry for whichever turn is currently active.
    liveStages.push(payload);
    renderNodeRailPanel();
    renderScrubber(); // the in-flight exchange's ticks grow as stages arrive, same as its rail nodes
  };

  es.onerror = () => {
    if (!es) return; // already closed deliberately elsewhere
    es.close();
    es = null;
    setTimeout(() => {
      if (!root || !runUuid) return;
      openStream();
    }, 1500);
  };
}

async function refreshArtifacts() {
  const uuid = runUuid;
  try {
    const r = await getRun(uuid);
    if (isStale(uuid)) return;
    applyRunDetail(r);
    rebuildExchanges();
    renderStatusBadge();
    renderNodeRailPanel();
    renderCodePanel();
    renderScrubber();
    renderClarification();
    renderTruncation();
    renderChatPanel();
  } catch {
    // keep whatever was already rendered
  }
}

// ── Skeleton ─────────────────────────────────────────────────────────

function renderSkeleton() {
  // Header (back button / uuid / status badge / Cancel) is restored from
  // the old renderSkeleton verbatim — the first cut of this file dropped
  // it, which silently removed the Cancel button and status badge
  // (renderStatusBadge no-ops when #run-subtitle/#run-header-actions
  // are missing) and the #run-body target the load-error path writes to.
  //
  // Everything below the header lives in .run-detail's flex column so
  // the 3-pane grid can take "whatever height is left" after the
  // clarify/truncate banners and the scrubber, instead of guessing a
  // fixed height for them.
  root.innerHTML = `
    <div class="run-detail">
      <div class="run-detail-head">
        <button class="btn-ghost" id="back-btn" style="width:fit-content;">${icon('arrowLeft')} All runs</button>
        <div class="view-header">
          <div>
            <h1 class="mono" style="font-size:16px;">${escapeHtml(runUuid)}</h1>
            <div class="view-desc" id="run-subtitle">Loading…</div>
          </div>
          <div style="display:flex;align-items:center;gap:10px;" id="run-header-actions"></div>
        </div>
      </div>
      <div id="run-body" class="run-detail-body">
        <div id="run-loading">${loadingRow('Loading run…')}</div>
        <div id="clarify-mount"></div>
        <div id="truncate-mount"></div>
        <div id="scrubber-mount"></div>
        <div id="grid" class="run-detail-grid">
          <aside id="node-rail-mount"></aside>
          <section id="chat-mount">
            <div id="chat-messages-mount"></div>
            <div id="chat-composer-mount"></div>
          </section>
          <section id="code-mount">
            <div class="code-panel-section">
              <div class="code-panel-section-head">Output</div>
              <div id="code-tabs-mount"></div>
            </div>
            <div class="code-panel-section" id="artifacts-section">
              <div class="code-panel-section-head">Artifacts &amp; metadata</div>
              <div id="artifacts-mount"></div>
            </div>
          </section>
        </div>
      </div>
    </div>
  `;
  document.getElementById('back-btn').addEventListener('click', () => { location.hash = '#/runs'; });
}

// ── Top-level render dispatch ───────────────────────────────────────

function renderAll() {
  const loading = document.getElementById('run-loading');
  if (loading) loading.remove();
  renderStatusBadge();
  renderClarification();
  renderTruncation();
  renderScrubber();
  renderNodeRailPanel();
  renderCodePanel();
  renderChatPanel();
}

function renderStatusBadge() {
  const sub = document.getElementById('run-subtitle');
  const actions = document.getElementById('run-header-actions');
  if (!sub || !actions) return;
  const color = statusColor(data.status);
  sub.innerHTML = `<span class="badge ${color}">${escapeHtml(titleCase(data.status || 'unknown'))}</span>`;

  const cancellable = ['running', 'pending', 'waiting_for_clarification', 'waiting_for_truncation_retry'].includes(data.status);
  actions.innerHTML = cancellable
    ? `<button class="btn-pill red" id="cancel-btn">${icon('x')} Cancel run</button>`
    : '';
  const cancelBtn = document.getElementById('cancel-btn');
  if (cancelBtn) {
    cancelBtn.addEventListener('click', async () => {
      cancelBtn.disabled = true;
      try {
        await cancelRun(runUuid);
        toastSuccess('Cancel requested — the current model call will finish first.');
      } catch (err) {
        toastError(err instanceof ApiError ? err.message : 'Could not cancel.');
        cancelBtn.disabled = false;
      }
    });
  }
}

// ── Clarification / truncation — ported near-verbatim from the old
// renderClarification/onClarifySubmit/renderTruncation/
// onTruncationRetrySubmit. Same markup, same race-condition guards;
// only DOM ids and the post-submit refresh calls changed to match this
// file's render function names. ──

function renderClarification() {
  const mount_ = document.getElementById('clarify-mount');
  if (!mount_) return;
  if (data.status !== 'waiting_for_clarification' || !data.clarification) {
    mount_.innerHTML = '';
    return;
  }
  mount_.innerHTML = `
    <div class="clarify-card">
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="badge purple">Needs your input</span>
      </div>
      <div class="clarify-question">${escapeHtml(data.clarification.question)}</div>
      <form class="clarify-form" id="clarify-form">
        <textarea class="textarea-input" id="clarify-answer" placeholder="Your answer…" required></textarea>
        <button type="submit" class="btn btn-primary" id="clarify-submit">Answer</button>
      </form>
    </div>
  `;
  document.getElementById('clarify-form').addEventListener('submit', onClarifySubmit);
}

async function onClarifySubmit(e) {
  e.preventDefault();
  if (clarifySubmitting) return;
  const answer = document.getElementById('clarify-answer').value.trim();
  if (!answer) return;
  clarifySubmitting = true;
  const btn = document.getElementById('clarify-submit');
  btn.disabled = true;
  btn.textContent = 'Sending…';
  try {
    await clarifyRun(runUuid, answer);
    data.status = 'running';
    data.lastAnsweredQuestion = data.clarification && data.clarification.question;
    data.clarification = null;
    data.justAnsweredClarification = true;
    toastSuccess('Answer sent — run resumed.');
    renderStatusBadge();
    renderClarification();
    renderChatPanel();
    openStream();
  } catch (err) {
    toastError(err instanceof ApiError ? err.message : 'Could not send answer.');
    btn.disabled = false;
    btn.textContent = 'Answer';
  } finally {
    clarifySubmitting = false;
  }
}

function renderTruncation() {
  const mount_ = document.getElementById('truncate-mount');
  if (!mount_) return;
  if (data.status !== 'waiting_for_truncation_retry' || !data.truncation) {
    mount_.innerHTML = '';
    return;
  }
  const t = data.truncation;
  const preview = (t.thinking_block || t.partial_answer || '').trim();
  const previewLabel = t.thinking_block ? 'What it was thinking' : 'Partial output';
  const suggestedCap = Math.max((Number(t.cap) || 0) * 2, (Number(t.cap) || 0) + 256, 512);
  mount_.innerHTML = `
    <div class="clarify-card">
      <div style="display:flex;align-items:center;gap:8px;">
        <span class="badge orange">Hit token limit</span>
        <span style="opacity:0.7;font-size:13px;">during "${escapeHtml(t.stage || 'unknown')}"</span>
      </div>
      <div class="clarify-question">
        Generated ${escapeHtml(String(t.tokens_out ?? '?'))} tokens and hit the cap
        (${escapeHtml(String(t.cap ?? '?'))}) before finishing.
      </div>
      ${preview ? `
        <div class="artifact-block">
          <button type="button" class="artifact-block-head" id="truncation-preview-toggle" aria-expanded="${truncationPreviewOpen}">
            <span>${escapeHtml(previewLabel)}<span class="mono" style="color:var(--text-disabled);font-weight:400;margin-left:8px;font-size:10.5px;">${preview.length.toLocaleString()} chars</span></span>
            ${icon('chevronRight', 'chev')}
          </button>
          ${truncationPreviewOpen ? `<div class="artifact-block-body">${escapeHtml(preview)}</div>` : ''}
        </div>
      ` : `
        <div style="opacity:0.7;font-size:13px;">No partial content was recovered.</div>
      `}
      <form class="clarify-form" id="truncate-form">
        <label for="truncate-cap" style="font-size:13px;opacity:0.8;">New token limit for this stage</label>
        <input type="number" class="text-input" id="truncate-cap" min="1" step="1" value="${suggestedCap}" required />
        <button type="submit" class="btn btn-primary" id="truncate-submit">Retry with higher limit</button>
      </form>
    </div>
  `;
  const previewToggle = document.getElementById('truncation-preview-toggle');
  if (previewToggle) {
    previewToggle.addEventListener('click', () => {
      truncationPreviewOpen = !truncationPreviewOpen;
      renderTruncation();
    });
  }
  document.getElementById('truncate-form').addEventListener('submit', onTruncationRetrySubmit);
}

async function onTruncationRetrySubmit(e) {
  e.preventDefault();
  if (truncationRetrySubmitting) return;
  const capInput = document.getElementById('truncate-cap');
  const outputCap = parseInt(capInput.value, 10);
  if (!outputCap || outputCap <= 0) {
    toastError('Enter a positive token limit.');
    return;
  }
  truncationRetrySubmitting = true;
  const btn = document.getElementById('truncate-submit');
  btn.disabled = true;
  btn.textContent = 'Retrying…';
  try {
    await retryTruncated(runUuid, outputCap);
    data.status = 'running';
    data.truncation = null;
    toastSuccess('Retrying with a higher token limit — run resumed.');
    renderStatusBadge();
    renderTruncation();
    renderChatPanel();
    openStream();
  } catch (err) {
    toastError(err instanceof ApiError ? err.message : 'Could not retry.');
    btn.disabled = false;
    btn.textContent = 'Retry with higher limit';
  } finally {
    truncationRetrySubmitting = false;
  }
}

// ── Panel renders ────────────────────────────────────────────────────

/**
 * The exchanges the scrubber should draw. Identical to `exchanges` except
 * that while a turn is in flight, the newest exchange's stage list is
 * swapped for the live SSE buffer — the same overlay renderNodeRailPanel
 * applies — so its ticks appear as stages stream in instead of only after
 * the next GET /run.
 */
function scrubberExchanges() {
  const last = exchanges.length - 1;
  if (last >= 0 && !TERMINAL_STATUSES.includes(data.status) && liveStages.length > exchanges[last].stages.length) {
    return exchanges.map((ex, i) => (i === last ? { ...ex, stages: liveStages } : ex));
  }
  return exchanges;
}

function renderScrubber() {
  const mount_ = document.getElementById('scrubber-mount');
  if (!mount_) return;
  scrubberState.selectedIndex = selectedExchangeIndex;
  // Built once, then patched in place — never re-innerHTML'd. The strip's
  // slide-to-center is a CSS transition (needs a surviving element), and
  // the Find box needs to keep focus while you type.
  if (scrubberCtl && scrubberCtl.container !== mount_) { scrubberCtl.destroy(); scrubberCtl = null; }
  if (!scrubberCtl) {
    scrubberCtl = mountScrubber(mount_, {
      getExchanges: scrubberExchanges,
      state: scrubberState,
      onSelect: selectExchange,
    });
  } else {
    scrubberCtl.update();
  }
}

/** Called whenever the SCRUBBER changes which exchange is selected — the one place rail/code panel selection actually changes. */
function selectExchange(index) {
  selectedExchangeIndex = index;
  hasExplicitSelection = true;
  renderNodeRailPanel();
  renderCodePanel();
}

function renderNodeRailPanel() {
  const mount_ = document.getElementById('node-rail-mount');
  if (!mount_) return;
  const ex = selectedExchange();
  if (!ex) { mount_.innerHTML = ''; return; }

  const live = isSelectedExchangeLive();
  const effMemMap = computeEffectiveMemory(exchanges);
  const effMem = live
    ? computeEffectiveMemoryForLive(exchanges.slice(0, selectedExchangeIndex), liveStages)
    : (effMemMap.get(ex.index) || []);

  // A node pick belongs to the exchange it was made in — switching exchanges
  // (scrubber, or auto-follow to a new turn) drops it rather than pointing
  // at whatever node happens to have the same index in the new one.
  const pickedNode = selectedNode && selectedNode.exchange === selectedExchangeIndex ? selectedNode.node : null;

  // innerHTML below destroys whatever had focus. Remember it so keyboard
  // users (Enter/Space on a node, or the collapse button) don't get dumped
  // back to <body> after every selection or SSE tick.
  const active = document.activeElement;
  let refocus = null;
  if (active && mount_.contains(active)) {
    if (active.matches('[data-rail-toggle]')) refocus = '[data-rail-toggle]';
    else if (active.dataset.nodeIndex != null) refocus = `[data-node-index="${active.dataset.nodeIndex}"]`;
  }
  // While an exchange is streaming, keep the newest node in view — but only
  // if the reader hasn't scrolled up to look at an earlier one.
  const nearBottom = mount_.scrollHeight - mount_.scrollTop - mount_.clientHeight < 80;

  const stageCount = (live ? liveStages : ex.stages).length;
  mount_.classList.toggle('collapsed', railCollapsed);
  const grid = document.getElementById('grid');
  if (grid) grid.classList.toggle('rail-collapsed', railCollapsed);

  mount_.innerHTML = `
    <div class="rail-head">
      <span class="rail-title">Nodes <em>· exchange #${ex.index + 1}${stageCount ? ` · ${stageCount}` : ''}</em></span>
      <button type="button" class="btn-icon rail-toggle" data-rail-toggle
              title="${railCollapsed ? 'Expand nodes' : 'Collapse to dots'}"
              aria-label="${railCollapsed ? 'Expand nodes' : 'Collapse nodes to dots'}"
              aria-expanded="${!railCollapsed}">${railCollapsed ? '›' : '‹'}</button>
    </div>
    ${renderNodeRail({
      exchange: ex,
      effMem,
      liveStages: live ? liveStages : null,
      isRunning: live,
      collapsed: railCollapsed,
      selectedNodeIndex: pickedNode,
    })}
  `;

  mount_.querySelector('[data-rail-toggle]').addEventListener('click', () => {
    railCollapsed = !railCollapsed;
    renderNodeRailPanel();
  });

  // wireNodeRail delegates from `mount_`, which is PERSISTENT (only its
  // innerHTML is replaced). Without removing the previous listeners each
  // render stacks another pair on it, and one click would fire N times.
  if (unwireRail) unwireRail();
  unwireRail = wireNodeRail(mount_, (nodeIndex) => {
    selectedNode = { exchange: selectedExchangeIndex, node: nodeIndex };
    renderNodeRailPanel();
  });

  if (refocus) {
    const el = mount_.querySelector(refocus);
    if (el) el.focus({ preventScroll: true });
  }
  if (live && nearBottom) mount_.scrollTop = mount_.scrollHeight;
}

function renderCodePanel() {
  const ex = selectedExchange();
  if (!ex) return;

  const tabsMount = document.getElementById('code-tabs-mount');
  if (tabsMount) {
    tabsMount.innerHTML = renderCodeTabs(ex, getSelectedCodeTab(ex));
    wireCodeTabs(tabsMount, ex, () => getSelectedCodeTab(ex), (i) => {
      setSelectedCodeTab(ex, i);
      renderCodePanel();
    });
  }

  const artifactsSection = document.getElementById('artifacts-section');
  const artifactsMount = document.getElementById('artifacts-mount');
  if (artifactsMount) {
    const state = getArtifactsPanelState(ex);
    const html = renderArtifactsPanel(ex, state);
    artifactsMount.innerHTML = html;
    if (artifactsSection) artifactsSection.style.display = html ? '' : 'none';
    wireArtifactsPanel(artifactsMount, state, renderCodePanel);
  }
}

function renderChatPanel() {
  const listMount = document.getElementById('chat-messages-mount');
  const composerMount = document.getElementById('chat-composer-mount');
  if (!listMount || !composerMount) return;

  // Stick to the newest message — but only if the reader is already at
  // (or near) the bottom, or this is the first real draw. A permanent
  // column has no drawer to keep "latest" in view for it, and yanking
  // someone away from an older message they're reading on every 5s
  // poll redraw would be worse than not scrolling at all.
  const nearBottom = !chatInitialScrollDone ||
    (listMount.scrollHeight - listMount.scrollTop - listMount.clientHeight < 80);
  const redrew = renderMessageList(listMount, chat.messages, chat.loaded);
  if (redrew) {
    if (nearBottom) listMount.scrollTop = listMount.scrollHeight;
    if (chat.loaded && chat.messages.length) chatInitialScrollDone = true;
    wireMessageList(listMount, runUuid, chat.messages, (deletedSeq) => {
      if (deletedSeq != null) {
        chat.messages = chat.messages.filter((m) => m.seq !== deletedSeq);
        rebuildExchanges();
        renderScrubber();
        renderNodeRailPanel();
        renderCodePanel();
      }
      renderChatPanel();
    });
  }

  composerMount.innerHTML = renderComposer({ status: data.status, terminalStatuses: TERMINAL_STATUSES });
  wireComposer(composerMount, {
    onToggleChanged: renderChatPanel,
    onSubmit: async (message, opts) => {
      await sendChatMessage(runUuid, message, opts.replan, opts.profile, null, opts.useSearch, opts.humanInTheLoop);
      // A new turn just started — refresh chat (the user message lands
      // immediately) and reopen the stream for the new turn's live stages.
      await loadChat();
      data.status = 'running';
      renderStatusBadge();
      openStream();
    },
  });
}