import { icon } from '../../icons.js';
import { escapeHtml, fmtRelativeTime } from '../../format.js';
import { classifyStage, primaryAccent, worstAccent, wasReplanHeuristic } from './stageStatus.js';
import { extractCodeBlocks } from './codePanel.js';

// runDetail/scrubber.js — the horizontal exchange timeline + HUD, ported
// from the design mock's #tl (timeline strip) / #hud (find + filter bar)
// / #flt (filter panel) / #mm (minimap) / #tip (hover tooltip).
//
// The mock's filters were built against its own fixed-shape fake data
// (exactly 5 nodes per exchange, a literal e.rp/e.att boolean per
// exchange). Real data doesn't have most of those fields, so each filter
// below is either a direct real equivalent, a documented heuristic, or
// deliberately dropped — never silently guessed:
//
//   e.t (title text)     -> the user message's own content, or a fixed
//                            label for exchange 0 (no user message exists
//                            for the original run — see turns.js).
//   e.nodes[].st          -> classifyStage()+primaryAccent() per stage,
//                            reusing the EXACT SAME logic nodeRail.js
//                            uses, imported from stageStatus.js — the
//                            rail and the scrubber can never show a
//                            stage in two different colors.
//   worst(e)              -> worstAccent(exchange.stages), same source.
//   e.rp (re-plan)        -> wasReplanHeuristic(exchange.stages) — a
//                            documented heuristic (see stageStatus.js),
//                            not a stored field; api.js confirms a
//                            non-replan follow-up skips classify/plan
//                            entirely, so seeing either run IS real
//                            evidence, just inferred rather than stated.
//   e.code (has code)     -> extractCodeBlocks(exchange).length > 0,
//                            reusing codePanel.js's real extraction.
//   Node filter, fixed     -> generalized to whatever stage names are
//     5-item NODES list       ACTUALLY present across this run's
//                              exchanges (availableStageNames below),
//                              since a real/custom pipeline's stage
//                              vocabulary isn't fixed at 5.
//   "Nodes run" 3/4/5      -> generalized to whatever stage COUNTS are
//     buckets                 actually present (availableStageCounts),
//                              same reasoning.
//   e.att (attachments)   -> DROPPED. runs.py writes a single
//                            attachments.json manifest at the top-level
//                            run_dir even for attachments added mid-chat
//                            (add_attachments never uses a turn
//                            directory) — attachments are a run-wide
//                            concept with no reliable per-exchange
//                            attribution in what the API exposes, so
//                            faking one here would be presenting
//                            invented data as real. Attachments get
//                            their own run-wide UI elsewhere instead of
//                            a per-exchange filter.

// ── Per-exchange summary — computed once per exchange, reused by the
// timeline strip, minimap, HUD caption, tooltip, and filters alike so
// none of them can drift from another. ──

/**
 * @typedef {Object} ExchangeSummary
 * @property {string} title
 * @property {string} agoTs - raw ISO timestamp, fmtRelativeTime'd at render time
 * @property {{accent:string}[]} stageAccents - parallel to exchange.stages
 * @property {string} worst - 'green'|'blue'|'orange'|'red'|'purple'
 * @property {boolean} isReplan
 * @property {boolean} hasCode
 * @property {Set<string>} stageNames
 * @property {number} stageCount
 */

/** @param {import('./turns.js').Exchange} exchange @returns {ExchangeSummary} */
export function summarizeExchange(exchange) {
  const stages = exchange.stages || [];
  // primaryAccent() is the SAME function nodeRail.js calls per node, so a
  // tick in the strip and its node in the rail can never differ in color.
  // (This block used to re-implement that priority chain inline.)
  const stageAccents = stages.map((s, i) => ({
    accent: primaryAccent(classifyStage(s, stages[i - 1])),
  }));
  const title = exchange.userMessage
    ? exchange.userMessage.content
    : 'Original run request';
  const agoTs = exchange.userMessage?.created_at
    ?? exchange.assistantMessages?.[0]?.created_at
    ?? stages[0]?.ts
    ?? null;

  return {
    title,
    agoTs,
    stageAccents,
    worst: worstAccent(stages),
    // Exchange 0 is the original run, which ALWAYS runs classify+plan — so the
    // heuristic would flag it as a "re-plan" every time. Only follow-up turns
    // can meaningfully re-plan.
    isReplan: exchange.index > 0 && wasReplanHeuristic(stages),
    hasCode: extractCodeBlocks(exchange).length > 0,
    stageNames: new Set(stages.map((s) => s.stage)),
    stageCount: stages.length,
  };
}

/** Every exchange's summary, in order — computed once per render pass. */
export function summarizeAll(exchanges) {
  return exchanges.map(summarizeExchange);
}

/** Distinct stage names actually seen anywhere in this run, sorted — drives the dynamic "Node" filter group. */
export function availableStageNames(summaries) {
  const names = new Set();
  for (const s of summaries) for (const n of s.stageNames) names.add(n);
  return [...names].sort();
}

/** Distinct stage counts actually seen, sorted ascending — drives the dynamic "Nodes run" filter group. */
export function availableStageCounts(summaries) {
  return [...new Set(summaries.map((s) => s.stageCount))].sort((a, b) => a - b);
}

const WORST_LABEL = { green: 'Passed', blue: 'In progress', orange: 'Retried', red: 'Error', purple: 'Escalated' };

// ── Filter state ─────────────────────────────────────────────────────

/** @returns fresh, empty filter/nav state */
export function createScrubberState(exchangeCount) {
  return {
    selectedIndex: Math.max(0, exchangeCount - 1), // mirrors the mock's `sel = E.length - 1` (latest selected by default)
    query: '',
    filtersOpen: false,
    filters: {
      worst: new Set(),      // subset of 'blue'|'orange'|'red'|'purple' (green/"passed" is never a filterable exception state)
      stageName: {},         // { [name]: 1 | -1 } — 1 = must have, -1 = must NOT have
      stageCount: new Set(),
      replan: false,
      code: false,
    },
  };
}

/** True if any filter (including text search) is currently narrowing the view. */
export function isFiltering(state) {
  const f = state.filters;
  return !!(state.query.trim() || f.worst.size || f.stageCount.size || f.replan || f.code || Object.values(f.stageName).some(Boolean));
}

/** @param {ExchangeSummary} summary */
export function matchesFilters(summary, state) {
  const f = state.filters;
  const query = state.query.trim().toLowerCase();
  if (query && !summary.title.toLowerCase().includes(query)) return false;
  if (f.worst.size && !f.worst.has(summary.worst)) return false;
  if (f.replan && !summary.isReplan) return false;
  if (f.code && !summary.hasCode) return false;
  if (f.stageCount.size && !f.stageCount.has(summary.stageCount)) return false;
  for (const name in f.stageName) {
    const want = f.stageName[name];
    const has = summary.stageNames.has(name);
    if (want === 1 && !has) return false;
    if (want === -1 && has) return false;
  }
  return true;
}

/** Toggle one filter chip's state, mirroring the mock's tf(key) dispatcher. Mutates state.filters in place. */
export function toggleFilter(state, key) {
  const f = state.filters;
  const [kind, value] = key.split(':');
  if (kind === 'worst') { f.worst.has(value) ? f.worst.delete(value) : f.worst.add(value); }
  else if (kind === 'count') { const n = Number(value); f.stageCount.has(n) ? f.stageCount.delete(n) : f.stageCount.add(n); }
  else if (kind === 'stage') { f.stageName[value] = f.stageName[value] === 1 ? -1 : f.stageName[value] === -1 ? 0 : 1; }
  else if (kind === 'clear') { f.worst.clear(); f.stageCount.clear(); f.stageName = {}; f.replan = false; f.code = false; state.query = ''; }
  else if (kind === 'replan') { f.replan = !f.replan; }
  else if (kind === 'code') { f.code = !f.code; }
}

// ── Navigation ───────────────────────────────────────────────────────

/** Jump straight to an index. Mirrors the mock's goto(). No-ops on an out-of-range or already-selected index. */
export function goto(state, index, exchangeCount) {
  if (index < 0 || index >= exchangeCount || index === state.selectedIndex) return false;
  state.selectedIndex = index;
  return true;
}

/**
 * Walk forward/backward from the current selection to the next exchange
 * matching the given summaries+state, wrapping around — mirrors the
 * mock's seek(predicate, direction). Returns the found index, or null if
 * nothing matches anywhere.
 */
export function seekMatch(state, summaries, direction) {
  const n = summaries.length;
  for (let k = 1; k <= n; k++) {
    const i = (((state.selectedIndex + direction * k) % n) + n) % n;
    if (matchesFilters(summaries[i], state)) return i;
  }
  return null;
}

/**
 * If a filter is currently active and the exchange at `index` doesn't
 * match it, snap to the nearest exchange (by index distance) that does.
 * Mirrors the mock's snap() — used right after a filter changes, so
 * selection never lands on a now-hidden exchange.
 */
export function snapToNearestMatch(state, summaries, index) {
  if (!isFiltering(state)) return index;
  const n = summaries.length;
  for (let k = 0; k < n; k++) {
    for (const j of [index - k, index + k]) {
      if (summaries[j] && matchesFilters(summaries[j], state)) return j;
    }
  }
  return index;
}

// ── Rendering ────────────────────────────────────────────────────────
//
// The old version re-rendered the whole scrubber with innerHTML on every
// state change. That broke three things the mock depends on:
//   1. The strip's slide-to-center is a CSS *transition* on #scrub-tl's
//      transform — it only animates if that element survives the update.
//   2. The Find box lived inside the re-rendered HTML, so it lost focus
//      after every keystroke.
//   3. Listeners were re-attached on every render.
// So: build the skeleton once (mountScrubber), then patch it in place.

function accentDotsHtml(summary) {
  // An exchange with no stage entries yet (a turn that just started) still
  // needs *something* to click on — one neutral grey tick.
  if (!summary.stageAccents.length) return '<i></i>';
  return summary.stageAccents.map((a) => `<i class="accent-${a.accent}"></i>`).join('');
}

/** Filter chips only — the #scrub-filters container itself is persistent. */
export function renderFilterPanel(summaries, state) {
  if (!state.filtersOpen) return '';
  const f = state.filters;
  const chip = (on, key, label, extraClass = '') =>
    `<button type="button" class="ch${on ? ' on' : ''} ${extraClass}" data-filter-key="${key}">${label}</button>`;
  const tri = (v) => (v === 1 ? '✓ ' : v === -1 ? '✕ ' : '');

  const stageNames = availableStageNames(summaries);
  const stageCounts = availableStageCounts(summaries);

  return `
    <div class="fg"><span>Status</span>${['blue', 'orange', 'red', 'purple'].map((a) => chip(f.worst.has(a), `worst:${a}`, `<i class="accent-${a}"></i>${WORST_LABEL[a]}`)).join('')}</div>
    <div class="fg"><span>Has</span>${chip(f.code, 'code:', `${icon('file')} Output code`)}${chip(f.replan, 'replan:', '◆ Re-plan')}</div>
    ${stageNames.length ? `<div class="fg"><span>Stage</span>${stageNames.map((n) => chip(f.stageName[n], `stage:${n}`, tri(f.stageName[n]) + escapeHtml(n), f.stageName[n] === -1 ? 'excluding' : '')).join('')}</div>` : ''}
    ${stageCounts.length > 1 ? `<div class="fg"><span>Stages run</span>${stageCounts.map((c) => chip(f.stageCount.has(c), `count:${c}`, String(c))).join('')}</div>` : ''}
    ${chip(false, 'clear:', 'Clear', 'clr')}
  `;
}

/** Hover tooltip content for one exchange. */
export function renderTooltip(exchanges, summaries, index) {
  const summary = summaries[index];
  return `
    <b>#${index + 1}</b> ${escapeHtml(summary.title.slice(0, 80))}
    <div class="scrub-tip-ticks">${accentDotsHtml(summary)}</div>
    <small>${summary.agoTs ? fmtRelativeTime(summary.agoTs) : '—'}${summary.isReplan ? ' · ◆ re-plan' : ''}${summary.worst !== 'green' ? ' · ' + WORST_LABEL[summary.worst] : ''}</small>
  `;
}

const LEGEND = [
  ['green', 'Passed'], ['orange', 'Retried'], ['purple', 'Escalated'], ['red', 'Error'], ['blue', 'Swap / resume'],
];

const SKELETON = `
  <div class="scrub-legend">
    <span class="scrub-hint"><b>Each pill</b> = one exchange · <b>each tick</b> = one stage, in order · ◆ re-plan · thin bar = whole history</span>
    <span class="scrub-legend-items">${LEGEND.map(([a, l]) => `<span><i class="accent-${a}"></i>${l}</span>`).join('')}</span>
  </div>
  <div class="scrub-tw"><div id="scrub-tl" class="scrub-tl"></div></div>
  <div id="scrub-minimap"></div>
  <div class="hud">
    <div class="hb">
      <button type="button" data-hud="first" title="First (Home)">⇤</button>
      <button type="button" data-hud="pm" title="Previous match ([)">‹ match</button>
      <button type="button" data-hud="nm" title="Next match (])">match ›</button>
      <button type="button" data-hud="last" title="Latest (End)">⇥</button>
    </div>
    <div id="scrub-cap"></div>
    <input id="scrub-q" placeholder="Find…" aria-label="Find exchange" autocomplete="off">
    <button type="button" class="hbtn" id="scrub-fb" data-hud="filters-toggle">${icon('sliders')} <span>Filters</span></button>
  </div>
  <div id="scrub-filters" class="scrub-filters"></div>
`;

// ── Controller ───────────────────────────────────────────────────────

/**
 * Build the scrubber inside `container` once, and return a handle that
 * patches it in place.
 *
 * @param {HTMLElement} container - e.g. #scrubber-mount
 * @param {Object} opts
 * @param {() => import('./turns.js').Exchange[]} opts.getExchanges - called on every update, so the
 *   caller can hand back a live-overlaid list without the scrubber knowing about SSE.
 * @param {Object} opts.state - from createScrubberState, mutated in place
 * @param {(index:number)=>void} opts.onSelect - called when the SELECTED exchange actually changes
 * @returns {{update: () => void, destroy: () => void, container: HTMLElement}}
 */
export function mountScrubber(container, { getExchanges, state, onSelect }) {
  container.innerHTML = SKELETON;
  const $ = (sel) => container.querySelector(sel);
  const tl = $('#scrub-tl');
  const tw = $('.scrub-tw');
  const mm = $('#scrub-minimap');
  const cap = $('#scrub-cap');
  const q = $('#scrub-q');
  const fb = $('#scrub-fb');
  const filters = $('#scrub-filters');

  // The tooltip is position:fixed, but #scrubber-mount has backdrop-filter +
  // overflow:hidden — both make it the containing block / clip region for
  // fixed descendants. So the tip has to live on <body>.
  const tip = document.createElement('div');
  tip.className = 'scrub-tip';
  tip.setAttribute('role', 'tooltip');
  document.body.appendChild(tip);

  let exchanges = [];
  let summaries = [];
  let firstPaint = true;

  // ── selection ──
  const select = (index) => {
    if (index == null) return;
    if (goto(state, index, exchanges.length)) onSelect(state.selectedIndex);
    update();
  };
  /** After a filter/query change: never leave selection on a now-hidden exchange. */
  const snapSelection = () => {
    const snapped = snapToNearestMatch(state, summaries, state.selectedIndex);
    if (snapped !== state.selectedIndex) { state.selectedIndex = snapped; onSelect(snapped); }
  };

  // ── painting ──
  function paintStrip() {
    const sel = state.selectedIndex;
    const filtering = isFiltering(state);
    if (tl.children.length !== exchanges.length) {
      tl.innerHTML = exchanges.map((_, i) =>
        `<div class="scrub-dot" role="button" data-exchange-index="${i}"><span class="scrub-dot-ticks"></span></div>`).join('');
    }
    for (let i = 0; i < exchanges.length; i++) {
      const el = tl.children[i];
      const summary = summaries[i];
      const d = Math.abs(i - sel);
      const dim = filtering && !matchesFilters(summary, state);
      const opacity = i === sel ? 1 : Math.max(0.08, 0.9 - d * 0.18);
      const scale = i === sel ? 1 : Math.max(0.5, 1 - d * 0.1);
      el.className = `scrub-dot${i === sel ? ' selected' : ''}${summary.isReplan ? ' is-replan' : ''}${dim ? ' dim' : ''}`;
      el.style.opacity = dim ? Math.min(opacity, 0.15) : opacity;
      el.style.transform = `scale(${scale})`;
      el.setAttribute('aria-label', `Exchange ${i + 1}: ${summary.title.slice(0, 60)}`);
      el.setAttribute('aria-current', i === sel ? 'true' : 'false');
      const html = accentDotsHtml(summary);
      if (el._ticks !== html) { el.firstChild.innerHTML = html; el._ticks = html; }
    }
    // Center on the selected dot by measuring it — exchanges have different
    // numbers of stages, so they're different widths (the mock's fixed 30px
    // step only works because every mock exchange has exactly 5 ticks).
    const cur = tl.children[sel];
    if (!cur) return;
    const x = cur.offsetLeft + cur.offsetWidth / 2;
    if (firstPaint) tl.style.transition = 'none'; // don't slide in from x=0 on load
    tl.style.transform = `translateX(${-x}px)`;
    if (firstPaint) { void tl.offsetWidth; tl.style.transition = ''; firstPaint = false; }
  }

  function paintMinimap() {
    const sel = state.selectedIndex;
    const filtering = isFiltering(state);
    mm.classList.toggle('filtering', filtering);
    if (mm.children.length !== exchanges.length) {
      mm.innerHTML = exchanges.map((_, i) => `<i data-exchange-index="${i}"></i>`).join('');
    }
    for (let i = 0; i < exchanges.length; i++) {
      const summary = summaries[i];
      const dim = filtering && !matchesFilters(summary, state);
      mm.children[i].className = `accent-${summary.worst}${i === sel ? ' selected' : ''}${summary.isReplan ? ' is-replan' : ''}${dim ? ' dim' : ''}`;
    }
  }

  function paintHud() {
    const sel = state.selectedIndex;
    const summary = summaries[sel];
    const filtering = isFiltering(state);
    const matchCount = filtering ? summaries.filter((s) => matchesFilters(s, state)).length : exchanges.length;
    cap.innerHTML = summary ? `
      <b>#${sel + 1}</b>/${exchanges.length} ${escapeHtml(summary.title.slice(0, 80))}
      <span>· ${summary.agoTs ? fmtRelativeTime(summary.agoTs) : '—'}${sel === exchanges.length - 1 ? ' · latest' : ''}${summary.isReplan ? ' · re-plan' : ''}${summary.worst !== 'green' ? ' · ' + WORST_LABEL[summary.worst] : ''}</span>
    ` : '';
    fb.classList.toggle('on', filtering);
    fb.querySelector('span').textContent = filtering ? `Filters · ${matchCount}/${exchanges.length}` : 'Filters';
    fb.setAttribute('aria-expanded', String(!!state.filtersOpen));
    // Only touch the input if state changed underneath it (e.g. "Clear"),
    // never while the user is typing — that would move the caret.
    if (q.value !== state.query) q.value = state.query;
  }

  function paintFilters() {
    filters.innerHTML = renderFilterPanel(summaries, state);
  }

  function update() {
    exchanges = getExchanges();
    summaries = summarizeAll(exchanges);
    if (!exchanges.length) return;
    state.selectedIndex = Math.max(0, Math.min(state.selectedIndex, exchanges.length - 1));
    paintStrip();
    paintMinimap();
    paintHud();
    paintFilters();
  }

  // ── tooltip ──
  function showTip(i, e) {
    if (!summaries[i]) return;
    tip.innerHTML = renderTooltip(exchanges, summaries, i);
    tip.style.display = 'block';
    tip.style.left = Math.min(e.clientX + 12, window.innerWidth - 260) + 'px';
    tip.style.top = (e.clientY + 16) + 'px';
  }
  const hideTip = () => { tip.style.display = 'none'; };

  // ── events (all delegated, attached exactly once) ──
  tl.addEventListener('click', (e) => {
    const dot = e.target.closest('[data-exchange-index]');
    if (dot) select(Number(dot.dataset.exchangeIndex));
  });
  tl.addEventListener('pointermove', (e) => {
    const dot = e.target.closest('[data-exchange-index]');
    dot ? showTip(Number(dot.dataset.exchangeIndex), e) : hideTip();
  });
  tl.addEventListener('pointerleave', hideTip);

  container.addEventListener('click', (e) => {
    const hudBtn = e.target.closest('[data-hud]');
    if (hudBtn) {
      const action = hudBtn.dataset.hud;
      if (action === 'first') select(0);
      else if (action === 'last') select(exchanges.length - 1);
      else if (action === 'pm') select(seekMatch(state, summaries, -1));
      else if (action === 'nm') select(seekMatch(state, summaries, 1));
      else if (action === 'filters-toggle') { state.filtersOpen = !state.filtersOpen; update(); }
      return;
    }
    const chip = e.target.closest('[data-filter-key]');
    if (chip) {
      toggleFilter(state, chip.dataset.filterKey);
      summaries = summarizeAll(exchanges);
      snapSelection();
      update();
    }
  });

  q.addEventListener('input', () => {
    state.query = q.value;
    summaries = summarizeAll(exchanges);
    snapSelection();
    update();
  });
  q.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); select(seekMatch(state, summaries, e.shiftKey ? -1 : 1)); }
    else if (e.key === 'Escape') { q.value = ''; state.query = ''; update(); q.blur(); }
  });

  // Minimap: click OR drag to scrub. Pointer capture keeps the drag alive
  // when the cursor leaves the 12px-tall bar.
  const minimapIndexAt = (e) => {
    const first = mm.firstChild.getBoundingClientRect();
    const last = mm.lastChild.getBoundingClientRect();
    const frac = (e.clientX - first.left) / (last.right - first.left);
    return Math.max(0, Math.min(exchanges.length - 1, Math.floor(frac * exchanges.length)));
  };
  let dragging = false;
  mm.addEventListener('pointerdown', (e) => {
    if (!mm.firstChild) return;
    dragging = true;
    mm.setPointerCapture(e.pointerId);
    select(snapToNearestMatch(state, summaries, minimapIndexAt(e)));
  });
  mm.addEventListener('pointermove', (e) => {
    if (!mm.firstChild) return;
    const i = minimapIndexAt(e);
    if (dragging) select(snapToNearestMatch(state, summaries, i));
    showTip(i, e);
  });
  const endDrag = () => { dragging = false; };
  mm.addEventListener('pointerup', endDrag);
  mm.addEventListener('pointercancel', endDrag);
  mm.addEventListener('pointerleave', hideTip);

  // Wheel over the strip / minimap steps through exchanges. Deltas are
  // normalized (one notch ≈ 100), accumulated with the remainder carried,
  // and several steps inside one frame collapse into a single render.
  let acc = 0;
  let lastWheel = 0;
  let pending = null;
  const queue = (n) => {
    n = Math.max(0, Math.min(exchanges.length - 1, n));
    const current = pending ?? state.selectedIndex;
    if (n === current) return;
    const first = pending == null;
    pending = n;
    if (first) requestAnimationFrame(() => {
      const t = pending;
      pending = null;
      if (t != null && t !== state.selectedIndex) select(t);
    });
  };
  const nextMatch = (from, dir) => {
    const L = exchanges.length;
    for (let k = 1; k <= L; k++) {
      const i = (((from + dir * k) % L) + L) % L;
      if (matchesFilters(summaries[i], state)) return i;
    }
    return from;
  };
  const onWheel = (e) => {
    if (e.ctrlKey) return; // pinch-zoom
    e.preventDefault();
    const raw = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
    const dv = e.deltaMode === 1 ? raw * 33 : e.deltaMode === 2 ? raw * 300 : raw;
    const now = performance.now();
    if (now - lastWheel > 180 || acc * dv < 0) acc = 0;
    lastWheel = now;
    acc += dv;
    const n = Math.round(acc / 100);
    if (!n) return;
    acc -= n * 100;
    const steps = Math.max(-8, Math.min(8, n));
    const dir = steps > 0 ? 1 : -1;
    let t = pending ?? state.selectedIndex;
    if (e.currentTarget === mm && isFiltering(state)) {
      for (let k = 0; k < Math.abs(steps); k++) t = nextMatch(t, dir); // minimap skips non-matches
    } else {
      t += steps;
    }
    queue(t);
  };
  tw.addEventListener('wheel', onWheel, { passive: false });
  mm.addEventListener('wheel', onWheel, { passive: false });

  // Keyboard: ← → Home End [ ]. Deliberately NOT ↑ ↓ (the mock binds them
  // too) — in the real page those scroll the chat and output panes.
  const onKey = (e) => {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
    const t = e.target;
    if (t && t.closest && t.closest('input, textarea, select, [contenteditable="true"]')) return;
    if (!exchanges.length) return;
    if (e.key === 'ArrowLeft') select(state.selectedIndex - 1);
    else if (e.key === 'ArrowRight') select(state.selectedIndex + 1);
    else if (e.key === 'Home') select(0);
    else if (e.key === 'End') select(exchanges.length - 1);
    else if (e.key === '[') select(seekMatch(state, summaries, -1));
    else if (e.key === ']') select(seekMatch(state, summaries, 1));
    else return;
    e.preventDefault();
  };
  window.addEventListener('keydown', onKey);

  update();

  return {
    container,
    update,
    destroy() {
      window.removeEventListener('keydown', onKey);
      tip.remove();
    },
  };
}