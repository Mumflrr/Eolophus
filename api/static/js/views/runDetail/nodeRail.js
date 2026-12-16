import { icon } from '../../icons.js';
import { escapeHtml, fmtMs, fmtNumber, titleCase } from '../../format.js';
import { classifyStage, fmtMib, stageTotals, primaryAccent } from './stageStatus.js';

// runDetail/nodeRail.js — the neon node rail from the design mock, wired
// to real per-exchange stage data instead of a fixed 5-node fake set.
//
// A real exchange can have anywhere from 1 stage entry (a quick reply
// that only reached classify) to a dozen-plus (multiple correction-loop
// iterations, an escalation or two, a flash-swap, a clarification
// resume) — there is no fixed node count to design a layout around, so
// unlike the mock this renders however many stage entries the exchange
// actually has.
//
// A single stage entry can ALSO carry more than one simultaneous signal
// (e.g. 2 retries AND a bad final status AND being an escalation) — the
// mock's 5-way ok/retry/esc/err/skip enum assumed these were mutually
// exclusive per node, which real data doesn't support. This picks ONE
// primary accent color per node (for the dot/glow/border) by priority —
// escalation beats error beats active(swap/resume) beats retried beats
// plain-ok — and still surfaces every individual signal as its own badge
///banner in the expanded card body, exactly as the old stageNode() did.

// Real pipeline role names (api.js's ALL_ROLES) plus the two synthetic
// stage-log entries (model_swap, clarification_resumed) mapped to an
// icons.js key. Reuses NODE_ICON's existing describe/clarify/gatekeeper/
// plan choices for consistency with the chat-bubble node pills. Anything
// not listed here (a custom-pipeline stage name, a future role) falls
// back to 'layers' — a generic pipeline-stage glyph — rather than
// guessing, since icons.js has no dedicated pipeline-stage-nothing icon.
const STAGE_ICON = {
  describe: 'info',
  clarify: 'zap',
  gatekeeper: 'checkCircle',
  plan: 'layers',
  classify: 'search',
  ideation: 'sliders',
  draft: 'edit',
  draft_short: 'edit',
  appraise: 'book',
  bugfix: 'gear',
  critic_a: 'alertTriangle',
  critic_b: 'alertTriangle',
  synthesis_complex: 'git',
  synthesis_simple: 'git',
  validate: 'checkCircle',
  final_validate: 'checkCircle',
  distill: 'zap',
  vision_decode: 'file',
  chess_fast: 'clock',
  chess_slow: 'clock',
  model_swap: 'swap',
  clarification_resumed: 'zap',
};

function stageIcon(stageName) {
  return STAGE_ICON[stageName] || 'layers';
}


/**
 * @param {Object} s - one stage-log entry
 * @param {Object|undefined} prev - the entry before it (for swap/escalation detection)
 * @param {{mem: Object|null, carried: boolean}|undefined} effMem
 * @param {number} nodeIndex - position within the exchange, for selection/click wiring
 * @param {boolean} selected
 * @returns {string} HTML for one expanded rail node
 */
function expandedNode(s, prev, effMem, nodeIndex, selected) {
  const c = classifyStage(s, prev);
  const accent = primaryAccent(c);

  if (c.isResumeEntry) {
    // Condensed banner-only node — mirrors the old stageNode()'s
    // early-return for stage:"clarification_resumed": no metrics to
    // show, it's a marker, not a model call.
    return `
      <div class="rail-node rail-node--marker accent-${accent}" data-node-index="${nodeIndex}">
        <span class="rail-node-dot"></span>
        <span class="rail-node-marker-text">${icon('zap')} resumed with clarification answer</span>
      </div>
    `;
  }

  const retryBadge = c.retries > 0
    ? `<span class="rail-badge accent-orange">${c.retries} retr${c.retries === 1 ? 'y' : 'ies'}</span>` : '';
  const statusBadge = c.isBadStatus
    ? `<span class="rail-badge accent-red">${escapeHtml(s.status)}</span>` : '';
  const banner = c.isEscalation
    ? `<div class="rail-banner accent-purple" title="Re-ran on a bigger model after truncation or low confidence on ${escapeHtml(c.swapFromModel)}">${icon('arrowUp')} escalated from ${escapeHtml(c.swapFromModel)}</div>`
    : c.showSwap
      ? `<div class="rail-banner accent-blue">${icon('swap')} swapped from ${escapeHtml(c.swapFromModel)}</div>` : '';

  const memInfo = effMem && effMem.mem;
  const gpuMib = memInfo && memInfo.gpu_total;
  const hostMib = memInfo && memInfo.host_total;
  const carriedTip = effMem && effMem.carried ? " (from this model's last load, not remeasured here)" : '';
  const vramBadge = gpuMib != null
    ? `<span class="rail-meta" title="VRAM this model occupies${carriedTip}">${fmtMib(gpuMib)} VRAM</span>` : '';
  const ramBadge = hostMib != null
    ? `<span class="rail-meta" title="Host RAM this model occupies${carriedTip}">${fmtMib(hostMib)} RAM</span>` : '';

  const thinkBar = s.think_ratio > 0 ? `
    <span class="rail-think" title="Fraction of the response spent thinking">
      <span class="rail-think-track"><span class="rail-think-fill" style="width:${Math.round(s.think_ratio * 100)}%"></span></span>
      <span>${Math.round(s.think_ratio * 100)}% think</span>
    </span>` : '';

  const displayName = titleCase(c.isSwapEntry ? 'model swap' : s.stage);

  return `
    <div class="rail-node accent-${accent}${selected ? ' selected' : ''}" data-node-index="${nodeIndex}" tabindex="0" role="button" aria-pressed="${selected}">
      <span class="rail-node-dot">${icon(stageIcon(c.isSwapEntry ? 'model_swap' : s.stage))}</span>
      <div class="rail-node-body">
        ${banner}
        <div class="rail-node-head">
          <span class="rail-node-name">${escapeHtml(displayName)}</span>
          <span class="rail-node-model mono">${escapeHtml(s.model || '—')}</span>
        </div>
        ${retryBadge || statusBadge ? `<div class="rail-node-badges">${retryBadge}${statusBadge}</div>` : ''}
        <div class="rail-node-meta">
          <span class="rail-meta"><strong>${fmtNumber(s.tokens_in)}</strong> in / <strong>${fmtNumber(s.tokens_out)}</strong> out</span>
          <span class="rail-meta">${fmtMs(s.latency_ms)}</span>
          ${s.load_ms ? `<span class="rail-meta">load ${fmtMs(s.load_ms)}</span>` : ''}
          ${s.ttft_ms ? `<span class="rail-meta">ttft ${fmtMs(s.ttft_ms)}</span>` : ''}
          ${vramBadge}${ramBadge}
          ${thinkBar}
        </div>
      </div>
    </div>
  `;
}

/** Collapsed rail: one small dot per stage entry, same accent logic, no body. */
function collapsedNode(s, prev, nodeIndex, selected) {
  const c = classifyStage(s, prev);
  const accent = primaryAccent(c);
  const label = c.isResumeEntry
    ? 'Resumed with clarification answer'
    : `${titleCase(c.isSwapEntry ? 'model swap' : s.stage)} · ${s.model || '—'}${c.retries ? ` · ${c.retries} retries` : ''}${c.isBadStatus ? ` · ${s.status}` : ''}`;
  return `<button type="button" class="rail-dot accent-${accent}${selected ? ' selected' : ''}" data-node-index="${nodeIndex}" title="${escapeHtml(label)}" aria-label="${escapeHtml(label)}"></button>`;
}

function runningIndicator(collapsed) {
  return collapsed
    ? `<span class="rail-dot accent-blue rail-dot--pulse" title="Running next stage…" aria-label="Running next stage…"></span>`
    : `
      <div class="rail-node accent-blue rail-node--pulse">
        <span class="rail-node-dot rail-node-dot--pulse">${icon('refresh')}</span>
        <div class="rail-node-body"><span class="rail-node-name text-secondary">Running next stage…</span></div>
      </div>
    `;
}

function totalsSummary(stages) {
  const t = stageTotals(stages);
  if (!t.tokensIn && !t.tokensOut && t.peakGpuMib === null && t.peakHostMib === null) return '';
  const gpu = t.peakGpuMib === null ? '' : `<span class="rail-meta" title="Largest single model's VRAM footprint seen this exchange">peak ${fmtMib(t.peakGpuMib)} VRAM</span>`;
  const host = t.peakHostMib === null ? '' : `<span class="rail-meta" title="Largest single model's host RAM footprint seen this exchange">peak ${fmtMib(t.peakHostMib)} RAM</span>`;
  return `<div class="rail-totals"><span class="rail-meta"><strong>${fmtNumber(t.tokensIn)}</strong> in / <strong>${fmtNumber(t.tokensOut)}</strong> out</span>${gpu}${host}</div>`;
}

/**
 * Render the node rail for one exchange.
 *
 * @param {Object} opts
 * @param {import('./turns.js').Exchange} opts.exchange
 * @param {{mem: Object|null, carried: boolean}[]} [opts.effMem] - parallel to
 *   exchange.stages (or to opts.liveStages, if given) — see stageStatus.js's
 *   computeEffectiveMemory/computeEffectiveMemoryForLive.
 * @param {Object[]} [opts.liveStages] - when the SSE stream is currently open
 *   for this exchange (it's the in-flight one), pass the live-accumulated
 *   stage list here instead of relying on exchange.stages, which only
 *   reflects the last static GET /run fetch and will lag mid-turn.
 * @param {boolean} [opts.isRunning] - shows the pulsing "running next
 *   stage…" trailing indicator (mirrors the old renderTimeline's `trailing`).
 * @param {boolean} [opts.collapsed] - collapsed dots vs. expanded cards.
 * @param {number|null} [opts.selectedNodeIndex]
 * @param {boolean} [opts.showTotals] - include the tokens/VRAM/RAM summary header (expanded only).
 * @returns {string} HTML
 */
export function renderNodeRail(opts) {
  const {
    exchange, effMem = [], liveStages = null, isRunning = false,
    collapsed = false, selectedNodeIndex = null, showTotals = true,
  } = opts;

  const stages = liveStages || exchange.stages;

  if (!stages.length && !isRunning) {
    return collapsed
      ? `<div class="rail-empty rail-empty--collapsed" title="No stage activity yet"></div>`
      : `<div class="rail-empty">No stage activity recorded for this exchange yet.</div>`;
  }

  const nodesHtml = stages.map((s, i) => {
    const prev = stages[i - 1];
    const em = effMem[i];
    const selected = selectedNodeIndex === i;
    return collapsed ? collapsedNode(s, prev, i, selected) : expandedNode(s, prev, em, i, selected);
  }).join('');

  const trailing = isRunning ? runningIndicator(collapsed) : '';
  const totals = !collapsed && showTotals ? totalsSummary(stages) : '';

  return collapsed
    ? `<div class="rail-dots">${nodesHtml}${trailing}</div>`
    // .rail-track owns the vertical connector line + left gutter for the dots, so the
    // totals card above it isn't crossed by the line or pushed into the gutter.
    : `<div class="rail-nodes">${totals}<div class="rail-track">${nodesHtml}${trailing}</div></div>`;
}

/**
 * Attach one delegated click/keyboard handler for node selection. Call
 * once after mounting the container that holds renderNodeRail's output
 * (expanded or collapsed — both use data-node-index identically).
 *
 * @param {HTMLElement} container
 * @param {(nodeIndex: number) => void} onSelectNode
 * @returns {() => void} cleanup — removes the listeners
 */
export function wireNodeRail(container, onSelectNode) {
  const handler = (e) => {
    const el = e.target.closest('[data-node-index]');
    if (!el || !container.contains(el)) return;
    onSelectNode(Number(el.dataset.nodeIndex));
  };
  const keyHandler = (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    const el = e.target.closest('[data-node-index]');
    if (!el || !container.contains(el)) return;
    e.preventDefault();
    onSelectNode(Number(el.dataset.nodeIndex));
  };
  container.addEventListener('click', handler);
  container.addEventListener('keydown', keyHandler);
  return () => {
    container.removeEventListener('click', handler);
    container.removeEventListener('keydown', keyHandler);
  };
}