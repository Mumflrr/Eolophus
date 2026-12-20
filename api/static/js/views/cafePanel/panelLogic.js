// static/js/views/cafePanel/panelLogic.js
// Pure helpers for the café side panel. NO imports, NO DOM, NO fetch — so the
// contract tests can load this file in plain Node. The tab modules own all
// DOM wiring; anything that decides *what* to show lives here.

export const GARDEN_SLOT_COUNT = 10;
export const TERMINAL_STATUSES = ['complete', 'unresolvable', 'error', 'cancelled', 'interrupted'];

export function esc(s) {
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

export const isTerminalStatus = (s) => TERMINAL_STATUSES.includes(String(s || '').toLowerCase());

// ── Runs & links ───────────────────────────────────────────────────────

/** Older cached runs may omit linked_runs: never crash on that. */
export function linkedRunsOf(run) {
  return run && Array.isArray(run.linked_runs) ? run.linked_runs : [];
}

export function normalizeRuns(res) {
  const list = Array.isArray(res) ? res : (res && Array.isArray(res.runs) ? res.runs : []);
  return list
    .filter((r) => r && typeof r.run_uuid === 'string' && r.run_uuid)
    .map((r) => ({ ...r, linked_runs: linkedRunsOf(r), parent_run_uuid: r.parent_run_uuid || null }));
}

export function runTitle(run, max = 36) {
  const raw = String((run && (run.title || run.prompt)) || (run && run.run_uuid) || '').replace(/\s+/g, ' ').trim();
  return raw.length > max ? raw.slice(0, max - 1) + '…' : raw;
}

export function filterRuns(runs, query) {
  const q = String(query || '').trim().toLowerCase();
  if (!q) return runs;
  return runs.filter((r) =>
    `${r.title || ''} ${r.prompt || ''} ${r.run_uuid || ''} ${r.status || ''}`.toLowerCase().includes(q));
}

/**
 * Link / branch badge counts for one run.
 *  links    = distinct runs joined by a manual link, in either direction
 *  branches = runs branched FROM this one (their parent_run_uuid)
 *  parent   = this run's own branch parent, if any
 */
export function runCounts(run, runs) {
  const id = run.run_uuid;
  const linked = new Set();
  linkedRunsOf(run).forEach((l) => { if (l.link_type !== 'branch') linked.add(l.run_uuid); });
  let branches = 0;
  for (const other of runs) {
    if (other.run_uuid === id) continue;
    if (linkedRunsOf(other).some((l) => l.run_uuid === id && l.link_type !== 'branch')) linked.add(other.run_uuid);
    if (other.parent_run_uuid === id) branches += 1;
  }
  return { links: linked.size, branches, parent: run.parent_run_uuid || null };
}

/**
 * turn_seq for "Branch from here" on an assistant message.
 * Run turn folders: 1 = the original run's output, first follow-up = 2 (Bot 1
 * CHANGES §5). Prefers an explicit m.turn_seq; otherwise the 1-based ordinal
 * among answer messages (clarify/truncated notices are not turns). The newest
 * answer returns null = "latest artifacts", which stays correct even if the
 * ordinal heuristic is off. Returns undefined if seq isn't an assistant message.
 */
export function turnSeqForMessage(messages, seq) {
  const answers = messages.filter((m) => m.role === 'assistant' && !['clarify', 'truncated'].includes(m.node_id));
  const idx = answers.findIndex((m) => m.seq === seq);
  if (idx === -1) return undefined;
  if (idx === answers.length - 1) return null;
  const explicit = Number(answers[idx].turn_seq);
  return Number.isInteger(explicit) && explicit >= 1 ? explicit : idx + 1;
}

// ── Models / Roji Garden ───────────────────────────────────────────────

export const ROLE_COLORS = {
  vision_decode: 'orange', classify: 'orange', describe: 'orange',
  ideation: 'purple', plan: 'purple',
  draft: 'blue', draft_short: 'blue', bugfix: 'blue',
  appraise: 'green', critic_a: 'green', critic_b: 'green', validate: 'green', final_validate: 'green', gatekeeper: 'green',
  synthesis_complex: 'red', synthesis_simple: 'red', distill: 'red',
  chess_fast: 'grey', chess_slow: 'grey',
};
export const roleColor = (role) => ROLE_COLORS[role] || 'grey';

export const modelName = (m) => (m && (m.name || m.id)) || '';
export const isLoaded = (m) => !!m && (m.status === 'loaded' || m.is_hot === true);

/** role -> modelId: server truth first, then the optimistic client overrides. */
export function effectiveRoleMap(models, allRoles, overrides = {}) {
  const map = {};
  for (const role of allRoles) {
    const owner = models.find((m) => (m.roles || []).includes(role));
    if (owner) map[role] = owner.id;
  }
  return Object.assign(map, overrides);
}

/**
 * View-model for the Models tab.
 * - models[0..9] get a planter badge; #11+ stay listed (none unreachable).
 * - busy = single-GPU lock: while a load/unload is in flight EVERY button is disabled.
 */
export function buildModelsView(models, { busy = false, selectedSlot = null, roleMap = {}, allRoles = [] } = {}) {
  const total = models.length;
  const overflow = total > GARDEN_SLOT_COUNT;
  const cards = models.map((m, i) => {
    const slot = i < GARDEN_SLOT_COUNT ? i : null;
    const roles = allRoles.filter((r) => roleMap[r] === m.id);
    return {
      model: m,
      slot,
      planterLabel: slot == null ? null : `Planter #${slot + 1}`,
      loaded: isLoaded(m),
      hot: m.is_hot === true,
      roles: roles.length ? roles : (m.roles || []),
      loadDisabled: busy || m.is_hot === true,
      unloadDisabled: busy || m.is_hot !== true,
      selected: slot != null && slot === selectedSlot,
    };
  });
  return {
    total,
    overflow,
    notice: overflow ? `Showing ${GARDEN_SLOT_COUNT} of ${total} configured models in Roji Garden` : null,
    emptySlots: Math.max(0, GARDEN_SLOT_COUNT - total),
    selectedEmptySlot: selectedSlot != null && selectedSlot >= total && selectedSlot < GARDEN_SLOT_COUNT ? selectedSlot : null,
    busy,
    cards,
  };
}

/** HTML for the Models tab body. `icon` is injectable so Node tests need no icons.js. */
export function renderModelsHtml(view, { icon = () => '' } = {}) {
  const parts = [];
  if (view.notice) parts.push(`<div class="cafe-notice" role="status">${esc(view.notice)}</div>`);
  if (view.selectedEmptySlot != null) {
    parts.push(`<div class="cafe-notice cafe-notice--soft" role="status">Planter #${view.selectedEmptySlot + 1} is an available model slot. Add a model to your config to plant it.</div>`);
  }
  if (view.busy) parts.push(`<div class="cafe-notice cafe-notice--soft" role="status">Swapping models. One at a time on this GPU.</div>`);
  if (!view.cards.length) parts.push('<div class="cafe-empty">No models configured.</div>');
  for (const c of view.cards) {
    const m = c.model;
    const statusLabel = c.hot ? 'Loaded, hot' : (c.loaded ? 'Loaded' : 'Unloaded');
    parts.push(`
      <article class="model-card${c.selected ? ' is-selected' : ''}" data-model-card="${esc(m.id)}"${c.slot != null ? ` data-slot="${c.slot}"` : ''} tabindex="0">
        <header class="model-card-head">
          <div class="model-card-title">
            <span class="model-card-name">${esc(modelName(m))}</span>
            <span class="model-card-id mono">${esc(m.id)}</span>
          </div>
          ${c.planterLabel ? `<span class="planter-badge">${esc(c.planterLabel)}</span>` : ''}
        </header>
        <div class="model-card-status"><span class="cafe-dot ${c.hot ? 'is-live' : (c.loaded ? 'is-on' : 'is-off')}"></span>${esc(statusLabel)}</div>
        <div class="tag-row">
          ${c.roles.map((r) => `<span class="tag ${roleColor(r)}">${esc(r)}</span>`).join('') || '<span class="cafe-muted">no roles assigned</span>'}
        </div>
        <div class="model-card-actions">
          <button type="button" class="btn-ghost model-action-btn" data-load="${esc(m.id)}" ${c.loadDisabled ? 'disabled' : ''}>${icon('play')} Load</button>
          <button type="button" class="btn-ghost model-action-btn" data-unload="${esc(m.id)}" ${c.unloadDisabled ? 'disabled' : ''}>${icon('power')} Unload</button>
        </div>
      </article>`);
  }
  return parts.join('');
}

export function renderRolesHtml(models, allRoles, roleMap) {
  return allRoles.map((role) => {
    const current = roleMap[role] || '';
    return `
      <label class="role-row">
        <span class="role-row-name mono">${esc(role)}</span>
        <select class="select-input" data-role="${esc(role)}">
          <option value="" ${current === '' ? 'selected' : ''}>Unassigned</option>
          ${models.map((m) => `<option value="${esc(m.id)}" ${current === m.id ? 'selected' : ''}>${esc(modelName(m))}</option>`).join('')}
        </select>
      </label>`;
  }).join('');
}