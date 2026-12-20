// static/js/views/cafePanel/historyTab.js
// "Previous" tab: GET /runs with search, status dot, timestamp and link/branch badges.
// Selecting a row selects that chat in the coordinator, which seats/highlights its mini cat
// (and, through cafeEngine, its linked arcs) and opens it in the Chat tab.
import { fmtRelativeTime } from '../../format.js';
import { esc, runTitle, filterRuns, runCounts } from './panelLogic.js';

const LIVE = new Set(['running', 'queued', 'pending', 'active', 'in_progress', 'starting']);
const dotClass = (status) => {
  const s = String(status || '').toLowerCase();
  if (LIVE.has(s)) return 'is-live';
  if (s === 'waiting_for_clarification') return 'is-wait';
  if (s === 'error' || s === 'unresolvable') return 'is-error';
  if (s === 'complete') return 'is-on';
  return '';
};
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

export function mountHistoryTab(root, coord) {
  root.innerHTML = `
    <div class="hist-search"><input class="cafe-field" type="search" placeholder="Search chats" aria-label="Search chats" data-search></div>
    <div class="cafe-scroll" data-list></div>`;
  const listEl = root.querySelector('[data-list]');
  const searchEl = root.querySelector('[data-search]');

  function render() {
    const runs = coord.getRuns();
    const active = coord.getState().activeRunUuid;
    const rows = filterRuns(runs, searchEl.value);
    if (!rows.length) {
      listEl.innerHTML = `<div class="cafe-empty">${runs.length ? 'No chats match that search.' : 'No chats yet. Send a message from the Chat tab to seat the first cat.'}</div>`;
      return;
    }
    listEl.innerHTML = rows.map((r) => {
      const c = runCounts(r, runs);
      const when = r.updated_at || r.created_at || r.started_at;
      return `
        <button type="button" class="hist-row${r.run_uuid === active ? ' is-active' : ''}" data-run="${esc(r.run_uuid)}">
          <span class="hist-row-top"><span class="cafe-dot ${dotClass(r.status)}"></span><span class="hist-row-title">${esc(runTitle(r, 60))}</span></span>
          <span class="hist-row-meta">
            ${when ? `<span>${esc(fmtRelativeTime(when))}</span>` : ''}
            ${c.links ? `<span class="hist-badge" title="Linked chats">${plural(c.links, 'link')}</span>` : ''}
            ${c.branches ? `<span class="hist-badge" title="Chats branched from this one">${plural(c.branches, 'branch')}</span>` : ''}
            ${c.parent ? '<span class="hist-badge" title="This chat was branched from another">branch</span>' : ''}
          </span>
        </button>`;
    }).join('');
  }

  listEl.addEventListener('click', (e) => {
    const row = e.target.closest('[data-run]');
    if (!row) return;
    coord.setTab('chat');
    coord.selectRun(row.dataset.run);
  });
  searchEl.addEventListener('input', render);
  coord.on('runs', render);
  coord.on('activeRun', render);
  render();
}