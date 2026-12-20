// static/js/views/cafeShell.js
// Binds the static markup in index.html to the coordinator: top-bar controls,
// the tab strip, the bottom status strip, and mounting the four tabs.
// Never touches the <canvas> inside #cafe-canvas-host (only cafeEngine may).
import { toastError } from '../toast.js';
import { runTitle } from './cafePanel/panelLogic.js';
import { mountChatTab } from './cafePanel/chatTab.js';
import { mountHistoryTab } from './cafePanel/historyTab.js';
import { mountModelsTab } from './cafePanel/modelsTab.js';
import { mountSettingsTab } from './cafePanel/settingsTab.js';

export function mountCafeShell(coord) {
  const $ = (id) => document.getElementById(id);
  const canvasHost = $('cafe-canvas-host');

  // ── tabs ─────────────────────────────────────────────────────────────
  const tabBtns = [...document.querySelectorAll('.cafe-tabs [role="tab"]')];
  const panels = {
    chat: $('panel-chat'), previous: $('panel-previous'), models: $('panel-models'), settings: $('panel-settings'),
  };
  function showTab(tab) {
    tabBtns.forEach((b) => {
      const on = b.dataset.tab === tab;
      b.setAttribute('aria-selected', String(on));
      b.tabIndex = on ? 0 : -1;
    });
    Object.entries(panels).forEach(([name, el]) => { el.hidden = name !== tab; });
  }
  tabBtns.forEach((btn, i) => {
    btn.addEventListener('click', () => coord.setTab(btn.dataset.tab));
    btn.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      const next = tabBtns[(i + (e.key === 'ArrowRight' ? 1 : tabBtns.length - 1)) % tabBtns.length];
      coord.setTab(next.dataset.tab);
      next.focus();
    });
  });
  coord.on('tab', showTab);
  showTab(coord.getState().activeTab);

  mountChatTab(panels.chat, coord);
  mountHistoryTab(panels.previous, coord);
  mountModelsTab(panels.models, coord);
  mountSettingsTab(panels.settings, coord);

  // ── top bar ──────────────────────────────────────────────────────────
  const ctl = { glow: $('ctl-glow'), links: $('ctl-links'), ssaa: $('ctl-ssaa'), season: $('ctl-season'), pause: $('ctl-pause') };
  // Anti-aliasing chip cycles Off → Background → Full (prefs.ssaa is always one of those strings).
  const AA_ORDER = ['off', 'pixel', 'bg', 'full'];
  const AA_LABEL = { off: 'Off', pixel: 'Pixel', bg: 'Background', full: 'Full 2×' };
  const syncPrefs = (p) => {
    ctl.glow.setAttribute('aria-pressed', String(!!p.glow));
    ctl.links.setAttribute('aria-pressed', String(!!p.chatLinks));
    ctl.ssaa.setAttribute('aria-pressed', String(p.ssaa !== 'off'));
    ctl.ssaa.textContent = `AA: ${AA_LABEL[p.ssaa] || AA_LABEL.full}`;
    ctl.ssaa.title = 'Anti-aliasing: click to cycle Off / Pixel / Background / Full 2×';
    ctl.season.setAttribute('aria-pressed', String(p.season === 'sakura'));
    ctl.season.textContent = `Season: ${p.season === 'sakura' ? 'Sakura' : 'Momiji'}`;
  };
  ctl.glow.addEventListener('click', () => coord.setPrefs({ glow: !coord.getPrefs().glow }));
  ctl.links.addEventListener('click', () => coord.setPrefs({ chatLinks: !coord.getPrefs().chatLinks }));
  ctl.ssaa.addEventListener('click', () => {
    const i = AA_ORDER.indexOf(coord.getPrefs().ssaa);
    coord.setPrefs({ ssaa: AA_ORDER[(i + 1) % AA_ORDER.length] });
  });
  ctl.season.addEventListener('click', () =>
    coord.setPrefs({ season: coord.getPrefs().season === 'sakura' ? 'momiji' : 'sakura' }));
  ctl.pause.addEventListener('click', () => coord.setCanvasPaused(ctl.pause.getAttribute('aria-pressed') !== 'true'));
  coord.on('prefs', syncPrefs);
  syncPrefs(coord.getPrefs());
  coord.on('paused', (p) => {
    ctl.pause.setAttribute('aria-pressed', String(!!p));
    ctl.pause.textContent = p ? 'Resume' : 'Pause';
  });

  const chip = $('cafe-model-chip');
  chip.addEventListener('click', () => coord.setTab('models'));
  coord.on('models', (models) => {
    const hot = models.find((m) => m.is_hot);
    chip.textContent = hot ? (hot.name || hot.id) : 'No model loaded';
    chip.classList.toggle('is-hot', !!hot);
  });

  // Run Inspector follows the selected chat; with none selected it opens the runs list.
  const inspector = $('dock-inspector');
  coord.on('activeRun', (uuid) => {
    inspector.href = uuid ? `#/runs/${encodeURIComponent(uuid)}/inspect` : '#/runs';
    inspector.title = uuid ? 'Open the full inspector for this chat' : 'Pick a run to inspect';
  });

  // ── status strip ─────────────────────────────────────────────────────
  const statusEl = $('cafe-status');
  const hoverEl = $('cafe-hover');
  coord.on('status', (msg) => { statusEl.textContent = msg || ''; });
  coord.on('hover', (tip) => { hoverEl.textContent = tip || ''; });
  coord.on('station', (s) => { statusEl.textContent = s && s.label ? s.label : ''; });

  let lastError = '';
  coord.on('error', (err) => {
    const msg = err && err.message ? err.message : 'Something went wrong talking to the API.';
    if (msg === lastError) return;      // the 15s refreshes would repeat the same toast
    lastError = msg;
    toastError(msg);
  });
  coord.on('runs', () => { lastError = ''; });

  return { canvasHost, showTab, runTitle };
}