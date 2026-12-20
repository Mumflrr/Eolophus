// static/js/views/cafePanel/settingsTab.js
// "Settings" tab: everything from settings.js (API base URL, SearXNG, config reload,
// pipeline budgets) plus Café Appearance and quick links. Café preferences live in the
// coordinator, which persists them under localStorage key kissaten_cafe_prefs_v1.
import {
  getApiBase, setApiBase, getSearxng, setSearxng, reloadConfig, getHealth, getBudgets, patchBudgets, ApiError,
} from '../../api.js';
import { titleCase } from '../../format.js';
import { toastError, toastSuccess } from '../../toast.js';
import { esc } from './panelLogic.js';

// The engine's eight coats (ids/names/swatches from cafeEngine.js COATS).
const COATS = [
  { id: 'tabby', n: 'Saba Tabby', c: '#969da6' }, { id: 'orange', n: 'Cha-tora', c: '#dc8f4e' },
  { id: 'calico', n: 'Mike Calico', c: '#d97b38' }, { id: 'tuxedo', n: 'Hachiware', c: '#3a3842' },
  { id: 'black', n: 'Kuro', c: '#2e2a35' }, { id: 'cream', n: 'Shiro', c: '#f0e7d6' },
  { id: 'siamese', n: 'Siamese', c: '#b99976' }, { id: 'tortie', n: 'Tortoiseshell', c: '#7a4834' },
];
const MAX_SPRITE_W = 48, MAX_SPRITE_H = 36, MAX_SPRITE_BYTES = 2 * 1024 * 1024;

/** PNG/WebP -> {w,h,g}: g[y][x] = [r,g,b] or null for transparent (the grid cafeEngine blits). */
async function fileToSpriteGrid(file) {
  if (!/^image\/(png|webp)$/.test(file.type)) throw new Error('Choose a PNG or WebP image.');
  if (file.size > MAX_SPRITE_BYTES) throw new Error('That image is over 2 MB.');
  const bmp = await createImageBitmap(file);
  const scale = Math.min(1, MAX_SPRITE_W / bmp.width, MAX_SPRITE_H / bmp.height);
  const w = Math.max(1, Math.round(bmp.width * scale));
  const h = Math.max(1, Math.round(bmp.height * scale));
  const cv = document.createElement('canvas');
  cv.width = w; cv.height = h;
  const ctx = cv.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(bmp, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);
  const g = [];
  for (let y = 0; y < h; y++) {
    const row = [];
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      row.push(data[i + 3] >= 128 ? [data[i], data[i + 1], data[i + 2]] : null);
    }
    g.push(row);
  }
  return { w, h, g };
}

export function mountSettingsTab(root, coord) {
  let budgetsBaseline = {};
  let budgetsSaving = false;

  root.innerHTML = `
    <div class="cafe-scroll">
      <section class="set-card">
        <h3>Café appearance</h3>
        <p>Applies instantly and is remembered in this browser.</p>
        <div class="coat-grid" data-coats role="group" aria-label="Cat coat"></div>
        <div class="set-row"><label>Cat style</label>
          <div class="seg" data-style role="group" aria-label="Cat style">
            <button type="button" data-v="loaf">Loaf</button><button type="button" data-v="stacked">Stacked</button>
          </div></div>
        <div class="set-row"><label>Custom sprite</label>
          <input type="file" data-sprite accept="image/png,image/webp" hidden>
          <button type="button" class="cafe-btn" data-sprite-pick>Upload PNG/WebP</button>
          <button type="button" class="cafe-btn" data-sprite-clear hidden>Remove</button></div>
        <p data-sprite-note>Pixel art up to 48×36 works best; larger images are shrunk. Kept for this session only.</p>
        <div class="set-row"><label>Glow</label><div class="seg" data-pref="glow" role="group" aria-label="Glow"><button type="button" data-v="true">On</button><button type="button" data-v="false">Off</button></div></div>
        <div class="set-row"><label>Chat links</label><div class="seg" data-pref="chatLinks" role="group" aria-label="Chat links"><button type="button" data-v="true">Show</button><button type="button" data-v="false">Hide</button></div></div>
        <div class="set-row"><label>Resolution</label><div class="seg" data-pref="resolution" role="group" aria-label="Render resolution"><button type="button" data-v="1">1×</button><button type="button" data-v="2">2×</button><button type="button" data-v="4">4×</button></div></div>
        <p>Pixels per café pixel. The canvas stays the same size on screen; higher values give smoother, finer curves and edges and cost more per frame.</p>
        <div class="set-row"><label>Pixel density</label><div class="seg" data-pref="density" role="group" aria-label="Pixel density"><button type="button" data-v="1">Standard</button><button type="button" data-v="2">Fine 2×</button></div></div>
        <p>Fine draws outlines, polygons and curves on a 2× finer pixel grid (thinner outlines, smoother diagonals). Needs Anti-aliasing = Pixel and Resolution 2× or 4×. Layout is unchanged.</p>
        <div class="set-row"><label>Anti-aliasing</label><div class="seg" data-pref="ssaa" role="group" aria-label="Anti-aliasing"><button type="button" data-v="off">Off</button><button type="button" data-v="pixel">Pixel</button><button type="button" data-v="bg">Background</button><button type="button" data-v="full">Full 2×</button></div></div>
        <div class="set-row"><label for="cafe-aa-edge">Edge smoothing <span class="cafe-muted" data-edge-val></span></label>
          <input type="range" id="cafe-aa-edge" data-edge min="0" max="1" step="0.05" style="width:130px"></div>
        <p>Pixel keeps the 1× pixel art and anti-aliases only diagonal stair-steps and corners using the extra pixels of 2×/4×; flat areas, straight edges and dithering stay hard. Needs a resolution above 1×. 0% = hard pixels.</p>
        <div class="set-row"><label for="cafe-aa-soft">Softness <span class="cafe-muted" data-soft-val></span></label>
          <input type="range" id="cafe-aa-soft" data-soft min="0" max="1" step="0.05" style="width:130px"></div>
        <p>Background smooths only the café itself and keeps cats and plants crisp. Lower softness sharpens the anti-aliased result (it has no effect with anti-aliasing off).</p>
        <p><strong>Art style</strong> (Pixel anti-aliasing only; 0% = original look)</p>
        <div class="set-row"><label for="cafe-style-outline">Rich outlines <span class="cafe-muted" data-style-val="styleOutline"></span></label>
          <input type="range" id="cafe-style-outline" data-style-slider="styleOutline" min="0" max="1" step="0.05" style="width:130px"></div>
        <div class="set-row"><label for="cafe-style-light">Edge light <span class="cafe-muted" data-style-val="styleLight"></span></label>
          <input type="range" id="cafe-style-light" data-style-slider="styleLight" min="0" max="1" step="0.05" style="width:130px"></div>
        <div class="set-row"><label for="cafe-style-grade">Warm grade <span class="cafe-muted" data-style-val="styleGrade"></span></label>
          <input type="range" id="cafe-style-grade" data-style-slider="styleGrade" min="0" max="1" step="0.05" style="width:130px"></div>
        <div class="set-row"><label for="cafe-style-surface">Surface shading <span class="cafe-muted" data-style-val="styleSurface"></span></label>
          <input type="range" id="cafe-style-surface" data-style-slider="styleSurface" min="0" max="1" step="0.05" style="width:130px"></div>
        <p>Rich outlines tint each outline from the colour it encloses; Edge light adds a warm top-left rim and violet shade inside outlines; Surface shading bands tall faces light-to-dark; Warm grade adds warmth, contrast and a vignette.</p>
        <div class="set-row"><label>Season</label><div class="seg" data-pref="season" role="group" aria-label="Season"><button type="button" data-v="momiji">Momiji</button><button type="button" data-v="sakura">Sakura</button></div></div>
      </section>

      <section class="set-card">
        <h3>Utility views</h3>
        <div class="set-row"><a class="cafe-btn" href="#/pipelines">Pipeline Editor</a><a class="cafe-btn" href="#/lessons">Lessons</a></div>
      </section>

      <section class="set-card">
        <h3>API server</h3>
        <p>Point the GUI at mock_server.py or server.py.</p>
        <label class="cafe-muted" for="cafe-api-base">Base URL</label>
        <div class="set-row"><input class="cafe-field" id="cafe-api-base" value="${esc(getApiBase())}" placeholder="http://localhost:8000">
          <button type="button" class="cafe-btn" data-test>Test</button></div>
        <div data-conn></div>
        <button type="button" class="cafe-btn cafe-btn--primary" data-save-base>Save</button>
      </section>

      <section class="set-card">
        <h3>SearXNG</h3>
        <p>Local search instance for the web-search node. Session-only; resets when the server restarts.</p>
        <div class="set-row"><input class="cafe-field" data-searxng placeholder="http://localhost:8888" aria-label="SearXNG instance URL">
          <button type="button" class="cafe-btn cafe-btn--primary" data-save-searxng>Save</button></div>
      </section>

      <section class="set-card">
        <h3>Config cache</h3>
        <p>Bust in-memory caches after editing YAML by hand.</p>
        <button type="button" class="cafe-btn" data-reload>Reload configuration</button>
      </section>

      <section class="set-card">
        <div class="set-row"><h3 style="flex:1;margin:0">Pipeline budgets</h3><button type="button" class="cafe-btn" data-save-budgets disabled>Save</button></div>
        <p>Token budget per stage of the built-in flow. <span class="mono">-1</span> = unlimited (ultra mode only).</p>
        <div data-budgets><div class="cafe-muted">Loading budgets…</div></div>
      </section>
    </div>`;
  const $ = (s) => root.querySelector(s);

  // ── Café appearance ──────────────────────────────────────────────────
  const coatsEl = $('[data-coats]');
  coatsEl.innerHTML = COATS.map((c) => `
    <button type="button" class="coat-btn" data-coat="${c.id}" aria-pressed="false" title="${esc(c.n)}">
      <span class="coat-swatch" style="background:${c.c}"></span>${esc(c.n.split(' ')[0])}
    </button>`).join('');

  function syncAppearance() {
    const p = coord.getPrefs();
    const hasSprite = !!coord.loadSprite();
    coatsEl.querySelectorAll('[data-coat]').forEach((b) => b.setAttribute('aria-pressed', String(!hasSprite && b.dataset.coat === p.coat)));
    $('[data-style]').querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === p.style)));
    root.querySelectorAll('[data-pref]').forEach((seg) => {
      const cur = String(p[seg.dataset.pref]);
      seg.querySelectorAll('button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === cur)));
    });
    $('[data-sprite-clear]').hidden = !hasSprite;
    const soft = $('[data-soft]');
    soft.value = String(p.ssaaSoftness);
    soft.disabled = p.ssaa === 'off';
    root.querySelectorAll('[data-style-slider]').forEach((sl) => {
      const k = sl.dataset.styleSlider;
      sl.value = String(p[k]);
      sl.disabled = p.ssaa !== 'pixel';
      const lab = root.querySelector(`[data-style-val="${k}"]`);
      if (lab) lab.textContent = `${Math.round(p[k] * 100)}%`;
    });
    const edge = $('[data-edge]');
    edge.value = String(p.pixelEdge);
    edge.disabled = p.ssaa !== 'pixel' || p.resolution < 2;
    $('[data-edge-val]').textContent = `${Math.round(p.pixelEdge * 100)}%`;
    $('[data-soft-val]').textContent = `${Math.round(p.ssaaSoftness * 100)}%`;
  }
  coatsEl.addEventListener('click', (e) => {
    const b = e.target.closest('[data-coat]');
    if (!b) return;
    coord.setCustomSprite(null);                       // a chosen coat replaces any custom sprite
    coord.setPrefs({ coat: b.dataset.coat });
  });
  $('[data-style]').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-v]');
    if (b) coord.setPrefs({ style: b.dataset.v });
  });
  root.querySelectorAll('[data-pref]').forEach((seg) => seg.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-v]');
    if (!b) return;
    const key = seg.dataset.pref;
    coord.setPrefs({
      [key]: key === 'season' || key === 'ssaa' ? b.dataset.v : key === 'resolution' || key === 'density' ? Number(b.dataset.v) : b.dataset.v === 'true',
    });
  }));
  root.querySelectorAll('[data-style-slider]').forEach((sl) => sl.addEventListener('input', (e) => coord.setPrefs({ [sl.dataset.styleSlider]: Number(e.target.value) })));
  $('[data-edge]').addEventListener('input', (e) => coord.setPrefs({ pixelEdge: Number(e.target.value) }));
  $('[data-soft]').addEventListener('input', (e) => coord.setPrefs({ ssaaSoftness: Number(e.target.value) }));
  $('[data-sprite-pick]').addEventListener('click', () => $('[data-sprite]').click());
  $('[data-sprite]').addEventListener('change', async (e) => {
    const file = e.target.files && e.target.files[0];
    e.target.value = '';
    if (!file) return;
    try {
      coord.setCustomSprite(await fileToSpriteGrid(file));
      toastSuccess('Custom sprite applied.');
    } catch (err) { toastError(err.message || 'Could not read that image.'); }
  });
  $('[data-sprite-clear]').addEventListener('click', () => { coord.setCustomSprite(null); syncAppearance(); });
  coord.on('prefs', syncAppearance);
  syncAppearance();

  // ── API server / SearXNG / config (ported from settings.js) ─────────
  $('[data-save-base]').addEventListener('click', () => {
    const val = $('#cafe-api-base').value.trim();
    if (!val) return;
    setApiBase(val);
    toastSuccess('API base URL saved.');
    coord.refreshRuns().catch(() => {});
    coord.refreshModels().catch(() => {});
    loadSearxng(); loadBudgets();
  });
  $('[data-test]').addEventListener('click', async () => {
    const out = $('[data-conn]');
    const input = $('#cafe-api-base').value.trim();
    const prev = getApiBase();
    if (input) setApiBase(input);
    out.innerHTML = '<div class="cafe-muted">Testing…</div>';
    try {
      const h = await getHealth();
      out.innerHTML = `<div class="cafe-notice cafe-notice--soft">Connected. Hot model: <span class="mono">${esc(h.hot_model || 'none')}</span></div>`;
    } catch (err) {
      out.innerHTML = `<div class="cafe-notice cafe-notice--error">${esc(err instanceof ApiError ? err.message : 'Could not connect.')}</div>`;
      if (!input) setApiBase(prev);
    }
  });
  async function loadSearxng() {
    try { const r = await getSearxng(); $('[data-searxng]').value = r.url || ''; } catch { /* base URL probably wrong; Test will say so */ }
  }
  $('[data-save-searxng]').addEventListener('click', async () => {
    const val = $('[data-searxng]').value.trim();
    if (!val) return;
    try { await setSearxng(val); toastSuccess('SearXNG URL updated.'); }
    catch (err) { toastError(err instanceof ApiError ? err.message : 'Could not update SearXNG URL.'); }
  });
  $('[data-reload]').addEventListener('click', async (e) => {
    e.currentTarget.disabled = true;
    try { await reloadConfig(); toastSuccess('Configuration reloaded from disk.'); }
    catch (err) { toastError(err instanceof ApiError ? err.message : 'Reload failed.'); }
    finally { e.currentTarget.disabled = false; }
  });

  // ── budgets ──────────────────────────────────────────────────────────
  const budgetsEl = $('[data-budgets]');
  const saveBudgetsBtn = $('[data-save-budgets]');
  function dirtyBudgets() {
    const dirty = {};
    budgetsEl.querySelectorAll('[data-stage]').forEach((input) => {
      const v = Number(input.value);
      if (!Number.isInteger(v) || v < -1) return;
      if (v !== budgetsBaseline[input.dataset.stage]) dirty[input.dataset.stage] = v;
    });
    return dirty;
  }
  const syncBudgetSave = () => { saveBudgetsBtn.disabled = budgetsSaving || !Object.keys(dirtyBudgets()).length; };
  async function loadBudgets() {
    try {
      const budgets = await getBudgets();
      budgetsBaseline = { ...budgets };
      const stages = Object.keys(budgets).sort();
      budgetsEl.innerHTML = stages.length ? stages.map((s) => `
        <div class="budget-row"><span class="mono">${esc(titleCase(s))}</span>
          <input class="cafe-field" type="number" min="-1" step="1" data-stage="${esc(s)}" value="${budgets[s]}" aria-label="${esc(titleCase(s))} budget"></div>`).join('')
        : '<div class="cafe-muted">No budgets configured.</div>';
      budgetsEl.querySelectorAll('[data-stage]').forEach((input) => input.addEventListener('input', () => {
        input.classList.toggle('dirty', Number(input.value) !== budgetsBaseline[input.dataset.stage]);
        syncBudgetSave();
      }));
      syncBudgetSave();
    } catch (err) {
      budgetsEl.innerHTML = `<div class="cafe-notice cafe-notice--error">${esc(err instanceof ApiError ? err.message : "Can't load budgets.")}</div>`;
    }
  }
  saveBudgetsBtn.addEventListener('click', async () => {
    const dirty = dirtyBudgets();
    const n = Object.keys(dirty).length;
    if (!n) return;
    budgetsSaving = true; saveBudgetsBtn.disabled = true;
    try {
      const res = await patchBudgets(dirty);
      budgetsBaseline = { ...res.budgets };
      budgetsEl.querySelectorAll('[data-stage]').forEach((i) => i.classList.remove('dirty'));
      toastSuccess(`Saved ${n} budget${n === 1 ? '' : 's'}.`);
    } catch (err) { toastError(err instanceof ApiError ? err.message : 'Could not save budgets.'); }
    finally { budgetsSaving = false; syncBudgetSave(); }
  });

  loadSearxng();
  loadBudgets();
}