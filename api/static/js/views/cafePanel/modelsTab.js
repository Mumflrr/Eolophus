// static/js/views/cafePanel/modelsTab.js
// "Models" tab: synced 10-planter Roji Garden panel. Keeps models.js's single-GPU
// busy lock, role colours (panelLogic.ROLE_COLORS) and optimistic roleOverrides.
// What to show is decided in panelLogic.buildModelsView (unit-tested); this file is DOM + API.
import { loadModel, unloadModel, reassignRole, ALL_ROLES, ApiError } from '../../api.js';
import { icon } from '../../icons.js';
import { titleCase } from '../../format.js';
import { toast, toastError, toastSuccess } from '../../toast.js';
import {
  buildModelsView, renderModelsHtml, renderRolesHtml, effectiveRoleMap,
} from './panelLogic.js';

export function mountModelsTab(root, coord) {
  root.innerHTML = `
    <div class="cafe-scroll" data-scroll>
      <div data-cards></div>
      <details class="roles-details" data-roles-details>
        <summary>Role assignment</summary>
        <p class="cafe-muted">Which model handles each pipeline stage.</p>
        <div data-roles></div>
      </details>
    </div>`;
  const cardsEl = root.querySelector('[data-cards]');
  const rolesEl = root.querySelector('[data-roles]');
  const scrollEl = root.querySelector('[data-scroll]');

  let busy = false;                 // true while a load/unload is in flight: locks EVERY control
  const roleOverrides = {};         // role -> modelId, optimistic client-side layer
  let selectedSlot = coord.getState().selectedPlanterSlot;

  function render() {
    const models = coord.getModels();
    const roleMap = effectiveRoleMap(models, ALL_ROLES, roleOverrides);
    const view = buildModelsView(models, { busy, selectedSlot, roleMap, allRoles: ALL_ROLES });
    cardsEl.innerHTML = renderModelsHtml(view, { icon });
    // The role selects keep focus/value while a swap runs; only rebuild them when models change.
    if (!rolesEl.dataset.sig || rolesEl.dataset.sig !== JSON.stringify([models.map((m) => m.id), roleMap])) {
      rolesEl.innerHTML = renderRolesHtml(models, ALL_ROLES, roleMap);
      rolesEl.dataset.sig = JSON.stringify([models.map((m) => m.id), roleMap]);
    }
    rolesEl.querySelectorAll('select').forEach((s) => { s.disabled = busy; });
  }

  async function swap(modelId, kind) {
    if (busy) return;
    busy = true;
    render();
    if (kind === 'load') toast(`Loading ${modelId}… this can take a few minutes on a cold start.`, 'info');
    try {
      await (kind === 'load' ? loadModel(modelId) : unloadModel(modelId));
      toastSuccess(kind === 'load' ? `${modelId} is now hot.` : `${modelId} unloaded.`);
    } catch (err) {
      toastError(err instanceof ApiError ? err.message : `Failed to ${kind} ${modelId}.`);
    } finally {
      busy = false;
      try { await coord.refreshModels(); } catch { render(); }   // refreshModels also feeds cafeEngine.setModels
    }
  }

  cardsEl.addEventListener('click', (e) => {
    const load = e.target.closest('[data-load]');
    const unload = e.target.closest('[data-unload]');
    if (load) { if (!load.disabled) swap(load.dataset.load, 'load'); return; }
    if (unload) { if (!unload.disabled) swap(unload.dataset.unload, 'unload'); return; }
    const card = e.target.closest('[data-slot]');
    if (card) coord.focusPlanter(Number(card.dataset.slot));
  });
  cardsEl.addEventListener('keydown', (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    if (e.target.closest('button')) return;
    const card = e.target.closest('[data-slot]');
    if (card) { e.preventDefault(); coord.focusPlanter(Number(card.dataset.slot)); }
  });

  rolesEl.addEventListener('change', async (e) => {
    const sel = e.target.closest('[data-role]');
    if (!sel || !sel.value) return;
    const role = sel.dataset.role;
    sel.disabled = true;
    try {
      await reassignRole(sel.value, role);
      roleOverrides[role] = sel.value;
      toastSuccess(`${titleCase(role)} → ${sel.value}`);
      render();
    } catch (err) {
      toastError(err instanceof ApiError ? err.message : 'Could not reassign role.');
    } finally { sel.disabled = busy; }
  });

  coord.on('models', render);
  coord.on('planter', ({ slotIndex }) => {
    selectedSlot = slotIndex;
    render();
    const card = cardsEl.querySelector(`[data-slot="${slotIndex}"]`);
    if (card) card.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  });
  render();
}