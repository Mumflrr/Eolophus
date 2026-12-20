// static/js/cafe/stageMapper.js
// Pure, dependency-free mapper from backend stage / SSE events to café engine actions.
// No DOM, no fetch, no EventSource. Contract: shared context §4.1, §4.2, §5.

const deepFreeze = (o) => {
  Object.values(o).forEach((v) => { if (v && typeof v === 'object') deepFreeze(v); });
  return Object.freeze(o);
};

// ── 16 stations (indices 0..15). p = barista walk destination [i, j]; anchor = prop [i, j].
// hitRadius / hitZ are the click hit-test circle (px in 480×300 space, prop height in px);
// say / work are the idle status line and work-pose duration (frames at ~60fps).
export const STATION_STOPS = deepFreeze([
  { index: 0,  id: 'classifier', label: 'Service Desk',    file: 'classifier.py',   p: [2.95, 5.95],  anchor: [2.85, 4.80],  hitRadius: 18, hitZ: 6,  say: 'Service Desk (classifier.py): waiting for your prompt' },
  { index: 1,  id: 'planner',    label: 'Kitchen Hearth',  file: 'planner.py',      p: [7.42, 2.55],  anchor: [7.42, 1.30],  hitRadius: 18, hitZ: 6,  say: 'Kitchen Hearth (planner.py): drafting step-by-step plan', work: 52 },
  { index: 2,  id: 'ideation',   label: 'Espresso Bar',    file: 'ideation.py',     p: [2.30, 2.75],  anchor: [2.30, 1.45],  hitRadius: 18, hitZ: 6,  say: 'Espresso Bar (ideation.py): brewing ideas', work: 50 },
  { index: 3,  id: 'critics',    label: "Critics' Podium", file: 'critics.py',      p: [4.80, 4.70],  anchor: [4.80, 3.70],  hitRadius: 14, hitZ: 8,  say: "Critics' Podium (critics.py): critic_a & critic_b reviewing", work: 54 },
  { index: 4,  id: 'garden',     label: 'Roji Garden',     file: 'models',          p: [11.7, 3.80],  anchor: [12.3, 4.00],  hitRadius: 0,  hitZ: 0,  say: 'Roji Garden (Models & Overrides): tending planter', work: 48 },
  { index: 5,  id: 'freeform',   label: 'Workbench',       file: 'custom:freeform', p: [0.95, 6.05],  anchor: [0.35, 5.20],  hitRadius: 18, hitZ: 6,  say: 'Custom Workbench (freeform): running custom prompt step', work: 52 },
  { index: 6,  id: 'vision',     label: 'Shoji Window',    file: 'vision.py',       p: [-2.15, 2.00], anchor: [-2.40, 0.85], hitRadius: 14, hitZ: 7,  say: 'Shoji Window (vision.py): decoding visual input', work: 46 },
  { index: 7,  id: 'drafter',    label: 'Drafting Desk',   file: 'drafter.py',      p: [-0.65, 2.25], anchor: [-0.75, 1.10], hitRadius: 14, hitZ: 7,  say: 'Drafting Desk (drafter.py): drafting output (draft / draft_short)', work: 54 },
  { index: 8,  id: 'describe',   label: 'Menu Plaques',    file: 'describe.py',     p: [0.65, 2.05],  anchor: [0.62, 0.35],  hitRadius: 14, hitZ: 18, say: 'Menu Plaques (describe.py): writing concise description', work: 42 },
  { index: 9,  id: 'appraiser',  label: 'Tasting Corner',  file: 'appraiser.py',    p: [4.12, 2.65],  anchor: [4.12, 1.55],  hitRadius: 13, hitZ: 6,  say: 'Tasting Corner (appraiser.py): scoring & appraising quality', work: 46 },
  { index: 10, id: 'finalize',   label: 'Pickup Stand',    file: 'finalize.py',     p: [5.40, 2.60],  anchor: [5.38, 1.45],  hitRadius: 13, hitZ: 6,  say: 'Pickup Stand (finalize.py): wrapping final output', work: 44 },
  { index: 11, id: 'distiller',  label: 'Tea Shelf',       file: 'distiller.py',    p: [9.25, 2.25],  anchor: [9.45, 0.90],  hitRadius: 14, hitZ: 8,  say: 'Tea Shelf (distiller.py): distilling key essence', work: 46 },
  { index: 12, id: 'gatekeeper', label: 'Garden Gate',     file: 'gatekeeper.py',   p: [9.10, 4.10],  anchor: [9.75, 3.55],  hitRadius: 12, hitZ: 6,  say: 'Garden Gate (gatekeeper.py): checking gate criteria', work: 42 },
  { index: 13, id: 'validator',  label: 'Validator Desk',  file: 'validator.py',    p: [3.90, 7.70],  anchor: [4.65, 7.55],  hitRadius: 14, hitZ: 6,  say: 'Validator Desk (validator.py): synthesising & validating output', work: 52 },
  { index: 14, id: 'bugfixer',   label: 'Bugfix Bench',    file: 'bugfixer.py',     p: [5.70, 10.90], anchor: [4.80, 10.60], hitRadius: 15, hitZ: 6,  say: 'Bugfix Bench (bugfixer.py): debugging & patching issues', work: 52 },
  { index: 15, id: 'chess',      label: 'Chess Table',     file: 'chess.py',        p: [3.10, 8.20],  anchor: [2.32, 7.65],  hitRadius: 16, hitZ: 4,  say: 'Chess Table (chess.py): evaluating strategy moves', work: 50 },
]);

// ── 10 Roji Garden planter slots (shared context §5)
export const PLANTER_SLOTS = deepFreeze([
  { slotIndex: 0, row: 'A', i: 11.85, j: 0.55, note: 'North engawa edge' },
  { slotIndex: 1, row: 'A', i: 11.85, j: 2.20, note: 'Beside shoji gate' },
  { slotIndex: 2, row: 'A', i: 12.15, j: 3.85, note: 'Nudged right to clear stepping stone' },
  { slotIndex: 3, row: 'A', i: 11.95, j: 5.55, note: 'Clears signpost (11.1, 5.9)' },
  { slotIndex: 4, row: 'A', i: 11.95, j: 7.25, note: 'Clears watering can (11.2, 6.8)' },
  { slotIndex: 5, row: 'B', i: 13.15, j: 0.30, note: 'Near yukimi-dōrō' },
  { slotIndex: 6, row: 'B', i: 13.20, j: 1.95, note: 'Near taiko bridge approach' },
  { slotIndex: 7, row: 'B', i: 13.15, j: 3.60, note: 'Mid garden path' },
  { slotIndex: 8, row: 'B', i: 13.20, j: 5.30, note: 'South-mid garden path' },
  { slotIndex: 9, row: 'B', i: 13.05, j: 7.00, note: 'Clears campfire (14.1, 8.2) & bench' },
]);

// ── Stage-name aliases → station index. Keys are lower-cased.
const STAGE_ALIASES = {
  classify: 0, classifier: 0,
  clarify: 0, clarification_resumed: 0,      // synthetic / clarify-node entries live at the Service Desk
  plan: 1, planner: 1,
  ideation: 2, ideate: 2,
  critic_a: 3, critic_b: 3, critics: 3, critic: 3,
  model_swap: 4, loading_model: 4,
  vision_decode: 6, vision: 6,
  draft: 7, draft_short: 7, drafter: 7,
  describe: 8,
  appraise: 9, appraiser: 9,
  finalize: 10,
  distiller: 11, distill: 11,
  gatekeeper: 12, gate: 12,
  synthesise: 13, synthesize: 13, validate: 13, validator: 13,
  bugfix: 14, bugfixer: 14,
  chess: 15,
};

const DECISION_NAMES = new Set(['decision', 'loop_back', 'loopback', 'retry']);
const SENTINELS = new Set(['complete', 'clarification', 'truncated', 'error']);
const FREEFORM = 5;
const GARDEN = 4;

/** Resolve a raw stage name to a station index (0..15). Unknown / custom:* → 5 (Workbench). */
export function stageToStopIndex(name) {
  if (name == null) return null;
  const key = String(name).trim().toLowerCase();
  if (!key) return null;
  if (Object.prototype.hasOwnProperty.call(STAGE_ALIASES, key)) return STAGE_ALIASES[key];
  return FREEFORM;
}

const firstString = (o, keys) => {
  for (const k of keys) {
    const v = o[k];
    if (typeof v === 'string' && v) return v;
  }
  return null;
};
const clip = (s, n) => {
  s = String(s == null ? '' : s).replace(/\s+/g, ' ').trim();
  return s.length > n ? s.slice(0, n - 1) + '…' : s;
};

function parseRaw(rawEvent) {
  if (rawEvent == null) return null;
  if (typeof rawEvent === 'object') return rawEvent;
  if (typeof rawEvent !== 'string') return null;
  let s = rawEvent.trim();
  if (!s) return null;
  // Tolerate full SSE framing: "event: x\ndata: {...}"
  const dataLines = s.split(/\r?\n/).filter((l) => l.startsWith('data:'));
  if (dataLines.length) s = dataLines.map((l) => l.slice(5).trim()).join('\n');
  try {
    const parsed = JSON.parse(s);
    return parsed && typeof parsed === 'object' ? parsed : null;
  } catch (_) {
    return null;
  }
}

const norm = (kind, stopIndex, stageName, statusText, raw, extra = {}) => ({
  kind,
  stopIndex,
  stageName,
  modelId: null,
  fromStopIndex: null,
  toStopIndex: null,
  statusText,
  raw,
  ...extra,
});

/**
 * Map a raw SSE line / parsed event / stages.log entry to a NormalizedCafeEvent, or null.
 * Accepts: JSON string, "data: {...}" string, stages.log entry ({stage, model, status, retries…}),
 * and sentinels ({type:'complete'|'clarification'|'truncated'|'error', …}).
 */
export function mapStageEvent(rawEvent) {
  const raw = parseRaw(rawEvent);
  if (!raw) return null;

  // Already normalized (e.g. replayed by the UI): pass through.
  if (typeof raw.kind === 'string' && 'stopIndex' in raw && 'statusText' in raw) return raw;

  const type = typeof raw.type === 'string' ? raw.type.toLowerCase()
    : typeof raw.event === 'string' ? raw.event.toLowerCase() : null;
  const stage = typeof raw.stage === 'string' ? raw.stage : null;
  const stageKey = stage ? stage.toLowerCase() : null;

  // ── Terminal / interrupt sentinels
  if (type && SENTINELS.has(type)) {
    if (type === 'complete') {
      const st = raw.status && raw.status !== 'complete' ? String(raw.status) : null;
      return norm('complete', 0, 'complete', st ? `Run ended: ${st}` : 'Run complete', raw);
    }
    if (type === 'clarification') {
      const q = raw.question ? `: ${clip(raw.question, 80)}` : '';
      return norm('clarification', 0, 'clarification', `Waiting for your answer${q}`, raw);
    }
    if (type === 'truncated') {
      const where = raw.stage ? ` at ${raw.stage}` : '';
      const cap = raw.cap != null ? ` (cap ${raw.cap})` : '';
      return norm('truncated', null, raw.stage ? String(raw.stage) : 'truncated', `Output truncated${where}${cap}`, raw);
    }
    return norm('error', null, 'error', `Error: ${clip(raw.message || raw.detail || 'unknown', 100)}`, raw);
  }

  // ── Decision / loop-back / retry-escalation
  const isDecision = (type && DECISION_NAMES.has(type)) || (stageKey && DECISION_NAMES.has(stageKey));
  if (isDecision) {
    const fromName = firstString(raw, ['from_stage', 'fromStage', 'from']);
    const toName = firstString(raw, ['to_stage', 'toStage', 'to']);
    const fromIdx = fromName ? stageToStopIndex(fromName) : null;
    const toIdx = toName ? stageToStopIndex(toName) : null;
    const label = firstString(raw, ['name', 'node', 'decision']) || (type || stageKey);
    const arrow = fromName || toName ? ` (${fromName || '?'} → ${toName || '?'})` : '';
    return norm('decision', null, String(label), `Decision '${label}'${arrow}`, raw, {
      fromStopIndex: fromIdx,
      toStopIndex: toIdx,
    });
  }

  if (!stage) return null;

  // ── Model swap (synthetic stages.log entry or explicit loading event)
  if (stageToStopIndex(stage) === GARDEN) {
    const modelId = firstString(raw, ['model_id', 'modelId', 'to_model', 'target_model', 'new_model', 'model']);
    return norm('model_swap', GARDEN, stage, `Roji Garden: loading ${modelId || 'model'}`, raw, { modelId });
  }

  // ── Plain stage
  const idx = stageToStopIndex(stage);
  const stop = STATION_STOPS[idx];
  const model = firstString(raw, ['model']);
  let text = `${stop.label} (${stop.file})`;
  if (idx === FREEFORM && stageKey.startsWith('custom:')) text = `${stop.label} (${stage})`;
  if (model) text += ` · ${model}`;
  if (raw.retries > 0) text += ` · retry ${raw.retries}`;
  if (raw.status && raw.status !== 'ok') text += ` · ${raw.status}`;
  return norm('stage', idx, stage, text, raw, { modelId: model });
}