// static/js/cafe/cafeEngine.js
// Headless-API 2.75D isometric Kissaten renderer, extracted from cat-cafe-harness.html.
//
//  • Zero global DOM coupling: no document.getElementById, no window load hook. The only DOM
//    touched is the <canvas> created in mount() and the offscreen canvases used for baking / SSAA.
//  • No fetch() / EventSource. All data arrives through setModels / setChats / onStageEvent.
//  • Contract: shared context §4.3 (CafeEngine) + Bot 2 playbook §2.2.
//
// All pixel-art primitives, sprites and station props below are ported unchanged from the harness.

import { H, W } from './core/constants.js';
import { resetRenderState, rs } from './core/renderState.js';
import { COATS, buildLoafSprite, buildStackedSprite, mkChick } from './sprites/cats.js';
import { createIsoPixelScene } from './scene/isoScene.js';
import { STATION_STOPS, PLANTER_SLOTS, mapStageEvent } from './stageMapper.js';

export function createCafeEngine() {
  resetRenderState();   // rs is shared module state: every engine starts from the defaults the old closure vars had

  // =========================================================================
  // ENGINE STATE (replaces the harness's DOM-bound globals)
  // =========================================================================
  const MAX_SLOTS = 10;
  const MAX_SEATS = 9;
  const RUNNING_STATUSES = new Set(['running', 'queued', 'active', 'in_progress', 'starting']);

  // Mutable copy of the canonical stations: STOPS[4].p moves to whichever planter is being tended.
  const STOPS = STATION_STOPS.map(s => ({ ...s, p: [...s.p], anchor: [...s.anchor] }));
  const GARDEN_DEFAULT_P = [...STATION_STOPS[4].p];

  let callbacks = {};
  let mounted = false, containerEl = null, canvasEl = null, scene = null, rafId = null, domHandlers = null;
  let bakeCount = 0, drawErrors = 0;

  let pk = 'orange', lastCoat = 'orange';
  let catStyle = 'loaf'; // 'loaf' (matcha apron) | 'stacked' (indigo maekake apron)
  let CUS = null;
  let pos = [...STOPS[0].p];
  let cp = [2.7, 7.1]; // baby chick follower position
  let target = 0;
  let busy = false;
  let paused = false;
  let gardenAction = null;     // { type: 'water', modelId } while a model_swap is being tended
  let activeDecision = null;   // transient { fromStop, toStop, ttl, msg }
  let workTick = 0;
  let statusText = STOPS[0].say;
  let t = 0, f = 0, dir = 1;
  // Anti-aliasing: 'pixel' (1× pixel art expanded to outScale with soft pixel edges) | 'off' (native 480×300) | 'bg' (baked background supersampled 2×, moving sprites native)
  //                | 'full' (whole frame rendered at 960×600, then resolved to 480×300)
  // 1 = plain 2×2 box resolve (softest AA); lower values sharpen the resolved image (0 = crispest).
  // Applies to 'bg' and 'full' resolves.
  // Output resolution: pixels per logical café pixel (1 | 2 | 4). The canvas keeps the same on-screen size;
  // its backing store is W·outScale × H·outScale. AA modes supersample ON TOP of this and resolve back down to it.
  // 'pixel' AA mode: the frame is drawn exactly as the 1× pixel art, then expanded to outScale× with edge-aware anti-aliasing
  // (see expandPixelAA). pixelEdge (0..1) scales how far diagonal corners are cut: 0 = hard pixels, 1 = half-pixel corner cut.
  // 'pixel' mode art-style pass (0..1 each; 0 = off). Works on the 1× frame before expansion:
  //  styleOutline: near-black outlines take a dark, hue-shifted tint of the colour they enclose (selective outlining)
  //  styleLight:   pixels just inside an outline get a warm top-left rim light / cool bottom-right shade (bevel)
  //  styleGrade:   warm grade, a touch of contrast and a soft vignette
  //  styleSurface: tall outlined fills (polygons/rects) get 3 hard tone bands, lit at the top and shaded/violet at the bottom
  // Pixel density (1 | 2) for 'pixel' mode: the frame is drawn on a grid `density`× finer than the logical one. Outlined
  // primitives (pLine/pPoly/pOval/pRect) rasterise on that finer grid with 1-device-px outlines; raw fillRect details keep
  // their logical size. Layout, hit-testing and every logical coordinate are unchanged.
  let liveRun = false;         // true while stage events are driving the barista cat

  // Roji Garden: 10 slot records backed by PLANTER_SLOTS
  const emptySlot = (ps) => ({
    slotIndex: ps.slotIndex, i: ps.i, j: ps.j,
    species: 'mint', stage: 0, empty: true, loaded: false, modelId: null, model: null,
  });
  let slots = PLANTER_SLOTS.map(emptySlot);
  let modelCount = 0;
  let hoverSlot = -1;

  // Customer seating
  let seatByIndex = new Array(MAX_SEATS).fill(null); // seated-cat records
  let linkPairs = [];                                // [[uuidA, uuidB], …] both seated
  let allRuns = [];
  let activeRunUuid = null;
  let selectedRunUuid = null;
  let activeStatus = null;

  const moving = () => Math.hypot(STOPS[target].p[0] - pos[0], STOPS[target].p[1] - pos[1]) > 0.03;

  function emit(name, payload) {
    const fn = callbacks && callbacks[name];
    if (typeof fn !== 'function') return;
    try { fn(payload); } catch (err) { console.error(`[cafeEngine] callback ${name} threw:`, err); }
  }

  function setStatus(msg) {
    if (msg == null || msg === statusText) return;
    statusText = msg;
    emit('onStatusChange', msg);
  }

  const activeIsRunning = () => liveRun || (activeStatus != null && RUNNING_STATUSES.has(String(activeStatus).toLowerCase()));

  // Baby chick companion sprite
  let CHK = null;

  function currentPose() {
    if (moving()) return 'walk' + (f & 3);
    if (busy) {
      if (target === 4 && gardenAction && gardenAction.type === 'water') {
        return (f % 6 < 3) ? 'water0' : 'water1';
      }
      return (f % 6 < 3) ? 'work0' : 'work1';
    }
    if (f % 56 < 3) return 'blink';
    return 'idle';
  }

  // Resolves the live cat grid and its native facing direction (-1 = left, +1 = right)
  function getActiveCatSprite() {
    const pose = currentPose();
    if (catStyle === 'stacked') {
      if (pose.startsWith('walk')) return { grid: buildStackedSprite(pk, 'walk', f & 1), nativeDir: 1 };
      if (pose.startsWith('water')) return { grid: buildStackedSprite(pk, 'water', pose === 'water0' ? 0 : 1), nativeDir: 1 };
      if (pose.startsWith('work')) return { grid: buildStackedSprite(pk, 'work', pose === 'work0' ? 0 : 1), nativeDir: 1 };
      if (pose === 'blink') return { grid: buildStackedSprite(pk, 'idle', 1), nativeDir: 1 };
      const breathe = (f % 32 >= 14 && f % 32 < 22) ? 2 : 0;
      return { grid: buildStackedSprite(pk, 'idle', breathe), nativeDir: 1 };
    }
    return { grid: buildLoafSprite(pk, pose), nativeDir: -1 };
  }

  // =========================================================================
  // SIMULATION STEP + RENDER LOOP
  // =========================================================================
  function stepSim() {
    t++;
    if (t % 7 === 0) f++;
    if (activeDecision && activeDecision.ttl > 0) {
      activeDecision.ttl--;
      if (activeDecision.ttl === 0) activeDecision = null;
    }

    const dest = STOPS[target].p;
    const dx = dest[0] - pos[0], dy = dest[1] - pos[1];
    const dist = Math.hypot(dx, dy);
    if (dist > 0.03) {
      const spd = 0.068;
      pos[0] += (dx / dist) * Math.min(spd, dist);
      pos[1] += (dy / dist) * Math.min(spd, dist);
      dir = (dx - dy) >= 0 ? 1 : -1;
      busy = false;
    } else {
      pos[0] = dest[0];
      pos[1] = dest[1];
      if (workTick > 0) workTick--;
      // Keep working while a live run is driving the cat or a planter is being watered
      busy = workTick > 0 || !!gardenAction || (liveRun && target !== 0);
    }

    const ctX = pos[0] - 0.55 * (dir >= 0 ? 1 : -1);
    const ctY = pos[1] + 0.62;
    cp[0] += (ctX - cp[0]) * 0.06;
    cp[1] += (ctY - cp[1]) * 0.06;
  }

  function reportDrawError(err) {
    drawErrors++;
    if (drawErrors <= 3) console.error('[cafeEngine] render loop error:', err);
  }

  function loop() {
    rafId = null; // this frame is now executing
    if (!mounted || paused) return;
    try {
      stepSim();
      scene.draw(rs.glowOn);
    } catch (err) {
      reportDrawError(err);
    }
    if (mounted && !paused) rafId = requestAnimationFrame(loop);
  }

  // =========================================================================
  // STATIONS, GARDEN & STAGE EVENTS
  // =========================================================================
  function goToStop(idx, msg = null, work = null) {
    target = idx;
    busy = false;
    workTick = work !== null ? work : (STOPS[idx].work || 0);
    setStatus(msg || STOPS[idx].say);
  }

  // Point the garden stop at a planter (barista stands just west of it) or reset to the default spot.
  function setGardenTarget(slot) {
    STOPS[4].p = slot ? [slot.i - 0.65, slot.j] : [...GARDEN_DEFAULT_P];
  }

  function applyStageEvent(ev) {
    switch (ev.kind) {
      case 'stage': {
        liveRun = true;
        gardenAction = null;
        if (ev.stopIndex != null && STOPS[ev.stopIndex]) goToStop(ev.stopIndex, ev.statusText, STOPS[ev.stopIndex].work || 40);
        else setStatus(ev.statusText);
        break;
      }
      case 'model_swap': {
        liveRun = true;
        const slot = ev.modelId != null ? slots.find(s => s.modelId === ev.modelId) : null;
        setGardenTarget(slot || null);
        gardenAction = slot ? { type: 'water', modelId: slot.modelId } : null;
        goToStop(4, ev.statusText, slot ? 0 : 48);
        break;
      }
      case 'decision': {
        const from = ev.fromStopIndex != null ? ev.fromStopIndex : target;
        const to = ev.toStopIndex != null ? ev.toStopIndex : target;
        activeDecision = { fromStop: from, toStop: to, ttl: 110, msg: ev.statusText };
        setStatus(ev.statusText);
        break;
      }
      case 'clarification':
      case 'complete': {
        liveRun = false;
        gardenAction = null;
        goToStop(0, ev.statusText, 0);
        break;
      }
      case 'truncated':
      case 'error':
      default: {
        liveRun = false;
        gardenAction = null;
        setStatus(ev.statusText);
      }
    }
  }

  function onStageEvent(evt) {
    const isNormalized = evt && typeof evt === 'object' && typeof evt.kind === 'string' && 'stopIndex' in evt;
    const ev = isNormalized ? evt : mapStageEvent(evt);
    if (!ev) return;
    applyStageEvent(ev);
  }

  function goToStation(stopIndex, text) {
    const idx = Number(stopIndex);
    if (!Number.isInteger(idx) || idx < 0 || idx >= STOPS.length) return;
    gardenAction = null;
    activeDecision = null;
    if (idx === 4) setGardenTarget(null);
    goToStop(idx, text || null);
  }

  // =========================================================================
  // MODELS (Roji Garden)
  // =========================================================================
  const SPECIES_RULES = [
    ['coffee',   ['planner', 'reasoner', 'synthesise', 'synthesize']],
    ['matcha',   ['drafter', 'bugfix', 'coder']],
    ['lavender', ['ideation', 'critic', 'creative']]
  ];
  // Deterministic species from roles + id + name; default (classifier / fast / describe / anything else) → mint
  function pickSpecies(m) {
    const hay = [].concat(Array.isArray(m.roles) ? m.roles : [], m.id, m.name)
      .filter(Boolean).join(' ').toLowerCase();
    for (const [species, words] of SPECIES_RULES) {
      if (words.some(w => hay.includes(w))) return species;
    }
    return 'mint';
  }

  function setModels(list) {
    const models = Array.isArray(list) ? list.filter(m => m && typeof m === 'object').slice(0, MAX_SLOTS) : [];
    modelCount = models.length;
    slots = PLANTER_SLOTS.map((ps, k) => {
      const m = models[k];
      if (!m) return emptySlot(ps);
      const loaded = m.status === 'loaded' || m.is_hot === true;
      return {
        slotIndex: ps.slotIndex, i: ps.i, j: ps.j,
        species: pickSpecies(m), stage: loaded ? 2 : 1,
        empty: false, loaded, modelId: m.id != null ? m.id : null, model: m,
      };
    });
    // A pending watering pose ends once the model it was tending is confirmed loaded
    if (gardenAction && gardenAction.type === 'water') {
      const s = slots.find(x => x.modelId != null && x.modelId === gardenAction.modelId);
      if (!s || s.loaded) gardenAction = null;
    }
    if (hoverSlot >= 0 && hoverSlot >= slots.length) hoverSlot = -1;
  }

  // =========================================================================
  // CHATS (customer seating)
  // =========================================================================
  function hashStr(s) {
    let h = 0x811c9dc5;
    for (let k = 0; k < s.length; k++) { h ^= s.charCodeAt(k); h = Math.imul(h, 0x01000193); }
    return h >>> 0;
  }
  const COAT_KEYS = Object.keys(COATS);
  const COLLAR_COLORS = ['#f08b4f', '#58b6cf', '#a884d8', '#e8c248', '#6cc28a', '#e86c8c', '#5c8ce0', '#c8a06a'];
  const CHAT_MODES = ['dots', 'reply', 'dots', 'reply', 'idea'];

  const shortId = (uuid) => String(uuid).slice(0, 8);
  const runTitle = (run) => String((run && (run.title || run.prompt)) || '').replace(/\s+/g, ' ').trim();
  const truncate = (s, n) => (s.length > n ? s.slice(0, n - 1) + '…' : s);

  const refsOf = (run) => {
    const ids = new Set();
    if (run && Array.isArray(run.linked_runs)) run.linked_runs.forEach(l => { if (l && l.run_uuid) ids.add(l.run_uuid); });
    if (run && run.parent_run_uuid) ids.add(run.parent_run_uuid);
    return ids;
  };
  const runStamp = (r) => {
    let best = NaN;
    ['updated_at', 'created_at', 'started_at', 'timestamp'].forEach(k => {
      const v = Date.parse(r[k]);
      if (!Number.isNaN(v) && !(v <= best)) best = v;
    });
    return best;
  };

  function setChats(runs, activeUuid) {
    const list = Array.isArray(runs) ? runs.filter(r => r && typeof r.run_uuid === 'string' && r.run_uuid) : [];
    allRuns = list;
    activeRunUuid = typeof activeUuid === 'string' && activeUuid ? activeUuid : null;
    const byId = new Map(list.map(r => [r.run_uuid, r]));
    const activeRun = activeRunUuid ? byId.get(activeRunUuid) || null : null;
    activeStatus = activeRun ? activeRun.status || null : null;

    // Priority: 1) active run  2) runs directly linked to/from it  3) most-recent runs
    const chosen = [];
    const used = new Set();
    const take = (r) => {
      if (r && !used.has(r.run_uuid) && chosen.length < MAX_SEATS) { used.add(r.run_uuid); chosen.push(r); }
    };
    take(activeRun);
    if (activeRun) {
      const mine = refsOf(activeRun);
      list.forEach(r => {
        if (mine.has(r.run_uuid) || refsOf(r).has(activeRunUuid)) take(r);
      });
    }
    const recent = list.map((r, idx) => ({ r, idx, ts: runStamp(r) }));
    recent.sort((a, b) => {
      const an = Number.isNaN(a.ts), bn = Number.isNaN(b.ts);
      if (an !== bn) return an ? 1 : -1;       // runs with timestamps first
      if (!an && a.ts !== b.ts) return b.ts - a.ts; // newest first
      return a.idx - b.idx;                    // otherwise keep API order
    });
    recent.forEach(x => take(x.r));

    // Stable seating: runs that were already seated keep their chair; newcomers fill free seats in order.
    const prev = new Map();
    seatByIndex.forEach((sc, k) => { if (sc) prev.set(sc.runUuid, k); });
    const next = new Array(MAX_SEATS).fill(null);
    const waiting = [];
    chosen.forEach(r => {
      const k = prev.get(r.run_uuid);
      if (k !== undefined) next[k] = r; else waiting.push(r);
    });
    waiting.forEach(r => { const k = next.indexOf(null); if (k >= 0) next[k] = r; });

    seatByIndex = next.map((r, k) => {
      if (!r) return null;
      const h = hashStr(r.run_uuid);
      return {
        seatIndex: k, runUuid: r.run_uuid, run: r,
        coat: COAT_KEYS[h % COAT_KEYS.length],
        baseCollar: COLLAR_COLORS[(h >>> 8) % COLLAR_COLORS.length],
        collar: COLLAR_COLORS[(h >>> 8) % COLLAR_COLORS.length],
        mode: CHAT_MODES[(h >>> 16) % CHAT_MODES.length],
      };
    });

    // Unique undirected link pairs where both ends are seated
    const seatedIds = new Set(seatByIndex.filter(Boolean).map(sc => sc.runUuid));
    const seen = new Set();
    linkPairs = [];
    seatByIndex.forEach(sc => {
      if (!sc) return;
      refsOf(sc.run).forEach(other => {
        if (other === sc.runUuid || !seatedIds.has(other)) return;
        const key = [sc.runUuid, other].sort().join('|');
        if (!seen.has(key)) { seen.add(key); linkPairs.push([sc.runUuid, other]); }
      });
    });

    // Linked clusters share a harmonizing accent: collars follow the selected (else active) chat
    const accentUuid = (selectedRunUuid && seatedIds.has(selectedRunUuid)) ? selectedRunUuid
      : (activeRunUuid && seatedIds.has(activeRunUuid)) ? activeRunUuid : null;
    if (accentUuid) {
      const accent = seatByIndex[seatIndexOfUuid(accentUuid)].baseCollar;
      linkPairs.forEach(([a, b]) => {
        if (a !== accentUuid && b !== accentUuid) return;
        const other = a === accentUuid ? b : a;
        seatByIndex[seatIndexOfUuid(other)].collar = accent;
      });
    }
    if (selectedRunUuid && !seatedIds.has(selectedRunUuid)) selectedRunUuid = null;
  }
  function seatIndexOfUuid(uuid) { return seatByIndex.findIndex(sc => sc && sc.runUuid === uuid); }

  // Every run directly linked to/from `uuid` among all known runs (not only seated ones)
  function linkedRunUuidsOf(uuid) {
    const out = new Set();
    const run = allRuns.find(r => r.run_uuid === uuid);
    if (run) refsOf(run).forEach(id => out.add(id));
    allRuns.forEach(r => { if (r.run_uuid !== uuid && refsOf(r).has(uuid)) out.add(r.run_uuid); });
    out.delete(uuid);
    return [...out];
  }

  // =========================================================================
  // POINTER INTERACTION (hover tooltips + clicks)
  // =========================================================================
  function tooltipFor(hit) {
    if (!hit) return null;
    if (hit.type === 'planter') {
      const s = slots[hit.slotIndex];
      const n = hit.slotIndex + 1;
      if (s.empty) return `Empty Planter #${n} · Available Model Slot`;
      const label = (s.model && s.model.name) || s.modelId;
      return `Planter #${n} · ${label} (${s.loaded ? 'Loaded' : 'Unloaded'})`;
    }
    if (hit.type === 'chat') {
      const sc = seatByIndex[hit.seatIndex];
      return `Chat ${shortId(sc.runUuid)} · "${truncate(runTitle(sc.run), 36)}"`;
    }
    const st = STOPS[hit.stopIndex];
    return `${st.label} (${st.file})`;
  }

  function pointerToCanvas(evt) {
    if (!canvasEl) return null;
    const rect = canvasEl.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    return [((evt.clientX - rect.left) / rect.width) * W, ((evt.clientY - rect.top) / rect.height) * H];
  }

  let lastHoverText = null;
  function setHover(hit) {
    const text = tooltipFor(hit);
    hoverSlot = hit && hit.type === 'planter' ? hit.slotIndex : -1;
    if (canvasEl) canvasEl.style.cursor = hit ? 'pointer' : 'default';
    if (text !== lastHoverText) {   // changed-only
      lastHoverText = text;
      emit('onHoverChange', text);
    }
  }

  function onPointerMove(evt) {
    const p = pointerToCanvas(evt);
    setHover(p && scene ? scene.hitTest(p[0], p[1]) : null);
  }
  function onPointerLeave() { setHover(null); }

  function onPointerClick(evt) {
    const p = pointerToCanvas(evt);
    const hit = p && scene ? scene.hitTest(p[0], p[1]) : null;
    if (!hit) return;

    if (hit.type === 'planter') {
      const s = slots[hit.slotIndex];
      if (!liveRun) {
        setGardenTarget(s);
        gardenAction = null;
        activeDecision = null;
        goToStop(4, s.empty
          ? `Roji Garden: Planter #${hit.slotIndex + 1} is an empty model slot`
          : `Roji Garden: inspecting Planter #${hit.slotIndex + 1} (${(s.model && s.model.name) || s.modelId})`, 26);
      }
      emit('onClickPlanter', { slotIndex: s.slotIndex, modelId: s.modelId, model: s.model, isEmpty: s.empty });
    } else if (hit.type === 'chat') {
      const sc = seatByIndex[hit.seatIndex];
      selectedRunUuid = selectedRunUuid === sc.runUuid ? null : sc.runUuid;
      setChats(allRuns, activeRunUuid); // refresh the harmonizing accent for the new selection
      setStatus(selectedRunUuid
        ? `Chat ${shortId(sc.runUuid)} · "${truncate(runTitle(sc.run), 60)}"`
        : 'Cleared chat highlight — click any mini cat or station to inspect');
      emit('onClickChat', { runUuid: sc.runUuid, seatIndex: sc.seatIndex, linkedRunUuids: linkedRunUuidsOf(sc.runUuid) });
    } else {
      const st = STOPS[hit.stopIndex];
      if (!liveRun) {
        gardenAction = null;
        activeDecision = null;
        goToStop(hit.stopIndex);
      }
      emit('onClickStation', { stopIndex: st.index, stationId: st.id, label: st.label });
    }
  }

  // =========================================================================
  // PUBLIC API
  // =========================================================================
  // Live view of engine state handed to the scene: getters read the current value on every access.
  const sceneView = {
    get activeDecision() { return activeDecision; },
    get activeIsRunning() { return activeIsRunning; },
    get activeRunUuid() { return activeRunUuid; },
    get bakeCount() { return bakeCount; }, set bakeCount(v) { bakeCount = v; },
    get busy() { return busy; },
    get catStyle() { return catStyle; },
    get CHK() { return CHK; },
    get cp() { return cp; },
    get CUS() { return CUS; },
    get dir() { return dir; },
    get f() { return f; },
    get gardenAction() { return gardenAction; },
    get getActiveCatSprite() { return getActiveCatSprite; },
    get hoverSlot() { return hoverSlot; },
    get linkPairs() { return linkPairs; },
    get moving() { return moving; },
    get pk() { return pk; },
    get pos() { return pos; },
    get seatByIndex() { return seatByIndex; },
    get selectedRunUuid() { return selectedRunUuid; },
    get slots() { return slots; },
    get STOPS() { return STOPS; },
    get t() { return t; },
    get target() { return target; },
  };

  function mount(el, cbs = {}) {
    if (!el) throw new Error('cafeEngine.mount: containerEl is required');
    if (mounted) unmount();
    callbacks = cbs || {};
    containerEl = el;

    const cv = document.createElement('canvas');
    cv.className = 'cafe-canvas';
    cv.width = W; cv.height = H;
    Object.assign(cv.style, {
      imageRendering: 'pixelated', aspectRatio: '8 / 5', width: '100%', display: 'block', touchAction: 'manipulation',
    });
    el.textContent = '';
    el.appendChild(cv);
    canvasEl = cv;

    scene = createIsoPixelScene(cv, sceneView);
    domHandlers = { click: onPointerClick, mousemove: onPointerMove, mouseleave: onPointerLeave };
    Object.entries(domHandlers).forEach(([type, fn]) => cv.addEventListener(type, fn));
    mounted = true;
    lastHoverText = null;

    try { scene.draw(rs.glowOn); } catch (err) { reportDrawError(err); }
    if (!paused) rafId = requestAnimationFrame(loop);
    emit('onStatusChange', statusText);
  }

  function unmount() {
    if (rafId != null) { cancelAnimationFrame(rafId); rafId = null; }
    if (canvasEl && domHandlers) {
      Object.entries(domHandlers).forEach(([type, fn]) => canvasEl.removeEventListener(type, fn));
    }
    if (containerEl) containerEl.textContent = '';
    domHandlers = null; canvasEl = null; containerEl = null; scene = null;
    mounted = false;
    hoverSlot = -1;
  }

  // Halts / resumes RAF only. The baked 2× isometric background lives in the scene and is untouched.
  function setPaused(p) {
    paused = !!p;
    if (paused) {
      if (rafId != null) { cancelAnimationFrame(rafId); rafId = null; }
    } else if (mounted && rafId == null) {
      rafId = requestAnimationFrame(loop);
    }
  }

  function setOptions(o = {}) {
    let rebake = false;
    if (typeof o.glow === 'boolean') rs.glowOn = o.glow;
    if (typeof o.chatLinks === 'boolean') rs.chatLinksOn = o.chatLinks;
    // ssaa: true → 'full', false → 'off' (back-compat) or an explicit 'off' | 'bg' | 'full'.
    // Switching modes only re-bakes when the background resolution changes (off ↔ bg/full).
    if (o.ssaa === true || o.ssaa === false || o.ssaa === 'off' || o.ssaa === 'bg' || o.ssaa === 'full' || o.ssaa === 'pixel') {
      rs.ssaaMode = o.ssaa === true ? 'full' : o.ssaa === false ? 'off' : o.ssaa;
    } else if (o.ssaa === 'hires') {                    // legacy experimental mode = AA off at a denser output
      rs.ssaaMode = 'off';
      if (typeof o.outScale !== 'number') rs.outScale = rs.ssaaScale >= 3 ? 4 : 2;
    }
    if (typeof o.outScale === 'number' && Number.isFinite(o.outScale)) {
      rs.outScale = o.outScale >= 3 ? 4 : o.outScale >= 1.5 ? 2 : 1;
      if (scene) scene.reresolve();
    }
    if (typeof o.ssaaScale === 'number' && Number.isFinite(o.ssaaScale)) {
      rs.ssaaScale = Math.min(4, Math.max(2, Math.round(o.ssaaScale)));
      if (scene) scene.reresolve();
    }
    if (typeof o.ssaaSoftness === 'number' && Number.isFinite(o.ssaaSoftness)) {
      rs.ssaaSoftness = Math.min(1, Math.max(0, o.ssaaSoftness));
      if (scene) scene.reresolve();
    }
    if (o.density === 1 || o.density === 2) { if (o.density !== rs.density) { rs.density = o.density; rebake = true; } }
    if (typeof o.styleSurface === 'number' && Number.isFinite(o.styleSurface)) {
      const v = Math.min(1, Math.max(0, o.styleSurface));
      if (v !== rs.styleSurface) { rs.styleSurface = v; rebake = true; }        // bands are baked into the background layer
    }
    for (const [k, set] of [['styleOutline', (v) => { rs.styleOutline = v; }], ['styleLight', (v) => { rs.styleLight = v; }], ['styleGrade', (v) => { rs.styleGrade = v; }]]) {
      if (typeof o[k] === 'number' && Number.isFinite(o[k])) { set(Math.min(1, Math.max(0, o[k]))); if (scene) scene.reresolve(); }
    }
    if (typeof o.pixelEdge === 'number' && Number.isFinite(o.pixelEdge)) {
      rs.pixelEdge = Math.min(1, Math.max(0, o.pixelEdge));
      if (scene) scene.reresolve();
    }
    if ((o.season === 'momiji' || o.season === 'sakura') && o.season !== rs.seasonMode) { rs.seasonMode = o.season; rebake = true; }
    if (rebake && scene) scene.invalidate();
    // While paused no RAF runs, so repaint once to show the change (handy when tuning AA/resolution).
    if (mounted && paused && scene) { try { scene.draw(rs.glowOn); } catch (err) { reportDrawError(err); } }
  }

  function setCatAppearance(o = {}) {
    if (o.style === 'loaf' || o.style === 'stacked') catStyle = o.style;
    if (Object.prototype.hasOwnProperty.call(o, 'customSprite')) {
      const cs = o.customSprite;
      if (cs && Array.isArray(cs.g) && cs.g.length) {
        CUS = { w: cs.w || cs.g[0].length, h: cs.h || cs.g.length, g: cs.g };
        pk = 'custom';
      } else {
        CUS = null;
        if (pk === 'custom') pk = lastCoat;
      }
    }
    if (typeof o.coat === 'string' && COATS[o.coat]) { lastCoat = o.coat; pk = o.coat; }
  }

  function getState() {
    return {
      paused,
      targetStop: target,
      activeRunUuid,
      options: { glow: rs.glowOn, chatLinks: rs.chatLinksOn, ssaa: rs.ssaaMode !== 'off', ssaaMode: rs.ssaaMode, ssaaScale: rs.ssaaScale, ssaaSoftness: rs.ssaaSoftness, outScale: rs.outScale, pixelEdge: rs.pixelEdge, styleOutline: rs.styleOutline, styleLight: rs.styleLight, styleGrade: rs.styleGrade, styleSurface: rs.styleSurface, density: rs.density, season: rs.seasonMode },
      modelSlotCount: modelCount,
      seatedChatCount: seatByIndex.filter(Boolean).length,
      // extras (diagnostics for tests / Bot 3)
      mounted, bakeCount, selectedRunUuid, liveRun, statusText,
      seatedRunUuids: seatByIndex.map(sc => (sc ? sc.runUuid : null)),
    };
  }

  CHK = mkChick();

  return {
    mount, unmount, setPaused, setModels, setChats, onStageEvent,
    setOptions, setCatAppearance, goToStation, getState,
  };
}