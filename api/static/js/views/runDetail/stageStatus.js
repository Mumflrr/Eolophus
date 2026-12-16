// runDetail/stageStatus.js — pure classification logic for a single
// stage-log entry, ported line-for-line from the old runDetail.js's
// stageNode()/runTotalsSummary()/fmtMib(). No DOM here — nodeRail.js
// (rendering) and scrubber.js both consume this so the underlying
// semantics can never drift between "the rail" and "the timeline HUD".
//
// Kept deliberately faithful to the original rather than redesigned:
// this is the one part of the whole rebuild that encodes real product
// knowledge (what an escalation vs. a flash-swap vs. a retry actually
// means, gathered from clients/llm.py's call_role escalation walk and
// pipeline/graph.py's model-swap handling) that isn't recoverable by
// reading the API contract alone.

/**
 * @typedef {Object} StageClassification
 * @property {'ok'|'active'|'error'} dotClass  - base visual state
 * @property {boolean} isSwapEntry    - synthetic stage:"model_swap" entry
 * @property {boolean} isResumeEntry  - synthetic stage:"clarification_resumed" entry
 * @property {boolean} showSwap       - prev entry used a different model
 *                                      (any stage transition, not just this one)
 * @property {boolean} isEscalation   - showSwap AND same `stage` as prev —
 *                                      call_role's internal escalation walk
 *                                      re-dispatching to a bigger model
 * @property {number}  retries        - s.retries, 0 if none
 * @property {boolean} isBadStatus    - s.status present and not "ok"
 * @property {string|null} displayName - titleCase'd stage name ("model_swap" -> "Model Swap")
 */

/** @param {Object} s - a stage-log entry, @param {Object|undefined} prev - the entry before it */
export function classifyStage(s, prev) {
  const isSwapEntry = s.stage === 'model_swap';
  const isResumeEntry = s.stage === 'clarification_resumed';
  const dotClass = isSwapEntry || isResumeEntry ? 'active' : s.status === 'ok' || !s.status ? 'ok' : 'error';
  const showSwap = !isSwapEntry && !isResumeEntry && !!(prev && prev.model && s.model && prev.model !== s.model);
  const isEscalation = showSwap && prev.stage === s.stage;

  return {
    dotClass,
    isSwapEntry,
    isResumeEntry,
    showSwap,
    isEscalation,
    retries: s.retries || 0,
    isBadStatus: !!(s.status && s.status !== 'ok'),
    swapFromModel: showSwap ? prev.model : null,
  };
}

/** MiB/GiB formatter — identical to the old fmtMib. */
export function fmtMib(mib) {
  return mib >= 1024 ? `${(mib / 1024).toFixed(2)} GiB` : `${Math.round(mib)} MiB`;
}

/**
 * Carry-forward memory reading per model, computed across the FULL
 * chronological stage history (every exchange's stages concatenated in
 * order) — not reset per exchange. Model memory footprint is a fact
 * about whichever model is currently resident, not about any one turn,
 * so a reading taken in exchange 0 should still "carry" onto exchange 3's
 * stages that reuse the same model with no fresh load in between, exactly
 * as the original flat-array version did.
 *
 * @param {import('./turns.js').Exchange[]} exchanges
 * @returns {Map<number, {mem: Object|null, carried: boolean}[]>} exchange.index -> effMem[] parallel to exchange.stages
 */
export function computeEffectiveMemory(exchanges) {
  const lastMemoryByModel = {};
  const result = new Map();
  for (const ex of exchanges) {
    const effMem = ex.stages.map((s) => {
      if (s.memory_mib) {
        lastMemoryByModel[s.model] = s.memory_mib;
        return { mem: s.memory_mib, carried: false };
      }
      const carried = s.model && lastMemoryByModel[s.model];
      return carried ? { mem: carried, carried: true } : { mem: null, carried: false };
    });
    result.set(ex.index, effMem);
  }
  return result;
}

/**
 * Same carry-forward as computeEffectiveMemory, but for a single live
 * stage array not yet attached to any Exchange (the in-flight exchange
 * while its SSE stream is open — see nodeRail.js). Needs the memory
 * state already accumulated from every PRIOR exchange so a model that
 * loaded earlier in the run still shows as "carried" on live stages that
 * reuse it, rather than resetting to blank the instant a turn starts
 * streaming.
 *
 * @param {import('./turns.js').Exchange[]} priorExchanges - every exchange BEFORE the live one
 * @param {Object[]} liveStages
 */
export function computeEffectiveMemoryForLive(priorExchanges, liveStages) {
  const lastMemoryByModel = {};
  for (const ex of priorExchanges) {
    for (const s of ex.stages) {
      if (s.memory_mib) lastMemoryByModel[s.model] = s.memory_mib;
    }
  }
  return liveStages.map((s) => {
    if (s.memory_mib) {
      lastMemoryByModel[s.model] = s.memory_mib;
      return { mem: s.memory_mib, carried: false };
    }
    const carried = s.model && lastMemoryByModel[s.model];
    return carried ? { mem: carried, carried: true } : { mem: null, carried: false };
  });
}

/**
 * Token/memory totals for one set of stages (one exchange, or the whole
 * run — caller decides scope by what it passes in). Ported from
 * runTotalsSummary(), generalized off the module-global `data.stages`.
 * Peak VRAM/RAM is the largest single reading seen, not a sum — models
 * are flash-swapped one at a time onto the same card, never resident
 * concurrently (model_manager.py's EXCLUSIVE_MODELS/_stop_current), so
 * summing would imply simultaneous usage that never happens.
 *
 * @param {Object[]} stages
 * @returns {{tokensIn:number, tokensOut:number, peakGpuMib:number|null, peakHostMib:number|null}}
 */
export function stageTotals(stages) {
  let tokensIn = 0, tokensOut = 0, peakGpuMib = null, peakHostMib = null;
  for (const s of stages) {
    tokensIn += s.tokens_in || 0;
    tokensOut += s.tokens_out || 0;
    const g = s.memory_mib && s.memory_mib.gpu_total;
    const h = s.memory_mib && s.memory_mib.host_total;
    if (g != null && (peakGpuMib === null || g > peakGpuMib)) peakGpuMib = g;
    if (h != null && (peakHostMib === null || h > peakHostMib)) peakHostMib = h;
  }
  return { tokensIn, tokensOut, peakGpuMib, peakHostMib };
}

/** True if isUltraRun's model_swap heuristic fires anywhere in these stages. */
export function hasModelSwap(stages) {
  return stages.some((s) => s.stage === 'model_swap');
}

// ── Shared accent logic — moved here (not nodeRail.js) specifically so
// scrubber.js's per-exchange summary dots and nodeRail.js's per-stage
// dots can never disagree about what color a given stage is. ──

/**
 * Primary accent for one stage entry — one of 'purple'|'red'|'blue'|
 * 'orange'|'green', matching components.css's existing --c-{color}
 * variables (and their -dim/-border pairs) exactly. Priority order when
 * a stage carries more than one simultaneous signal (see classifyStage's
 * doc comment): escalation beats error beats active(swap/resume) beats
 * retried beats plain-ok.
 * @param {StageClassification} classification
 */
export function primaryAccent(classification) {
  if (classification.isEscalation) return 'purple';
  if (classification.dotClass === 'error') return 'red';
  if (classification.dotClass === 'active') return 'blue';
  if (classification.retries > 0) return 'orange';
  return 'green';
}

const ACCENT_RANK = { green: 0, blue: 1, orange: 2, red: 3, purple: 4 };

/**
 * The single worst accent across a whole set of stages (e.g. one
 * exchange), for the scrubber's compact per-exchange summary dot and
 * "Status" filter — same priority order as primaryAccent, just reduced
 * across every stage instead of one.
 * @param {Object[]} stages
 * @returns {'green'|'blue'|'orange'|'red'|'purple'} 'green' for an empty list
 */
export function worstAccent(stages) {
  let worst = 'green';
  for (let i = 0; i < stages.length; i++) {
    const accent = primaryAccent(classifyStage(stages[i], stages[i - 1]));
    if (ACCENT_RANK[accent] > ACCENT_RANK[worst]) worst = accent;
  }
  return worst;
}

/**
 * Heuristic for "did this turn re-plan" — there's no stored replan flag
 * on a chat message (sendChatMessage's `replan` is a request param, not
 * echoed back into storage), but api.js's own doc comment confirms a
 * non-replan follow-up "reuses this run's already-established
 * classification/plan" — i.e. it skips classify_node/plan_node entirely.
 * So seeing either stage actually run in a turn is real evidence it
 * re-planned, not just an assumption. Named accordingly as a heuristic,
 * not treated as ground truth the way classifyStage's fields are.
 * @param {Object[]} stages
 */
export function wasReplanHeuristic(stages) {
  return stages.some((s) => s.stage === 'classify' || s.stage === 'plan');
}