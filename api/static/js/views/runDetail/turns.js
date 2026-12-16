// runDetail/turns.js — the adapter layer.
//
// The API returns four separate flat structures that all need to be
// re-grouped by "which chat exchange does this belong to" before the
// 3-pane view (rail | chat | code panel) can show one exchange at a time:
//
//   run.stages          — the ORIGINAL run's node/stage activity only.
//                          (clients/llm.py's _log_stage_entry writes to
//                          Path(state["run_dir"])/"stages.log", and
//                          state["run_dir"] is the top-level run_dir only
//                          for the original run — see paths.py.)
//   run.turn_stages      — { seq: [stage entries] }, one key per chat
//                          follow-up turn (added alongside chat_artifacts/
//                          turn_iterations — same turns/<seq>/ directory,
//                          same per-line JSON shape as run.stages).
//   run.chat_artifacts   — { seq: { classification: {...}, draft: {...} } }
//   run.turn_iterations  — { seq: { iteration: { fixed: {...}, ... } } }
//   chat.messages        — flat, oldest-first: { seq, role, content,
//                          created_at, node_id, lessons_used, run_iteration }
//
// buildExchanges() below turns all of that into a single ordered array,
// one entry per user turn (exchange 0 = the original run, which has no
// user chat message of its own — chat.messages only ever gets an
// assistant reply appended for it, see runs.py's _run_pipeline_thread).
//
// This is the ONLY module that should know about turns/<seq>/ directory
// layout or stages.log's shape — nodeRail.js, chatPanel.js, codePanel.js,
// and scrubber.js all consume Exchange objects and nothing else, so a
// backend change to how turns are stored only ever needs a change here.

/**
 * @typedef {Object} Exchange
 * @property {number} index         - 0-based position in the run (0 = original run)
 * @property {number|null} userSeq  - chat.messages seq of the triggering user
 *                                     message, or null for exchange 0
 * @property {Object|null} userMessage      - the user chat message, or null for exchange 0
 * @property {Object[]} assistantMessages   - usually one, occasionally more
 *                                             (e.g. a halt notice + a later reply)
 * @property {Object[]} stages      - this exchange's stage/node log entries, in order
 * @property {Object} artifacts     - this exchange's artifact snapshot
 *                                     (classification/draft/etc.), {} if none
 * @property {Object} iterations    - this exchange's correction-loop snapshots,
 *                                     {} if this exchange never looped
 * @property {string} artifactKey   - the key chat_artifacts/turn_iterations/
 *                                     turn_stages use for this exchange
 *                                     ("run" for exchange 0, else String(userSeq))
 */

/**
 * Build one Exchange per chat turn, oldest first.
 *
 * @param {Object} run  - GET /run/{uuid} response
 * @param {Object} chat - GET /chat/{uuid} response
 * @returns {Exchange[]}
 */
export function buildExchanges(run, chat) {
  const messages = (chat && chat.messages) || [];

  // Exchange 0 is always the original run — it owns run.stages,
  // run.artifacts/run.iterations (NOT chat_artifacts/turn_iterations,
  // which are turn-scoped only), and whatever leading assistant-only
  // message(s) precede the first user message in chat.messages (there's
  // no synthetic user message for the original task — see module header).
  const firstUserIdx = messages.findIndex((m) => m.role === 'user');
  const leadingMessages = firstUserIdx === -1 ? messages.slice() : messages.slice(0, firstUserIdx);

  const exchanges = [
    {
      index: 0,
      userSeq: null,
      userMessage: null,
      assistantMessages: leadingMessages.filter((m) => m.role === 'assistant'),
      stages: (run && run.stages) || [],
      artifacts: (run && run.artifacts) || {},
      iterations: (run && run.iterations) || {},
      artifactKey: 'run',
    },
  ];

  if (firstUserIdx === -1) return exchanges;

  // Every subsequent user message starts a new exchange; every message
  // between it and the next user message (normally just one assistant
  // reply, occasionally a halt notice + a resumed reply) belongs to it.
  const rest = messages.slice(firstUserIdx);
  let current = null;
  for (const m of rest) {
    if (m.role === 'user') {
      if (current) exchanges.push(current);
      const seq = m.seq;
      current = {
        index: exchanges.length,
        userSeq: seq,
        userMessage: m,
        assistantMessages: [],
        stages: ((run && run.turn_stages) || {})[String(seq)] || [],
        artifacts: ((run && run.chat_artifacts) || {})[String(seq)] || {},
        iterations: ((run && run.turn_iterations) || {})[String(seq)] || {},
        artifactKey: String(seq),
      };
    } else if (current) {
      // system notices (e.g. "Chat turn failed: ...") ride along with the
      // exchange they occurred in too, so hasDetail/message rendering
      // upstream keeps working exactly as before per-message.
      current.assistantMessages.push(m);
    }
  }
  if (current) exchanges.push(current);

  return exchanges;
}

/** The Exchange a given chat message seq belongs to, or null. */
export function exchangeForSeq(exchanges, seq) {
  if (seq == null) return exchanges[0] || null;
  return (
    exchanges.find(
      (ex) => ex.userSeq === seq || ex.assistantMessages.some((m) => m.seq === seq),
    ) || null
  );
}

/**
 * True once an exchange has any node activity at all — lets callers tell
 * "this turn hasn't started yet" apart from "this turn has zero stages
 * for some other reason" without special-casing index 0 vs N everywhere.
 */
export function hasStarted(exchange) {
  return !!(exchange && exchange.stages && exchange.stages.length > 0);
}