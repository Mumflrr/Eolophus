import { icon } from '../../icons.js';
import { escapeHtml, prettyJson, titleCase } from '../../format.js';

// runDetail/codePanel.js — the right column. Two distinct jobs that the
// old runDetail.js never separated:
//
// 1. "Output" — the mock's tabbed code-file view. The old app had no
//    equivalent: renderMarkdown() turned fenced code blocks straight
//    into HTML inline in the chat bubble, with no step that kept them
//    as addressable DATA. extractCodeBlocks() below reuses the exact
//    same fence-matching pattern chatPanel.js's renderMarkdown uses
//    (CODE_FENCE_PATTERN, imported from there so the two can never drift
//    apart) but returns structured blocks instead of HTML, which is what
//    lets this panel show them as tabs independent of chat scroll
//    position.
//
// 2. "Artifacts" — the JSON metadata viewer, ported from the old
//    renderArtifacts(): same ARTIFACT_ORDER, same ITERATION_AWARE_KEYS,
//    same per-key expand/collapse and iteration picker. The one real
//    change is WHAT it reads: the old version always read module-global
//    data.artifacts/data.iterations (whichever exchange happened to be
//    "the" run at the time — it had no concept of viewing a past turn's
//    artifacts independent of the live chat). This reads exchange.artifacts
//    /exchange.iterations directly off whichever Exchange the rail/scrubber
//    currently has selected — turns.js already unified "top-level run
//    artifacts" vs. "chat_artifacts[seq]" into that one shape, so this
//    module never needs to know which exchange index means "the original
//    run" vs. "a chat turn." NODE_ARTIFACT_KEY is deliberately NOT ported
//    here — it only ever existed to resolve "which ONE artifact does
//    THIS specific node_id-tagged chat message represent," a per-message
//    narrowing that doesn't apply now that the whole exchange's artifact
//    set is shown together.

export const ARTIFACT_ORDER = [
  'classification', 'planspec', 'draft', 'appraisal_report', 'audit', 'fixed',
  'critique', 'verdict', 'final', 'final_validation', 'run',
];

export const ITERATION_AWARE_KEYS = new Set(['fixed', 'verdict', 'draft', 'critique', 'audit']);

// ── Code extraction ──────────────────────────────────────────────────

/**
 * @typedef {Object} CodeBlock
 * @property {string} lang
 * @property {string} code
 * @property {number} lineCount
 * @property {number} sourceMsgSeq - which assistant message this came from
 */

/**
 * Pull every fenced code block out of one message's content.
 * @param {string} text
 * @param {number} msgSeq
 * @returns {CodeBlock[]}
 */
function extractFromMessage(text, msgSeq) {
  if (!text) return [];
  const blocks = [];
  const re = /```([a-zA-Z0-9_+-]*)\r?\n?([\s\S]*?)```/g;
  let match;
  while ((match = re.exec(text)) !== null) {
    const code = match[2].replace(/\r?\n$/, '');
    blocks.push({
      lang: match[1] || '',
      code,
      lineCount: code.split('\n').length,
      sourceMsgSeq: msgSeq,
    });
  }
  return blocks;
}

/**
 * Every code block across an exchange's assistant message(s), in message
 * order. An exchange USUALLY has one assistant reply, occasionally more
 * (a halt notice followed by a resumed reply) — blocks from both show up
 * here in the order the messages happened.
 * @param {import('./turns.js').Exchange} exchange
 * @returns {CodeBlock[]}
 */
export function extractCodeBlocks(exchange) {
  const messages = exchange.assistantMessages || [];
  const blocks = [];
  for (const m of messages) {
    if (m.role !== 'assistant') continue;
    blocks.push(...extractFromMessage(m.content, m.seq));
  }
  return blocks;
}

// A short, stable label for a tab. Fenced blocks rarely carry a filename
// (```python, not ```main.py```), so this infers one from the language
// tag rather than leaving every tab labeled "code" — falls back to a
// numbered generic label when even the language is blank.
const LANG_EXT = {
  python: 'py', py: 'py', javascript: 'js', js: 'js', typescript: 'ts', ts: 'ts',
  jsx: 'jsx', tsx: 'tsx', json: 'json', bash: 'sh', sh: 'sh', shell: 'sh',
  yaml: 'yaml', yml: 'yaml', sql: 'sql', html: 'html', css: 'css',
  rust: 'rs', go: 'go', java: 'java', c: 'c', cpp: 'cpp', ruby: 'rb',
};

function tabLabel(block, index) {
  if (block.lang) return `snippet${LANG_EXT[block.lang.toLowerCase()] ? '.' + LANG_EXT[block.lang.toLowerCase()] : ` (${block.lang})`}`;
  return `snippet ${index + 1}`;
}

/**
 * The tabbed code-output view for one exchange.
 * @param {import('./turns.js').Exchange} exchange
 * @param {number} selectedIndex
 * @returns {string} HTML
 */
export function renderCodeTabs(exchange, selectedIndex = 0) {
  const blocks = extractCodeBlocks(exchange);
  if (!blocks.length) {
    return `<div class="code-panel-empty">${icon('file')}<div>No code in this exchange's reply.</div></div>`;
  }
  const idx = Math.min(Math.max(selectedIndex, 0), blocks.length - 1);
  const active = blocks[idx];

  const tabs = blocks.map((b, i) => `
    <button type="button" class="code-tab${i === idx ? ' active' : ''}" data-code-tab-index="${i}">
      ${escapeHtml(tabLabel(b, i))}
    </button>
  `).join('');

  return `
    <div class="code-panel-tabs" role="tablist">${tabs}</div>
    <div class="code-panel-toolbar">
      <span class="mono text-tertiary" style="font-size:11px;">${active.lineCount} line${active.lineCount === 1 ? '' : 's'}${active.lang ? ` · ${escapeHtml(active.lang)}` : ''}</span>
      <button type="button" class="btn-icon" data-code-tab-copy title="Copy" aria-label="Copy code">⧉</button>
    </div>
    <pre class="code-panel-body"><code${active.lang ? ` class="lang-${escapeHtml(active.lang)}"` : ''}>${escapeHtml(active.code)}</code></pre>
  `;
}

export function wireCodeTabs(container, exchange, getSelectedIndex, onSelectTab) {
  container.querySelectorAll('[data-code-tab-index]').forEach((btn) => {
    btn.addEventListener('click', () => onSelectTab(Number(btn.dataset.codeTabIndex)));
  });
  const copyBtn = container.querySelector('[data-code-tab-copy]');
  if (copyBtn) copyBtn.addEventListener('click', async () => {
    const blocks = extractCodeBlocks(exchange);
    const block = blocks[getSelectedIndex()];
    if (!block) return;
    try {
      await navigator.clipboard.writeText(block.code);
      const original = copyBtn.textContent;
      copyBtn.textContent = '✓';
      setTimeout(() => { copyBtn.textContent = original; }, 1200);
    } catch { /* clipboard denied — silently no-op, matches chatPanel's soft-fail */ }
  });
}

// ── Artifacts / metadata viewer (ported from the old renderArtifacts) ──

/**
 * @typedef {Object} ArtifactsPanelState
 * @property {Set<string>} openKeys
 * @property {Object<string,string>} selectedIteration - key -> iteration string or 'latest'
 */

/** @returns {ArtifactsPanelState} */
export function createArtifactsPanelState() {
  return { openKeys: new Set(), selectedIteration: {} };
}

/**
 * @param {import('./turns.js').Exchange} exchange
 * @param {ArtifactsPanelState} state
 * @returns {string} HTML, or '' if this exchange has no artifacts at all
 *   (caller decides whether to hide the whole section on empty — mirrors
 *   the old renderArtifacts()'s section.style.display toggle).
 */
export function renderArtifactsPanel(exchange, state) {
  const artifacts = exchange.artifacts || {};
  const iterations = exchange.iterations || {};
  const present = ARTIFACT_ORDER.filter((key) => artifacts[key] !== undefined);
  if (!present.length) return '';

  const iterationsFor = (key) => Object.keys(iterations)
    .filter((iter) => iterations[iter][key] !== undefined)
    .sort((a, b) => Number(a) - Number(b));

  return present.map((key, i) => {
    const isOpen = state.openKeys.has(key);
    const iterOptions = ITERATION_AWARE_KEYS.has(key) ? iterationsFor(key) : [];
    const showPicker = iterOptions.length > 1;
    const selected = state.selectedIteration[key] || 'latest';
    const value = selected === 'latest' ? artifacts[key] : (iterations[selected] || {})[key];

    return `
      <div class="artifact-block" style="${i > 0 ? 'margin-top:10px;' : ''}">
        <button type="button" class="artifact-block-head" data-artifact-key="${escapeHtml(key)}" aria-expanded="${isOpen}">
          <span>${escapeHtml(titleCase(key))}<span class="mono" style="color:var(--text-disabled);font-weight:400;margin-left:8px;font-size:10.5px;">${escapeHtml(key)}.json</span></span>
          ${icon('chevronRight', 'chev')}
        </button>
        ${isOpen ? `
          ${showPicker ? `
            <div class="artifact-iteration-picker" style="display:flex;align-items:center;gap:6px;padding:8px 14px;border-top:1px solid var(--glass-border);flex-wrap:wrap;">
              <span style="font-size:10.5px;color:var(--text-tertiary);">Iteration</span>
              <div class="segmented" data-iteration-group="${escapeHtml(key)}">
                ${iterOptions.map((iter) => `<button type="button" data-iteration-value="${escapeHtml(iter)}" class="${selected === iter ? 'active' : ''}">${escapeHtml(iter)}</button>`).join('')}
                <button type="button" data-iteration-value="latest" class="${selected === 'latest' ? 'active' : ''}">Latest</button>
              </div>
            </div>
          ` : ''}
          <div class="artifact-block-body">${escapeHtml(prettyJson(value))}</div>
        ` : ''}
      </div>
    `;
  }).join('');
}

/**
 * @param {HTMLElement} container
 * @param {ArtifactsPanelState} state - mutated in place, same object passed to renderArtifactsPanel
 * @param {() => void} onChanged - re-render after any toggle
 */
export function wireArtifactsPanel(container, state, onChanged) {
  container.querySelectorAll('[data-artifact-key]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const key = btn.dataset.artifactKey;
      if (state.openKeys.has(key)) state.openKeys.delete(key); else state.openKeys.add(key);
      onChanged();
    });
  });
  container.querySelectorAll('[data-iteration-group]').forEach((group) => {
    group.addEventListener('click', (e) => {
      const btn = e.target.closest('[data-iteration-value]');
      if (!btn) return;
      state.selectedIteration[group.dataset.iterationGroup] = btn.dataset.iterationValue;
      onChanged();
    });
  });
}

// ── Per-exchange state cache ────────────────────────────────────────────
// The old app only ever showed one exchange's artifacts at a time (it had
// no notion of "go look at turn 2's artifacts while turn 5 is selected"),
// so a single global openArtifacts/selectedIteration was enough. Here the
// rail/scrubber can jump between exchanges freely, so state is cached per
// exchange.artifactKey — switching away and back preserves what was open
// instead of resetting it. New capability, not a straight port; noted as
// such rather than silently changing behavior.

const panelStateByExchange = new Map();
const codeTabByExchange = new Map();

export function getArtifactsPanelState(exchange) {
  if (!panelStateByExchange.has(exchange.artifactKey)) {
    panelStateByExchange.set(exchange.artifactKey, createArtifactsPanelState());
  }
  return panelStateByExchange.get(exchange.artifactKey);
}

export function getSelectedCodeTab(exchange) {
  return codeTabByExchange.get(exchange.artifactKey) || 0;
}

export function setSelectedCodeTab(exchange, index) {
  codeTabByExchange.set(exchange.artifactKey, index);
}

export function resetCodePanelState() {
  panelStateByExchange.clear();
  codeTabByExchange.clear();
}