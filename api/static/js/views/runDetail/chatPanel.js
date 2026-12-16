import { icon } from '../../icons.js';
import { escapeHtml, fmtRelativeTime, titleCase } from '../../format.js';
import { toastError, toastSuccess } from '../../toast.js';
import { emptyState, loadingRow } from '../../components/card.js';
import { deleteChatMessage, ApiError } from '../../api.js';

// runDetail/chatPanel.js — the middle column. Ported from the old
// renderChat()/chatBubble()/onChatSubmit(), with two deliberate changes:
//
// 1. No more drawer. The old view only ever showed the last 2 messages
//    collapsed (`msgs.slice(-2)`) with a wheel-gesture/handle to expand
//    to full history — that only existed because the chat was a
//    bottom-anchored overlay competing for space with the stage timeline
//    above it. In the 3-pane layout chat has its own permanent column,
//    so the full history always renders; drawerExpanded/drawerTransitioning
//    /onDrawerWheel and friends have no equivalent here and are gone.
//
// 2. No more inline artifact detail. The old card's "View N artifacts"
//    expansion (keyed by _triggeringUserSeq into data.chatArtifacts) is
//    now codePanel.js's job — turns.js's buildExchanges() already groups
//    every artifact onto the Exchange that produced it, so there's a
//    single source of truth for "what did this turn produce" instead of
//    re-deriving the triggering-user-seq lookup a second time here. What
//    stays here is the lessons-used detail: which lessons were injected
//    into THIS turn's prompt is a conversational fact about the message,
//    not an output artifact, so it still expands in-card.
//
// sendChatMessage itself is NOT called from here. Sending kicks off a
// new pipeline run (a fresh SSE stream, a rail refresh once it lands) —
// cross-panel effects this module has no business owning. wireComposer's
// onSubmit hook hands the composer's current state to the orchestrator,
// which makes the actual call and coordinates everything downstream.
// Per-message delete has no such cross-panel effect (it only ever
// mutates this panel's own message list), so it's handled entirely here,
// exactly as before.

// ── Markdown renderer — verbatim port, unchanged. See the original
// runDetail.js's top-of-file comment for the full safety rationale
// (escape-first, then apply syntax; only http(s)/mailto links pass). ──

const LONG_CODE_LINES = 22;

function _codeKey(str) {
  let h = 5381;
  for (let i = 0; i < str.length; i++) h = ((h << 5) + h + str.charCodeAt(i)) | 0;
  return (h >>> 0).toString(36) + ':' + str.length;
}

function _b64EncodeUtf8(str) {
  try {
    return btoa(unescape(encodeURIComponent(str)));
  } catch {
    return '';
  }
}

// Long code blocks the user has expanded, keyed by a hash of the block's
// own source so the choice survives a re-render. Reset on mount() for a
// new run — see resetChatPanelState().
let openCodeBlocks = new Set();

function renderMarkdown(raw) {
  if (!raw) return '';

  const codeBlocks = [];
  let text = String(raw).replace(/```([a-zA-Z0-9_+-]*)\r?\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const cleanCode = code.replace(/\r?\n$/, '');
    const rawB64 = _b64EncodeUtf8(cleanCode);
    const langLabel = lang ? escapeHtml(lang) : 'code';
    const lineCount = cleanCode.split('\n').length;
    const longClass = lineCount > LONG_CODE_LINES ? ' is-long' : '';
    const codeKey = _codeKey(cleanCode);
    const openClass = longClass && openCodeBlocks.has(codeKey) ? ' is-open' : '';
    codeBlocks.push(
      `<div class="chat-code-block-wrap${longClass}${openClass}" data-code-key="${codeKey}">` +
        `<div class="chat-code-head">` +
          `<span class="chat-code-lang">${langLabel}</span>` +
          `<button type="button" class="chat-action-btn chat-code-copy-btn" data-code-copy-b64="${rawB64}" title="Copy code">⧉</button>` +
        `</div>` +
        `<pre class="chat-code-block"><code${lang ? ` class="lang-${escapeHtml(lang)}"` : ''}>${escapeHtml(cleanCode)}</code></pre>` +
        (longClass
          ? `<button type="button" class="chat-code-more" data-code-more data-lines="${lineCount}">${openClass ? 'Show less ▴' : `Show all ${lineCount} lines ▾`}</button>`
          : '') +
      `</div>`
    );
    return `\u0000CODEBLOCK${idx}\u0000`;
  });

  text = text.replace(/\r\n?/g, '\n');
  text = escapeHtml(text);

  const codeSpans = [];
  text = text.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code class="chat-inline-code">${code}</code>`);
    return `\u0000CODESPAN${idx}\u0000`;
  });

  text = text.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  text = text.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  text = text.replace(/^# (.+)$/gm, '<h1>$1</h1>');

  text = text.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/__([^_\n]+)__/g, '<strong>$1</strong>');
  text = text.replace(/\*([^*\n]+)\*/g, '<em>$1</em>');
  text = text.replace(/(?<![A-Za-z0-9])_([^_\n]+)_(?![A-Za-z0-9])/g, '<em>$1</em>');

  text = text.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+|mailto:[^\s)]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

  text = text.replace(/(?:^[-*] .+$\n?)+/gm, (block) => {
    const items = block.trim().split('\n').map((line) => `<li>${line.replace(/^[-*] /, '')}</li>`).join('');
    return `<ul>${items}</ul>\n`;
  });

  text = text.replace(/\n*(<h[1-3]>|<ul>|\u0000CODEBLOCK\d+\u0000)/g, '\n\n$1');
  text = text.replace(/(<\/h[1-3]>|<\/ul>|\u0000CODEBLOCK\d+\u0000)\n*/g, '$1\n\n');
  text = text.replace(/^[ \t]+$/gm, '');
  const blockOnly = /^(?:<h[1-3]>[^\n]*<\/h[1-3]>|<ul>[\s\S]*<\/ul>|\u0000CODEBLOCK\d+\u0000)$/;
  text = text
    .split(/\n{2,}/)
    .map((chunk) => chunk.replace(/^\n+|\n+$/g, ''))
    .filter(Boolean)
    .map((chunk) => (blockOnly.test(chunk) ? chunk : `<p>${chunk.replace(/\n/g, '<br>')}</p>`))
    .join('');

  text = text.replace(/\u0000CODESPAN(\d+)\u0000/g, (_, i) => codeSpans[Number(i)]);
  text = text.replace(/\u0000CODEBLOCK(\d+)\u0000/g, (_, i) => codeBlocks[Number(i)]);

  return text;
}

async function copyToClipboard(text, btn) {
  const showCopied = () => {
    if (!btn) return;
    const original = btn.textContent;
    btn.textContent = '✓';
    btn.disabled = true;
    setTimeout(() => {
      btn.textContent = original;
      btn.disabled = false;
    }, 1200);
  };
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      showCopied();
      return;
    }
  } catch { /* fall through */ }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
    showCopied();
  } catch {
    toastError('Could not copy to clipboard.');
  }
}

// Chat message's own node_id (describe/clarify/gatekeeper/plan/
// truncated) — distinct from nodeRail.js's STAGE_ICON, which is keyed by
// stages.log's `stage` field. Same icon choices as the original NODE_ICON
// for describe/clarify/gatekeeper/plan; 'truncated' added since
// chat-drawer.css already has a .node-truncated pill class waiting for
// an icon choice — alertTriangle matches the pill's warning framing.
const NODE_ICON = {
  describe: 'info',
  clarify: 'zap',
  gatekeeper: 'checkCircle',
  plan: 'layers',
  truncated: 'alertTriangle',
};

// ── Per-panel UI state ──────────────────────────────────────────────────
// Mirrors the original module-level state exactly (minus drawer/artifact
// fields — see module header). Call resetChatPanelState() from the
// orchestrator's mount(), matching the old mount()'s resets.
let confirmingDeleteSeq = null;
let openLessonsSeq = null; // seq of the message whose lessons-used detail is open
let chatReplan = false;
let chatProfile = '';
let chatUseSearch = false;
let chatHumanInTheLoop = true;
let chatSending = false;
let lastFingerprint = null;

export const CHAT_PROFILES = [
  { id: '', label: 'Auto' },
  { id: 'short', label: 'Short' },
  { id: 'medium', label: 'Medium' },
  { id: 'long', label: 'Long' },
  { id: 'ultra', label: 'Ultra' },
];

export function resetChatPanelState() {
  openCodeBlocks = new Set();
  confirmingDeleteSeq = null;
  openLessonsSeq = null;
  chatReplan = false;
  chatProfile = '';
  chatUseSearch = false;
  chatHumanInTheLoop = true;
  chatSending = false;
  lastFingerprint = null;
}

export function isSending() {
  return chatSending;
}

function messageActions(seq, confirming) {
  if (confirming) {
    return `
      <div class="chat-actions">
        <span class="chat-actions-label">Delete this message?</span>
        <button type="button" class="chat-action-btn" data-cancel-delete-msg="${seq}" title="Cancel" aria-label="Cancel">${icon('x')}</button>
        <button type="button" class="chat-action-btn chat-action-btn--confirm" data-confirm-delete-msg="${seq}">Delete</button>
      </div>
    `;
  }
  return `
    <div class="chat-actions">
      <button type="button" class="chat-action-btn" data-copy-seq="${seq}" title="Copy message" aria-label="Copy message">⧉</button>
      <button type="button" class="chat-action-btn" data-ask-delete-msg="${seq}" title="Delete message" aria-label="Delete message">${icon('trash')}</button>
    </div>
  `;
}

function lessonsUsedDetail(lessonsUsed) {
  return `
    <div class="chat-card-detail">
      <div class="chat-card-detail-label">Lessons used (${lessonsUsed.length})</div>
      <div style="display:flex;flex-direction:column;gap:10px;margin-top:6px;">
        ${lessonsUsed.map((l) => `
          <div class="lesson-mini-card">
            <div class="tag-row">
              <span class="tag">${escapeHtml(titleCase(l.issue_category || 'other'))}</span>
              <span class="tag">${escapeHtml(titleCase(l.task_type || ''))}</span>
              ${l.score != null ? `<span class="text-tertiary mono" style="font-size:11px;">score ${Number(l.score).toFixed(2)}</span>` : ''}
            </div>
            <div class="lesson-resolution" style="margin-top:6px;">${escapeHtml(l.resolution_pattern || '(lesson deleted since)')}</div>
          </div>
        `).join('')}
      </div>
    </div>
  `;
}

/** One message bubble. @param {Object} m - a chat.messages entry */
export function renderMessage(m) {
  if (m.role === 'system') {
    return `
      <div class="chat-system-notice">
        ${icon('alertTriangle')}
        <span>${escapeHtml(m.content)}</span>
      </div>
    `;
  }

  if (m.role === 'user') {
    const confirming = confirmingDeleteSeq === m.seq;
    return `
      <div class="chat-bubble-row user">
        <div class="chat-bubble user">
          <div class="chat-bubble-content">${escapeHtml(m.content)}</div>
          ${confirming ? `
            <div class="chat-bubble-time" style="display:flex;align-items:center;gap:8px;">
              <span>Delete this message?</span>
              <button type="button" class="btn-pill grey btn-sm" data-cancel-delete-msg="${m.seq}">Cancel</button>
              <button type="button" class="btn-pill red btn-sm" data-confirm-delete-msg="${m.seq}">${icon('trash')} Confirm</button>
            </div>
          ` : `<div class="chat-bubble-time">${fmtRelativeTime(m.created_at)}</div>`}
        </div>
        ${confirming ? '' : `<button type="button" class="chat-action-btn chat-action-btn--user" data-ask-delete-msg="${m.seq}" title="Delete message" aria-label="Delete message">${icon('trash')}</button>`}
      </div>
    `;
  }

  // Assistant turn. Artifact/metadata detail lives in codePanel.js now
  // (see module header) — the only expandable detail left here is
  // lessons-used, toggled by clicking the lessons badge itself rather
  // than the whole card, since the card is no longer "clickable" for any
  // other reason.
  const lessonsUsed = m.lessons_used || [];
  const isOpen = openLessonsSeq === m.seq;
  const confirming = confirmingDeleteSeq === m.seq;

  return `
    <div class="chat-bubble-row assistant">
      <div class="chat-card ${isOpen ? 'open' : ''} ${confirming ? 'is-confirming' : ''}">
        ${m.node_id ? `
          <div class="chat-card-head">
            <span class="node-pill node-${escapeHtml(m.node_id)}">${icon(NODE_ICON[m.node_id] || 'info')}${escapeHtml(titleCase(m.node_id))}</span>
            <span class="chat-card-time">${fmtRelativeTime(m.created_at)}</span>
          </div>
          <div class="chat-card-content chat-markdown">${renderMarkdown(m.content)}</div>
        ` : `
          <div class="chat-card-content chat-markdown">
            <span class="chat-card-time-inline">${fmtRelativeTime(m.created_at)}</span>
            ${renderMarkdown(m.content)}
          </div>
        `}
        ${messageActions(m.seq, confirming)}
        ${lessonsUsed.length ? `
          <div class="tag-row" style="margin-top:8px;">
            <button type="button" class="badge purple" data-toggle-lessons="${m.seq}" title="Lessons injected into this turn's prompt" style="border:0;cursor:pointer;">
              ${icon('book')} ${lessonsUsed.length} lesson${lessonsUsed.length === 1 ? '' : 's'} used
              <span class="chev" style="margin-left:2px;">${icon(isOpen ? 'chevronUp' : 'chevronDown')}</span>
            </button>
          </div>
        ` : ''}
        ${isOpen && lessonsUsed.length ? lessonsUsedDetail(lessonsUsed) : ''}
        ${m.run_iteration != null ? `<div class="chat-card-expand-row"><span style="margin-left:auto;">iteration ${m.run_iteration}</span></div>` : ''}
      </div>
    </div>
  `;
}

/**
 * Render the full message list into `container` (an .innerHTML target),
 * skipping the rebuild when nothing visible actually changed — same
 * fingerprint-based guard as the original renderChat(), since the 5s
 * lesson poller calls this far more often than content actually changes,
 * and rebuilding unconditionally replayed every card's fade-in.
 *
 * @param {HTMLElement} container
 * @param {Object[]} messages - chat.messages, oldest-first
 * @param {boolean} loaded - chat.loaded
 */
export function renderMessageList(container, messages, loaded) {
  const fingerprint = JSON.stringify([
    loaded, openLessonsSeq, confirmingDeleteSeq,
    messages.map((m) => [m.seq, m.content, (m.lessons_used || []).length]),
  ]);
  if (fingerprint === lastFingerprint) return false; // nothing to redraw
  lastFingerprint = fingerprint;

  if (!loaded) {
    container.innerHTML = loadingRow('Loading conversation…');
  } else if (!messages.length) {
    container.innerHTML = emptyState({ iconName: 'runs', title: 'No messages yet' });
  } else {
    container.innerHTML = messages.map(renderMessage).join('');
  }
  return true;
}

/**
 * Attach delegated click handlers for one render pass of the message
 * list: copy, delete ask/cancel/confirm, lessons-toggle, code-block copy,
 * code-block show-more. Call after every renderMessageList that actually
 * redrew (its return value tells you). Re-wiring on every redraw (rather
 * than once, delegated from a stable ancestor) matches the original's
 * approach — kept as-is since chat-drawer.css's card-click-to-expand
 * pattern this was built around relied on the same re-wire-per-draw
 * shape, and changing that isn't in scope for this port.
 *
 * @param {HTMLElement} container
 * @param {string} runUuid - needed for deleteChatMessage; this module
 *   owns no run-level state of its own, so the orchestrator passes it
 *   explicitly rather than this reaching for a global.
 * @param {Object[]} messages
 * @param {(deletedSeq?: number)=>void} onChanged - called after any state
 *   change that requires a re-render (delete succeeded, lessons toggled,
 *   etc.); passed the deleted seq when the change was a successful
 *   delete, so the orchestrator knows to remove it from its own copy.
 */
export function wireMessageList(container, runUuid, messages, onChanged) {
  container.querySelectorAll('[data-toggle-lessons]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const seq = Number(btn.dataset.toggleLessons);
      openLessonsSeq = openLessonsSeq === seq ? null : seq;
      onChanged();
    });
  });
  container.querySelectorAll('[data-copy-seq]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const seq = Number(btn.dataset.copySeq);
      const msg = messages.find((m) => m.seq === seq);
      if (msg) copyToClipboard(msg.content, btn);
    });
  });
  container.querySelectorAll('[data-code-copy-b64]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      let code = '';
      try {
        code = decodeURIComponent(escape(atob(btn.dataset.codeCopyB64 || '')));
      } catch {
        code = '';
      }
      if (code) copyToClipboard(code, btn);
    });
  });
  container.querySelectorAll('.chat-actions').forEach((el) => {
    el.addEventListener('click', (e) => e.stopPropagation());
  });
  container.querySelectorAll('[data-code-more]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const wrap = btn.closest('.chat-code-block-wrap');
      if (!wrap) return;
      const key = wrap.dataset.codeKey;
      const nowOpen = wrap.classList.toggle('is-open');
      if (nowOpen) openCodeBlocks.add(key); else openCodeBlocks.delete(key);
      btn.textContent = nowOpen ? 'Show less ▴' : `Show all ${btn.dataset.lines} lines ▾`;
    });
  });
  container.querySelectorAll('[data-ask-delete-msg]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      confirmingDeleteSeq = Number(btn.dataset.askDeleteMsg);
      onChanged();
    });
  });
  container.querySelectorAll('[data-cancel-delete-msg]').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      confirmingDeleteSeq = null;
      onChanged();
    });
  });
  container.querySelectorAll('[data-confirm-delete-msg]').forEach((btn) => {
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      const seq = Number(btn.dataset.confirmDeleteMsg);
      btn.disabled = true;
      try {
        await deleteChatMessage(runUuid, seq);
        confirmingDeleteSeq = null;
        toastSuccess('Message deleted.');
        onChanged(seq); // orchestrator removes seq from its own chat.messages copy
      } catch (err) {
        toastError(err instanceof ApiError ? err.message : 'Could not delete message.');
        btn.disabled = false;
      }
    });
  });
}

// ── Composer ──────────────────────────────────────────────────────────

/**
 * @param {Object} opts
 * @param {string} opts.status - current run status, for input gating
 * @param {string[]} opts.terminalStatuses
 */
export function renderComposer({ status, terminalStatuses }) {
  const canSend = terminalStatuses.includes(status) && !chatSending;
  const placeholder = chatSending
    ? 'Sending…'
    : status === 'running' || status === 'pending'
      ? 'Waiting for the run to finish…'
      : status === 'waiting_for_clarification'
        ? 'Answer the question above first…'
        : 'Message…';

  return `
    <div class="chat-replan-row" title="Off: quick follow-up, reuses this run's existing plan. On: full re-plan from scratch, as if task type/profile could change.">
      <span class="row-title">Re-plan next message</span>
      <button type="button" class="toggle${chatReplan ? ' on' : ''}" id="toggle-replan" aria-pressed="${chatReplan}" aria-label="Full re-plan on next message"></button>
    </div>
    <div class="chat-replan-row" title="Fold web search results into this message's prompt. Applies regardless of re-plan.">
      <span class="row-title">Search the web</span>
      <button type="button" class="toggle${chatUseSearch ? ' on' : ''}" id="toggle-search" aria-pressed="${chatUseSearch}" aria-label="Use web search for next message"></button>
    </div>
    <div class="chat-profile-row" id="chat-profile-row" style="display:${chatReplan ? '' : 'none'};" title="Only applies when re-plan is on.">
      <span class="row-title">Profile</span>
      <div class="segmented" id="chat-profile-segmented" role="group" aria-label="Profile">
        ${CHAT_PROFILES.map((m) => `<button type="button" data-chat-profile="${m.id}" class="${m.id === 'ultra' ? 'danger' : ''} ${chatProfile === m.id ? 'active' : ''}">${m.label}</button>`).join('')}
      </div>
    </div>
    <div class="chat-replan-row" id="chat-human-in-the-loop-row" style="display:${chatReplan ? '' : 'none'};" title="On (default): pause and ask if confidence stays low. Off: proceed best-effort instead.">
      <span class="row-title">Ask if unsure</span>
      <button type="button" class="toggle${chatHumanInTheLoop ? ' on' : ''}" id="toggle-human-in-the-loop" aria-pressed="${chatHumanInTheLoop}" aria-label="Halt for clarification when confidence stays low"></button>
    </div>
    <form class="chat-input-row" id="chat-input-form">
      <textarea class="textarea-input" id="chat-input" placeholder="${placeholder}" rows="1" ${canSend ? '' : 'disabled'}></textarea>
      <button type="submit" class="btn-icon" id="chat-send-btn" title="Send" ${canSend ? '' : 'disabled'}>${icon('send')}</button>
    </form>
  `;
}

/**
 * @param {Object} opts
 * @param {(message: string, opts: {replan:boolean, profile:string|null, useSearch:boolean, humanInTheLoop:boolean}) => Promise<void>} opts.onSubmit
 *   Orchestrator does the actual sendChatMessage call + cross-panel
 *   effects (openStream, rail refresh). Throwing an ApiError here shows
 *   the 409-specific "still busy" toast automatically; any other error
 *   shows err.message.
 * @param {() => void} opts.onToggleChanged - re-render the composer (profile/HITL row visibility)
 */
export function wireComposer(container, { onSubmit, onToggleChanged }) {
  const replanBtn = container.querySelector('#toggle-replan');
  const searchBtn = container.querySelector('#toggle-search');
  const hitlBtn = container.querySelector('#toggle-human-in-the-loop');
  const profileSeg = container.querySelector('#chat-profile-segmented');
  const form = container.querySelector('#chat-input-form');

  if (replanBtn) replanBtn.addEventListener('click', (e) => {
    chatReplan = !chatReplan;
    e.currentTarget.classList.toggle('on', chatReplan);
    e.currentTarget.setAttribute('aria-pressed', String(chatReplan));
    if (!chatReplan) chatProfile = '';
    onToggleChanged();
  });
  if (searchBtn) searchBtn.addEventListener('click', (e) => {
    chatUseSearch = !chatUseSearch;
    e.currentTarget.classList.toggle('on', chatUseSearch);
    e.currentTarget.setAttribute('aria-pressed', String(chatUseSearch));
  });
  if (hitlBtn) hitlBtn.addEventListener('click', (e) => {
    chatHumanInTheLoop = !chatHumanInTheLoop;
    e.currentTarget.classList.toggle('on', chatHumanInTheLoop);
    e.currentTarget.setAttribute('aria-pressed', String(chatHumanInTheLoop));
  });
  if (profileSeg) profileSeg.addEventListener('click', (e) => {
    const btn = e.target.closest('button[data-chat-profile]');
    if (!btn) return;
    chatProfile = btn.dataset.chatProfile;
    profileSeg.querySelectorAll('button').forEach((b) => b.classList.toggle('active', b === btn));
  });
  if (form) form.addEventListener('submit', async (e) => {
    e.preventDefault();
    if (chatSending) return;
    const input = form.querySelector('#chat-input');
    const message = input.value.trim();
    if (!message) return;

    chatSending = true;
    const sendBtn = form.querySelector('#chat-send-btn');
    input.disabled = true;
    if (sendBtn) sendBtn.disabled = true;

    try {
      await onSubmit(message, {
        replan: chatReplan,
        profile: chatReplan ? (chatProfile || null) : null,
        useSearch: chatUseSearch,
        humanInTheLoop: chatHumanInTheLoop,
      });
      input.value = '';
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        toastError("This run is still busy — wait for it to finish before sending another message.");
      } else {
        toastError(err instanceof ApiError ? err.message : 'Could not send message.');
      }
    } finally {
      chatSending = false;
      onToggleChanged(); // re-render to re-enable input/button
    }
  });
}