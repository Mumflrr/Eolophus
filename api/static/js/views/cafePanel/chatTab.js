// static/js/views/cafePanel/chatTab.js
// Side-panel "Chat" tab: active conversation, linked-artifact strip, branching,
// clarification/truncation banners and the composer.
//
// Reuses runDetail/chatPanel.js for message rendering and the composer (that
// module is read-only for us). Two consequences handled below:
//  - chatPanel.js keeps module-level state shared with the legacy run view, so we
//    resetChatPanelState() on every run change and when the café is shown again.
//  - renderComposer() emits fixed element ids, so while a utility route is on
//    screen we empty our composer ('hidden' topic) to avoid duplicate ids.
import { toastError, toastSuccess } from '../../toast.js';
import { getChat, listPipelines, ApiError } from '../../api.js';
import { mapStageEvent } from '../../cafe/stageMapper.js';
import {
  renderMessageList, wireMessageList, renderComposer, wireComposer, resetChatPanelState,
} from '../runDetail/chatPanel.js';
import {
  esc, runTitle, linkedRunsOf, TERMINAL_STATUSES, turnSeqForMessage,
} from './panelLogic.js';

const errMsg = (err, fallback) => (err instanceof ApiError || (err && err.message) ? err.message : fallback);

export function mountChatTab(root, coord) {
  root.innerHTML = `
    <div class="chat-head">
      <div class="chat-head-title" data-title>New chat</div>
      <button type="button" class="cafe-btn" data-new title="Start a new chat">New</button>
      <button type="button" class="cafe-btn" data-branch title="Branch this chat">Branch Chat</button>
    </div>
    <div class="link-strip" data-strip></div>
    <div class="link-picker" data-picker hidden></div>
    <div data-branchbox></div>
    <div class="chat-messages" data-messages></div>
    <div data-banners></div>
    <div class="chat-live-line" data-live hidden></div>
    <div class="chat-composer">
      <div class="chat-composer-meta" data-meta></div>
      <div data-composer></div>
      <a class="chat-inspector-link" data-inspector href="#/runs">Open Full Inspector</a>
    </div>`;
  const $ = (sel) => root.querySelector(sel);
  const titleEl = $('[data-title]'), stripEl = $('[data-strip]'), pickerEl = $('[data-picker]');
  const branchBoxEl = $('[data-branchbox]'), messagesEl = $('[data-messages]'), bannersEl = $('[data-banners]');
  const liveEl = $('[data-live]'), metaEl = $('[data-meta]'), composerEl = $('[data-composer]'), inspectorEl = $('[data-inspector]');
  const branchBtn = $('[data-branch]');

  let runUuid = null;
  let messages = [];
  let loaded = true;             // a draft chat has nothing to load
  let loadToken = 0;
  let clarification = null;      // { question } from an SSE 'clarification' event
  let truncation = null;         // { stage, cap } from an SSE 'truncated' event
  let branchOpen = null;         // { turnSeq: number|null, label: string }
  let pickerOpen = false;
  let pipelines = [];
  let newChatPipeline = '';
  let lastStatus = null;
  let hiddenByRoute = false;

  const activeRun = () => coord.getActiveRun();
  const statusOf = () => String((activeRun() && activeRun().status) || '').toLowerCase();

  // ── conversation ─────────────────────────────────────────────────────
  async function loadChat() {
    const token = ++loadToken;
    const uuid = runUuid;
    if (!uuid) { messages = []; loaded = true; renderMessages(); return; }
    try {
      const res = await getChat(uuid);
      if (token !== loadToken) return;                       // a newer load/selection superseded this one
      messages = Array.isArray(res) ? res : (res && Array.isArray(res.messages) ? res.messages : []);
    } catch (err) {
      if (token !== loadToken) return;
      messages = [];
      if (!(err instanceof ApiError && err.status === 404)) toastError(errMsg(err, 'Could not load this chat.'));
    }
    // A brand-new run may not have stored its first message yet: show the prompt we know about.
    const run = activeRun();
    if (!messages.length && run && run.prompt) {
      messages = [{ role: 'user', seq: 0, content: run.prompt, created_at: run.created_at || run.started_at || null }];
    }
    loaded = true;
    renderMessages(true);
    renderBanners();
  }

  function renderMessages(stickToBottom = false) {
    const nearBottom = messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 80;
    const redrew = renderMessageList(messagesEl, messages, loaded);
    if (!redrew) return;
    wireMessageList(messagesEl, runUuid, messages, (deletedSeq) => {
      if (deletedSeq != null) messages = messages.filter((m) => m.seq !== deletedSeq);
      renderMessages();
    });
    decorateBranchButtons();
    if (stickToBottom || nearBottom) messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  // chatPanel stops click propagation inside .chat-actions, so each injected button gets its own handler.
  function decorateBranchButtons() {
    messagesEl.querySelectorAll('.chat-actions [data-copy-seq]').forEach((copyBtn) => {
      const seq = Number(copyBtn.dataset.copySeq);
      const turn = turnSeqForMessage(messages, seq);
      if (turn === undefined || copyBtn.parentElement.querySelector('[data-branch-seq]')) return;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'chat-action-btn chat-branch-here';
      b.dataset.branchSeq = String(seq);
      b.title = 'Branch from here';
      b.setAttribute('aria-label', 'Branch from here');
      b.textContent = 'Branch';
      b.addEventListener('click', (e) => {
        e.stopPropagation();
        openBranchBox(turn, turn == null ? 'Branching from the latest answer' : `Branching from answer ${turn}`);
      });
      copyBtn.after(b);
    });
  }

  // ── header + linked artifacts ────────────────────────────────────────
  function renderHeader() {
    const run = activeRun();
    titleEl.textContent = run ? runTitle(run, 40) : 'New chat';
    branchBtn.disabled = !runUuid;
    inspectorEl.href = runUuid ? `#/runs/${encodeURIComponent(runUuid)}/inspect` : '#/runs';
  }

  function linkEntries() {
    if (runUuid) return linkedRunsOf(activeRun()).map((l) => ({ ...l }));
    return coord.getState().pendingLinks.map((u) => ({ run_uuid: u, link_type: 'manual', turn_seq: null, queued: true }));
  }

  function renderStrip() {
    const runs = coord.getRuns();
    const pills = linkEntries().map((l) => {
      const target = runs.find((r) => r.run_uuid === l.run_uuid);
      const label = (target ? runTitle(target, 24) : l.run_uuid.slice(0, 8)) + (l.turn_seq ? ` (turn ${l.turn_seq})` : '');
      const kind = l.link_type === 'branch' ? 'branch' : 'manual';
      return `<span class="link-pill link-pill--${kind}" title="${kind === 'branch' ? 'Branched from' : 'Linked'}: ${esc(l.run_uuid)}">
        <span aria-hidden="true">${kind === 'branch' ? '⑂' : '⋯'}</span>
        <span class="link-pill-label">${esc(label)}</span>
        <button type="button" data-unlink="${esc(l.run_uuid)}" aria-label="Remove link to ${esc(label)}">×</button>
      </span>`;
    }).join('');
    stripEl.innerHTML = `${pills}<button type="button" class="cafe-btn" data-pick>+ Link Artifacts</button>`;
  }

  function renderPicker() {
    pickerEl.hidden = !pickerOpen;
    if (!pickerOpen) return;
    const taken = new Set(linkEntries().map((l) => l.run_uuid));
    const candidates = coord.getRuns().filter((r) => r.run_uuid !== runUuid && !taken.has(r.run_uuid)).slice(0, 30);
    pickerEl.innerHTML = candidates.length
      ? candidates.map((r) => `<button type="button" data-link-target="${esc(r.run_uuid)}"><span class="cafe-dot ${r.status === 'complete' ? 'is-on' : ''}"></span>${esc(runTitle(r, 44))}</button>`).join('')
      : '<div class="cafe-muted">No other chats to link yet.</div>';
  }

  stripEl.addEventListener('click', async (e) => {
    if (e.target.closest('[data-pick]')) { pickerOpen = !pickerOpen; renderPicker(); return; }
    const un = e.target.closest('[data-unlink]');
    if (!un) return;
    const target = un.dataset.unlink;
    try {
      if (runUuid) await coord.removeLink(runUuid, target); else coord.unqueueLink(target);
    } catch (err) { toastError(errMsg(err, 'Could not remove the link.')); }
  });
  pickerEl.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-link-target]');
    if (!btn) return;
    const target = btn.dataset.linkTarget;
    pickerOpen = false;
    renderPicker();
    try {
      if (runUuid) { await coord.addLink(runUuid, target); toastSuccess('Linked. This chat can now use its artifacts.'); }
      else coord.queueLink(target);
    } catch (err) { toastError(errMsg(err, 'Could not link that chat.')); }
  });

  // ── branching ────────────────────────────────────────────────────────
  function openBranchBox(turnSeq, label) {
    if (!runUuid) return;
    branchOpen = { turnSeq, label };
    branchBoxEl.innerHTML = `
      <form class="branch-box" data-branch-form>
        <p>Shares artifacts only — starts with fresh chat history</p>
        <p>${esc(label)}</p>
        <textarea class="cafe-field" name="prompt" placeholder="What should the new chat work on?" required></textarea>
        <label class="chat-composer-meta">Pipeline
          <select class="cafe-field" name="pipeline">
            <option value="">Same as this chat</option>
            ${pipelines.map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join('')}
          </select>
        </label>
        <div class="branch-box-actions">
          <button type="button" class="cafe-btn" data-branch-cancel>Cancel</button>
          <button type="submit" class="cafe-btn cafe-btn--primary">Start branch</button>
        </div>
      </form>`;
    branchBoxEl.querySelector('textarea').focus();
  }
  function closeBranchBox() { branchOpen = null; branchBoxEl.innerHTML = ''; }

  branchBtn.addEventListener('click', () => (branchOpen ? closeBranchBox() : openBranchBox(null, 'Branching from the latest artifacts')));
  $('[data-new]').addEventListener('click', () => coord.newChat());
  branchBoxEl.addEventListener('click', (e) => { if (e.target.closest('[data-branch-cancel]')) closeBranchBox(); });
  branchBoxEl.addEventListener('submit', async (e) => {
    e.preventDefault();
    const form = e.target;
    const prompt = form.elements.prompt.value.trim();
    if (!prompt || !branchOpen || !runUuid) return;
    const submit = form.querySelector('[type="submit"]');
    submit.disabled = true;
    try {
      await coord.branch(runUuid, { prompt, turn_seq: branchOpen.turnSeq, pipeline: form.elements.pipeline.value || null });
      closeBranchBox();
      toastSuccess('Branch started with a fresh chat history.');
    } catch (err) {
      toastError(errMsg(err, 'Could not branch this chat.'));
      submit.disabled = false;
    }
  });

  // ── banners (clarification / truncation) ─────────────────────────────
  function clarificationQuestion() {
    if (clarification && clarification.question) return clarification.question;
    const last = [...messages].reverse().find((m) => m.node_id === 'clarify');
    return last ? last.content : '';
  }
  function renderBanners() {
    const waiting = statusOf() === 'waiting_for_clarification' || !!clarification;
    const parts = [];
    if (waiting && runUuid) {
      parts.push(`<div class="cafe-notice chat-banner" data-clarify-banner>
        <strong>The café needs a quick answer.</strong>
        <div>${esc(clarificationQuestion())}</div>
        <form data-clarify-form><input class="cafe-field" name="answer" placeholder="Your answer" required><button class="cafe-btn cafe-btn--primary" type="submit">Send answer</button></form>
      </div>`);
    }
    if (truncation && runUuid) {
      const cap = Number(truncation.cap) > 0 ? Number(truncation.cap) * 2 : 4096;
      parts.push(`<div class="cafe-notice cafe-notice--error chat-banner" data-trunc-banner>
        <strong>Output was cut off${truncation.stage ? ` at ${esc(truncation.stage)}` : ''}.</strong>
        <div>Retry that step with a larger output limit.</div>
        <form data-trunc-form><input class="cafe-field" type="number" name="cap" min="1" step="1" value="${cap}" required><button class="cafe-btn cafe-btn--primary" type="submit">Retry step</button></form>
      </div>`);
    }
    bannersEl.innerHTML = parts.join('');
  }
  bannersEl.addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = e.target.querySelector('button');
    btn.disabled = true;
    try {
      if (e.target.matches('[data-clarify-form]')) {
        await coord.answerClarification(runUuid, e.target.elements.answer.value.trim());
        clarification = null;
      } else if (e.target.matches('[data-trunc-form]')) {
        await coord.retryTruncated(runUuid, Number(e.target.elements.cap.value));
        truncation = null;
      }
      renderBanners();
    } catch (err) {
      toastError(errMsg(err, 'Could not send that.'));
      btn.disabled = false;
    }
  });

  // ── composer ─────────────────────────────────────────────────────────
  function renderMeta() {
    if (runUuid) { metaEl.innerHTML = ''; return; }
    metaEl.innerHTML = `<label for="chat-pipeline-select">Pipeline</label>
      <select class="cafe-field" id="chat-pipeline-select">
        <option value="">Built-in</option>
        ${pipelines.map((p) => `<option value="${esc(p)}" ${p === newChatPipeline ? 'selected' : ''}>${esc(p)}</option>`).join('')}
      </select>`;
    metaEl.querySelector('select').addEventListener('change', (e) => { newChatPipeline = e.target.value; });
  }

  function renderComposerArea() {
    if (hiddenByRoute) { composerEl.innerHTML = ''; return; }
    const draft = composerEl.querySelector('#chat-input');
    const keep = draft ? draft.value : '';
    // A chat that doesn't exist yet is "ready to send": reuse chatPanel's gating with a terminal status.
    const status = runUuid ? statusOf() : 'complete';
    composerEl.innerHTML = renderComposer({ status, terminalStatuses: TERMINAL_STATUSES });
    const input = composerEl.querySelector('#chat-input');
    if (input && keep) input.value = keep;
    wireComposer(composerEl, {
      onToggleChanged: renderComposerArea,
      onSubmit: async (message, o) => {
        if (!runUuid) {
          const payload = { prompt: message, use_search: o.useSearch, human_in_the_loop: o.humanInTheLoop };
          if (newChatPipeline) payload.pipeline = newChatPipeline;
          if (o.profile) payload.requested_profile = o.profile;
          await coord.startChat(payload);
        } else {
          await coord.sendFollowUp(runUuid, message, o);
        }
      },
    });
  }

  // ── live line (barista progress) ─────────────────────────────────────
  function setLive(text) {
    liveEl.hidden = !text;
    liveEl.innerHTML = text ? `<span class="cafe-dot is-live"></span>${esc(text)}` : '';
  }

  // Called by the coordinator for every SSE event (after it forwards the same event to cafeEngine).
  function onStreamEvent(evt) {
    const n = mapStageEvent(evt);
    if (!n) return;
    if (n.kind === 'stage' || n.kind === 'model_swap' || n.kind === 'decision') { setLive(n.statusText); return; }
    setLive(null);
    if (n.kind === 'clarification') { clarification = { question: n.raw && n.raw.question ? String(n.raw.question) : '' }; loadChat(); }
    else if (n.kind === 'truncated') { truncation = { stage: n.raw && n.raw.stage, cap: n.raw && n.raw.cap }; renderBanners(); }
    else if (n.kind === 'complete' || n.kind === 'error') { clarification = null; loadChat(); }
    renderBanners();
  }
  coord.registerChatTab({ onStreamEvent });

  // ── coordinator subscriptions ────────────────────────────────────────
  coord.on('activeRun', (uuid) => {
    runUuid = uuid;
    clarification = null; truncation = null; closeBranchBox(); pickerOpen = false;
    setLive(null);
    resetChatPanelState();
    loaded = !uuid; messages = [];
    lastStatus = statusOf();
    renderHeader(); renderStrip(); renderPicker(); renderMeta(); renderBanners(); renderMessages();
    renderComposerArea();
    loadChat();
  });
  coord.on('runs', () => {
    renderHeader(); renderStrip(); renderPicker();
    const s = statusOf();
    if (s !== lastStatus) { lastStatus = s; renderComposerArea(); renderBanners(); }
  });
  coord.on('pending', () => { renderStrip(); renderPicker(); });
  coord.on('hidden', (hidden) => {
    hiddenByRoute = hidden;
    if (hidden) { renderComposerArea(); return; }
    resetChatPanelState();                       // the legacy run view shares chatPanel.js state
    renderComposerArea();
    if (runUuid) loadChat();
  });

  // First paint (draft chat) + pipelines for the dropdowns.
  renderHeader(); renderStrip(); renderMeta(); renderComposerArea(); renderMessages();
  listPipelines().then((res) => {
    const list = Array.isArray(res) ? res : (res && Array.isArray(res.pipelines) ? res.pipelines : []);
    pipelines = list.map((p) => (typeof p === 'string' ? p : p && p.name)).filter(Boolean);
    renderMeta();
  }).catch(() => { /* custom pipelines are optional; built-in still works */ });

  return { onStreamEvent, reload: loadChat };
}