"""
storage/chat_store.py — persist chat turns.

A chat is 1:1 with a run: chat_uuid == run_uuid (see api.js). This module
is deliberately independent of the `runs` table — no foreign key, no
cascade — so chats (and the lessons distilled from them) survive a run
row being deleted. See schema_additions.sql for the rationale.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from storage.db import get_conn

log = logging.getLogger(__name__)


def append_message(
    run_uuid:       str,
    role:           str,             # 'user' | 'assistant' | 'system'
    content:        str,
    node_id:        Optional[str] = None,
    run_iteration:  Optional[int] = None,
) -> int:
    """
    Append a message to a chat, auto-assigning the next seq.
    Returns the assigned seq.
    """
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT COALESCE(MAX(seq), -1) + 1 AS next_seq FROM chats WHERE run_uuid = ?",
            (run_uuid,),
        ).fetchone()
        seq = row["next_seq"]

        conn.execute(
            """
            INSERT INTO chats (run_uuid, seq, role, content, node_id, run_iteration)
            VALUES (?,?,?,?,?,?)
            """,
            (run_uuid, seq, role, content, node_id, run_iteration),
        )
        conn.commit()
        log.debug("Chat message appended: run=%s seq=%d role=%s", run_uuid, seq, role)
        return seq
    finally:
        conn.close()


def get_messages(run_uuid: str) -> list[dict]:
    """Return all messages for a chat, oldest-first, exactly as stored."""
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM chats WHERE run_uuid = ? ORDER BY seq ASC",
            (run_uuid,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_last_seq(run_uuid: str) -> Optional[int]:
    conn = get_conn()
    try:
        row = conn.execute(
            "SELECT MAX(seq) AS last_seq FROM chats WHERE run_uuid = ?",
            (run_uuid,),
        ).fetchone()
        return row["last_seq"] if row and row["last_seq"] is not None else None
    finally:
        conn.close()


def format_history_for_prompt(messages: list[dict], max_chars: int = 12_000) -> str:
    """
    Render chat history as plain text for folding into normalised_input
    on a full re-plan turn. Truncates from the FRONT (keeps the most
    recent turns) if the history is long — recent context matters most
    for a follow-up message, and this mirrors MAX_ATTACHMENT_CHARS's
    "guard, don't silently blow the budget" philosophy in server.py.
    """
    if not messages:
        return ""
    lines = []
    for m in messages:
        speaker = "User" if m["role"] == "user" else ("System" if m["role"] == "system" else "Assistant")
        lines.append(f"{speaker}: {m['content']}")
    text = "\n\n".join(lines)
    if len(text) > max_chars:
        text = "…[earlier turns truncated]…\n\n" + text[-max_chars:]
    return text


def find_orphaned_chats() -> list[dict]:
    """
    Chats whose run_uuid has no matching row in `runs` — i.e. chats that
    outlived their run. That survival is deliberate (see this module's
    docstring), but nothing previously surfaced WHICH chats are in that
    state or let anyone clean them up once the history is no longer
    wanted. Read-only; still no FK — this is one query, not a constraint.

    Returns one dict per orphaned run_uuid, newest-first: message_count,
    first_message_at, last_message_at, and a short preview of the first
    message so an orphan is identifiable without opening it.
    """
    conn = get_conn()
    try:
        rows = conn.execute(
            """
            SELECT
                c.run_uuid,
                COUNT(*)                      AS message_count,
                MIN(c.created_at)              AS first_message_at,
                MAX(c.created_at)              AS last_message_at,
                (SELECT content FROM chats c2
                 WHERE c2.run_uuid = c.run_uuid
                 ORDER BY c2.seq ASC LIMIT 1)   AS first_message_preview
            FROM chats c
            LEFT JOIN runs r ON r.run_uuid = c.run_uuid
            WHERE r.run_uuid IS NULL
            GROUP BY c.run_uuid
            ORDER BY last_message_at DESC
            """
        ).fetchall()
        out = []
        for row in rows:
            d = dict(row)
            d["first_message_preview"] = (d.get("first_message_preview") or "")[:200]
            out.append(d)
        return out
    finally:
        conn.close()


def delete_message(run_uuid: str, seq: int) -> bool:
    """
    Delete a single message from a chat by its (run_uuid, seq). Returns
    True if a row was deleted, False if no such message existed.

    Same chat-agnostic-lessons contract as delete_chat: lesson_usage rows
    referencing this chat_seq are left alone — a lesson's usage history
    is allowed to reference a now-deleted turn, same as it's already
    allowed to reference a now-deleted lesson (see get_lessons_used_for_chat's
    LEFT JOIN in lesson_store.py).
    """
    conn = get_conn()
    try:
        cur = conn.execute("DELETE FROM chats WHERE run_uuid = ? AND seq = ?", (run_uuid, seq))
        conn.commit()
        existed = cur.rowcount > 0
        log.debug("Chat message delete: run=%s seq=%d existed=%s", run_uuid, seq, existed)
        return existed
    finally:
        conn.close()


def delete_chat(run_uuid: str) -> int:
    """
    Delete all messages for a chat. Does NOT touch lessons or
    lesson_usage — lessons are chat-agnostic by design and must survive
    this. Returns the number of rows deleted.
    """
    conn = get_conn()
    try:
        cur = conn.execute("DELETE FROM chats WHERE run_uuid = ?", (run_uuid,))
        conn.commit()
        log.debug("Chat deleted: run=%s (%d messages)", run_uuid, cur.rowcount)
        return cur.rowcount
    finally:
        conn.close()


# ═════════════════════════════════════════════════════════════════════
# Chat links (manual links + branches) — ARTIFACT sharing only.
#
# A row here says "chat <source_run_uuid> may read the run artifacts of
# <target_run_uuid>". It NEVER implies sharing message history: nothing
# in this section touches the `chats` table, and the loader that consumes
# these rows (api/linked_artifacts.py) deliberately has no access to it.
#
# Same decoupling as `chats`: no FOREIGN KEY, no cascade, so deleting a
# run or clearing its messages can never break a link lookup. A link
# whose target directory has since vanished is skipped by the loader.
#
# source_turn_seq is the turn of the TARGET run to snapshot (it is stored
# on the source's row because the link "belongs" to the source chat).
# NULL = "latest artifacts of the target".
# ═════════════════════════════════════════════════════════════════════

_LINK_TYPES = ("manual", "branch")

_CHAT_LINKS_DDL = (
    """
    CREATE TABLE IF NOT EXISTS chat_links (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      source_run_uuid TEXT NOT NULL,
      target_run_uuid TEXT NOT NULL,
      source_turn_seq INTEGER NULL,
      link_type TEXT NOT NULL DEFAULT 'manual',
      created_at TEXT NOT NULL,
      UNIQUE(source_run_uuid, target_run_uuid, link_type)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chat_links_source ON chat_links(source_run_uuid)",
    "CREATE INDEX IF NOT EXISTS idx_chat_links_target ON chat_links(target_run_uuid)",
)

# SQLite's default SQLITE_MAX_VARIABLE_NUMBER is 999 on older builds.
_IN_CHUNK = 500


def init_chat_links_table(conn=None) -> None:
    """
    Idempotently create chat_links + its indexes. Safe to call from DB
    init (storage/db.py) if you want it created eagerly, but every helper
    below also calls it, so no migration step is required.
    """
    own = conn is None
    if own:
        conn = get_conn()
    try:
        for stmt in _CHAT_LINKS_DDL:
            conn.execute(stmt)
        conn.commit()
    finally:
        if own:
            conn.close()


def _open_links_conn():
    conn = get_conn()
    try:
        init_chat_links_table(conn)
    except Exception:
        conn.close()
        raise
    return conn


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _row_to_ref(row) -> dict:
    """chat_links row -> LinkedRunRef dict (see shared context section 3.1)."""
    return {
        "run_uuid":   row["target_run_uuid"],
        "turn_seq":   row["source_turn_seq"],
        "link_type":  row["link_type"],
        "created_at": row["created_at"],
    }


def add_chat_link(
    source_run_uuid: str,
    target_run_uuid: str,
    source_turn_seq: Optional[int] = None,
    link_type: str = "manual",
) -> dict:
    """
    Link source -> target (artifacts only). Idempotent per
    (source, target, link_type): a repeat insert updates turn_seq and
    returns the existing row rather than creating a duplicate.
    Returns the LinkedRunRef dict. Raises ValueError on a self-link, a
    turn_seq < 1, or an unknown link_type (routers turn these into 400s
    before ever getting here; this is the backstop).
    """
    if source_run_uuid == target_run_uuid:
        raise ValueError("a chat cannot be linked to itself")
    if source_turn_seq is not None and source_turn_seq < 1:
        raise ValueError("turn_seq must be >= 1")
    if link_type not in _LINK_TYPES:
        raise ValueError(f"link_type must be one of {_LINK_TYPES}")

    conn = _open_links_conn()
    try:
        conn.execute(
            """
            INSERT INTO chat_links
                (source_run_uuid, target_run_uuid, source_turn_seq, link_type, created_at)
            VALUES (?,?,?,?,?)
            ON CONFLICT(source_run_uuid, target_run_uuid, link_type)
            DO UPDATE SET source_turn_seq = excluded.source_turn_seq
            """,
            (source_run_uuid, target_run_uuid, source_turn_seq, link_type, _now_iso()),
        )
        conn.commit()
        row = conn.execute(
            """
            SELECT * FROM chat_links
            WHERE source_run_uuid = ? AND target_run_uuid = ? AND link_type = ?
            """,
            (source_run_uuid, target_run_uuid, link_type),
        ).fetchone()
        log.debug("Chat link added: %s -> %s (%s)", source_run_uuid, target_run_uuid, link_type)
        return _row_to_ref(row)
    finally:
        conn.close()


def remove_chat_link(source_run_uuid: str, target_run_uuid: str) -> bool:
    """
    Remove every link (any link_type) from source to target. Returns True
    if at least one row was deleted.
    """
    conn = _open_links_conn()
    try:
        cur = conn.execute(
            "DELETE FROM chat_links WHERE source_run_uuid = ? AND target_run_uuid = ?",
            (source_run_uuid, target_run_uuid),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_chat_links(source_run_uuid: str) -> list[dict]:
    """LinkedRunRef dicts for one chat, oldest link first."""
    conn = _open_links_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM chat_links WHERE source_run_uuid = ? ORDER BY id ASC",
            (source_run_uuid,),
        ).fetchall()
        return [_row_to_ref(r) for r in rows]
    finally:
        conn.close()


def get_links_for_runs(run_uuids: list[str]) -> dict[str, list[dict]]:
    """
    Batched version of get_chat_links for GET /runs — one IN (...) query
    per 500 runs instead of one query per run. Every requested uuid is
    present in the result (empty list when it has no links), so callers
    can index without .get() and Bot 2 never sees an undefined
    linked_runs.
    """
    out: dict[str, list[dict]] = {u: [] for u in run_uuids}
    unique = list(out.keys())
    if not unique:
        return out

    conn = _open_links_conn()
    try:
        for i in range(0, len(unique), _IN_CHUNK):
            chunk = unique[i:i + _IN_CHUNK]
            placeholders = ",".join("?" * len(chunk))
            rows = conn.execute(
                f"SELECT * FROM chat_links WHERE source_run_uuid IN ({placeholders}) ORDER BY id ASC",
                chunk,
            ).fetchall()
            for r in rows:
                out[r["source_run_uuid"]].append(_row_to_ref(r))
        return out
    finally:
        conn.close()


def get_parent_run(source_run_uuid: str) -> Optional[str]:
    """The run this chat was branched from (earliest 'branch' link), if any."""
    conn = _open_links_conn()
    try:
        row = conn.execute(
            """
            SELECT target_run_uuid FROM chat_links
            WHERE source_run_uuid = ? AND link_type = 'branch'
            ORDER BY id ASC LIMIT 1
            """,
            (source_run_uuid,),
        ).fetchone()
        return row["target_run_uuid"] if row else None
    finally:
        conn.close()