"""
api/linked_artifacts.py — artifact-only context for linked / branched chats.

A linked or branched chat may READ another run's artifacts (final.json,
fixed.json, draft.json, ... and non-excluded attachments). It must never
see that run's conversation. This module enforces that structurally: it
imports nothing from the chat message store and only ever opens files
under the runs directory, so there is no code path from here to another
chat's transcript.

Public API
----------
load_linked_artifacts(linked_runs, runs_root, ...) -> str
    The delimited, size-capped text block that start_run / the chat replan
    path fold into the model input. "" when there is nothing to include.
preview_linked_artifacts(linked_runs, runs_root) -> list[str]
    Artifact paths ("<run_uuid>/turns/2/final.json") that WOULD be loaded,
    for GET /run's linked_artifact_preview.
mirror_links_into_run_json(run_dir, linked_runs) -> bool
    Best-effort copy of the link list into run.json (the DB table is the
    source of truth; run.json is a convenience mirror).
parent_run_uuid_from_refs(refs) -> str | None
is_valid_run_id(value) -> bool
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Optional

from api.attachments import load_live_attachments

log = logging.getLogger(__name__)

HEADER = "[LINKED ARTIFACTS — READ-ONLY CONTEXT (NO CHAT HISTORY)]"
FOOTER = "[/LINKED ARTIFACTS]"
TRUNCATION_MARKER = "[...truncated]"

# Read in this order; anything that doesn't fit the budget is cut, so
# order == priority. custom_*.json (outputs of custom-pipeline steps) are
# appended after these, sorted by name.
CANONICAL_ARTIFACTS: tuple[str, ...] = (
    "final.json",
    "fixed.json",
    "draft.json",
    "planspec.json",
    "verdict.json",
    "describe.json",
    "distiller.json",
)

# Keys that hold the "actual answer" inside an artifact dict, best first.
_PREFERRED_TEXT_KEYS: tuple[str, ...] = (
    "result", "final_output", "output", "code", "summary", "plan",
)

# Bookkeeping that only burns tokens when we fall back to dumping the dict.
_NOISY_KEYS = frozenset({
    "metadata", "meta", "usage", "token_usage", "tokens", "tokens_in",
    "tokens_out", "timing", "timings", "duration", "duration_ms",
    "timestamp", "created_at", "updated_at", "model", "model_id",
    "thinking", "thinking_block", "raw", "raw_response", "trace",
    "run_uuid", "run_dir",
})

# A single artifact bigger than this is skipped, not read — protects
# against a pathological file stalling a request.
_MAX_ARTIFACT_BYTES = 5 * 1024 * 1024

# Below this much remaining total budget a run's block isn't worth adding.
_MIN_USEFUL_CHARS = 120


# ── small helpers ────────────────────────────────────────────────────

def is_valid_run_id(value: Any) -> bool:
    """
    True if value is usable as a single directory name under the runs
    root. Link targets come from request bodies, so a '../' must never be
    joinable onto runs_root.
    """
    if not isinstance(value, str) or not value or len(value) > 200:
        return False
    if value in (".", "..") or ".." in value:
        return False
    return not any(c in value for c in ("/", "\\", "\x00"))


def _get(ref: Any, key: str, default: Any = None) -> Any:
    if isinstance(ref, dict):
        return ref.get(key, default)
    return getattr(ref, key, default)


def parent_run_uuid_from_refs(refs: Iterable[Any]) -> Optional[str]:
    """First 'branch' link's target, else None."""
    for r in refs or []:
        if _get(r, "link_type") == "branch":
            return _get(r, "run_uuid")
    return None


def _clip(text: str, limit: int) -> str:
    """Cut text to at most `limit` chars, ending with the marker if cut."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if limit <= len(TRUNCATION_MARKER):
        return TRUNCATION_MARKER[:limit]
    keep = limit - len(TRUNCATION_MARKER) - 1
    return text[:keep].rstrip() + "\n" + TRUNCATION_MARKER


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _dedupe_refs(linked_runs: Iterable[Any]) -> list[dict]:
    """Normalise to plain dicts, dropping repeats of (run_uuid, turn_seq)."""
    seen: set[tuple] = set()
    out: list[dict] = []
    for ref in linked_runs or []:
        uid = _get(ref, "run_uuid")
        if not uid:
            continue
        turn = _get(ref, "turn_seq")
        key = (uid, turn)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "run_uuid":  uid,
            "turn_seq":  turn,
            "link_type": _get(ref, "link_type") or "manual",
        })
    return out


# ── locating a linked run's artifacts on disk ────────────────────────

def _resolve_target_dir(runs_root: Path, run_uuid: str) -> Optional[Path]:
    if not is_valid_run_id(run_uuid):
        log.warning("Linked run id %r rejected as unsafe — skipping", run_uuid)
        return None
    root = Path(runs_root)
    target = root / run_uuid
    if not target.is_dir():
        log.warning("Linked run %s not found under %s — skipping", run_uuid, root)
        return None
    try:
        if target.resolve().parent != root.resolve():
            log.warning("Linked run %s resolves outside the runs root — skipping", run_uuid)
            return None
    except OSError:
        return None
    return target


def _artifact_files(base: Path) -> list[Path]:
    """Canonical artifact files present in `base`, in priority order,
    then custom_*.json by name."""
    files: list[Path] = []
    for name in CANONICAL_ARTIFACTS:
        p = base / name
        if p.is_file():
            files.append(p)
    try:
        customs = sorted(p for p in base.glob("custom_*.json") if p.is_file())
    except OSError:
        customs = []
    files.extend(customs)
    return files


def _turn_dirs_desc(target_dir: Path) -> list[Path]:
    turns = target_dir / "turns"
    if not turns.is_dir():
        return []
    dirs = [p for p in turns.iterdir() if p.is_dir() and p.name.isdigit()]
    return sorted(dirs, key=lambda p: int(p.name), reverse=True)


def _resolve_artifact_base(target_dir: Path, turn_seq: Optional[int]) -> Optional[Path]:
    """
    Which directory to read artifacts from.

    Explicit turn_seq >= 1: turns/<seq>/ if it exists; for seq == 1 with
      no turns/1/ fall back to the top-level run artifacts (the original
      run's output IS "turn 1"). Any other missing snapshot returns None
      — better to include nothing than silently substitute different data.
    turn_seq None: the highest-numbered turns/<N>/ that actually holds an
      artifact (an in-flight turn's directory can exist but still be
      empty), else the top-level run directory.
    """
    if isinstance(turn_seq, int) and turn_seq >= 1:
        turn_dir = target_dir / "turns" / str(turn_seq)
        if turn_dir.is_dir():
            return turn_dir
        if turn_seq == 1:
            return target_dir
        log.warning("Linked run %s has no turns/%d snapshot — skipping artifacts",
                    target_dir.name, turn_seq)
        return None

    for d in _turn_dirs_desc(target_dir):
        if _artifact_files(d):
            return d
    return target_dir


# ── extracting readable text ─────────────────────────────────────────

def _extract_text(data: Any) -> str:
    """
    Pull the human-meaningful content out of one parsed artifact: the
    first preferred key that has content, else a pretty-printed dump with
    bookkeeping keys removed (or the whole thing if that leaves nothing).
    """
    if isinstance(data, str):
        return data.strip()
    if isinstance(data, dict):
        for key in _PREFERRED_TEXT_KEYS:
            val = data.get(key)
            if val is None or val == "" or val == [] or val == {}:
                continue
            return val.strip() if isinstance(val, str) else _dump(val)
        slim = {k: v for k, v in data.items()
                if k not in _NOISY_KEYS and v not in (None, "", [], {})}
        return _dump(slim or data)
    if data is None:
        return ""
    return _dump(data)


def _read_artifact_text(path: Path) -> str:
    try:
        if path.stat().st_size > _MAX_ARTIFACT_BYTES:
            log.warning("Linked artifact %s too large — skipping", path)
            return ""
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        log.warning("Could not read linked artifact %s: %s", path, e)
        return ""
    try:
        return _extract_text(json.loads(raw))
    except ValueError:
        return raw.strip()          # not valid JSON — use it as plain text


def _attachment_sections(target_dir: Path) -> list[str]:
    """Non-excluded attachments of the target run, as text sections."""
    try:
        atts = load_live_attachments(target_dir) or []
    except Exception as e:      # missing/corrupt manifest must not break a turn
        log.warning("Could not load attachments of linked run %s: %s", target_dir.name, e)
        return []
    sections: list[str] = []
    for a in atts:
        name = _get(a, "filename") or _get(a, "name") or "attachment"
        content = _get(a, "content")
        if content is None:
            content = _get(a, "text")
        if not isinstance(content, str) or not content.strip():
            continue
        sections.append(f"[attachment: {name}]\n{content.strip()}")
    return sections


def _build_run_body(target_dir: Path, turn_seq: Optional[int], max_chars: int) -> str:
    sections: list[str] = []
    base = _resolve_artifact_base(target_dir, turn_seq)
    if base is not None:
        for f in _artifact_files(base):
            text = _read_artifact_text(f)
            if text:
                # Pre-clip each file so one huge artifact can't make us
                # hold megabytes of strings just to cut them afterwards.
                sections.append(f"[{f.name}]\n{_clip(text, max_chars)}")
    sections.extend(s if len(s) <= max_chars else _clip(s, max_chars)
                    for s in _attachment_sections(target_dir))
    if not sections:
        return ""
    return _clip("\n\n".join(sections), max_chars)


# ── public: the context block ────────────────────────────────────────

def load_linked_artifacts(
    linked_runs: Iterable[Any],
    runs_root: Path,
    *,
    max_chars_per_run: int = 6000,
    max_total_chars: int = 16000,
) -> str:
    """
    Build the read-only artifact block for every linked run.

    Budgets: each run's body is at most max_chars_per_run (marker
    included); the run headers plus bodies together are at most
    max_total_chars. The two wrapper lines (HEADER/FOOTER) sit outside
    both budgets. Runs whose directory is gone are skipped with a warning
    — a deleted target never raises. Returns "" when nothing was found.
    """
    blocks: list[str] = []
    used = 0

    for ref in _dedupe_refs(linked_runs):
        target_dir = _resolve_target_dir(runs_root, ref["run_uuid"])
        if target_dir is None:
            continue

        body = _build_run_body(target_dir, ref["turn_seq"], max_chars_per_run)
        if not body:
            continue

        turn_label = ref["turn_seq"] if ref["turn_seq"] is not None else "latest"
        header = (f"--- Linked Run {ref['run_uuid'][:8]} "
                  f"(type={ref['link_type']}, turn={turn_label}) ---")

        room = max_total_chars - used - len(header) - 1   # newline after header
        if room < _MIN_USEFUL_CHARS:
            log.info("Linked-artifact budget exhausted; %s and later runs omitted",
                     ref["run_uuid"])
            break

        block = f"{header}\n{_clip(body, min(max_chars_per_run, room))}"
        blocks.append(block)
        used += len(block) + 2                            # "\n\n" joiner

    if not blocks:
        return ""
    return f"{HEADER}\n" + "\n\n".join(blocks) + f"\n{FOOTER}"


def preview_linked_artifacts(linked_runs: Iterable[Any], runs_root: Path) -> list[str]:
    """
    Which artifact files load_linked_artifacts would draw from, as
    "<run_uuid>/<relative path>" strings (e.g. "a1b2.../turns/2/final.json").
    Attachments are not listed. Never raises; missing targets are skipped.
    """
    out: list[str] = []
    for ref in _dedupe_refs(linked_runs):
        try:
            target_dir = _resolve_target_dir(runs_root, ref["run_uuid"])
            if target_dir is None:
                continue
            base = _resolve_artifact_base(target_dir, ref["turn_seq"])
            if base is None:
                continue
            for f in _artifact_files(base):
                rel = f.relative_to(target_dir).as_posix()
                out.append(f"{ref['run_uuid']}/{rel}")
        except Exception as e:
            log.warning("Linked-artifact preview failed for %s: %s", ref.get("run_uuid"), e)
    return out


# ── run.json mirror ──────────────────────────────────────────────────

def mirror_links_into_run_json(run_dir: Path, linked_runs: list[dict]) -> bool:
    """
    Copy linked_runs / parent_run_uuid into run_dir/run.json (read-modify-
    write, atomic replace). The chat_links table is authoritative; this
    mirror exists so on-disk tooling can see the links. Returns False (and
    logs) rather than raising — a mirror failure must not fail a request.

    Callers should not invoke this while a worker thread may be writing
    run.json for the same run (the thread rewrites run.json on status
    changes), except in start_run where the thread has not been submitted
    yet.
    """
    path = Path(run_dir) / "run.json"
    try:
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        data["linked_runs"] = list(linked_runs)
        data["parent_run_uuid"] = parent_run_uuid_from_refs(linked_runs)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return True
    except (OSError, ValueError) as e:
        log.warning("Could not mirror links into %s: %s", path, e)
        return False