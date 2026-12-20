"""
tests/test_chat_links_and_branching.py

Artifact-only chat linking / branching (shared context sections 2, 3).

Isolation strategy — nothing here touches your real DB, runs directory or
LLMs:
  * runs root     -> tmp_path, patched into both routers
  * SQLite        -> a temp file, patched in as storage.chat_store.get_conn
  * pipeline run  -> runs._run_pipeline_thread replaced by a recorder
  * graph         -> pipeline.graph replaced by a recorder (replan test)
  * critique_store / db_helpers -> tiny fakes via sys.modules, so the
    production DB is never opened

The invariant under test: a linked/branched chat sees the OTHER run's
artifacts and attachments, and never its messages.
"""

from __future__ import annotations

import inspect
import json
import logging
import shutil
import sqlite3
import sys
import types
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import linked_artifacts, state
from api.linked_artifacts import (
    FOOTER,
    HEADER,
    TRUNCATION_MARKER,
    load_linked_artifacts,
)
from api.routers import chat as chat_mod
from api.routers import runs as runs_mod
from storage import chat_store

SECRET = "SECRET_CHAT_A_TURN"

# Minimal schema for what chat_store reads/writes. Your real `chats` table
# may have more columns; these are the ones chat_store.py touches.
_CHATS_DDL = """
CREATE TABLE chats (
    run_uuid      TEXT NOT NULL,
    seq           INTEGER NOT NULL,
    role          TEXT NOT NULL,
    content       TEXT NOT NULL,
    node_id       TEXT,
    run_iteration INTEGER,
    created_at    TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_uuid, seq)
);
CREATE TABLE runs (run_uuid TEXT PRIMARY KEY);
"""


# ─────────────────────────────── fixtures ───────────────────────────────

class Env:
    def __init__(self, runs_root: Path, client: TestClient, captured: dict, db_runs: list):
        self.runs_root = runs_root
        self.client = client
        self.captured = captured       # run_uuid -> initial_state given to the runner
        self.db_runs = db_runs         # what GET /runs' DB query returns (mutable)

    # -- seeding -----------------------------------------------------
    def seed_run(self, uid: str, *, final=None, turns: dict | None = None,
                 extra: dict | None = None, attachments: dict | None = None) -> Path:
        d = self.runs_root / uid
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"run_uuid": uid, "status": "complete"}))
        if final is not None:
            (d / "final.json").write_text(json.dumps(final))
        for name, payload in (extra or {}).items():
            (d / name).write_text(json.dumps(payload))
        for seq, files in (turns or {}).items():
            td = d / "turns" / str(seq)
            td.mkdir(parents=True)
            for name, payload in files.items():
                (td / name).write_text(json.dumps(payload))
        if attachments:
            (d / "attachments").mkdir()
            manifest = []
            for fname, content in attachments.items():
                (d / "attachments" / fname).write_text(content)
                manifest.append({"filename": fname, "path": f"attachments/{fname}",
                                 "excluded": False})
            (d / "attachments.json").write_text(json.dumps(manifest))
        self.db_runs.append({"run_uuid": uid})
        return d

    def wait_for_runner(self, uid: str):
        state.active_runs[uid]["future"].result(timeout=10)
        return self.captured[uid]


@pytest.fixture
def env(tmp_path, monkeypatch):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()

    # temp SQLite wired into chat_store
    db_path = tmp_path / "chat.db"

    def _get_conn():
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        return conn

    conn = _get_conn()
    conn.executescript(_CHATS_DDL)
    conn.commit()
    conn.close()
    monkeypatch.setattr(chat_store, "get_conn", _get_conn)

    # runs root + status, patched everywhere they were imported by name
    def _get_run_dir(u):
        return runs_root / u

    for mod in (runs_mod, chat_mod):
        monkeypatch.setattr(mod, "RUNS_DIR", runs_root)
        monkeypatch.setattr(mod, "get_run_dir", _get_run_dir)
        monkeypatch.setattr(mod, "run_status", lambda u: "complete")
    monkeypatch.setattr(runs_mod, "active_sentinel_dir", _get_run_dir)
    monkeypatch.setattr(chat_mod, "get_chat_turn_dir",
                        lambda u, seq: runs_root / u / "turns" / str(seq))

    # keep the production DB closed; write_run registers into the fake
    # runs table that GET /runs reads, like the real one would
    db_runs: list[dict] = []
    fake_critique = types.ModuleType("storage.critique_store")
    fake_critique.write_run = lambda **kw: db_runs.append({"run_uuid": kw["run_uuid"]})
    fake_critique.update_run_status = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "storage.critique_store", fake_critique)

    fake_helpers = types.ModuleType("api.db_helpers")
    fake_helpers.get_runs_from_db = lambda limit=50: [dict(r) for r in db_runs]
    monkeypatch.setitem(sys.modules, "api.db_helpers", fake_helpers)

    # pipeline runner -> recorder
    captured: dict = {}

    def _fake_pipeline_thread(run_uuid, initial_state, env_overrides, pipeline_name=None):
        captured[run_uuid] = initial_state
        return {}

    monkeypatch.setattr(runs_mod, "_run_pipeline_thread", _fake_pipeline_thread)

    app = FastAPI()
    app.include_router(runs_mod.router)
    app.include_router(chat_mod.router)
    yield Env(runs_root, TestClient(app), captured, db_runs)
    state.active_runs.clear()


def _link_pairs(refs):
    return [(r["run_uuid"], r["link_type"]) for r in refs]


# ───────────────────────────────── tests ────────────────────────────────

def test_chat_links_crud_and_validation(env):
    env.seed_run("run-a", final={"final_output": "A"})
    env.seed_run("run-b", final={"final_output": "B"})
    c = env.client

    # manual link
    r = c.post("/chat/run-a/links", json={"target_run_uuid": "run-b"})
    assert r.status_code == 200
    body = r.json()
    assert body["run_uuid"] == "run-a"
    assert _link_pairs(body["linked_runs"]) == [("run-b", "manual")]
    ref = body["linked_runs"][0]
    assert ref["turn_seq"] is None and ref["created_at"]

    # duplicate insert is deduplicated (and updates turn_seq)
    r = c.post("/chat/run-a/links", json={"target_run_uuid": "run-b", "turn_seq": 2})
    assert r.status_code == 200
    assert _link_pairs(r.json()["linked_runs"]) == [("run-b", "manual")]
    assert r.json()["linked_runs"][0]["turn_seq"] == 2

    # a branch link to the same target is a distinct row
    r = c.post("/chat/run-a/links", json={"target_run_uuid": "run-b", "link_type": "branch"})
    assert _link_pairs(r.json()["linked_runs"]) == [("run-b", "manual"), ("run-b", "branch")]

    # run.json mirror
    mirrored = json.loads((env.runs_root / "run-a" / "run.json").read_text())
    assert mirrored["parent_run_uuid"] == "run-b"
    assert len(mirrored["linked_runs"]) == 2

    # validation
    assert c.post("/chat/run-a/links", json={"target_run_uuid": "run-a"}).status_code == 400
    assert c.post("/chat/run-a/links", json={"target_run_uuid": "nope"}).status_code == 404
    assert c.post("/chat/nope/links", json={"target_run_uuid": "run-b"}).status_code == 404
    assert c.post("/chat/run-a/links",
                  json={"target_run_uuid": "run-b", "turn_seq": 0}).status_code == 400
    # path traversal is "not found", never a filesystem probe
    assert c.post("/chat/run-a/links",
                  json={"target_run_uuid": "../run-b"}).status_code == 404

    # delete removes every link type to that target; repeat is idempotent
    r = c.delete("/chat/run-a/links/run-b")
    assert r.status_code == 200 and r.json()["linked_runs"] == []
    assert c.delete("/chat/run-a/links/run-b").json()["linked_runs"] == []
    assert c.delete("/chat/nope/links/run-b").status_code == 404
    assert json.loads((env.runs_root / "run-a" / "run.json").read_text())["linked_runs"] == []


def test_branch_isolates_chat_history_and_injects_artifacts(env):
    env.seed_run("run-a", final={"final_output": "ARTIFACT_A_CONTENT"})
    for role, text in [("user", "first question"), ("assistant", "first answer"),
                       ("user", SECRET), ("assistant", "second answer")]:
        chat_store.append_message("run-a", role=role, content=text)
    assert len(chat_store.get_messages("run-a")) == 4

    r = env.client.post("/run/run-a/branch", json={"prompt": "Explore alternative"})
    assert r.status_code == 201
    body = r.json()
    b = body["run_uuid"]
    assert b != "run-a"
    assert body["parent_run_uuid"] == "run-a"
    assert body["parent_turn_seq"] is None
    assert body["status"] == "running"
    assert _link_pairs(body["linked_runs"]) == [("run-a", "branch")]

    # Run B's own transcript: only its own prompt, nothing from A.
    b_messages = chat_store.get_messages(b)
    assert [m["content"] for m in b_messages] == ["Explore alternative"]
    assert SECRET not in json.dumps(b_messages)
    # ...and A's transcript is untouched.
    assert len(chat_store.get_messages("run-a")) == 4

    # What the model is given: A's artifact yes, A's chat no.
    initial = env.wait_for_runner(b)
    assert "ARTIFACT_A_CONTENT" in initial["normalised_input"]
    assert initial["normalised_input"].startswith("Explore alternative")
    assert SECRET not in json.dumps(initial)

    # GET /runs exposes parent + links; unlinked runs get [] / None.
    runs = {r["run_uuid"]: r for r in env.client.get("/runs").json()}
    assert runs[b]["parent_run_uuid"] == "run-a"
    assert [l["run_uuid"] for l in runs[b]["linked_runs"]] == ["run-a"]
    assert runs[b]["linked_runs"][0]["link_type"] == "branch"
    assert runs["run-a"]["linked_runs"] == []
    assert runs["run-a"]["parent_run_uuid"] is None

    # GET /run/{uuid}
    detail = env.client.get(f"/run/{b}").json()
    assert detail["parent_run_uuid"] == "run-a"
    assert detail["linked_runs"][0]["run_uuid"] == "run-a"
    assert detail["linked_artifact_preview"] == ["run-a/final.json"]
    plain = env.client.get("/run/run-a").json()
    assert plain["linked_runs"] == [] and plain["linked_artifact_preview"] == []

    # run.json mirror written before the worker started
    mirrored = json.loads((env.runs_root / b / "run.json").read_text())
    assert mirrored["parent_run_uuid"] == "run-a"


def test_branch_from_specific_turn_seq(env):
    env.seed_run("run-a", final={"final_output": "TOP_LEVEL_OUT"}, turns={
        1: {"final.json": {"final_output": "TURN_1_OUT"}},
        2: {"final.json": {"final_output": "TURN_2_OUT"}},
    })

    r = env.client.post("/run/run-a/branch", json={"prompt": "from turn 1", "turn_seq": 1})
    assert r.status_code == 201 and r.json()["parent_turn_seq"] == 1
    assert r.json()["linked_runs"][0]["turn_seq"] == 1
    text = env.wait_for_runner(r.json()["run_uuid"])["normalised_input"]
    assert "TURN_1_OUT" in text
    assert "TURN_2_OUT" not in text and "TOP_LEVEL_OUT" not in text

    # no turn_seq -> the latest turn
    r = env.client.post("/run/run-a/branch", json={"prompt": "from latest"})
    text = env.wait_for_runner(r.json()["run_uuid"])["normalised_input"]
    assert "TURN_2_OUT" in text and "TURN_1_OUT" not in text

    # turn 1 with no turns/1 directory falls back to the top-level artifacts
    env.seed_run("run-c", final={"final_output": "C_TOP_LEVEL"})
    r = env.client.post("/run/run-c/branch", json={"prompt": "x", "turn_seq": 1})
    assert "C_TOP_LEVEL" in env.wait_for_runner(r.json()["run_uuid"])["normalised_input"]

    # validation
    assert env.client.post("/run/run-a/branch",
                           json={"prompt": "x", "turn_seq": 0}).status_code == 400
    assert env.client.post("/run/run-a/branch", json={"prompt": "   "}).status_code == 400
    assert env.client.post("/run/ghost/branch", json={"prompt": "x"}).status_code == 404
    before = {p.name for p in env.runs_root.iterdir()}
    assert env.client.post("/run", json={"task": "t", "linked_run_uuids": ["ghost"]}
                           ).status_code == 404
    assert {p.name for p in env.runs_root.iterdir()} == before   # nothing left behind


def test_post_run_with_manual_links_and_attachments(env):
    env.seed_run("run-a", final={"final_output": "A_FINAL"},
                 attachments={"notes.py": "ATTACHED_NOTE_A"})
    env.seed_run("run-b", final={"final_output": "B_FINAL"})
    chat_store.append_message("run-a", role="user", content=SECRET)

    r = env.client.post("/run", json={
        "task": "do it", "linked_run_uuids": ["run-a", "run-b", "run-a"],   # dup ignored
    })
    assert r.status_code == 200
    body = r.json()
    assert _link_pairs(body["linked_runs"]) == [("run-a", "manual"), ("run-b", "manual")]
    assert body["parent_run_uuid"] is None
    text = env.wait_for_runner(body["run_uuid"])["normalised_input"]
    assert "A_FINAL" in text and "B_FINAL" in text and "ATTACHED_NOTE_A" in text
    assert SECRET not in text

    # a plain run is unchanged and reports empty links
    r = env.client.post("/run", json={"task": "plain"})
    assert r.json()["linked_runs"] == [] and r.json()["parent_run_uuid"] is None
    assert env.wait_for_runner(r.json()["run_uuid"])["normalised_input"] == "plain"


def test_replan_includes_linked_artifacts_without_history_leak(env, monkeypatch):
    env.seed_run("run-a", final={"final_output": "ARTIFACT_A_CONTENT"})
    chat_store.append_message("run-a", role="user", content=SECRET)
    env.seed_run("run-b", final={"final_output": "B_OWN"})
    chat_store.append_message("run-b", role="user", content="B original task")
    chat_store.append_message("run-b", role="assistant", content="B original answer")
    env.client.post("/chat/run-b/links", json={"target_run_uuid": "run-a"})

    # Record whatever state reaches the graph.
    seen: dict = {}

    class _Graph:
        def invoke(self, turn_state, config=None):
            seen["state"] = turn_state
            return {}

    fake_graph_mod = types.ModuleType("pipeline.graph")
    fake_graph_mod.get_graph = lambda: (_Graph(), [])
    monkeypatch.setitem(sys.modules, "pipeline.graph", fake_graph_mod)

    # POST /chat/{run_uuid} spawns _run_chat_turn_thread; replace it with a
    # thin stand-in that runs the real _run_chat_replan with the real args.
    def _thread(run_uuid, run_dir, history, replan, pipeline_name, turn_seq, *rest):
        chat_mod._run_chat_replan(
            run_uuid, Path(run_dir), str(env.runs_root / run_uuid / "turns" / str(turn_seq)),
            chat_store.format_history_for_prompt(history), pipeline_name, [],
        )
        return {}

    monkeypatch.setattr(chat_mod, "_run_chat_turn_thread", _thread)

    r = env.client.post("/chat/run-b", json={"message": "follow-up on B", "replan": True})
    assert r.status_code == 200
    state.active_runs["run-b"]["future"].result(timeout=10)

    chat_input = seen["state"]["normalised_input"]
    assert "ARTIFACT_A_CONTENT" in chat_input          # linked artifacts present
    assert "B original task" in chat_input             # B's own history present
    assert "follow-up on B" in chat_input
    assert SECRET not in chat_input                    # A's history absent
    assert SECRET not in json.dumps(seen["state"], default=str)
    # B's transcript still holds only B's turns
    assert SECRET not in json.dumps(chat_store.get_messages("run-b"))


def test_missing_target_dir_and_char_budget_truncation(env, caplog):
    env.seed_run("run-a", final={"final_output": "x" * 30_000})
    refs = [{"run_uuid": "run-a", "turn_seq": None, "link_type": "manual"}]

    # 30k artifact -> body cut to <= per-run budget, with the marker
    out = load_linked_artifacts(refs, env.runs_root, max_chars_per_run=6000)
    lines = out.splitlines()
    assert lines[0] == HEADER and lines[-1] == FOOTER
    body = "\n".join(lines[2:-1])
    assert len(body) <= 6000
    assert body.endswith(TRUNCATION_MARKER)

    # total budget across several runs
    for i in range(3):
        env.seed_run(f"run-big-{i}", final={"final_output": "y" * 30_000})
    many = [{"run_uuid": f"run-big-{i}", "turn_seq": None, "link_type": "manual"}
            for i in range(3)]
    out = load_linked_artifacts(many, env.runs_root,
                                max_chars_per_run=1500, max_total_chars=2000)
    assert len(out) <= 2000 + len(HEADER) + len(FOOTER) + 4
    assert TRUNCATION_MARKER in out

    # link, then delete the target directory on disk -> skipped, no raise
    env.seed_run("run-b", final={"final_output": "B"})
    env.client.post("/chat/run-b/links", json={"target_run_uuid": "run-a"})
    shutil.rmtree(env.runs_root / "run-a")
    with caplog.at_level(logging.WARNING, logger="api.linked_artifacts"):
        out = load_linked_artifacts(chat_store.get_chat_links("run-b"), env.runs_root)
    assert out == ""
    assert any("run-a" in rec.getMessage() for rec in caplog.records)
    # a stale link doesn't break a request that lists it, and can be removed
    assert env.client.get("/run/run-b").status_code == 200
    assert env.client.delete("/chat/run-b/links/run-a").json()["linked_runs"] == []


def test_loader_extraction_ordering_and_safety(env):
    env.seed_run("run-a", extra={
        "final.json":    {"final_output": "FINAL_TXT", "usage": {"tokens": 99}},
        "draft.json":    {"code": "print('DRAFT_CODE')"},
        "planspec.json": {"goal": "PLAN_GOAL", "model": "noisy-model-id", "usage": {"t": 1}},
        "custom_x.json": {"result": "CUSTOM_X"},
        "classification.json": {"result": "NOT_AN_ARTIFACT_WE_LOAD"},
    })
    (env.runs_root / "run-a" / "verdict.json").write_text("{not json")   # corrupt -> raw text
    refs = [{"run_uuid": "run-a", "turn_seq": None, "link_type": "manual"}]
    out = load_linked_artifacts(refs, env.runs_root)

    assert out.index("FINAL_TXT") < out.index("DRAFT_CODE") < out.index("PLAN_GOAL") \
        < out.index("CUSTOM_X")
    assert "noisy-model-id" not in out and "usage" not in out     # bookkeeping dropped
    assert "NOT_AN_ARTIFACT_WE_LOAD" not in out
    assert "{not json" in out                                     # corrupt file didn't raise
    assert "--- Linked Run run-a (type=manual, turn=latest) ---" in out

    # unsafe ids are never joined onto the runs root
    evil = [{"run_uuid": "../run-a", "turn_seq": None, "link_type": "manual"},
            {"run_uuid": "a/b", "turn_seq": None, "link_type": "manual"}]
    assert load_linked_artifacts(evil, env.runs_root) == ""
    # explicit turn that doesn't exist (and isn't turn 1) -> nothing, not "latest"
    assert load_linked_artifacts(
        [{"run_uuid": "run-a", "turn_seq": 7, "link_type": "manual"}], env.runs_root) == ""
    # nothing linked -> ""
    assert load_linked_artifacts([], env.runs_root) == ""


def test_loader_has_no_access_to_chat_history():
    """Structural guard: the loader module must not reference the chat
    message store at all."""
    src = inspect.getsource(linked_artifacts)
    for forbidden in ("chat_store", "get_messages", "format_history_for_prompt"):
        assert forbidden not in src, f"linked_artifacts must not reference {forbidden}"


def test_get_links_for_runs_is_batched_and_total(env):
    chat_store.add_chat_link("s1", "t1", None, "branch")
    chat_store.add_chat_link("s1", "t2", 3, "manual")
    chat_store.add_chat_link("s2", "t1", None, "manual")
    out = chat_store.get_links_for_runs(["s1", "s2", "s3", "s1"])
    assert set(out) == {"s1", "s2", "s3"}
    assert [(l["run_uuid"], l["turn_seq"], l["link_type"]) for l in out["s1"]] == \
        [("t1", None, "branch"), ("t2", 3, "manual")]
    assert out["s3"] == []
    assert chat_store.get_parent_run("s1") == "t1"
    assert chat_store.get_parent_run("s2") is None
    assert chat_store.get_links_for_runs([]) == {}
    assert chat_store.remove_chat_link("s1", "t1") is True
    assert chat_store.remove_chat_link("s1", "t1") is False
    with pytest.raises(ValueError):
        chat_store.add_chat_link("s1", "s1")
    with pytest.raises(ValueError):
        chat_store.add_chat_link("s1", "t9", 0)