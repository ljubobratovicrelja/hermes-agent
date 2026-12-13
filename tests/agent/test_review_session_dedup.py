"""The review fork must not re-patch a skill this session's earlier reviews already wrote.

The fork is ``_persist_disabled`` and replays the parent's transcript, so it cannot see its own past
tool calls. The ledger row's ``evidence.session_id`` is the only trace, and it is read back into the
prompt at spawn time.
"""

import json
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock

from agent.background_review import (
    _earlier_review_writes,
    _review_writes_prelude,
    spawn_background_review_thread,
)


def _row(session_id, skill, *, actor="curator", action="patch", ts=None):
    return json.dumps({
        "id": "x", "ts": ts or datetime.now(timezone.utc).isoformat(), "actor": actor,
        "action": action, "skill": skill, "evidence": {"session_id": session_id},
        "before": [], "after": [],
    })


def _agent(session_id="sid-1"):
    agent = MagicMock()
    agent.session_id = session_id
    return agent


def test_counts_only_this_sessions_review_writes(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text("\n".join([
        _row("sid-1", "devops/skill-authoring"),
        _row("sid-1", "skill-authoring"),
        _row("sid-1", "other-skill"),
        _row("sid-2", "skill-authoring"),            # another session
        _row("sid-1", "skill-authoring", actor="agent"),  # foreground write, not the fork
    ]), encoding="utf-8")
    assert _earlier_review_writes(_agent(), path=str(ledger)) == [
        ("skill-authoring", 2), ("other-skill", 1),
    ]


def test_missing_ledger_is_empty(tmp_path):
    assert _earlier_review_writes(_agent(), path=str(tmp_path / "nope.jsonl")) == []


def test_rows_outside_the_lookback_are_ignored(tmp_path):
    ledger = tmp_path / "l.jsonl"
    old = datetime.fromtimestamp(time.time() - 48 * 3600, timezone.utc).isoformat()
    ledger.write_text(_row("sid-1", "skill-authoring", ts=old), encoding="utf-8")
    assert _earlier_review_writes(_agent(), path=str(ledger)) == []


def test_missing_session_id_is_empty(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text(_row("sid-1", "skill-authoring"), encoding="utf-8")
    assert _earlier_review_writes(_agent(session_id=None), path=str(ledger)) == []


def test_prelude_names_the_skills_and_forbids_a_repeat(tmp_path):
    ledger = tmp_path / "l.jsonl"
    ledger.write_text("\n".join([
        _row("sid-1", "skill-authoring"), _row("sid-1", "skill-authoring"),
    ]), encoding="utf-8")
    text = _review_writes_prelude(_agent(), path=str(ledger))
    assert "skill-authoring (2 writes)" in text
    assert "Nothing to change" in text


def test_prelude_is_empty_without_history(tmp_path):
    assert _review_writes_prelude(_agent(), path=str(tmp_path / "nope.jsonl")) == ""


def test_spawn_appends_the_prelude_for_a_skill_review(monkeypatch):
    agent = _agent()
    for attr in ("_MEMORY_REVIEW_PROMPT", "_SKILL_REVIEW_PROMPT", "_COMBINED_REVIEW_PROMPT"):
        delattr(agent, attr)
    monkeypatch.setattr(
        "agent.background_review._earlier_review_writes", lambda *a, **k: [("skill-authoring", 1)],
    )
    _t, prompt = spawn_background_review_thread(
        agent, [], review_memory=False, review_skills=True, task_cfg={},
    )
    assert "skill-authoring (1 write)" in prompt


def test_spawn_does_not_append_the_prelude_for_a_memory_review(monkeypatch):
    agent = _agent()
    for attr in ("_MEMORY_REVIEW_PROMPT", "_SKILL_REVIEW_PROMPT", "_COMBINED_REVIEW_PROMPT"):
        delattr(agent, attr)
    monkeypatch.setattr(
        "agent.background_review._earlier_review_writes", lambda *a, **k: [("skill-authoring", 1)],
    )
    _t, prompt = spawn_background_review_thread(
        agent, [], review_memory=True, review_skills=False, task_cfg={},
    )
    assert "skill-authoring" not in prompt
