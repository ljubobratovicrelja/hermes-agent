"""The TUI/Desktop Stop button (session.interrupt) must end the session's background delegations.

The hard interrupt fans out only to in-process children; background delegate_task
units are detached from the turn. ``_interrupt_session_turn`` used to stop only the
foreground turn, so a stopped TUI session left its children running to completion.
"""

import threading

import pytest

from tui_gateway import server


def _record(sid: str, **state) -> dict:
    session = {
        "agent": None,
        "agent_ready": threading.Event(),
        "agent_error": None,
        "history": [],
        "history_lock": threading.RLock(),
        "running": False,
        "session_key": sid,
        **state,
    }
    server._sessions[sid] = session
    return session


@pytest.fixture
def sid(request):
    sid = f"stop-{request.node.name}"
    yield sid
    server._sessions.pop(sid, None)


def test_stop_interrupts_the_sessions_background_delegations(sid, monkeypatch):
    calls = []
    import agent.subagents.background as bg

    monkeypatch.setattr(bg, "interrupt_for_session", lambda **kw: calls.append(kw) or 0)
    _record(sid)
    server._methods["session.interrupt"](1, {"session_id": sid})

    assert calls, "session.interrupt did not call interrupt_for_session"
    assert calls[0].get("reason") == "user_stop"
    assert calls[0].get("origin_ui_session_id") == sid


def test_orphan_reap_does_not_interrupt_background_delegations(sid, monkeypatch):
    """A dropped Desktop connection (WS-orphan reap) cancels nothing: delegations keep running."""
    calls = []
    import agent.subagents.background as bg

    monkeypatch.setattr(bg, "interrupt_for_session", lambda **kw: calls.append(kw) or 0)
    _record(sid)
    server._interrupt_session_turn(sid, server._sessions[sid], orphan=True)

    assert not calls
