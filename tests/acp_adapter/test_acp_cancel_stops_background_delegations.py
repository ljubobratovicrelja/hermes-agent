"""An ACP cancel (the editor's /stop) ends THIS session's background delegations too.

The hard interrupt on the agent fans out only to in-process children; background
delegate_task units are detached from the turn. If cancel() does not call
interrupt_for_session, a cancelled ACP turn leaves them running to completion and
their result arrives later as a parked wake (the same defect the gateway/TUI fix
closed for their stop surfaces).
"""

import asyncio
import threading
from types import SimpleNamespace

from acp_adapter.server import HermesACPAgent


def test_cancel_interrupts_session_background_delegations(monkeypatch):
    calls = []
    import agent.subagents.background as bg

    monkeypatch.setattr(
        bg, "interrupt_for_session",
        lambda **kw: calls.append(kw) or 0,
    )

    obj = object.__new__(HermesACPAgent)
    state = SimpleNamespace(
        cancel_event=threading.Event(),
        runtime_lock=threading.RLock(),
        is_running=False,
        current_prompt_text="",
        interrupted_prompt_text=None,
        agent=SimpleNamespace(session_id="agent-sess-acp-1"),
    )
    obj.session_manager = SimpleNamespace(get_session=lambda sid: state)

    asyncio.run(HermesACPAgent.cancel(obj, "sess-acp-1"))

    assert calls, "cancel() did not call interrupt_for_session"
    assert calls[0].get("parent_session_id") == "agent-sess-acp-1"
