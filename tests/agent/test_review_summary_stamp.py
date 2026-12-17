"""The self-improvement summary carries the time it happened.

The desktop renders the review summary as a persistent transcript message that is never expired, so
a row from hours ago reads exactly like a fresh one (seen 2026-12-13: the 11:21 patch was blamed
for a patch on every later turn). The clock in the text is what makes staleness visible.
"""

import re
from unittest.mock import MagicMock

from agent.background_review import _publish_review_summary


def _agent():
    agent = MagicMock()
    agent.background_review_callback = None
    agent._safe_print = lambda message: None
    return agent


def test_summary_is_stamped_with_the_review_clock():
    seen = []
    agent = _agent()
    agent._safe_print = seen.append
    _publish_review_summary(agent, ["Skill 'memory-store-hygiene' patched"])
    assert len(seen) == 1
    assert "memory-store-hygiene" in seen[0]
    assert re.search(r"\d{2}:\d{2}(?!\d)", seen[0]), seen[0]


def test_callback_message_carries_the_same_stamp():
    seen = []
    agent = _agent()
    agent.background_review_callback = seen.append
    _publish_review_summary(agent, ["Skill 'x' patched"])
    assert seen and re.search(r"\d{2}:\d{2}(?!\d)", seen[0]), seen


def test_duplicate_actions_collapse_and_still_get_one_stamp():
    seen = []
    agent = _agent()
    agent._safe_print = seen.append
    _publish_review_summary(agent, ["Skill 'x' patched", "Skill 'x' patched"])
    assert seen[0].count("x' patched") == 1
    assert re.search(r"\d{2}:\d{2}(?!\d)", seen[0]), seen[0]


def test_empty_actions_are_not_stamped():
    seen = []
    agent = _agent()
    agent._safe_print = seen.append
    _publish_review_summary(agent, [])
    assert seen and "·" not in seen[0]
