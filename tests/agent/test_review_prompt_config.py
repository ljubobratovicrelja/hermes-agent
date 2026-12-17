"""Review prompt resolution: auxiliary.background_review.prompts.{skill,combined,memory}."""

from unittest.mock import MagicMock

from agent.background_review import (
    _COMBINED_REVIEW_PROMPT,
    _SKILL_REVIEW_PROMPT,
    spawn_background_review_thread,
)


def _bare_agent():
    agent = MagicMock()
    for attr in ("_MEMORY_REVIEW_PROMPT", "_SKILL_REVIEW_PROMPT", "_COMBINED_REVIEW_PROMPT"):
        delattr(agent, attr)
    return agent


def test_default_prompt_when_config_empty():
    _t, prompt = spawn_background_review_thread(
        _bare_agent(), [], review_memory=False, review_skills=True, task_cfg={},
    )
    assert prompt == _SKILL_REVIEW_PROMPT


def test_inline_prompt_overrides_the_constant():
    _t, prompt = spawn_background_review_thread(
        _bare_agent(), [], review_memory=False, review_skills=True,
        task_cfg={"prompts": {"skill": "CUSTOM SKILL PROMPT"}},
    )
    assert prompt == "CUSTOM SKILL PROMPT"


def test_at_path_reads_a_file(tmp_path):
    p = tmp_path / "prompt.md"
    p.write_text("PROMPT FROM FILE\n", encoding="utf-8")
    _t, prompt = spawn_background_review_thread(
        _bare_agent(), [], review_memory=False, review_skills=True,
        task_cfg={"prompts": {"skill": f"@{p}"}},
    )
    assert prompt == "PROMPT FROM FILE"


def test_missing_file_falls_back_to_the_constant(tmp_path):
    _t, prompt = spawn_background_review_thread(
        _bare_agent(), [], review_memory=False, review_skills=True,
        task_cfg={"prompts": {"skill": f"@{tmp_path / 'nope.md'}"}},
    )
    assert prompt == _SKILL_REVIEW_PROMPT


def test_blank_value_falls_back_to_the_constant():
    _t, prompt = spawn_background_review_thread(
        _bare_agent(), [], review_memory=False, review_skills=True,
        task_cfg={"prompts": {"skill": "   "}},
    )
    assert prompt == _SKILL_REVIEW_PROMPT


def test_combined_scope_uses_the_combined_key():
    _t, prompt = spawn_background_review_thread(
        _bare_agent(), [], review_memory=True, review_skills=True,
        task_cfg={"prompts": {"combined": "COMBINED CUSTOM"}},
    )
    assert prompt == "COMBINED CUSTOM"


def test_config_wins_over_a_per_agent_attribute():
    agent = _bare_agent()
    agent._SKILL_REVIEW_PROMPT = "PLUGIN DEFAULT"
    _t, prompt = spawn_background_review_thread(
        agent, [], review_memory=False, review_skills=True,
        task_cfg={"prompts": {"skill": "CONFIG WINS"}},
    )
    assert prompt == "CONFIG WINS"


def test_agent_attribute_still_works_without_config():
    agent = _bare_agent()
    agent._SKILL_REVIEW_PROMPT = "PLUGIN DEFAULT"
    _t, prompt = spawn_background_review_thread(
        agent, [], review_memory=False, review_skills=True, task_cfg={},
    )
    assert prompt == "PLUGIN DEFAULT"


def test_focus_is_appended_after_an_override():
    _t, prompt = spawn_background_review_thread(
        _bare_agent(), [], review_memory=False, review_skills=True,
        task_cfg={"prompts": {"skill": "BASE"}}, focus="tighten the deploy steps",
    )
    assert prompt.startswith("BASE")
    assert "tighten the deploy steps" in prompt
