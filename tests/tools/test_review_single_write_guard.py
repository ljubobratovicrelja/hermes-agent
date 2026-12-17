"""One write per skill per background-review pass.

The review fork is a small model call asked to "act"; left alone it issues several patch ops on the
same skill in one pass (two ledger rows, one target, seen twice on 2026-12-13). The read-before-write
guard stops blind edits but not repeats. This guard refuses the second write to a skill inside one
review run, so the remaining change is reported in the summary instead of applied.
"""

from tools.skill_manager_guards import (
    _background_review_preflight,
    _reset_review_write_marks,
    _review_single_write_guard,
    note_review_skill_write,
)


def test_second_write_to_the_same_skill_is_refused():
    _reset_review_write_marks()
    assert _review_single_write_guard("memory-store-hygiene", "patch") is None
    note_review_skill_write("memory-store-hygiene", "patch")
    refusal = _review_single_write_guard("memory-store-hygiene", "patch")
    assert refusal and refusal["success"] is False
    assert "already wrote to it" in refusal["error"]


def test_path_and_bare_name_resolve_to_one_record():
    _reset_review_write_marks()
    note_review_skill_write("devops/memory-store-hygiene", "patch")
    assert _review_single_write_guard("memory-store-hygiene", "patch") is not None


def test_trailing_slash_spelling_resolves_to_one_record():
    _reset_review_write_marks()
    note_review_skill_write("memory-store-hygiene/", "patch")
    assert _review_single_write_guard("memory-store-hygiene", "patch") is not None


def test_batch_validation_refuses_a_repeat_before_applying():
    """A second write to one skill inside one batch is refused at validation, not mid-apply."""
    from tools import skill_manager_guards as guards
    from tools.skill_manager_batch import _validate_batch_ops

    _reset_review_write_marks()
    try:
        names, err = _validate_batch_ops(
            [{"action": "patch", "name": "memory-store-hygiene", "old_string": "a", "new_string": "b"},
             {"action": "patch", "name": "memory-store-hygiene", "old_string": "b", "new_string": "c"}],
            default_name=None, tool_error=lambda m, success=False: m)
    finally:
        guards._review_written_skills.set(None)
        guards._reset_background_review_read_marks()
    assert names is None and "already wrote to it" in err


def test_a_different_skill_is_allowed():
    _reset_review_write_marks()
    note_review_skill_write("skill-authoring", "patch")
    assert _review_single_write_guard("memory-store-hygiene", "patch") is None


def test_create_then_scaffolding_write_file_is_allowed():
    _reset_review_write_marks()
    note_review_skill_write("new-skill", "create")
    assert _review_single_write_guard("new-skill", "write_file") is None


def test_create_is_never_refused():
    _reset_review_write_marks()
    note_review_skill_write("new-skill", "create")
    assert _review_single_write_guard("new-skill", "create") is None


def test_reset_clears_the_pass():
    _reset_review_write_marks()
    note_review_skill_write("memory-store-hygiene", "patch")
    _reset_review_write_marks()
    assert _review_single_write_guard("memory-store-hygiene", "patch") is None


def test_guard_is_inert_outside_a_review_pass():
    """No review scope seeded (a foreground turn): the guard must never fire."""
    import tools.skill_manager_guards as guards
    token = guards._review_written_skills.set(None)
    try:
        note_review_skill_write("memory-store-hygiene", "patch")
        assert _review_single_write_guard("memory-store-hygiene", "patch") is None
    finally:
        guards._review_written_skills.reset(token)


def test_preflight_carries_the_guard():
    """The batch and single-op paths both funnel through _background_review_preflight."""
    _reset_review_write_marks()
    note_review_skill_write("memory-store-hygiene", "patch")
    refusal = _background_review_preflight("patch", "memory-store-hygiene")
    assert refusal and "already wrote to it" in refusal["error"]


def test_curator_read_reset_leaves_the_single_write_guard_inert():
    """The curator consolidation pass writes many skills in one run; its reset must NOT arm the guard."""
    from tools import skill_manager_guards as guards

    guards._review_written_skills.set(None)
    guards._reset_background_review_read_marks()
    assert guards._review_written_skills.get() is None
