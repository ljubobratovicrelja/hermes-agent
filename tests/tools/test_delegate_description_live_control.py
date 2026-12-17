def test_background_delivery_description_mentions_live_control():
    from tools.delegate_task_tool import _DESCRIPTION_DELIVERY

    assert "`action` (list/steer/stop) controls them live" in _DESCRIPTION_DELIVERY
