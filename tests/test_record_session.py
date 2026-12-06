from __future__ import annotations

import pytest
from scripts.record_session import action_at_time, parse_action_plan


def test_parse_action_plan_and_lookup_boundaries():
    plan = parse_action_plan("standing:2,arms-both:3,turn-left:1.5")

    assert plan == [("standing", 2.0), ("arms-both", 3.0), ("turn-left", 1.5)]
    assert action_at_time(0.0, plan) == "standing"
    assert action_at_time(1.99, plan) == "standing"
    assert action_at_time(2.0, plan) == "arms-both"
    assert action_at_time(4.99, plan) == "arms-both"
    assert action_at_time(5.0, plan) == "turn-left"
    assert action_at_time(6.5, plan) is None


@pytest.mark.parametrize("value", ["standing", "standing:0", "standing:-1", ":2"])
def test_parse_action_plan_rejects_invalid_segments(value: str):
    with pytest.raises(ValueError):
        parse_action_plan(value)
