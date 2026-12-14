from types import SimpleNamespace

import pytest

from pokemon_red_completion.red_scripted_rival import _PROTECTED, _rival_approach_preserved


def snapshot(hp, status):
    fields = dict.fromkeys(_PROTECTED, ())
    fields.update(party_hp=hp, party_status=status, badge_bits=255)
    return SimpleNamespace(**fields)


def walk(count):
    step = SimpleNamespace(kind="walk", stays_on_map=True, source_mode="land", expected_mode="land",
                           source_at=(0, 0), expected_at=(0, 1))
    return SimpleNamespace(executed_steps=[SimpleNamespace(step=step)] * count,
                           interruptions=(), replans=())


@pytest.mark.parametrize(("hp", "allowed"), [
    ((20, 19, 19, 0), True),
    ((20, 20, 20, 0), True),
    ((20, 24, 24, 0), True),
    ((19, 19, 19, 0), False),
    ((20, 19, 20, 0), False),
    ((20, 18, 18, 0), False),
    ((20, 25, 25, 0), False),
    ((20, 0, 0, 0), False),
    ((20, 19, 19, 1), False),
])
def test_poison_on_acknowledged_walk(hp, allowed):
    before = snapshot((20, 24, 24, 0), (0, 8, 8, 8))
    after = snapshot(hp, before.party_status)
    assert _rival_approach_preserved(before, after, walk(19)) is allowed


def test_other_changes_remain_protected():
    before = snapshot((24,), (8,))
    after = snapshot((19,), (8,))
    route = walk(19)
    after.badge_bits = 127
    assert not _rival_approach_preserved(before, after, route)
    after.badge_bits = 255
    route.interruptions = ("battle",)
    assert not _rival_approach_preserved(before, after, route)
    route.interruptions = ()
    route.executed_steps[0].step.kind = "ledge"
    assert not _rival_approach_preserved(before, after, route)
