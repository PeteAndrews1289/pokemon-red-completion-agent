from types import SimpleNamespace as N

import pytest

from pokemon_red_completion.red_player_gym_switches import (
    CANS,
    can_stances,
    next_can,
    visible_locks,
)


def test_first_lock_sweeps_only_possible_cans_without_solution_reads():
    history = []
    for target in tuple(range(0, len(CANS), 2)) * 2:
        assert next_can(history, (False, False)) == target
        history.append(dict(can=target, before=[False, False], after=[False, False]))
    assert next_can(history, (True, True)) is None


@pytest.mark.parametrize(
    ("first", "candidates"),
    [(0, [3, 0]), (2, [5, 0]), (4, [7, 0]), (6, [3, 7, 9, 0]),
     (8, [5, 7, 11, 0]), (10, [13, 0]), (12, [13, 0]), (14, [13, 0])],
)
def test_second_lock_rotates_possible_draws_across_resets(first, candidates):
    first_opened = dict(can=first, before=[False, False], after=[True, False])
    history = [first_opened]
    for target in candidates + candidates[:1]:
        assert next_can(history, (True, False)) == target
        history.append(dict(can=target, first_can=first, before=[True, False], after=[False, False]))
        history.append(first_opened)


def test_second_lock_requires_the_observed_first_check():
    with pytest.raises(ValueError, match="observed interaction history"):
        next_can([], (True, False))


def test_first_lock_sweep_can_resume_an_old_odd_can_check():
    history = [dict(can=13, before=[False, False], after=[False, False])]
    assert next_can(history, (False, False)) == 14


def test_visible_event_flags_not_hidden_solution_indices():
    flags = [0] * 320
    flags[0x161 // 8] = 2
    assert visible_locks(N(event_flags=tuple(flags))) == (True, False)
    flags[0x161 // 8] = 3
    assert visible_locks(N(event_flags=tuple(flags))) == (True, True)
    with pytest.raises(ValueError):
        visible_locks(N(event_flags=None))


def test_can_stances_face_the_can():
    for i, target in enumerate(CANS):
        for at, facing in can_stances(i):
            assert tuple(a + d for a, d in zip(at, facing.delta, strict=True)) == target


@pytest.mark.parametrize("fault", [None, "cash", "hp", "stale", "unreachable"])
def test_native_can_binding_preserves_resources_and_is_single_use(monkeypatch, fault):
    from copy import copy

    from test_red_player_story_battle import setup

    from pokemon_red_completion import red_player_gym_switches as s
    from pokemon_red_completion.actions import MacroActionKind
    from pokemon_red_completion.route_plan import RoutePlanningError

    rt, actions, route, raw, *_ = setup(monkeypatch)
    raw.map_id = 92
    raw.event_flags = bytes(320)
    raw.party_moves, raw.party_pp, raw.party_status = ((33, 0, 0, 0),), ((35, 0, 0, 0),), (0,)
    current = [raw]
    rt.reader.read = lambda: current[0]
    monkeypatch.setattr(s, "_field_ready", lambda _: True)
    monkeypatch.setattr(s, "Gen1TraversalObserver", lambda *a, **k: N(observe=lambda: object()))
    monkeypatch.setattr(s, "Gen1TrainerSightProjector", lambda *a, **k: object())
    monkeypatch.setattr(s, "face_pc_boundary", lambda *a: None)
    if fault == "unreachable":

        def reject(*a, **k):
            raise RoutePlanningError("blocked")

        monkeypatch.setattr(
            type(route), "route_world", property(lambda _: N(plan_feasible_to_map=reject))
        )

    def act(action):
        actions.actions_executed += 1
        if action.kind is MacroActionKind.INTERACT:
            current[0] = copy(raw)
            if fault == "cash":
                current[0].player_money -= 1
            if fault == "hp":
                current[0].party_hp = (0,)

    actions.execute = act
    history, records = [], []
    binding = s.gym_switch_binding(rt, actions, route=route, history=history, record=records.append)
    assert actions.actions_executed == 0 and not records
    if fault == "unreachable":
        assert binding is None
        return
    if fault == "stale":
        rt.emulator.save_state_bytes = lambda: b"changed"
        with pytest.raises(ValueError, match="stale"):
            binding.execute()
    elif fault:
        with pytest.raises(RuntimeError, match="protected"):
            binding.execute()
    else:
        report = binding.execute()
        assert report.evidence["hidden_lock_indices_read"] is False
        assert report.evidence["objective_completed"] is False
        assert records == history and len(history) == 1
        assert binding.verify(report).status.value == "succeeded"
        with pytest.raises(ValueError, match="consumed"):
            binding.execute()
    if fault:
        assert not records and not history


def test_native_poison_debit_matches_walk_and_omits_healthy_party_members():
    from pokemon_red_completion.red_player_gym_switches import _verified_gym_walk

    before = N(map_id=92, party_hp=(9, 20), party_status=(8, 0), event_flags=bytes(320))
    after = N(map_id=92, player_y=6, player_x=1, party_hp=(5, 20), event_flags=bytes(320))
    result = _verified_gym_walk(before, after, at=(6, 1), first=31, last=15, steps=16, actions=16)
    assert result["poison_ticks"] == 4 and result["party_hp_debits"] == (4, 0)
    after.party_hp = (5, 19)
    with pytest.raises(RuntimeError, match="beyond verified native poison"):
        _verified_gym_walk(before, after, at=(6, 1), first=31, last=15, steps=16, actions=16)
