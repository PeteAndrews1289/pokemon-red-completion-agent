"""Regression cases for poison and the ticket guard during the same approach."""
from types import SimpleNamespace

import pytest
from test_red_player_early_story_options import fixture
from test_red_training_ground_route import _world

from pokemon_red_completion import red_player_early_story_options as options


@pytest.mark.parametrize(("health", "status", "permit_field_faint", "expected"), [
    ((81, 33, 0, 3, 4, 0), (0, 64, 0, 0, 8, 0), True, True),
    ((81, 4), (0, 8), False, False),
    ((81, 0), (0, 8), True, False),
    ((81, 4), (0, 64), True, False),
    ((81, 4), (0,), True, False),
    (None, None, True, False),
    ((81, 4), (0, None), True, False),
])
def test_ticket_guard_uses_separate_native_poison_handler(monkeypatch, health, status, permit_field_faint, expected):
    runtime, _, actor, binding, calls, raw = fixture(monkeypatch, room=int(options.MapId.VERMILION_CITY))
    raw.bag_items = ((int(options.ItemId.SS_TICKET), 1),)
    raw.party_hp, raw.party_status = health, status
    route = options.RedVermilionGroundTransition(
        b"fixture", _world(), allow_wild_faints=permit_field_faint, allow_field_faint_dialogue=permit_field_faint
    )

    def travel(*args, **kwargs):
        calls.append(("travel", kwargs))
        return binding

    monkeypatch.setattr(options, "story_travel_binding", travel)
    row = options.early_story_travel_option(runtime, SimpleNamespace(), objective_id="obtain_cut", route=route, battler=actor)
    selected = calls[0][1]["route"]
    assert row[1].combat_required is False and calls[0][1]["certify_cash_approach"] is False
    assert selected.maximum_scripted_dialogues == 1 and selected.maximum_flees == route.maximum_flees
    assert selected.allow_wild_faints is expected and selected.allow_field_faint_dialogue is expected
    assert selected.maximum_learned_trainers == route.maximum_learned_trainers
    assert route.maximum_scripted_dialogues == 0 and selected.route_world is route.route_world
