from copy import deepcopy
from types import SimpleNamespace

import pytest

from pokemon_red_completion.goal_manager import GoalFailureReason, GoalKind
from pokemon_red_completion.goal_manager_runtime import GoalExecutionReport, GoalVerification
from pokemon_red_completion.observation import EventFlag
from pokemon_red_completion.red_autonomous_player import AutonomousSnapshot
from pokemon_red_completion.red_integrated_play import ordinary_player_setback


@pytest.mark.parametrize(
    "fault",
    [
        None, "different_binding", "lost_event_missing", "other_flag_changed",
        "from_wrong_map", "balls_left", "collection_changed", "story_changed",
        "cash_changed", "still_in_battle", "wrong_verdict", "missing_flags",
        "short_flags", "button_held", "source_reset", "no_cost",
    ],
)
def test_normal_capture_recovery_retains_only_verified_route12_loss(fault):
    event = int(EventFlag.BEAT_ROUTE12_SNORLAX)
    old_flags = bytes(319)
    changed = bytearray(old_flags)
    changed[event // 8] |= 1 << (event % 8)

    original = dict(
        actions=0, completed_actions=0, frames=0, cash=13465,
        owned_species=["starter"], specimen_counts={"starter": 1},
        completed_objectives=["rescue_fuji"], battle_state=1,
        compulsory_battle_control=True, buttons_released=True, input_ready=True,
        movement_event_flags=old_flags.hex(),
        diagnostics=dict(
            battle_state=1, map_id=23, player_x=10, player_y=61,
            player_money=13465, badge_bits=15, bag_items=[[4, 5]],
        ),
    )
    current = deepcopy(original)
    current.update(
        actions=133, completed_actions=133, frames=11604, battle_state=0,
        movement_event_flags=changed.hex(),
    )
    current["diagnostics"].update(battle_state=0, bag_items=[])
    loss = dict(
        species_number=143, internal_species=132, level=30, map_id=23,
        object_index=1, sprite_id=67, at=(62, 10), event_flag=event,
    )
    evidence = dict(capture_resume=True, captured=False, source_reset=False, lost_static_target=loss)
    failure = GoalFailureReason.RESOURCE_LOST

    if fault == "lost_event_missing":
        current["movement_event_flags"] = old_flags.hex()
    if fault == "other_flag_changed":
        changed[0] = 1
        current["movement_event_flags"] = changed.hex()
    if fault == "from_wrong_map":
        original["diagnostics"]["map_id"] = 27
    if fault == "balls_left":
        current["diagnostics"]["bag_items"] = [[4, 1]]
    if fault == "collection_changed":
        current["owned_species"].append("extra")
    if fault == "story_changed":
        current["completed_objectives"].append("new")
    if fault == "cash_changed":
        current["cash"] -= 1
    if fault == "still_in_battle":
        current["battle_state"] = 1
    if fault == "wrong_verdict":
        failure = GoalFailureReason.OUTCOME_NOT_VERIFIED
    if fault == "missing_flags":
        del current["movement_event_flags"]
    if fault == "short_flags":
        original["movement_event_flags"] = "00"
    if fault == "button_held":
        current["buttons_released"] = False
    if fault == "source_reset":
        evidence["source_reset"] = True
    if fault == "no_cost":
        current["actions"] = current["completed_actions"] = 0

    before = AutonomousSnapshot(b"retained", original, True)
    end = AutonomousSnapshot(b"field", current, True)
    binding = SimpleNamespace(
        kind=GoalKind.RECOVER_CONTROL,
        binding_ref="pokemon.red:retained-capture:" + before.sha256,
    )
    if fault == "different_binding":
        binding.binding_ref = "pokemon.red:unrelated:" + before.sha256
    report = GoalExecutionReport(133, 11604, evidence)
    verdict = GoalVerification.failed(failure)
    assert ordinary_player_setback(binding, before, end, report, verdict, None) is (fault is None)
