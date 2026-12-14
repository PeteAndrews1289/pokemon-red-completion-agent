"""Check elective preparation gates on ordinary native readiness facts."""
from dataclasses import replace

from pokemon_red_completion.observation import MapId, RawGameState
from pokemon_red_completion.player_option_challenge import OptionChallenge
from pokemon_red_completion.player_option_preparation import OptionPreparation
from pokemon_red_completion.red_vermilion_preparation_tradeoff import (
    preparation_can_wait,
    ready_for_vermilion_story,
)


LEAD = RawGameState(
    game_started=True, map_id=MapId.SS_ANNE_2F, player_x=5, player_y=8,
    party_count=2, battle_state=0, party_levels=(29, 6), party_hp=(80, 20),
    party_max_hp=(80, 20), party_status=(0, 0), party_moves=((33, 39, 91, 61),),
    party_pp=((35, 30, 10, 20),),
)
RIVAL = OptionChallenge.from_levels(combat_levels=(29,), opponent_levels=(18, 20, 19, 16))
TRANSFER = OptionChallenge(False, False, 0, 0, 0)
RESERVE = OptionPreparation(
    current_level=6, target_level=9, remaining_xp=461, hp_fraction=1.0, pp_fraction=1.0,
    existing_combat_intent=False, undecided_intent=True, evolution_level=22,
)


def test_earns_story_preference_for_healthy_lead_with_observed_opposition():
    assert ready_for_vermilion_story(LEAD, [("obtain_cut", RIVAL)], input_ready=True)
    assert ready_for_vermilion_story(LEAD, [("obtain_cut", TRANSFER)], input_ready=True)


def test_keeps_training_open_for_weak_or_unknown_combat_boundaries():
    challenging = OptionChallenge.from_levels(combat_levels=(29,), opponent_levels=(28, 33))
    unknown = OptionChallenge(True, False, 0, 0, 0)
    for quote in (challenging, unknown):
        assert not ready_for_vermilion_story(LEAD, [("defeat_surge", quote)], input_ready=True)
    assert not ready_for_vermilion_story(LEAD, [("help_bill", RIVAL)], input_ready=True)


def test_keeps_training_open_for_low_hp_status_or_exhausted_damage_pp():
    for changed in (
        replace(LEAD, party_hp=(52, 20)),
        replace(LEAD, party_status=(0x40, 0)),
        replace(LEAD, party_pp=((0, 30, 0, 0),)),
    ):
        assert not ready_for_vermilion_story(changed, [("defeat_surge", RIVAL)], input_ready=True)
    assert not ready_for_vermilion_story(LEAD, [("defeat_surge", RIVAL)], input_ready=False)


def test_only_undecided_and_subordinate_doses_can_wait():
    assert preparation_can_wait(RESERVE, 29)
    assert not preparation_can_wait(RESERVE, 9)
    assert not preparation_can_wait(replace(RESERVE, evolution_level=8), 29)
    assert not preparation_can_wait(replace(RESERVE, existing_combat_intent=True, undecided_intent=False), 29)
