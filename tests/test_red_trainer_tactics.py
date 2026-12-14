from copy import deepcopy

import pytest
from test_red_trainer_practice_features import _observation

from pokemon_red_completion.battle_actions import BattleAction
from pokemon_red_completion.battle_semantics import BattleFeatureProjector
from pokemon_red_completion.red_battle_catalog import PokemonRedBattleCatalog
from pokemon_red_completion.red_trainer_tactical_replacement import tactical_forced_replacement
from pokemon_red_completion.red_trainer_tactics import rank_tactical_choices, tactical_stay_offer


def _fixture():
    observation = _observation()
    party = observation["features"]["party"]
    lead, reserve, _ = party["members"]
    lead.update(species_ref="pokemon.red.gb.us.rev0:species:028", level=55, hp=150, max_hp=171, hp_ratio=150 / 171)
    lead["stats"]["attack"] = 130
    lead["moves"] = [{"slot_index": 0, "move_ref": "pokemon.red.gb.us.rev0:move:034", "pp": 12}]
    reserve.update(species_ref="pokemon.red.gb.us.rev0:species:005", level=16, hp=37, max_hp=37, hp_ratio=1.0)
    reserve["stats"]["attack"] = 31
    observation["features"]["battle"]["status_context"] = {"player_confused": False}
    return observation


def _inputs(observation):
    catalog = PokemonRedBattleCatalog()
    return BattleFeatureProjector(catalog).project(observation), catalog


def test_quotes_charge_switch_and_respect_supported_action_inventory():
    sample = _fixture()
    original = deepcopy(sample)
    base, catalog = _inputs(sample)
    stay, switch = rank_tactical_choices(sample, base, catalog, move_slots=(1,), switch_slots=(2,))
    assert stay.action == BattleAction.move(1)
    assert switch.action == BattleAction.switch(2)
    assert stay.estimated_turns is not None
    assert switch.estimated_turns is None or stay.estimated_turns < switch.estimated_turns
    assert stay.best_attack_fraction > switch.best_attack_fraction
    assert sample == original


def test_stay_comparator_uses_existing_model_move_and_never_invents_pp():
    sample = _fixture()
    base, catalog = _inputs(sample)
    offer = tactical_stay_offer(sample, base, catalog, move_slots=(1,), switch_slot=2, proposed_move_slot=1)
    assert offer is not None and offer[0] == BattleAction.move(1)
    sample["features"]["party"]["lead"]["moves"][0]["pp"] = 0
    base, catalog = _inputs(sample)
    assert tactical_stay_offer(sample, base, catalog, move_slots=(), switch_slot=2, proposed_move_slot=None) is None


@pytest.mark.parametrize("context", ["confused", "low_hp", "disabled", "trapped", "strong_reserve"])
def test_stay_comparator_preserves_uncertain_or_productive_replacements(context):
    sample = _fixture()
    party = sample["features"]["party"]
    battle = sample["features"]["battle"]
    if context == "confused":
        battle["status_context"]["player_confused"] = True
    elif context == "low_hp":
        party["lead"].update(hp=20, hp_ratio=20 / 171)
    elif context == "disabled":
        battle["player_disabled_move_slot"] = 1
    elif context == "trapped":
        battle["opponent_using_trapping_move"] = True
    else:
        party["members"][1].update(hp=155, max_hp=155)
    base, catalog = _inputs(sample)
    assert tactical_stay_offer(sample, base, catalog, move_slots=(1,), switch_slot=2, proposed_move_slot=1) is None


def test_forced_replacement_can_compare_reserves_without_a_main_menu():
    sample = _fixture()
    features = sample["features"]
    party = features["party"]
    fainted = party["members"][2]
    fainted.update(hp=0, hp_ratio=0.0)
    party.update(active_index=2, lead=fainted)
    features["menu"] = None
    features["battle"]["opponent_hp"] = 100
    unchanged = deepcopy(sample)

    offer = tactical_forced_replacement(
        sample, PokemonRedBattleCatalog(), legal_party_slots=(1, 2), proposed_slot=2,
    )

    assert offer is not None and offer[0] == 1
    assert offer[1]["ordinary_party_slot"] == 2
    assert sample == unchanged


def test_forced_replacement_preserves_a_single_legal_reserve():
    sample = _fixture()
    assert tactical_forced_replacement(
        sample, PokemonRedBattleCatalog(), legal_party_slots=(2,), proposed_slot=2,
    ) is None


def test_optional_prompt_screens_a_fragile_slow_reserve_without_choosing_an_attack():
    from pokemon_red_completion.red_trainer_tactics import tactical_prompt_switch_slots

    sample = _fixture()
    sample["features"]["menu"] = None
    sample["features"]["battle"].update(opponent_hp=40, opponent_using_trapping_move=False)
    before = deepcopy(sample)
    kept, evidence = tactical_prompt_switch_slots(sample, PokemonRedBattleCatalog(), legal_party_slots=(2,))
    assert kept == ()
    assert evidence["supplied_comparison"]
    assert evidence["removed_switch_quotes"][0]["action"]["party_slot"] == 2
    assert sample == before


@pytest.mark.parametrize("missing_readiness", ["low_hp", "no_pp", "confused", "trapped", "healthy_reserve"])
def test_optional_prompt_preserves_switches_when_the_comparison_is_unqualified(missing_readiness):
    from pokemon_red_completion.red_trainer_tactics import tactical_prompt_switch_slots

    sample = _fixture()
    features = sample["features"]
    features["menu"] = None
    party = features["party"]
    battle = features["battle"]
    battle.update(opponent_hp=40, opponent_using_trapping_move=missing_readiness == "trapped")
    if missing_readiness == "low_hp":
        party["lead"].update(hp=19, hp_ratio=19 / 171)
    elif missing_readiness == "no_pp":
        party["lead"]["moves"][0]["pp"] = 0
    elif missing_readiness == "confused":
        battle["status_context"]["player_confused"] = True
    elif missing_readiness == "healthy_reserve":
        party["members"][1].update(hp=155, max_hp=155)
    assert tactical_prompt_switch_slots(sample, PokemonRedBattleCatalog(), legal_party_slots=(2,)) == ((2,), None)

@pytest.mark.parametrize("fault", [None, "no_pp", "unknown_status", "trapped"])
def test_shorter_damage_screen_preserves_facts_and_status_choices(fault):
    from pokemon_red_completion.red_trainer_tactics import shorter_attack_choices

    sample = _fixture()
    features = sample["features"]
    lead = features["party"]["lead"]
    lead.update(level=41, hp=111, max_hp=128, hp_ratio=111 / 128)
    lead["stats"].update(attack=89, special=94)
    lead["moves"] = [
        {"slot_index": slot, "move_ref": f"pokemon.red.gb.us.rev0:move:{move:03d}",
         "pp": 0 if slot == 0 and fault == "no_pp" else 10}
        for slot, move in enumerate((34, 39, 61))
    ]
    features["battle"].update(
        kind="trainer", opponent_species_ref="pokemon.red.gb.us.rev0:species:022",
        opponent_level=38, opponent_hp=67, opponent_max_hp=126,
        player_disabled_move_slot=None, opponent_using_trapping_move=fault == "trapped",
        opponent_public_base_stats=dict(hp=95,attack=125,defense=79,speed=81,special=100),
    )
    if fault == "unknown_status":
        features["battle"].pop("status_context")
    before = deepcopy(sample)
    base, catalog = _inputs(sample)
    legal = (2, 3) if fault == "no_pp" else (1, 2, 3)
    kept, screened = shorter_attack_choices(sample, base, catalog, legal)
    if fault is None:
        assert kept == (1, 2) and screened == (3,)
    else:
        assert kept == legal and not screened
    assert sample == before
