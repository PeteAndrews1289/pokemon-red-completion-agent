from dataclasses import replace

import pytest

from pokemon_red_completion.observation import RawGameState
from pokemon_red_completion.party import (
    MoveObservation,
    PartyMemberObservation,
    PartyObservation,
    StatusCondition,
)
from pokemon_red_completion.player_challenge_readiness import (
    ChallengeReadiness,
    DamagePp,
    project_challenge_readiness,
)
from pokemon_red_completion.red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_species_ref
from pokemon_red_completion.red_party import party_observation_from_raw


def _member(slot, moves, *, hp=100, status=StatusCondition.HEALTHY, level=40):
    observed = tuple(MoveObservation(move_id, pp) for move_id, pp in moves)
    padded = observed + (MoveObservation(0, 0),) * (4 - len(observed))
    return PartyMemberObservation(
        slot, species_id=28, level=level, hp=hp, max_hp=100, status=status, moves=padded
    )


def test_depleted_attack_pp_differs_from_status_stock_and_one_dig():
    exhausted = _member(1, ((34, 0), (39, 30), (91, 0), (57, 0)))
    one_dig = replace(
        exhausted, moves=(*exhausted.moves[:2], MoveObservation(91, 1), exhausted.moves[3])
    )

    empty = project_challenge_readiness(PartyObservation((exhausted,)))
    one = project_challenge_readiness(PartyObservation((one_dig,)))

    assert empty.lead.damage_pp == DamagePp(0, 0, None, None)
    assert one.lead.damage_pp == DamagePp(1, 1, None, None)


def test_type_screen_keeps_fixed_damage_distinct_and_exposes_reserve_condition():
    # Gyarados is Flying/Water: immune to Dig and weak to Thunderbolt.
    opponent = RED_BATTLE_CATALOG.resolve_species(pokemon_red_species_ref(22))
    lead = _member(1, ((91, 4), (57, 2), (85, 8), (69, 3)))
    fainted = _member(2, ((34, 2),), hp=0)
    disabled = _member(3, ((85, 7),), hp=70, status=StatusCondition.FREEZE, level=29)
    healthy = _member(4, ((39, 20),), hp=45)

    projection = project_challenge_readiness(
        PartyObservation((lead, fainted, disabled, healthy)), opponent=opponent
    )

    assert projection.lead.damage_pp == DamagePp(17, 8, 10, 8)
    assert [(m.hp_ratio, m.status, m.level, m.damage_pp.total) for m in projection.reserves] == [
        (0.0, StatusCondition.HEALTHY, 40, 2),
        (0.45, StatusCondition.HEALTHY, 40, 0),
        (0.7, StatusCondition.FREEZE, 29, 7),
    ]


def test_reserve_and_move_reordering_preserves_same_explicit_lead():
    lead = _member(1, ((91, 7), (57, 4), (39, 15)))
    first = _member(2, ((34, 4), (39, 20)), hp=37)
    second = _member(3, ((91, 2),), hp=50)
    party = PartyObservation((lead, first, second))
    reordered = PartyObservation(
        (
            replace(second, slot=1),
            replace(lead, slot=2, moves=tuple(reversed(lead.moves))),
            replace(first, slot=3, moves=tuple(reversed(first.moves))),
        )
    )

    assert project_challenge_readiness(party) == project_challenge_readiness(reordered, lead_slot=2)


def test_incomplete_or_unrecognized_moves_do_not_claim_zero():
    unknown = _member(1, ((255, 2), (34, 3)))
    party_without_moves = PartyObservation((replace(unknown, moves=()),))

    assert project_challenge_readiness(party_without_moves).lead.damage_pp is None
    assert project_challenge_readiness(PartyObservation((unknown,))).lead.damage_pp is None
    assert project_challenge_readiness(PartyObservation()) == ChallengeReadiness(None, ())
    with pytest.raises(ValueError, match="observed lead slot"):
        project_challenge_readiness(PartyObservation((unknown,)), lead_slot=2)


def test_native_party_adapter_passes_current_pp_after_decoding_pp_ups():
    raw = RawGameState(
        game_started=True,
        map_id=1,
        player_x=2,
        player_y=3,
        party_count=1,
        battle_state=0,
        party_species_ids=(28,),
        party_levels=(55,),
        party_hp=(206,),
        party_max_hp=(206,),
        party_status=(0x40,),
        party_moves=((34, 39, 91, 57),),
        party_pp=((0xC0, 30, 1, 0xC0),),
    )

    readiness = project_challenge_readiness(party_observation_from_raw(raw))

    assert readiness.lead.status is StatusCondition.PARALYSIS
    assert readiness.lead.damage_pp == DamagePp(1, 1, None, None, capacity=58)
