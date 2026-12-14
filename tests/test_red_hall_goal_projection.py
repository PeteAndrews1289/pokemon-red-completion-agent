from dataclasses import dataclass

import pytest
from test_red_bill_capture_readiness import _events, _ready
from test_red_live_option_menu import _binding

from pokemon_red_completion.goal_manager import GoalKind
from pokemon_red_completion.living_dex_option_value import LivingDexOptionFeatures, LivingDexOptionKind
from pokemon_red_completion.observation import Badge, EventFlag, ItemId, MapId
from pokemon_red_completion.red_hall_goal_projection import (
    boxed_bill_capture_credit_applies,
    eastern_hall_roles_covered,
    project_boxed_bill_captures,
    project_eastern_hall_choices,
)


def field(**changes):
    return _ready(**(dict(
        map_id=MapId.ROUTE_12,
        event_flags=_events(EventFlag.RESCUED_MR_FUJI),
        badge_bits=int(Badge.CASCADE | Badge.THUNDER),
        bag_items=((int(ItemId.POKE_FLUTE), 1),),
        party_moves=((33, 39, 145, 61), (71, 15, 0, 0), (64, 45, 43, 19)),
        party_pp=((35, 30, 30, 20), (20, 30, 0, 0), (35, 40, 30, 15)),
    ) | changes))


@pytest.mark.parametrize("change", [
    {"party_hp": (65, 0, 30)},
    {"party_hp": (65, 24, 0)},
    {"party_status": (1, 0, 0)},
    {"event_flags": b""},
    {"party_pp": ((0, 30, 0, 0), (20, 30, 0, 0), (35, 40, 30, 15))},
    {"map_id": MapId.ROUTE_16},
])
def test_projection_requires_safe_earned_field_and_combat_resources(change):
    assert not eastern_hall_roles_covered(
        field(**change), ((57, 70), (15,), (19,)), input_ready=True, fuchsia_reached=False,
    )


def test_complete_roles_enable_only_before_fuchsia():
    roles = ((57, 70), (15,), (19,))
    assert eastern_hall_roles_covered(field(), roles, input_ready=True, fuchsia_reached=False)
    assert not eastern_hall_roles_covered(field(), roles, input_ready=True, fuchsia_reached=True)
    assert not eastern_hall_roles_covered(field(), roles, input_ready=False, fuchsia_reached=False)


@dataclass(frozen=True)
class Row:
    features: LivingDexOptionFeatures


@dataclass(frozen=True)
class Menu:
    candidates: tuple[Row, ...]


@dataclass(frozen=True)
class Options:
    bindings: tuple
    menu: Menu


def test_projection_preserves_every_binding_and_the_other_features():
    calls = []
    ref = "pokemon.red:static-capture:23:1:elective"
    catch = _binding(GoalKind.ACQUIRE_SPECIES, binding_ref=ref, calls=calls)
    restore = _binding(GoalKind.RESTORE_TEAM, binding_ref="pokemon.red:routed-restoration", calls=calls)
    coverage = _binding(GoalKind.ACQUIRE_SPECIES, binding_ref="pokemon.red:earned-reserve", calls=calls)
    rows = tuple(Row(LivingDexOptionFeatures(kind, 1.0, 1.0, 0.3, 0.4, 0.1, 0.0, 0.1, 0.0, 0.2))
                 for kind in (LivingDexOptionKind.ACQUIRE, LivingDexOptionKind.RESTORE, LivingDexOptionKind.ACQUIRE))
    start = Options((catch, restore, coverage), Menu(rows))
    result = project_eastern_hall_choices(start)
    assert result.bindings == start.bindings and not calls
    assert result.menu.candidates[1:] == rows[1:]
    assert result.menu.candidates[0].features.completion_gain == 0.0
    assert result.menu.candidates[0].features.dependency_unlock_gain == 0.0
    assert result.menu.candidates[0].features.execution_effort == 0.4



def test_boxed_credit_requires_six_living_members_and_an_offered_bill_approach():
    roles = ((57, 70), (15,), (19,), (), (), ())
    start = _ready(
        party_hp=(65, 24, 30, 25, 25, 25), party_max_hp=(72, 24, 30, 25, 25, 25),
    )
    assert boxed_bill_capture_credit_applies(start, roles, bill_offer=True, input_ready=True)
    assert not boxed_bill_capture_credit_applies(start, roles, bill_offer=False, input_ready=True)
    assert not boxed_bill_capture_credit_applies(start, roles, bill_offer=True, input_ready=False)
    assert not boxed_bill_capture_credit_applies(
        _ready(), roles[:3], bill_offer=True, input_ready=True,
    )
    start.party_hp = (65, 24, 0, 25, 25, 25)
    assert not boxed_bill_capture_credit_applies(start, roles, bill_offer=True, input_ready=True)


def test_boxed_bill_projection_preserves_capture_authority_and_story_value():
    calls = []
    acquisition = _binding(GoalKind.ACQUIRE_SPECIES, binding_ref="red-resource-goal:ordinary", calls=calls)
    coverage = _binding(GoalKind.ACQUIRE_SPECIES, binding_ref="pokemon.red:earned-reserve", calls=calls)
    restore = _binding(GoalKind.RESTORE_TEAM, binding_ref="pokemon.red:routed-restoration", calls=calls)
    rows = tuple(Row(LivingDexOptionFeatures(kind, 1.0, 1.0, 0.3, 0.4, 0.1, 0.0, 0.1, 0.0, 0.2))
                 for kind in (LivingDexOptionKind.ACQUIRE, LivingDexOptionKind.ACQUIRE, LivingDexOptionKind.RESTORE))
    options = Options((acquisition, coverage, restore), Menu(rows))
    projected = project_boxed_bill_captures(options)
    assert projected.bindings == options.bindings and not calls
    assert projected.menu.candidates[1:] == rows[1:]
    assert projected.menu.candidates[0].features.completion_gain == 0.0
    assert projected.menu.candidates[0].features.dependency_unlock_gain == 0.0
    assert projected.menu.candidates[0].features.execution_effort == 0.4
