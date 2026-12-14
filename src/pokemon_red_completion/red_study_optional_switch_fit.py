from math import exp, fsum, log

from .battle_actions import BattleAction
from .battle_semantics import BattleFeatureProjector
from .red_battle_catalog import RED_BATTLE_CATALOG
from .red_trainer_tactics import rank_tactical_choices

def facts(observation, slot):
    features = observation["features"]
    party = features["party"]
    lead, reserve = party["lead"], party["members"][slot - 1]
    battle = features["battle"]
    catalog = RED_BATTLE_CATALOG
    opponent = catalog.resolve_species(battle["opponent_species_ref"])

    def exposure(member):
        defending = catalog.resolve_species(member["species_ref"]).types
        return max(catalog.type_effectiveness(kind, defending) for kind in opponent.types)

    projected = dict(observation, features=dict(features, menu={"kind": "battle_main"}))
    base = BattleFeatureProjector(catalog).project(projected)
    moves = tuple(i+1 for i, valid in zip(base.slot_indices, base.legal_mask, strict=True) if valid)
    ranked = rank_tactical_choices(projected, base, catalog, move_slots=moves, switch_slots=(slot,))
    stay = next((value for value in ranked if value.action.move_slot is not None), None)
    swap = next((value for value in ranked if value.action == BattleAction.switch(slot)), None)
    both = bool(stay and swap and stay.estimated_turns is not None and swap.estimated_turns is not None)
    difference = (min(10, swap.estimated_turns)-min(10, stay.estimated_turns))/10 if both else 0.0
    return (1.0, lead["hp_ratio"], log(lead["level"]/reserve["level"]),
            (exposure(lead) - exposure(reserve))/4, float(both), difference)


COEFFICIENTS = (-3.2221845071652466, 1.1338659855135955, 1.8334137622918185, -1.0183907205788894, 2.1642338262566736, 1.7313870610053392)
CONFIDENCE = 0.8


def stay_probability(observation, slot):
    x = facts(observation, slot)
    linear = fsum(w*v for w,v in zip(COEFFICIENTS, x, strict=True))
    return 1.0/(1.0+exp(-max(-30.0, min(30.0, linear))))
