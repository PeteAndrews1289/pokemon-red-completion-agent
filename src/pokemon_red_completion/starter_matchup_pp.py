"""Expose reserved starter PP for a clearly better immediate League matchup."""
from . import starter_only_runtime
from .red_trainer_tactics import rank_tactical_choices


def release_matchup_pp(observation, prepared, catalog, available, reserved):
    """Return one native option for the ordinary actor, using only public battle state."""
    if not starter_only_runtime.starter_only_enabled() or not available or not reserved:
        return None
    features = observation["features"]
    party = features["party"]
    lead = party["lead"]
    battle = features["battle"]
    status = battle.get("status_context", {})
    foe_stages = status.get("opponent_stages")
    if (
        observation.get("mode") != "battle"
        or features["world"].get("area_kind") != "league"
        or features["world"].get("area_ref", "").rsplit(":", 1)[-1] != "lances_room"
        or features["menu"].get("kind") != "battle_main"
        or party.get("active_index") != 0
        or lead.get("hp", 0) <= 0
        or "status" not in lead or lead["status"] not in (None, "poison")
        or battle.get("kind") != "trainer"
        or status.get("player_confused") is not False
        or battle.get("player_accuracy_stage") != 0
        or not isinstance(foe_stages, (list, tuple)) or len(foe_stages) != 6 or foe_stages[5] != 0
        or battle.get("opponent_using_trapping_move") is not False
        or battle.get("player_disable_turns") != 0
        or "player_disabled_move_slot" not in battle
        or battle["player_disabled_move_slot"] is not None
    ):
        return None
    starter_only_runtime.require_public_starter(observation)
    supported = {
        slot + 1 for slot, legal, native in zip(prepared.features.slot_indices, prepared.features.legal_mask,
                                               prepared.supported_candidate_mask, strict=True)
        if legal and native
    }
    if not set(available + reserved) <= supported:
        return None
    mechanics = {row["slot_index"] + 1: catalog.resolve_move(row["move_ref"]) for row in lead["moves"]}
    if not set(available + reserved) <= mechanics.keys():
        return None
    direct = {
        slot for slot in available + reserved
        if mechanics[slot].power > 0 and mechanics[slot].category in ("physical", "special")
        and mechanics[slot].effect_flags <= {"status", "debuff"}
    }
    stock_slots = tuple(slot for slot in available if slot in direct)
    if not stock_slots:
        return None
    stocks = rank_tactical_choices(observation, prepared.features, catalog, move_slots=stock_slots, switch_slots=())
    if not stocks or stocks[0].estimated_turns is None or stocks[0].estimated_turns < 3:
        return None
    best = stocks[0]
    incumbent = mechanics[best.action.move_slot]
    alternatives = []
    for slot in reserved:
        if slot not in direct:
            continue
        new_move = mechanics[slot]
        if new_move.priority != incumbent.priority or new_move.accuracy < incumbent.accuracy:
            continue
        quote = rank_tactical_choices(observation, prepared.features, catalog, move_slots=(slot,), switch_slots=())
        if not quote:
            continue
        challenger = quote[0]
        if (
            challenger.estimated_turns is not None
            and challenger.estimated_turns <= 2
            and challenger.estimated_turns + 2 <= best.estimated_turns
            and challenger.best_attack_fraction >= 2 * best.best_attack_fraction
        ):
            alternatives.append(challenger)
    if not alternatives:
        return None
    choice = min(alternatives, key=lambda row: (row.estimated_turns, -row.best_attack_fraction, row.action.move_slot))
    return {
        "released_slot": choice.action.move_slot,
        "stock_slot": best.action.move_slot,
        "released_pp": choice.first_action_pp,
        "released_estimated_turns": choice.estimated_turns,
        "stock_estimated_turns": best.estimated_turns,
        "released_expected_hp_fraction": choice.best_attack_fraction,
        "stock_expected_hp_fraction": best.best_attack_fraction,
    }
