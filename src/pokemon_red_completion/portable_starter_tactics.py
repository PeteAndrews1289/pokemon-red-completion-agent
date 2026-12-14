"""Opt-in public damage comparison. No model parameters are changed."""

from math import ceil, isfinite

from . import starter_only_runtime
from .battle_actions import BattleActionKind
from .red_trainer_tactics import rank_tactical_choices


# Supported single-hit effects that don't add a turn or self-damage.
_DIRECT_EFFECTS = frozenset(("status", "debuff"))


def _ordinary_attack(mechanics):
    return (
        mechanics.category in ("physical", "special")
        and mechanics.power > 0
        and mechanics.accuracy > 0
        and mechanics.effect_flags <= _DIRECT_EFFECTS
    )


def _funded_repeat(quote):
    hits = ceil(1.0 / quote.best_attack_fraction)
    return hits if hits <= quote.first_action_pp else None


def choose_better_attack(observation, prepared, catalog, ordinary, mechanically_available):
    """Return one supplied attack only on a cleared, strictly improving estimate."""
    if not starter_only_runtime.starter_only_enabled() or ordinary.kind is not BattleActionKind.SELECT_MOVE:
        return ordinary, None
    if observation.get("mode") != "battle":
        return ordinary, None
    features = observation.get("features", {})
    party = features.get("party", {})
    lead = party.get("lead", {})
    battle = features.get("battle", {})
    status = battle.get("status_context")
    opponent_stages = status.get("opponent_stages") if isinstance(status, dict) else None
    if (
        features.get("menu", {}).get("kind") != "battle_main"
        or party.get("active_index") != 0
        or type(lead.get("hp")) is not int or lead["hp"] <= 0
        or "status" not in lead or lead["status"] is not None
        or type(battle.get("opponent_hp")) is not int or battle["opponent_hp"] <= 0
        or not isinstance(status, dict) or status.get("player_confused") is not False
        or battle.get("player_accuracy_stage") != 0
        or not isinstance(opponent_stages, (list, tuple)) or len(opponent_stages) != 6
        or opponent_stages[5] != 0
        or battle.get("opponent_using_trapping_move") is not False
        or battle.get("player_disable_turns") != 0 or "player_disabled_move_slot" not in battle
        or battle["player_disabled_move_slot"] is not None
    ):
        return ordinary, None
    starter_only_runtime.require_public_starter(observation)

    native = {
        slot + 1 for slot, legal, supported in zip(
            prepared.features.slot_indices, prepared.features.legal_mask,
            prepared.supported_candidate_mask, strict=True,
        ) if legal and supported
    }
    available = native.intersection(mechanically_available)
    if ordinary.move_slot not in available or len(available) < 2:
        return ordinary, None
    moves = {move["slot_index"] + 1: move for move in lead.get("moves", ())}
    if not available <= moves.keys():
        return ordinary, None
    mechanics = {
        slot: catalog.resolve_move(moves[slot]["move_ref"])
        for slot in sorted(available)
        if type(moves[slot].get("pp")) is int and moves[slot]["pp"] > 0
    }
    incumbent = mechanics.get(ordinary.move_slot)
    # Reopen only the supported mechanics set on a trainer turn on Route 22.
    # This is a declaration, never a learned move or a guarantee of moving first.
    player_stages = status.get("player_stages")
    route_compare = (
        features.get("world", {}).get("area_ref") == "pokemon.red.gb.us.rev0:area:route_22"
        and battle.get("kind") == "trainer" and status.get("opponent_confused") is False
        and isinstance(player_stages, (list, tuple)) and len(player_stages) == 6
        and all(player_stages[i] == 0 for i in (0, 3, 4))
        and all(opponent_stages[i] == 0 for i in (1, 3, 5))
    )
    if (
        route_compare and incumbent is not None and "charge" in incumbent.effect_flags
        and type(battle.get("opponent_max_hp")) is int
        and 4 * battle["opponent_hp"] <= battle["opponent_max_hp"]
    ):
        from .starter_finishing_admission import _minimum_on_hit, _stat_upper
        from .battle_actions import BattleAction
        own = catalog.resolve_species(lead["species_ref"]).types
        foe = catalog.resolve_species(battle["opponent_species_ref"]).types
        finishes = []
        for slot, attack in mechanics.items():
            if (not _ordinary_attack(attack) or attack.priority != incumbent.priority
                    or attack.accuracy != 1.0 or attack.power < 2
                    or catalog.move_effect(moves[slot]["move_ref"]) not in
                    ("NO_ADDITIONAL_EFFECT", "PARALYZE_SIDE_EFFECT2")):
                continue
            off, defense = ("attack", "defense") if attack.category == "physical" else ("special", "special")
            defense_upper = 2 * _stat_upper(battle["opponent_public_base_stats"][defense], battle["opponent_level"])
            if max(lead["stats"][off], defense_upper) > 255:
                continue
            floor = _minimum_on_hit(catalog, attack, lead["level"], lead["stats"][off],
                                    defense_upper, own, foe)
            if floor >= battle["opponent_hp"]:
                finishes.append((moves[slot]["pp"], floor, attack.power, -slot))
        if finishes:
            pp, floor, _, negative_slot = max(finishes)
            chosen = BattleAction.move(-negative_slot)
            return chosen, {
                "schema": "pokemon.red.route22.direct-finish.v1", "supplied_not_learned": True,
                "reason": "direct_finish_over_charge", "ordinary_slot": ordinary.move_slot,
                "selected_action": {"kind": "select_move", "move_slot": -negative_slot},
                "mechanically_available_slots": sorted(available), "selected_pp": pp,
                "ordinary_pp": moves[ordinary.move_slot]["pp"], "minimum_damage_if_landed": floor,
                "assumes_unchanged_hp_before_hit": True,
            }
    if incumbent is None or not _ordinary_attack(incumbent):
        return ordinary, None
    eligible = tuple(
        slot for slot, attack in mechanics.items()
        if _ordinary_attack(attack) and attack.priority == incumbent.priority
        and attack.accuracy >= incumbent.accuracy
    )
    if len(eligible) < 2:
        return ordinary, None
    quotes = tuple(
        quote for quote in rank_tactical_choices(
            observation, prepared.features, catalog, move_slots=eligible, switch_slots=(),
        ) if quote.estimated_turns is not None and isfinite(quote.best_attack_fraction)
        and quote.best_attack_fraction > 0
    )
    baseline = next((quote for quote in quotes if quote.action == ordinary), None)
    if baseline is None or baseline.estimated_turns <= 1:
        return ordinary, None

    baseline_repeat = _funded_repeat(baseline)
    improvements = []
    for quote in quotes:
        if quote.best_attack_fraction <= baseline.best_attack_fraction:
            continue
        if quote.estimated_turns < baseline.estimated_turns:
            improvements.append((quote, "fewer_estimated_finishing_turns"))
        elif quote.estimated_turns == baseline.estimated_turns:
            repeat = _funded_repeat(quote)
            if repeat is not None and baseline_repeat is not None and repeat < baseline_repeat:
                improvements.append((quote, "fewer_funded_repeat_hits"))
            elif (
                route_compare and baseline_repeat is None and repeat is not None
                and repeat <= 2 and quote.best_attack_fraction >= 1.35 * baseline.best_attack_fraction
                and quote.first_action_pp >= repeat + 1
            ):
                improvements.append((quote, "two_hit_line_over_unfunded_tie"))
    if not improvements:
        return ordinary, None
    chosen, reason = min(improvements, key=lambda item: (
        item[0].estimated_turns, -item[0].best_attack_fraction,
        -item[0].first_action_pp, item[0].action.move_slot,
    ))
    return chosen.action, {
        "schema": "pokemon.red.portable-public-tactical-move.v1",
        "supplied_not_learned": True,
        "reason": reason,
        "ordinary_frozen_action": baseline.public_dict(),
        "selected_action": chosen.public_dict(),
        "mechanically_available_slots": sorted(available),
        "eligible_single_hit_slots": list(eligible),
        "ordinary_pp": baseline.first_action_pp,
        "selected_pp": chosen.first_action_pp,
        "ordinary_funded_repeat_hits": baseline_repeat,
        "selected_funded_repeat_hits": _funded_repeat(chosen),
    }
