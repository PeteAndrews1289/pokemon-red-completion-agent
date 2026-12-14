"""Require two observed comparable hits before retaining a lawful finishing move."""
from dataclasses import dataclass
from math import isclose

from .battle_actions import BattleAction, BattleActionKind

_STATUS_SCHEMA = "pokemon.core.battle.status-context.v1"


@dataclass(frozen=True, slots=True)
class PublicClosingHit:
    """The native executor's checked public HP and PP observations."""

    matchup: tuple
    move_ref: str
    move_slot: int
    foe_hp_before: int
    foe_hp_after: int
    pp_before: int
    pp_after: int


def _clear_matchup(observation):
    if not isinstance(observation, dict):
        return None
    features = observation.get("features") or {}
    menu = features.get("menu") or {}
    if menu.get("kind") != "battle_main" or (features.get("world") or {}).get("area_kind") != "league":
        return None
    party = features.get("party") or {}
    lead = party.get("lead") or {}
    battle = features.get("battle") or {}
    context = battle.get("status_context") or {}
    if (
        battle.get("kind") != "trainer"
        or battle.get("active") is not True
        or lead.get("status") is not None
        or battle.get("opponent_status") is not None
        or battle.get("opponent_using_trapping_move") is not False
        or battle.get("player_disabled_move_slot") is not None
        or battle.get("player_disable_turns") != 0
        or context.get("schema") != _STATUS_SCHEMA
        or context.get("player_confused") is not False
        or context.get("opponent_confused") is not False
    ):
        return None
    stages = tuple(context.get(key) for key in ("player_stages", "opponent_stages"))
    if any(not isinstance(row, (list, tuple)) or len(row) != 6 for row in stages):
        return None
    if any(type(stage) is not int or not -6 <= stage <= 6 for row in stages for stage in row):
        return None
    if any(stage < 0 for stage in stages[0]):
        return None
    member, hp, capacity, level, target_cap, remaining = (
        party.get("active_index"), lead.get("hp"), lead.get("max_hp"), lead.get("level"),
        battle.get("opponent_max_hp"), battle.get("opponent_remaining_count"),
    )
    if any(type(value) is not int for value in (member, hp, capacity, level, target_cap, remaining)):
        return None
    if not (0 <= member < 6 and 0 < hp <= capacity and hp * 2 >= capacity
            and level > 0 and target_cap > 0 and remaining > 0):
        return None
    return (member, hp, capacity, level, target_cap, remaining, *(tuple(row) for row in stages))


def _visible_move(observation, slot):
    if type(slot) is not int or not 1 <= slot <= 4:
        return None
    matches = [
        move for move in observation["features"]["party"]["lead"]["moves"]
        if move.get("slot_index") == slot - 1
    ]
    if len(matches) != 1:
        return None
    ref, pp = matches[0].get("move_ref"), matches[0].get("pp")
    if not isinstance(ref, str) or type(pp) is not int or pp <= 0:
        return None
    return ref, pp


def project_public_closing_hit(decision):
    """Project an executor receipt without exposing the referee's reserve roster."""
    if decision.get("kind") != "attack":
        return None
    view = decision.get("observation")
    matchup = _clear_matchup(view)
    if matchup is None:
        return None
    slot = decision.get("move_slot")
    move = _visible_move(view, slot)
    if move is None:
        return None
    outcome = decision.get("outcome") or {}
    before, after = decision.get("state_before") or {}, decision.get("state_after") or {}
    if not (
        outcome.get("move_executed") is True
        and outcome.get("player_fainted") is False
        and outcome.get("opponent_fainted") is False
        and before.get("battle_state") == after.get("battle_state") == 2
        and type(before.get("opponent_party_position")) is int
    ):
        return None
    # The opponent position is checked here only to reject a detected send-out.
    # Neither position nor opponent identity is sent to the policy comparator.
    unchanged = (
        "active_party_slot", "active_hp", "active_max_hp", "active_level", "active_status",
        "player_confused", "player_disabled_move_slot", "player_disable_turns", "player_stat_stages",
        "opponent_party_position", "opponent_status", "enemy_confused", "enemy_stat_stages",
        "enemy_using_trapping_move",
    )
    if any(before.get(key) != after.get(key) for key in unchanged):
        return None
    slot_index, hp, max_hp, level, foe_max, _, player_stages, opponent_stages = matchup
    if (
        before.get("active_party_slot") != slot_index + 1
        or before.get("active_hp") != hp
        or before.get("active_max_hp") != max_hp
        or before.get("active_level") != level
        or before.get("active_status") != 0
        or before.get("opponent_status") != 0
        or before.get("player_confused") is not False
        or before.get("enemy_confused") is not False
        or before.get("enemy_using_trapping_move") is not False
        or before.get("player_disabled_move_slot") is not None
        or before.get("player_disable_turns") != 0
        or tuple(before.get("player_stat_stages") or ()) != tuple(stage + 7 for stage in player_stages)
        or tuple(before.get("enemy_stat_stages") or ()) != tuple(stage + 7 for stage in opponent_stages)
    ):
        return None
    foe_hp_before, foe_hp_after = before.get("opponent_hp"), after.get("opponent_hp")
    old_pp, new_pp = before.get("active_pp"), after.get("active_pp")
    if not (
        type(foe_hp_before) is int and type(foe_hp_after) is int
        and 0 < foe_hp_after < foe_hp_before <= foe_max
        and view["features"]["battle"].get("opponent_hp") == foe_hp_before
        and isinstance(old_pp, (list, tuple)) and isinstance(new_pp, (list, tuple))
        and len(old_pp) >= slot and len(new_pp) >= slot
        and old_pp[slot - 1] == move[1] and type(new_pp[slot - 1]) is int
        and new_pp[slot - 1] == move[1] - 1
    ):
        return None
    damage = foe_hp_before - foe_hp_after
    fraction = outcome.get("opponent_damage_fraction")
    if type(fraction) not in (int, float) or not isclose(fraction, damage / foe_max):
        return None
    return PublicClosingHit(matchup, move[0], slot, foe_hp_before, foe_hp_after, move[1], move[1] - 1)


def observed_finisher_offer(observation, prepared, catalog, action, legal_moves, proposal, hits):
    """Keep the model's own move when two paid hits cover the live enemy HP."""
    if action.kind is not BattleActionKind.SWITCH or len(hits) != 2 or proposal not in legal_moves:
        return None
    matchup = _clear_matchup(observation)
    if matchup is None:
        return None
    move = _visible_move(observation, proposal)
    if move is None:
        return None
    batch = prepared.features
    if proposal - 1 not in batch.slot_indices:
        return None
    index = batch.slot_indices.index(proposal - 1)
    if not batch.legal_mask[index] or not prepared.supported_candidate_mask[index] or batch.current_pp[index] != move[1]:
        return None
    first, second = hits
    foe_hp = observation["features"]["battle"].get("opponent_hp")
    if not (
        type(foe_hp) is int and 0 < foe_hp <= matchup[4]
        and first.matchup == second.matchup == matchup
        and first.move_slot == second.move_slot == proposal
        and first.move_ref == second.move_ref == move[0]
        and first.foe_hp_after == second.foe_hp_before and second.foe_hp_after == foe_hp
        and first.pp_after == second.pp_before and second.pp_after == move[1]
    ):
        return None
    damage = [hit.foe_hp_before - hit.foe_hp_after for hit in hits]
    mechanics = catalog.resolve_move(move[0])
    if mechanics.category == "status" or mechanics.power <= 0 or min(damage) < foe_hp:
        return None
    selected = BattleAction.move(proposal)
    return selected, dict(
        schema="pokemon.red.observed-closing-hit.v1", supplied_comparison=True,
        original=action.public_dict(), chosen=selected.public_dict(), remaining_hp=foe_hp,
        move_pp=move[1], comparable_public_hp_drops=damage,
    )
