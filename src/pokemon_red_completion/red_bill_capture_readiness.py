"""Recognize when the observed Cerulean party already covers its field roles."""
from __future__ import annotations

from collections.abc import Iterable

from .observation import EventFlag, MapId, RawGameState, event_flag_is_set
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_party_pp import decode_red_party_pp


_BILL_APPROACH = frozenset({MapId.CERULEAN_CITY, MapId.ROUTE_24, MapId.ROUTE_25, MapId.BILLS_HOUSE})
_FIELD_MOVES = frozenset({15, 19, 57, 70})  # Cut, Fly, Surf and Strength.


def defer_elective_bill_captures(
    raw: RawGameState,
    compatible_moves: Iterable[Iterable[int]],
    *,
    bill_offer: bool,
    input_ready: bool,
) -> bool:
    """Gate a development comparison on living legal carriers and a usable lead."""
    if (
        not bill_offer
        or not input_ready
        or raw.battle_state != 0
        or raw.map_id not in _BILL_APPROACH
        or not raw.event_flags
        or not event_flag_is_set(raw.event_flags, EventFlag.BEAT_MISTY)
        or event_flag_is_set(raw.event_flags, EventFlag.LEFT_BILLS_HOUSE_AFTER_HELPING)
        or not raw.party_hp
        or not raw.party_max_hp
        or not raw.party_status
        or not raw.party_moves
        or not raw.party_pp
        or raw.party_hp[0] <= 0
        or raw.party_hp[0] * 2 < raw.party_max_hp[0]
        or raw.party_status[0]
    ):
        return False

    living_roles = {
        move
        for hp, moves in zip(raw.party_hp, compatible_moves, strict=True)
        if hp > 0
        for move in moves
        if move in _FIELD_MOVES
    }
    if living_roles != _FIELD_MOVES:
        return False

    moves = decode_red_party_pp(raw.party_moves[0], raw.party_pp[0]).moves
    return any(
        move.current_pp > 0
        and move.move_id
        and RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(move.move_id)).power > 0
        for move in moves
    )
