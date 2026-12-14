"""Use native readiness to defer elective reserve training before a feasible story action."""
from __future__ import annotations

from collections.abc import Iterable
from math import ceil

from .observation import MapId, RawGameState
from .player_option_challenge import OptionChallenge
from .player_option_preparation import OptionPreparation
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_party_pp import decode_red_party_pp


_VERMILION_APPROACH = frozenset({
    MapId.VERMILION_CITY, MapId.VERMILION_POKECENTER, MapId.VERMILION_DOCK,
    MapId.VERMILION_GYM, MapId.SS_ANNE_1F, MapId.SS_ANNE_2F, MapId.SS_ANNE_CAPTAINS_ROOM,
})


def ready_for_vermilion_story(
    raw: RawGameState,
    challenges: Iterable[tuple[str | None, OptionChallenge]],
    *,
    input_ready: bool,
) -> bool:
    """Qualify a settled lead and an executable, low-risk native story peer."""
    if (
        not input_ready or raw.battle_state != 0 or raw.map_id not in _VERMILION_APPROACH
        or not raw.party_hp or not raw.party_max_hp or not raw.party_status
        or not raw.party_levels or not raw.party_moves or not raw.party_pp
        or 4 * raw.party_hp[0] < 3 * raw.party_max_hp[0]
        or raw.party_hp[0] <= 0 or raw.party_status[0]
    ):
        return False
    active_moves = decode_red_party_pp(raw.party_moves[0], raw.party_pp[0]).moves
    damage_pp = sum(
        move.current_pp
        for move in active_moves
        if move.move_id and RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(move.move_id)).power > 0
    )
    return damage_pp >= 8 and any(
        objective in {"obtain_cut", "defeat_surge"}
        and (
            not challenge.combat_required
            or (
                challenge.opposition_known
                and challenge.maximum_level_deficit <= -0.03
                and damage_pp >= 3 * ceil(6 * challenge.opponent_fraction)
            )
        )
        for objective, challenge in challenges
    )


def preparation_can_wait(preparation: OptionPreparation, lead_level: int) -> bool:
    """Keep committed or milestone-changing preparation as legal alternatives."""
    return (
        preparation.undecided_intent
        and preparation.target_level < lead_level
        and (preparation.evolution_level is None or preparation.target_level < preparation.evolution_level)
    )
