"""Project Hall progress for elective choices on the eastern Fuchsia route."""
from dataclasses import replace

from .goal_manager import GoalKind
from .observation import Badge, EventFlag, ItemId, MapId, event_flag_is_set
from .player_challenge_readiness import _NONSTANDARD_DAMAGE
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_bill_capture_readiness import defer_elective_bill_captures
from .red_party_pp import decode_red_party_pp

_EASTERN_ROUTES = frozenset({MapId.ROUTE_12, MapId.ROUTE_13, MapId.ROUTE_14, MapId.ROUTE_15})
_COLLECTION_EXECUTORS = ("pokemon.red:static-capture:", "red-collection-fly-goal:")


def eastern_hall_roles_covered(raw, compatible_moves, *, input_ready, fuchsia_reached):
    """Check an earned route and enough living field and combat coverage."""
    travel_badges = int(Badge.CASCADE | Badge.THUNDER)
    if (
        raw.map_id not in _EASTERN_ROUTES
        or raw.battle_state != 0
        or not input_ready
        or fuchsia_reached
        or not raw.event_flags
        or not event_flag_is_set(raw.event_flags, EventFlag.RESCUED_MR_FUJI)
        or not dict(raw.bag_items or ()).get(int(ItemId.POKE_FLUTE))
        or int(raw.badge_bits or 0) & travel_badges != travel_badges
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

    carried = set()
    teachable = set()
    for hp, moves, species_moves in zip(raw.party_hp, raw.party_moves, compatible_moves, strict=True):
        if hp > 0:
            carried.update(moves)
            teachable.update(species_moves)
    if not {15, 19} <= carried or not {57, 70} <= teachable:
        return False

    for stock in decode_red_party_pp(raw.party_moves[0], raw.party_pp[0]).moves:
        if stock.current_pp and stock.move_id:
            move = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(stock.move_id))
            if move.power > 0 and move.category != "status" and not move.effect_flags & _NONSTANDARD_DAMAGE:
                return True
    return False


def project_eastern_hall_choices(options):
    """Keep every executable binding while correcting elective completion credit."""
    rows = []
    for binding, candidate in zip(options.bindings, options.menu.candidates, strict=True):
        if (
            binding.story_objective_ref is None
            and binding.kind in (GoalKind.ACQUIRE_SPECIES, GoalKind.EVOLVE_SPECIES)
            and binding.binding_ref.startswith(_COLLECTION_EXECUTORS)
        ):
            candidate = _without_hall_credit(candidate)
        rows.append(candidate)
    return replace(options, menu=replace(options.menu, candidates=tuple(rows)))



def _without_hall_credit(candidate):
    return replace(candidate, features=replace(
        candidate.features, completion_gain=0.0, dependency_unlock_gain=0.0,
    ))


def boxed_bill_capture_credit_applies(raw, compatible_moves, *, bill_offer, input_ready):
    """Require a full living field team before treating a new catch as elective."""
    return bool(
        raw.party_hp
        and len(raw.party_hp) == 6
        and all(raw.party_hp)
        and defer_elective_bill_captures(
            raw, compatible_moves, bill_offer=bill_offer, input_ready=input_ready,
        )
    )


def project_boxed_bill_captures(options):
    """Give ordinary boxed captures no immediate Hall progress credit."""
    rows = []
    for binding, candidate in zip(options.bindings, options.menu.candidates, strict=True):
        if (
            binding.story_objective_ref is None
            and binding.kind is GoalKind.ACQUIRE_SPECIES
            and binding.binding_ref.startswith(("red-resource-goal:", "pokemon.red:acquisition:"))
        ):
            candidate = _without_hall_credit(candidate)
        rows.append(candidate)
    return replace(options, menu=replace(options.menu, candidates=tuple(rows)))
