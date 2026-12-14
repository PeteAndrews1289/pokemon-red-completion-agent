"""Cold prospective eligibility for the existing early Viridian workouts."""
from dataclasses import replace

from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_sight import Gen1TrainerSightProjector
from .observation import ItemId, MapId
from .red_living_dex_provider_plan import red_living_dex_route_terminal_snapshot
from .red_player_fly import _noncombat_fly_world
from .red_training_ground_route import ground_route_capability_projector
from .route_plan import RoutePlanningError
from .starter_viridian_poison_return import planned_poison_ticks

_LOCAL_WORKOUT_MAPS = {MapId.ROUTE_1, MapId.ROUTE_2, MapId.VIRIDIAN_FOREST}


def viridian_return_quotes(runtime, route, venues, *, starter_ref, trainee_ref):
    """Only geometry and present health/ownership are facts. Future battles can change HP."""
    reader, emulator = runtime.reader, runtime.emulator
    raw = reader.read()
    local = [
        venue for venue in venues
        if venue.home_map == MapId.VIRIDIAN_POKECENTER and venue.corridor.map_id in _LOCAL_WORKOUT_MAPS
    ]
    if (
        not local or starter_ref != trainee_ref or raw.party_count != 1
        or not raw.party_hp or not raw.party_hp[0] or not raw.party_status
        or raw.battle_state or raw.bag_items is None
        or not route.observe_terrain or route.excluded_maps or emulator.pressed_buttons
    ):
        return {}
    start = Gen1TraversalObserver(
        reader,
        hazard_projector=Gen1TrainerSightProjector(
            route.rom, reader, full_event_offsets=route.full_event_offsets,
        ),
        capability_projector=ground_route_capability_projector(route, emulator),
    ).observe()
    if not start.ready or start.mode != "land" or start.interruption is not None:
        return {}
    world = _noncombat_fly_world(route.route_world.with_current_observation(reader), raw)
    home = int(MapId.VIRIDIAN_POKECENTER)
    nurse = (3, 3)
    try:
        approach = world.plan_feasible_to_map(start, home, goal_at=nurse)
        nurse_field = red_living_dex_route_terminal_snapshot(world, start, approach)
    except RoutePlanningError:
        return {}
    owned = dict(raw.bag_items).get(int(ItemId.ANTIDOTE), 0)
    quotes = {}
    for venue in local:
        corridor = venue.corridor
        endpoints = (corridor.origin_at, corridor.terminal_at)
        try:
            outbound = world.plan_feasible_to_map(nurse_field, corridor.map_id, goal_at=endpoints[0])
            field = red_living_dex_route_terminal_snapshot(world, nurse_field, outbound)
            returns = tuple(
                len(world.plan_feasible_to_map(replace(field, at=at), home, goal_at=nurse).steps)
                for at in endpoints
            )
        except RoutePlanningError:
            continue
        cap = planned_poison_ticks(max(returns))
        quotes[venue.source_id] = {
            "source": venue.source_id,
            "map_id": corridor.map_id,
            "endpoint_return_steps": returns,
            "maximum_planned_poison_ticks": cap,
            "starter_hp": raw.party_hp[0],
            "owned_antidotes": owned,
            "hp_covers_quoted_return": raw.party_hp[0] > cap,
        }
    return quotes


def exclude_unfunded_forest(siblings, venues, quotes):
    """Require a real existing shorter bound before declining the long forest return."""
    short = [
        v.source_id for v in venues
        if v.corridor.map_id in {MapId.ROUTE_1, MapId.ROUTE_2}
        and quotes.get(v.source_id, {}).get("hp_covers_quoted_return") is True
    ]
    withheld = [
        v.source_id for v in venues if v.corridor.map_id == MapId.VIRIDIAN_FOREST
        and quotes.get(v.source_id, {}).get("hp_covers_quoted_return") is False
        and quotes[v.source_id]["owned_antidotes"] == 0 and short
    ]
    eligible = [
        (binding, venue) for binding, venue in zip(siblings, venues, strict=True)
        if venue.source_id not in withheld
    ]
    evidence = {
        "forecast_uses_present_hp": True,
        "native_settlement_required": True,
        "eligible_shorter_sources": short,
        "withheld_unfunded_sources": withheld,
        "return_quotes": list(quotes.values()),
    }
    return [row[0] for row in eligible], [row[1] for row in eligible], evidence

