"""Opted-in legal escape followed by the existing fresh Center recovery skill."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .actions import MacroAction, MacroActionKind
from .blaine import _field_dig
from .gen1_field_moves import DIG_MOVE_ID
from .gen1_route_runtime import Gen1TraversalObserver
from .goal_manager import GoalKind
from .goal_manager_composition_qualification import HardCompositionActionLimiter
from .goal_manager_runtime import (
    ExecutableGoalBinding,
    GoalBindingSet,
    GoalExecutionReport,
    GoalVerification,
)
from .observation import MapId, OverworldMovementMode, PokemonRedStateReader, RawGameState
from .provenance import canonical_sha256
from .red_collection_fly import red_fly_landings
from .red_dual_capability_curriculum_runtime import dependency_specimen_ledger
from .red_goal_manager import RedGoalObservation
from .red_goal_skills import _POKEMON_CENTER_MAPS
from .red_training_transitions import RED_ESCAPE_WARP_TILESETS
from .route_executor import TraversalSnapshot
from .route_plan import RoutePlanningError

if TYPE_CHECKING:
    from .red_resource_goal_router import RedResourceGoalRouter


class RedDigRecoveryError(RuntimeError):
    """Escape cannot retain the declared recovery goal or its protected state."""


@dataclass(frozen=True)
class DigEscapePlan:
    origin_map: int
    origin_at: tuple[int, int]
    anchor: int
    landing: tuple[int, int]
    holder: int
    tileset: int


@dataclass(frozen=True)
class DigRecoveryPlan:
    anchor: int
    landing: tuple[int, int]
    holder: int
    tileset: int
    center: int
    steps: int


def plan_dig_escape(world, reader: PokemonRedStateReader, raw: RawGameState,
                    start: TraversalSnapshot) -> DigEscapePlan | None:
    """Quote legal native escape independently of the caller's goal profile.

    Recovery and story navigation share this mechanic. Its destination comes
    from the observed healing anchor and cartridge landing, not a town list
    attached to the chapter that requested escape.
    """
    # ItemUseEscapeRope explicitly rejects Agatha's room even though its
    # tileset is otherwise escapable. Field Dig shares that native dispatch.
    if (raw.battle_state != 0 or raw.map_id == MapId.AGATHAS_ROOM or not start.ready
            or (raw.map_id, raw.player_y, raw.player_x) != (start.map_id, *start.at)
            or not reader.read_input_readiness().ready
            or start.interruption is not None or start.mode != "land"
            or reader.read_overworld_movement_mode() is not OverworldMovementMode.WALKING
            or reader.read_bottom_dialogue_box_visible()
            or reader.read_pending_trainer_battle_identity() is not None
            or reader.read_fly_menu_state() is not None):
        return None
    tileset, anchor = reader.read_current_map_tileset(), reader.read_last_blackout_map()
    hp, moves = raw.party_hp or (), raw.party_moves or ()
    if (tileset not in RED_ESCAPE_WARP_TILESETS or type(anchor) is not int
            or not 0 <= anchor <= 10 or raw.party_count != len(hp) or len(hp) != len(moves)):
        return None
    # Red's field-menu Dig dispatch uses the Escape Rope pseudo-item without an
    # HP check (pret/pokered engine/menus/start_sub_menus.asm, .dig). Fainting
    # prevents combat, not this field action. Match the compiler's first holder;
    # never substitute a later slot. Native execution still verifies every HP/PP.
    holder = next((i for i, known in enumerate(moves) if DIG_MOVE_ID in known), None)
    if holder is None or not any(value > 0 for value in hp):
        return None
    landings = dict(red_fly_landings(world.rom))
    if anchor not in landings or anchor == start.map_id:
        return None
    landing = landings[anchor]
    graph = world.local_graphs.get(anchor)
    if (graph is None or landing not in graph.edges
            or landing in world.object_blockers[anchor]):
        return None
    return DigEscapePlan(start.map_id, start.at, anchor, landing, holder, tileset)


def execute_dig_escape(world, reader, emulator, actions, plan: DigEscapePlan) -> dict:
    """Execute one quoted escape and verify landing, party and resources.

    The enclosing stage owns the frame/time budget and failure persistence.
    This primitive also caps every controller dispatch, including settlement.
    """
    before = reader.read()
    start = Gen1TraversalObserver(reader).observe()
    if plan_dig_escape(world, reader, before, start) != plan:
        raise RedDigRecoveryError("escape origin or healing anchor changed before input")
    bounded = HardCompositionActionLimiter(
        actions, maximum_actions_per_decision=128, maximum_episode_actions=128,
    )
    frames = emulator.frame_count
    _field_dig(bounded, reader, emulator, expected_map=MapId(plan.anchor))
    for _ in range(60):
        if (reader.read_input_readiness().ready
                and not reader.read_bottom_dialogue_box_visible()
                and reader.read_overworld_movement_mode() is OverworldMovementMode.WALKING):
            break
        bounded.execute(MacroAction(MacroActionKind.WAIT, repeat=12))
    after = reader.read()
    landed = Gen1TraversalObserver(reader).observe()
    protected = (
        "party_count", "party_species_ids", "party_levels", "party_hp", "party_max_hp",
        "party_stats", "party_status", "party_moves", "party_pp", "bag_items",
        "player_money", "badge_bits",
    )
    if (landed.map_id != plan.anchor or landed.at != plan.landing or not landed.ready
            or landed.interruption is not None or landed.mode != "land"
            or after.battle_state != 0 or reader.read_bottom_dialogue_box_visible()
            or any(getattr(before, key) != getattr(after, key) for key in protected)):
        raise RedDigRecoveryError("escape did not preserve its exact safe landing and party")
    return {"anchor_map": plan.anchor, "landing": list(plan.landing),
            "escape_actions": bounded.attempted_actions,
            "escape_frames": emulator.frame_count - frames, "verified_escape": True}


def plan_dig_recovery(
    router: RedResourceGoalRouter, observation: RedGoalObservation, start: TraversalSnapshot,
) -> DigRecoveryPlan | None:
    from .red_resource_goal_router import _walking_plan

    if not any(s.kind is GoalKind.RESTORE_TEAM and s.parameters.get("dig_recovery") is True
               for s in router.runtime.profile.providers) or not observation.input_ready:
        return None
    escape = plan_dig_escape(router.world, router.runtime.reader, observation.raw, start)
    if escape is None:
        return None
    anchor, landing = escape.anchor, escape.landing
    projected = replace(start, map_id=anchor, at=landing, last_outside_map=anchor,
                        occupied=frozenset(), hazards=())
    routes = []
    for center in sorted(_POKEMON_CENTER_MAPS):
        try:
            route = router.world.plan_feasible_to_map(projected, int(center), goal_at=(7, 3))
        except RoutePlanningError:
            continue
        if route.steps and len(route.steps) <= 256 and _walking_plan(route):
            routes.append(route)
    if not routes:
        return None
    route = min(routes, key=lambda r: (len(r.steps), r.terminal_map))
    return DigRecoveryPlan(anchor, landing, escape.holder, escape.tileset,
                           route.terminal_map, len(route.steps))


def _starter_round_trip_effort(runtime, world, raw, origin, outbound, effort, divisor):
    """Add a supported nurse-to-exact-origin leg to an optional PP-only offer."""
    from dataclasses import replace
    from math import isfinite

    from .global_router import GlobalRouterError
    from .local_router import without_coordinates
    from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
    from .red_player_fly import _noncombat_fly_world
    from .red_resource_goal_router import _supported_plan
    from .red_party_pp import decode_red_party_pp
    from .route_plan import RoutePlanningError
    from .starter_only_runtime import starter_only_enabled

    if not starter_only_enabled() or not raw.party_hp or raw.party_hp != raw.party_max_hp:
        return effort
    if not raw.party_status or any(raw.party_status) or not raw.party_moves or not raw.party_pp:
        return effort
    try:
        moves = decode_red_party_pp(raw.party_moves[0], raw.party_pp[0]).moves
        attacks = [
            move for move in moves
            if move.move_id
            and RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(move.move_id)).power > 0
        ]
    except (KeyError, ValueError):
        return effort
    if not attacks or any(move.current_pp < max(2, (move.maximum_pp + 1) // 2) for move in attacks):
        return effort
    if not outbound.steps or outbound.terminal_mode not in (None, "land") or origin.mode != "land":
        return effort
    outside = next((map_id for map_id in reversed(outbound.macro_path.maps)
                    if map_id in world.macro_graph.outside_nodes), origin.last_outside_map)
    if outside not in world.macro_graph.outside_nodes:
        return effort

    nurse = replace(origin, map_id=outbound.terminal_map, at=outbound.terminal_at,
                    last_outside_map=outside, mode=outbound.terminal_mode or "land",
                    occupied=frozenset(), hazards=())
    try:
        current = world.with_current_observation(runtime.reader)
        current = _noncombat_fly_world(current, raw)
        blocked = frozenset(hazard.at for hazard in origin.hazards)
        if blocked:
            graph = without_coordinates(current.local_graphs[origin.map_id], blocked)
            current = replace(current,
                              local_graphs={**current.local_graphs, origin.map_id: graph},
                              object_blockers={**current.object_blockers, origin.map_id:
                                  current.object_blockers[origin.map_id] | blocked})
        back = current.plan_feasible_to_map(nurse, origin.map_id, goal_at=origin.at)
    except (RoutePlanningError, GlobalRouterError, ValueError):
        return effort
    if (back is None or not back.steps or back.terminal_map != origin.map_id
            or back.terminal_at != origin.at or back.terminal_mode not in (None, origin.mode)
            or not _supported_plan(back, allow_cut=True) or not isfinite(back.cost)):
        return effort
    return min(1.0, effort + back.cost / divisor)


def bind_dig_recovery(
    router: RedResourceGoalRouter, bindings: GoalBindingSet, observation: RedGoalObservation,
    start: TraversalSnapshot, *, prepare_escort: Callable[[], None], require_pp_restore: bool,
    require_full_pp_restore: bool = False,
) -> GoalBindingSet:
    from .red_goal_skills import _raw_party_fully_restored

    if type(require_full_pp_restore) is not bool:
        raise ValueError("explicit full PP recovery mode must be boolean")
    if require_full_pp_restore and _raw_party_fully_restored(observation.raw):
        return bindings
    plan = plan_dig_recovery(router, observation, start)
    if plan is None:
        return bindings
    reader, emulator, actions = router.runtime.reader, router.runtime.emulator, router.actions
    ledger = dependency_specimen_ledger(observation.collection_observation)
    claimed = False
    completed: list[tuple[ExecutableGoalBinding, GoalExecutionReport]] = []

    def execute() -> GoalExecutionReport:
        nonlocal claimed
        if claimed:
            raise RedDigRecoveryError("escape binding already consumed")
        claimed = True
        fresh = router.runtime.adapter.observe()
        traversal = Gen1TraversalObserver(reader).observe()
        if (fresh.raw != observation.raw or fresh.party != observation.party or traversal != start
                or dependency_specimen_ledger(fresh.collection_observation) != ledger
                or plan_dig_recovery(router, fresh, traversal) != plan):
            raise RedDigRecoveryError("escape origin or healing anchor changed before input")
        action_start, frame_start = actions.actions_executed, emulator.frame_count

        escape = DigEscapePlan(start.map_id, start.at, plan.anchor, plan.landing,
                               plan.holder, plan.tileset)
        execute_dig_escape(router.world, reader, emulator, actions, escape)
        after = router.runtime.adapter.observe()
        landed = Gen1TraversalObserver(reader).observe()
        if (landed.map_id != plan.anchor or landed.at != plan.landing or not landed.ready
                or landed.interruption is not None or landed.mode != "land"
                or after.raw.battle_state or not after.input_ready
                or after.party != observation.party
                or after.raw.bag_items != observation.raw.bag_items
                or after.raw.player_money != observation.raw.player_money
                or dependency_specimen_ledger(after.collection_observation) != ledger):
            raise RedDigRecoveryError(
                "escape did not preserve its exact safe landing and collection",
            )
        escape_actions = actions.actions_executed-action_start
        escape_frames = emulator.frame_count-frame_start
        from .red_routed_recovery import bind_routed_center_recovery

        rebound = bind_routed_center_recovery(
            router, bindings, after, prepare_escort=prepare_escort,
            require_pp_restore=require_pp_restore,
            require_full_pp_restore=require_full_pp_restore,
        )
        selected = next((b for b in rebound.bindings if b.kind is GoalKind.RESTORE_TEAM), None)
        if selected is None:
            raise RedDigRecoveryError("escaped but no fresh recovery offer exists")
        report = selected.execute()
        completed.append((selected, report))
        return GoalExecutionReport(
            actions_executed=actions.actions_executed-action_start,
            frames_executed=emulator.frame_count-frame_start,
            evidence={**report.evidence, "dig_recovery": {
                "anchor_map": plan.anchor, "landing": list(plan.landing),
                "escape_actions": escape_actions, "escape_frames": escape_frames,
                "verified_escape": True,
            }},
        )

    def verify(_report: GoalExecutionReport) -> GoalVerification:
        if len(completed) != 1:
            raise RedDigRecoveryError("escape has no completed recovery")
        binding, report = completed[0]
        return binding.verify(report)

    effort = min(1.0, 0.2+plan.steps/1000)
    from .global_router import GlobalRouterError
    from .starter_only_runtime import starter_only_enabled
    if starter_only_enabled() and plan.steps:
        landing = replace(start, map_id=plan.anchor, at=plan.landing,
                          last_outside_map=plan.anchor, occupied=frozenset(), hazards=())
        try:
            outbound = router.world.plan_feasible_to_map(landing, plan.center, goal_at=(7, 3))
        except (RoutePlanningError, GlobalRouterError, ValueError):
            outbound = None
        if (outbound is not None and outbound.terminal_map == plan.center
                and len(outbound.steps) == plan.steps):
            effort = _starter_round_trip_effort(
                router.runtime, router.world, observation.raw, start, outbound, effort, 1000,
            )

    binding = ExecutableGoalBinding(
        binding_ref="pokemon.red:recovery:dig:"+canonical_sha256({
            "anchor":plan.anchor, "landing":list(plan.landing), "center":plan.center,
        }), kind=GoalKind.RESTORE_TEAM, estimated_effort=effort,
        estimated_risk=0.05, execute=execute, verify=verify,
    )
    return GoalBindingSet(
        tuple(o for o in bindings.opportunities if o.kind is not GoalKind.RESTORE_TEAM)
        +(binding.opportunity,),
        tuple(b for b in bindings.bindings if b.kind is not GoalKind.RESTORE_TEAM)+(binding,),
    )
