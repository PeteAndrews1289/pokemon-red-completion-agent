"""Opt-in finite trainer income for an otherwise unaffordable ball reserve.

One semantic RESUPPLY option earns funds through an ordinary trainer. It does
not pretend balls were purchased, choose a model action, or fit a support label.
Existing route/battle skills own controls; a fresh verifier owns success.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from hashlib import sha256
from typing import TYPE_CHECKING, TypedDict

from .battle_runtime import DEFAULT_BATTLE_RUNTIME_TIMING
from .gen1_route_runtime import Gen1TraversalObserver, Gen1WildFleeHandler
from .gen1_trainer_parties import trainer_party_quote
from .gen1_trainer_sight import (
    Gen1TrainerSightProjector,
    TrainerFacing,
    static_trainer_sight_zones,
    trainer_headers,
    trainer_sight_zones,
)
from .gen1_traversal import map_object_events
from .global_router import MacroPath
from .goal_manager import GoalAvailability, GoalFailureReason, GoalKind
from .goal_manager_runtime import (
    ExecutableGoalBinding,
    GoalBindingSet,
    GoalExecutionReport,
    GoalVerification,
)
from .goal_resource_quote import GoalResourceQuote
from .observation import OverworldMovementMode, PokemonRedStateReader, event_flag_is_set
from .provenance import canonical_sha256
from .red_capture_lead import RedCaptureLeadError, plan_capture_lead
from .red_capture_preparation import prepare_capture_escort
from .red_dual_capability_curriculum_runtime import dependency_specimen_ledger
from .red_goal_manager import RedGoalObservation
from .red_goal_skills import (
    _POKEMON_CENTER_MAPS,
    RedCenterRestoreGoalProvider,
    RedMartResupplyGoalProvider,
    _raw_party_fully_restored,
    prepare_center_departure,
)
from .red_pc_storage import ActionExecutor, RedPCStorageError, face_pc_boundary
from .red_regional_trainer_funding import (
    funding_scope,
    regional_trainer_funding_candidates,
)
from .red_routed_recovery import RecoveryRouteInterruptionHandler
from .red_trainer_funding import TrainerFundingCandidate, local_trainer_funding_candidates
from .route_executor import InterruptionReceipt, execute_route
from .route_plan import RoutePlan, RoutePlanningError

if TYPE_CHECKING:
    from .red_funding_fly import FundingFlyCandidate
    from .red_resource_goal_router import RedResourceGoalRouter
    from .red_trainer_funding_battle import TrainerFundingBattleReceipt
    from .strategic_navigation_scenario_runtime import StrategicScenarioRouteWorld


class _StoryIncomeRecoveryOptions(TypedDict, total=False):
    story_income_recovery: bool


class RedTrainerFundingError(RuntimeError):
    """A trainer income opportunity or its retained state is no longer valid."""


def _funding_approach_terminal_valid(runtime, current, money, bag, species, ledger, event, events):
    raw = current.raw
    return (
        raw.battle_state == 0
        and current.input_ready
        and not runtime.emulator.pressed_buttons
        and not runtime.reader.read_bottom_dialogue_box_visible()
        and runtime.reader.read_pending_trainer_battle_identity() is None
        and not runtime.reader.trainer_engagement_active()
        and raw.player_money == money
        and raw.bag_items == bag
        and tuple(raw.party_species_ids or ()) == species
        and bool(raw.party_hp)
        and all(hp > 0 for hp in raw.party_hp)
        and raw.event_flags == events
        and events is not None
        and not event_flag_is_set(raw.event_flags, event)
        and dependency_specimen_ledger(current.collection_observation) == ledger
    )


def _funding_evolution_ledger(guard, start, won, species, ledger):
    """Return the post-battle ledger, admitting only verified level evolutions.

    Unchanged party species keep the exact original ledger. A changed party is
    accepted only through the cartridge level-evolution guard taken at battle
    start, with every specimen outside the party unchanged. Otherwise None.
    """
    from collections import Counter

    from .collection import CollectionLocation

    after = tuple(won.raw.party_species_ids or ())
    current = dependency_specimen_ledger(won.collection_observation)
    if after == species:
        return current if current == ledger else None
    if (
        guard is None
        or start is None
        or tuple(start.raw.party_species_ids or ()) != species
        or dependency_specimen_ledger(start.collection_observation) != ledger
        or len(after) != len(species)
        or not guard.matches(start.raw, won.raw)
    ):
        return None

    def outside_party(observation):
        return Counter(
            s.species_ref
            for s in observation.specimens
            if s.location is not CollectionLocation.PARTY
        )

    party_specimens = sum(
        1 for s in won.collection_observation.specimens if s.location is CollectionLocation.PARTY
    )
    if (
        outside_party(start.collection_observation) != outside_party(won.collection_observation)
        or party_specimens != len(after)
    ):
        return None
    return current


def _restore_funding_party(router):
    """Compose legal native escape, live ground/Surf routing and the existing nurse."""
    from functools import partial

    from .red_resource_goal_router import collection_field_capabilities
    from .red_training_ground_route import RedVermilionGroundTransition

    runtime = router.runtime
    reader = runtime.reader

    def quote_return():
        world = router.world.with_current_blocks(reader.read_current_map_blocks())
        traversal = Gen1TraversalObserver(
            reader,
            Gen1TrainerSightProjector(world.rom, reader, full_event_offsets=True),
            capability_projector=partial(
                collection_field_capabilities,
                runtime.emulator,
                allow_cut=True,
                allow_surf=runtime.trainer_funding_surf,
            ),
        )
        start = traversal.observe()
        routes = []
        for center in sorted(_POKEMON_CENTER_MAPS):
            try:
                plan = world.plan_feasible_to_map(start, int(center), goal_at=(3, 3))
            except RoutePlanningError:
                continue
            routes.append(plan)
        return world, start, routes

    world, start, routes = quote_return()
    escape_receipt = None
    if not routes:
        from .red_dig_recovery import execute_dig_escape, plan_dig_escape

        escape = plan_dig_escape(world, reader, reader.read(), start)
        if escape is not None:
            # One existing, revalidated escape preserves the earned reward and
            # damaged roster. Replan from its actual landing; never invent a
            # Center, healing result, transport capability or second escape.
            escape_receipt = execute_dig_escape(
                world, reader, runtime.emulator, router.actions, escape
            )
            world, start, routes = quote_return()
    if not routes:
        raise RedTrainerFundingError("earned funding has no legal native Center return")
    route = min(routes, key=lambda plan: (len(plan.steps), plan.terminal_map))
    transition = RedVermilionGroundTransition(
        rom=world.rom,
        route_world=world,
        full_event_offsets=True,
        observe_terrain=True,
        allow_surf=runtime.trainer_funding_surf,
        maximum_scripted_dialogues=4,
        destination_map=route.terminal_map,
        destination_at=(3, 3),
    )
    transition(router.actions, reader, runtime.emulator)
    offer = RedCenterRestoreGoalProvider(
        router.actions,
        reader,
        runtime.emulator,
        runtime.adapter,
        require_full_pp_restore=True,
    ).offer(runtime.adapter.observe())
    if offer.binding is None:
        raise RedTrainerFundingError("earned funding return lacks a full-PP nurse offer")
    sink = getattr(runtime, "trainer_funding_event_sink", None)
    if sink is not None:
        sink(
            {
                "phase": "funding_return",
                "event": "nurse_started",
                "center_map_id": route.terminal_map,
            }
        )
    recorded_restore = getattr(router.actions, "execute_restoration", None)
    report = (
        recorded_restore(offer.binding) if callable(recorded_restore) else offer.binding.execute()
    )
    if offer.binding.verify(report) != GoalVerification.succeeded():
        raise RedTrainerFundingError("earned funding nurse return did not verify")
    runtime.adapter.party_guard.verify()
    final = reader.read()
    if (
        not _raw_party_fully_restored(final)
        or (final.map_id, final.player_y, final.player_x) != (route.terminal_map, 3, 3)
        or final.battle_state
        or not reader.read_input_readiness().ready
        or runtime.emulator.pressed_buttons
    ):
        raise RedTrainerFundingError("earned funding return is not a restored safe terminal")
    if sink is not None:
        sink(
            {
                "phase": "funding_return",
                "event": "nurse_verified",
                "center_map_id": route.terminal_map,
                "whole_party_restore": True,
            }
        )
    return {
        "center_map_id": route.terminal_map,
        "whole_party_restore": True,
        "nurse_evidence": dict(report.evidence),
        "ground_surf_return": True,
        **({"dig_escape": escape_receipt} if escape_receipt is not None else {}),
    }


def _execute_recorded_route(router, label, plan, *args, **kwargs):
    """Retain exact planned/acknowledged hops, including failed prefixes."""
    sink = getattr(router.runtime, "trainer_funding_event_sink", None)
    if sink is not None:
        sink(
            {
                "phase": label,
                "event": "route_started",
                "steps": [asdict(step) for step in plan.steps],
            }
        )
    try:
        report = execute_route(plan, *args, **kwargs)
    except BaseException as error:
        if sink is not None:
            failure = getattr(error, "failure", None)
            sink(
                {
                    "phase": label,
                    "event": "route_failed",
                    "error": str(error),
                    "acknowledged_steps": [asdict(r.step) for r in failure.executed_steps]
                    if failure is not None
                    else [],
                    "movement_requests": failure.movement_requests if failure is not None else None,
                }
            )
        raise
    if sink is not None:
        from .route_evidence import public_route_execution

        sink({"phase": label, "event": "route_finished", "report": public_route_execution(report)})
    return report


def _face_trainer_boundary(
    actions: ActionExecutor,
    reader: PokemonRedStateReader,
    direction: str,
    *,
    route_name: str = "ordinary trainer funding facing",
) -> InterruptionReceipt | None:
    """Face an adjacent trainer, settling one wild encounter caused by the turn.

    Gen I may roll a grass encounter while a blocked directional input merely
    turns the player toward an occupied trainer tile.  The walking route has
    already ended at that point, so its interruption handler cannot own this
    final input. Preserve the exact interaction square and flee once through the
    ordinary bounded mechanic. The encounter can precede the facing update; in
    that case finish the same blocked turn once, without tolerating displacement.
    """

    before = reader.read()
    try:
        face_pc_boundary(actions, reader, direction)
    except RedPCStorageError as error:
        interruption = Gen1TraversalObserver(reader).observe()
        if (
            interruption.interruption != "wild_battle"
            or interruption.map_id != before.map_id
            or interruption.at != (before.player_y, before.player_x)
        ):
            raise RedTrainerFundingError(
                "trainer facing failed outside an unchanged wild interruption"
            ) from error
        receipt = Gen1WildFleeHandler(
            actions,
            reader,
            maximum_flees=1,
            stabilization_frames=180,
            route_name=route_name,
        ).handle(interruption)
        after = reader.read()
        if (
            receipt.kind != "wild_battle"
            or receipt.resumed_map != before.map_id
            or receipt.resumed_at != (before.player_y, before.player_x)
            or (after.map_id, after.player_y, after.player_x)
            != (before.map_id, before.player_y, before.player_x)
            or after.battle_state != 0
            or not reader.read_input_readiness().ready
            or reader.read_bottom_dialogue_box_visible()
        ):
            raise RedTrainerFundingError(
                "wild interruption did not restore the trainer interaction boundary"
            ) from error
        if reader.read_player_facing() != direction:
            # No broad retry: one verified wild return can leave the original
            # turn unconsumed. The same strict helper must now finish it; another
            # interruption, displacement or unsettled state is still an error.
            face_pc_boundary(actions, reader, direction)
        after = reader.read()
        if (
            (after.map_id, after.player_y, after.player_x)
            != (before.map_id, before.player_y, before.player_x)
            or after.battle_state != 0
            or not reader.read_input_readiness().ready
            or reader.read_bottom_dialogue_box_visible()
            or reader.read_player_facing() != direction
        ):
            raise RedTrainerFundingError(
                "trainer facing retry lost the verified boundary"
            ) from error
        return receipt
    return None


def _funding_flights_enabled(router: RedResourceGoalRouter) -> bool:
    return getattr(router, "regional_trainer_funding", False) and any(
        spec.kind is GoalKind.RESUPPLY and spec.parameters.get("funding_fly_transport") is True
        for spec in router.runtime.profile.providers
    )


def _execute_funding_flight(
    router: RedResourceGoalRouter,
    selected: FundingFlyCandidate,
) -> None:
    """Recheck a frozen destination, then verify its landing before any onward walk."""
    from .actions import MacroAction, MacroActionKind
    from .gen1_field_moves import Gen1FieldMovePort
    from .goal_manager_composition_qualification import HardCompositionActionLimiter
    from .observation import RED_FLY_TOWN_NAMES, OverworldMovementMode
    from .red_funding_fly import funding_fly_candidates

    if selected not in funding_fly_candidates(router):
        raise RedTrainerFundingError("funding flight quote changed before input")
    if selected.departure is not None:
        from dataclasses import replace

        from .red_resource_goal_router import _ROUTE_LIMITS

        departure = selected.departure
        report = _execute_recorded_route(
            router,
            "indoor_departure",
            departure,
            router.actions,
            Gen1TraversalObserver(router.runtime.reader),
            limits=_ROUTE_LIMITS,
            interruption_handler=Gen1WildFleeHandler(
                router.actions,
                router.runtime.reader,
                maximum_flees=8,
                stabilization_frames=180,
                route_name="funding indoor departure",
            ),
        )
        raw = router.runtime.reader.read()
        if (
            not report.passed
            or raw.battle_state != 0
            or (raw.map_id, raw.player_y, raw.player_x)
            != (departure.terminal_map, *departure.terminal_at)
        ):
            raise RedTrainerFundingError(
                "funding indoor departure did not reach its observed outside"
            )
        # Rebind from the real outdoor state before executing any flight.
        selected = replace(selected, departure=None)
        if selected not in funding_fly_candidates(router):
            raise RedTrainerFundingError("funding flight changed after indoor departure")
    actions = HardCompositionActionLimiter(
        router.actions,
        maximum_actions_per_decision=min(256, router.maximum_controller_actions),
        maximum_episode_actions=min(256, router.maximum_controller_actions),
    )
    runtime = router.runtime
    port = Gen1FieldMovePort(actions, runtime.reader, runtime.emulator)
    port.execute(
        MacroAction(
            MacroActionKind.FIELD_MOVE,
            "fly:" + RED_FLY_TOWN_NAMES[selected.town].lower().replace(" ", "_"),
        )
    )
    current = runtime.adapter.observe()
    if (
        len(port.fly_receipts) != 1
        or not current.input_ready
        or current.raw.battle_state != 0
        or (current.raw.map_id, current.raw.player_y, current.raw.player_x)
        != (selected.town, *selected.landing)
        or runtime.reader.read_overworld_movement_mode() is not OverworldMovementMode.WALKING
        or runtime.reader.read_bottom_dialogue_box_visible()
        or runtime.reader.read_pending_trainer_battle_identity() is not None
    ):
        raise RedTrainerFundingError("funding Fly landing differs; no onward route permitted")


def active_trainer_funding_candidate(
    rom: bytes, reader: PokemonRedStateReader
) -> TrainerFundingCandidate:
    """Identify an already-active ordinary battle for zero-label failure recovery.

    This does not advertise a new player goal or move out of a trainer sight lane.
    Only a unique adjacent cartridge trainer matching stable combat identity fits.
    """
    raw = reader.read()
    if raw.battle_state != 2 or raw.map_id is None or raw.player_y is None or raw.player_x is None:
        raise RedTrainerFundingError("funding recovery requires an active trainer battle")
    opponent, trainer_class, trainer_set = reader.read_active_trainer_identity()
    if opponent != trainer_class + 200 or trainer_set <= 0:
        raise RedTrainerFundingError("active trainer identity is inconsistent")
    facing = TrainerFacing(reader.read_player_facing())
    dy, dx = facing.delta
    at = (raw.player_y, raw.player_x)
    zones = trainer_sight_zones(
        trainer_headers(rom, {raw.map_id}, full_event_offsets=True),
        map_object_events(rom, {raw.map_id}),
        raw,
        reader.read_current_map_objects(),
    )
    matches = tuple(
        z
        for z in zones
        if z.visible
        and not z.defeated
        and (z.trainer_class, z.trainer_set) == (opponent, trainer_set)
        and z.at == (at[0] + dy, at[1] + dx)
    )
    if len(matches) != 1:
        raise RedTrainerFundingError("active trainer has no unique adjacent cartridge binding")
    return TrainerFundingCandidate(
        matches[0],
        (
            trainer_party_quote(rom, opponent, trainer_set, allow_final_class=True)
            if opponent == 247
            else trainer_party_quote(rom, opponent, trainer_set)
        ),
        RoutePlan(MacroPath((raw.map_id,), ()), at, None, (), None, at, None),
        facing,
    )


def _candidates(
    router: RedResourceGoalRouter,
    *,
    world: StrategicScenarioRouteWorld | None = None,
    required_interaction_at: tuple[int, int] | None = None,
) -> tuple[TrainerFundingCandidate, ...]:
    observed = world is None and getattr(router, "observed_trainer_funding", False)
    world = router.world if world is None else world
    reader, rom = router.runtime.reader, router.world.rom
    raw = reader.read()
    if raw.map_id is None:
        return ()
    regional = getattr(router, "regional_trainer_funding", False)
    headers = trainer_headers(rom, {raw.map_id}, full_event_offsets=regional)
    zones = trainer_sight_zones(
        headers,
        map_object_events(rom, {raw.map_id}),
        raw,
        reader.read_current_map_objects(),
    )
    if regional and len(zones) != len(headers):
        # Liberation can hide otherwise undefeated Rocket objects. They are
        # not earning candidates and must not poison independent collection
        # offers. Only native toggle evidence accounts for a missing header;
        # an uninitialized, absent or merely off-screen record still fails.
        hidden = reader.read_hidden_current_sprite_indices()
        expected = {header.sprite_index for header in headers}
        present = {zone.sprite_index for zone in zones}
        if present != expected - hidden or present & hidden:
            raise RedTrainerFundingError("regional funding lacks a complete live trainer inventory")
    pending = reader.read_pending_trainer_battle_identity()
    if pending is not None and router.trainer_pending_recovery:
        # Talking turns the trainer toward the player, so the retained square
        # is now inside its sight lane. Do not route out/re-enter or clear that
        # hazard: recover only the exact already-armed adjacent interaction.
        if raw.player_y is None or raw.player_x is None:
            return ()
        at = (raw.player_y, raw.player_x)
        facing = TrainerFacing(reader.read_player_facing())
        dy, dx = facing.delta
        matches = tuple(
            zone
            for zone in zones
            if (zone.trainer_class, zone.trainer_set) == pending
            and zone.visible
            and not zone.defeated
            and zone.at == (at[0] + dy, at[1] + dx)
        )
        if len(matches) != 1:
            return ()
        return (
            TrainerFundingCandidate(
                matches[0],
                trainer_party_quote(rom, *pending),
                RoutePlan(MacroPath((raw.map_id,), ()), at, None, (), None, at, None),
                facing,
            ),
        )
    start = Gen1TraversalObserver(
        reader, Gen1TrainerSightProjector(rom, reader, full_event_offsets=regional)
    ).observe()
    if getattr(router.runtime, "trainer_funding_surf", False) is True:
        from dataclasses import replace

        from .red_resource_goal_router import collection_field_capabilities

        start = replace(
            start,
            capabilities=start.capabilities
            | collection_field_capabilities(
                router.runtime.emulator,
                raw,
                allow_cut=False,
                allow_surf=True,
            ),
        )
    if observed:
        blocks = reader.read_current_map_blocks()
        if (
            blocks.map_id != raw.map_id
            or start.map_id != raw.map_id
            or start.at != (raw.player_y, raw.player_x)
            or not start.ready
            or start.interruption is not None
        ):
            raise RedTrainerFundingError("observed funding menu does not match active field")
        world = world.with_current_blocks(blocks)
        if reader.read() != raw or reader.read_current_map_blocks() != blocks:
            raise RedTrainerFundingError("funding menu state changed during terrain projection")
    if regional:
        if raw.event_flags is None:
            return ()
        indoor_exit = (
            start.last_outside_map
            if _indoor_funding_enabled(router) and raw.map_id in _POKEMON_CENTER_MAPS
            else None
        )
        if indoor_exit is None:
            from .red_declared_funding_departure import declared_mart_funding_exit

            indoor_exit = declared_mart_funding_exit(router.runtime.profile, start)
        gate_transit = getattr(router, "funding_gate_transit", None)
        maps = funding_scope(
            world.macro_graph, start, indoor_exit_map=indoor_exit, gate_transit=gate_transit
        )
        for map_id in sorted(maps - {raw.map_id}):
            zones += static_trainer_sight_zones(
                trainer_headers(rom, {map_id}, full_event_offsets=True),
                map_object_events(rom, {map_id}),
                raw.event_flags,
            )
        return regional_trainer_funding_candidates(
            rom,
            world,
            start,
            zones,
            inventoried_maps=maps,
            allow_ledges=getattr(router.runtime, "trainer_funding_ledges", False),
            allow_surf=getattr(router.runtime, "trainer_funding_surf", False),
            indoor_exit_map=indoor_exit,
            gate_transit=gate_transit,
            static_blockers=(
                {m: world.object_blockers[m] for m in maps}
                if _funding_flights_enabled(router) or gate_transit is not None
                else None
            ),
            required_interaction_at=required_interaction_at,
        )
    return local_trainer_funding_candidates(
        rom,
        world,
        start,
        zones,
        allow_ledges=getattr(router.runtime, "trainer_funding_ledges", False),
    )


def _indoor_funding_enabled(router: RedResourceGoalRouter) -> bool:
    return any(
        spec.kind is GoalKind.RESUPPLY and spec.parameters.get("indoor_funding_departure") is True
        for spec in router.runtime.profile.providers
    )


def _observed_funding_target(
    router: RedResourceGoalRouter,
    target: TrainerFundingCandidate,
) -> TrainerFundingCandidate:
    """Requalify the same quoted trainer before input, keeping old menus stable."""
    reader = router.runtime.reader
    before = reader.read()
    blocks = reader.read_current_map_blocks()
    if before.map_id != blocks.map_id or before.battle_state != 0:
        raise RedTrainerFundingError("funding terrain does not match the active field")
    world = router.world.with_current_blocks(blocks)
    candidates = _candidates(router, world=world)
    if reader.read() != before or reader.read_current_map_blocks() != blocks:
        raise RedTrainerFundingError("funding observation changed during route qualification")
    matches = tuple(
        candidate
        for candidate in candidates
        if candidate.trainer == target.trainer and candidate.quote == target.quote
    )
    if len(matches) != 1:
        raise RedTrainerFundingError("quoted trainer has no unique observed-terrain approach")
    return matches[0]


def _funding_approach_replanner(router, target):
    """Refresh a bounded approach to the SAME quoted trainer and interaction.

    Use the existing route executor's live-blocker recovery. Do not substitute
    a trainer, expand the inventoried funding corridor, or enable new actions.
    Visibility/facing can change as the player approaches; native cartridge
    identity, position, reward, endpoint and interaction direction cannot.
    """
    from .local_router import without_coordinates

    def identity(trainer):
        return (
            trainer.map_id,
            trainer.sprite_index,
            trainer.trainer_class,
            trainer.trainer_set,
            trainer.event_flag,
            trainer.at,
        )

    def replan(request):
        if (request.goal_map, request.goal_at) != (
            target.trainer.map_id,
            target.approach.terminal_at,
        ):
            raise RedTrainerFundingError("funding replan changed its quoted interaction")
        raw = router.runtime.reader.read()
        if (raw.map_id, raw.player_y, raw.player_x) != (
            request.current.map_id,
            *request.current.at,
        ):
            raise RedTrainerFundingError("funding replan no longer matches live position")
        world = router.world.with_current_observation(router.runtime.reader)
        world = replace(
            world,
            local_graphs={
                m: without_coordinates(graph, request.blocked.get(m, frozenset()))
                for m, graph in world.local_graphs.items()
            },
        )
        matches = tuple(
            candidate
            for candidate in _candidates(
                router,
                world=world,
                required_interaction_at=request.goal_at,
            )
            if identity(candidate.trainer) == identity(target.trainer)
            and candidate.quote == target.quote
            and candidate.interaction_facing == target.interaction_facing
        )
        if len(matches) != 1:
            raise RoutePlanningError("same quoted trainer has no bounded live detour")
        return matches[0].approach

    return replan


def bind_local_trainer_funding(
    router: RedResourceGoalRouter,
    bindings: GoalBindingSet,
    observation: RedGoalObservation,
) -> GoalBindingSet:
    """Retain purchases; an explicit reserve mode may add a separate earning offer."""
    from .red_learned_trainer import (
        FROZEN_K_SHA256,
        K_QUALIFICATION_SHA256,
        FrozenTrainerBattler,
        qualified_party_limit,
    )

    owner = getattr(router.runtime.trainer_battle_runner, "__self__", None)
    recovery = getattr(router.runtime, "trainer_funding_recovery", False)
    if type(recovery) is not bool:
        raise RedTrainerFundingError("funding recovery opt-in must be boolean")
    if recovery and (
        not isinstance(owner, FrozenTrainerBattler)
        or owner.model_sha256 != FROZEN_K_SHA256
        or owner.qualification_sha256 != K_QUALIFICATION_SHA256
        or router.runtime.trainer_battle_model_sha256 != owner.model_sha256
        or router.runtime.trainer_battle_qualification_sha256 != owner.qualification_sha256
    ):
        return bindings
    if isinstance(owner, FrozenTrainerBattler):
        try:
            owner.require_funding_scope()
        except ValueError:
            # Do not travel into a trainer battle the bound actor cannot own.
            return bindings

    variants = any(
        s.kind is GoalKind.RESUPPLY and s.parameters.get("resource_choice_variants") is True
        for s in router.runtime.profile.providers
    )
    composable_income = any(
        s.kind is GoalKind.RESUPPLY and s.parameters.get("composable_trainer_funding") is True
        for s in router.runtime.profile.providers
    )
    purchases = tuple(b for b in bindings.bindings if b.kind is GoalKind.RESUPPLY)
    if bindings.allow_resource_variants or (purchases and not variants):
        return bindings
    if purchases and (
        len(purchases) != 1
        or purchases[0].resource_quote is None
        or purchases[0].resource_quote.purchase_cost <= 0
        or purchases[0].resource_quote.expected_income != 0
    ):
        return bindings
    if not any(s.kind is GoalKind.RESUPPLY for s in router.runtime.profile.providers):
        return bindings
    if not any(o.kind is GoalKind.RESUPPLY for o in bindings.opportunities):
        return bindings
    provider = router.runtime.provider_for(GoalKind.RESUPPLY, router.actions)
    raw = observation.raw
    target_cash = getattr(router, "trainer_funding_target_cash", None)
    if target_cash is not None and (type(target_cash) is not int or target_cash < 0):
        raise RedTrainerFundingError("trainer funding target cash differs")
    if (
        not isinstance(provider, RedMartResupplyGoalProvider)
        or not provider.affordable_ball_purchase
        or raw.battle_state != 0
        or not observation.input_ready
        or raw.player_money is None
        or raw.player_money < 0
        or raw.event_flags is None
        or raw.bag_items is None
        or not raw.party_hp
        or len(raw.party_hp) != observation.party.size
        or any(hp <= 0 for hp in raw.party_hp)
        or (
            router.runtime.trainer_battle_runner is not None
            and not 1
            <= observation.party.size
            <= qualified_party_limit(
                router.runtime.trainer_battle_model_sha256,
                getattr(router.runtime, "trainer_battle_qualification_sha256", None),
            )
        )
    ):
        return bindings
    proactive_shortfall = target_cash is not None and raw.player_money < target_cash
    if variants:
        from .red_capture_funding_budget import red_capture_funding_budget

        reserve = getattr(router, "capture_reserve", None)
        if reserve is not None:
            from .red_capture_readiness import capture_reserve_purchase

            # Exact-reserve buying and income must answer the same deficit.
            # Keep the original provider for trainer execution/quotes; never
            # make the legacy ten-ball reserve silently override this budget.
            _, reserve_quote = capture_reserve_purchase(observation, reserve, provider)
            needed = min(reserve_quote["missing_quantity"], provider.purchases[0].quantity)
            shortfall = max(0, needed * provider.purchases[0].unit_price - raw.player_money)
        else:
            budget = red_capture_funding_budget(observation, provider)
            shortfall = 0 if budget is None else budget.shortfall
        if shortfall == 0 and not proactive_shortfall:
            return bindings
        if purchases:
            assert purchases[0].resource_quote is not None
            if purchases[0].resource_quote.available_funds != raw.player_money:
                return bindings
    elif raw.player_money >= provider.purchases[0].unit_price and not proactive_shortfall:
        return bindings
    try:
        escort = plan_capture_lead(observation.party)
    except RedCaptureLeadError:
        return bindings
    level = observation.party.members[escort.target_index].level
    pending_identity = (
        router.runtime.reader.read_pending_trainer_battle_identity()
        if router.trainer_pending_recovery
        else None
    )
    quoted: list[tuple[TrainerFundingCandidate, FundingFlyCandidate | None]] = [
        (candidate, None) for candidate in _candidates(router)
    ]
    if _funding_flights_enabled(router):
        from .red_funding_fly import funding_fly_candidates

        quoted.extend((flight.target, flight) for flight in funding_fly_candidates(router))

    preparations = {}

    def entry_level(candidate):
        if getattr(router.runtime, "trainer_funding_roster_preparation", False) is not True:
            return level
        from .red_trainer_party import RedTrainerPartyError, plan_trainer_party

        try:
            preparation = plan_trainer_party(observation.party, candidate.quote)
        except RedTrainerPartyError:
            return -1
        if pending_identity is not None and preparation.lead.requires_swap:
            return -1  # An already-armed encounter cannot prepare a new lead.
        preparations[(candidate.trainer.map_id, candidate.trainer.sprite_index)] = preparation
        return preparation.lead.target_member.level

    candidates = tuple(
        (c, flight)
        for c, flight in quoted
        if entry_level(c) >= max(m.level for m in c.quote.party) + 10
        # Finite trainer rewards may need to compose before even one ball is
        # affordable.  Requiring every individual payout to cross the shop
        # threshold creates a deadlock when several safe, undefeated trainers
        # collectively cover the shortfall.  The active reserve budget above
        # proves that income is needed; this guard requires each selected
        # battle to make irreversible positive progress toward it.
        and (
            composable_income
            or c.quote.expected_money_after(raw.player_money) >= provider.purchases[0].unit_price
        )
        and c.quote.expected_money_after(raw.player_money) > raw.player_money
        and (
            pending_identity is None
            or (
                pending_identity == (c.trainer.trainer_class, c.trainer.trainer_set)
                and not c.approach.steps
                and c.approach.terminal_at == (raw.player_y, raw.player_x)
                and escort.target_index == 0
                and router.runtime.reader.read_player_facing() == c.interaction_facing.value
            )
        )
    )
    if not candidates:
        return bindings
    # Skill-internal selection, not learned trainer selection. The model's
    # prospective choice is whether to pursue funding versus another goal.
    target, selected_flight = max(
        candidates,
        key=lambda pair: (
            pair[0].quote.expected_victory_money
            / (
                len(pair[0].approach.steps)
                + (
                    len(pair[1].departure.steps)
                    if pair[1] is not None and pair[1].departure is not None
                    else 0
                )
                + 10 * len(pair[0].quote.party)
                + (32 if pair[1] is not None else 0)
            )
        ),
    )
    runtime, actions = router.runtime, router.actions
    surf_transport = getattr(runtime, "trainer_funding_surf", False)
    gate_transit = getattr(router, "funding_gate_transit", None)
    preparation = preparations.get((target.trainer.map_id, target.trainer.sprite_index))
    ledger = dependency_specimen_ledger(observation.collection_observation)
    before_party, before_money, before_bag = observation.party, raw.player_money, raw.bag_items
    original_at = (raw.map_id, raw.player_y, raw.player_x)
    claimed = False
    completed_report: GoalExecutionReport | None = None
    completed_receipt: TrainerFundingBattleReceipt | None = None
    final_party_species: tuple[int, ...] = ()
    recovery_receipt = None
    approach_terminal = None

    def require_target(*, before_departure: bool = False) -> None:
        current = runtime.reader.read()
        t = target.trainer
        if (
            before_departure
            and getattr(router, "regional_trainer_funding", False)
            and current.map_id != t.map_id
        ):
            if current.event_flags is None:
                raise RedTrainerFundingError("remote trainer events are not observed")
            static = static_trainer_sight_zones(
                trainer_headers(router.world.rom, {t.map_id}, full_event_offsets=True),
                map_object_events(router.world.rom, {t.map_id}),
                current.event_flags,
            )
            if t not in static or t.defeated:
                raise RedTrainerFundingError("remote trainer quote changed before departure")
            if (
                trainer_party_quote(router.world.rom, t.trainer_class, t.trainer_set)
                != target.quote
            ):
                raise RedTrainerFundingError(
                    "remote trainer roster/reward changed before departure"
                )
            return
        if (
            current.map_id != t.map_id
            or current.event_flags is None
            or event_flag_is_set(current.event_flags, t.event_flag)
        ):
            raise RedTrainerFundingError("trainer map or defeated event changed before interaction")
        zones = trainer_sight_zones(
            # Fresh execution must check the real defeated bit even while old
            # checkpoint menus retain their historical decode. An aliased old
            # quote is rejected before input, never silently reinterpreted.
            trainer_headers(router.world.rom, {t.map_id}, full_event_offsets=True),
            map_object_events(router.world.rom, {t.map_id}),
            current,
            runtime.reader.read_current_map_objects(),
        )
        actual = next((z for z in zones if z.sprite_index == t.sprite_index), None)
        if actual is None or (
            actual.trainer_class,
            actual.trainer_set,
            actual.at,
            actual.event_flag,
            actual.defeated,
        ) != (t.trainer_class, t.trainer_set, t.at, t.event_flag, False):
            raise RedTrainerFundingError("trainer binding changed before interaction")
        if (
            current.player_y,
            current.player_x,
        ) == target.approach.terminal_at and not actual.visible:
            raise RedTrainerFundingError("trainer is not visible at interaction boundary")
        if (
            getattr(router, "regional_trainer_funding", False)
            and pending_identity is None
            and actual.active
            and (current.player_y, current.player_x) in actual.lane
        ):
            raise RedTrainerFundingError("trainer turned toward the reserved interaction boundary")
        if trainer_party_quote(router.world.rom, t.trainer_class, t.trainer_set) != target.quote:
            raise RedTrainerFundingError("trainer roster/reward changed before interaction")

    def execute() -> GoalExecutionReport:
        nonlocal claimed, completed_receipt, completed_report, final_party_species, target
        nonlocal recovery_receipt, approach_terminal, ledger
        if claimed:
            raise RedTrainerFundingError("trainer funding binding already consumed")
        claimed = True
        if getattr(router, "funding_gate_transit", None) != gate_transit:
            raise RedTrainerFundingError("funding gate transit changed before input")
        if getattr(runtime, "trainer_funding_surf", False) != surf_transport:
            raise RedTrainerFundingError("funding Surf scope changed before input")
        if getattr(runtime, "trainer_funding_recovery", False) != recovery:
            raise RedTrainerFundingError("funding recovery scope changed before input")
        if recovery and (
            getattr(runtime.trainer_battle_runner, "__self__", None) is not owner
            or runtime.trainer_battle_model_sha256 != FROZEN_K_SHA256
            or runtime.trainer_battle_qualification_sha256 != K_QUALIFICATION_SHA256
        ):
            raise RedTrainerFundingError("funding recovery actor changed before input")
        if isinstance(owner, FrozenTrainerBattler):
            owner.require_funding_scope()
        current = runtime.adapter.observe()
        if (
            current.party != before_party
            or current.raw.player_money != before_money
            or current.raw.bag_items != before_bag
            or (current.raw.map_id, current.raw.player_y, current.raw.player_x) != original_at
            or current.raw.battle_state != 0
            or not current.input_ready
            or dependency_specimen_ledger(current.collection_observation) != ledger
        ):
            raise RedTrainerFundingError("trainer funding origin changed before input")
        require_target(before_departure=True)
        action_start, frame_start = actions.actions_executed, runtime.emulator.frame_count
        if runtime.reader.read_pending_trainer_battle_identity() != pending_identity:
            raise RedTrainerFundingError("pending trainer transition changed before input")
        if pending_identity is None:
            if selected_flight is not None:
                _execute_funding_flight(router, selected_flight)
            target = _observed_funding_target(router, target)
            require_target(before_departure=True)
            if _indoor_funding_enabled(router):
                prepare_center_departure(actions, runtime.reader)
            if preparation is None:
                prepare_capture_escort(runtime, actions)
            else:
                from .red_trainer_party import prepare_trainer_lead

                prepare_trainer_lead(runtime, actions, preparation, current_quote=target.quote)
            if getattr(router, "regional_trainer_funding", False) and getattr(
                router, "observed_trainer_funding", False
            ):
                # Party/menu inputs advance walking NPCs after the first quote.
                target = _observed_funding_target(router, target)
        prepared_raw = runtime.reader.read()
        final_party_species = tuple(prepared_raw.party_species_ids or ())
        guard = RecoveryRouteInterruptionHandler(
            actions,
            runtime.reader,
            final_party_species,
            tuple(i for i, hp in enumerate(prepared_raw.party_hp or ()) if hp > 0),
            maximum_trainer_battles=0,
        )
        traversal = Gen1TraversalObserver(
            runtime.reader,
            Gen1TrainerSightProjector(
                router.world.rom,
                runtime.reader,
                full_event_offsets=getattr(router, "regional_trainer_funding", False),
            ),
        )
        from .route_executor import RouteActionPort

        route_actions: RouteActionPort = actions
        surf_actions = None
        if surf_transport:
            from functools import partial

            from .gen1_field_moves import Gen1FieldMovePort
            from .red_resource_goal_router import collection_field_capabilities

            traversal.capability_projector = partial(
                collection_field_capabilities,
                runtime.emulator,
                allow_cut=False,
                allow_surf=True,
            )
            surf_actions = Gen1FieldMovePort(actions, runtime.reader, runtime.emulator)
            route_actions = surf_actions
        from .red_funding_approach import BoundedFundingApproach, FundingApproachLimit
        from .red_resource_goal_router import _ROUTE_LIMITS

        route_result = None
        approach_handler = BoundedFundingApproach(
            Gen1WildFleeHandler(
                actions,
                runtime.reader,
                maximum_flees=8,
                stabilization_frames=180,
                route_name="ordinary trainer funding approach",
            ),
            runtime.reader,
            runtime.emulator,
            (target.trainer.map_id, *target.approach.terminal_at),
        )
        try:
            if target.approach.steps:
                route_result = _execute_recorded_route(
                    router,
                    "trainer_approach",
                    target.approach,
                    route_actions,
                    traversal,
                    limits=_ROUTE_LIMITS,
                    interruption_handler=approach_handler,
                    replanner=(
                        _funding_approach_replanner(router, target)
                        if getattr(router, "regional_trainer_funding", False)
                        and getattr(router, "observed_trainer_funding", False)
                        else None
                    ),
                )
                if not route_result.passed:
                    raise RedTrainerFundingError("trainer funding approach failed")
        except FundingApproachLimit as stopped:
            if (
                type(stopped) is not FundingApproachLimit
                or stopped.handler is not approach_handler
                or approach_handler.stop_receipt is not stopped.receipt
            ):
                raise
            guard._require_preserved_living_slots(runtime.reader.read())
            current = runtime.adapter.observe()
            if not _funding_approach_terminal_valid(
                runtime,
                current,
                before_money,
                before_bag,
                final_party_species,
                ledger,
                target.trainer.event_flag,
                raw.event_flags,
            ):
                raise RedTrainerFundingError(
                    "bounded funding approach did not preserve its terminal"
                ) from stopped
            approach_terminal = runtime.emulator.save_state_bytes()
            completed_report = GoalExecutionReport(
                actions.actions_executed - action_start,
                runtime.emulator.frame_count - frame_start,
                dict(
                    funding_approach_partial=dict(
                        schema="pokemon.red.funding-approach-partial.v1",
                        stop_reason="verified_flee_limit",
                        maximum_flees=8,
                        completed_flees=8,
                        trainer_attempted=False,
                        income_earned=0,
                        target_reached=False,
                        terminal_sha256=sha256(approach_terminal).hexdigest(),
                        terminal_map=current.raw.map_id,
                        terminal_at=[current.raw.player_y, current.raw.player_x],
                        last_escape=dict(stopped.receipt.details),
                    )
                ),
            )
            return completed_report
        guard._require_preserved_living_slots(runtime.reader.read())
        require_target()
        facing_interruption = None
        if pending_identity is None:
            facing_interruption = _face_trainer_boundary(
                actions, runtime.reader, target.interaction_facing.value
            )
            require_target()
        from .red_trainer_funding_battle import run_prepared_trainer_funding

        evolution_guard = battle_start = None
        if recovery:
            # A qualified recovery win can level a member into its cartridge
            # evolution. Admit only that observed level edge per retained
            # specimen; strict funding without recovery stays unchanged.
            from .red_trainer_evolution import RedTrainerEvolutionGuard

            battle_start = runtime.adapter.observe()
            evolution_guard = RedTrainerEvolutionGuard.from_rom(router.world.rom, runtime.emulator)
        receipt = run_prepared_trainer_funding(
            runtime.reader,
            actions,
            target=target,
            validate_target=require_target,
            move_slot_policy=guard._safe_trainer_move,
            timing=DEFAULT_BATTLE_RUNTIME_TIMING,
            battle_runner_override=runtime.trainer_battle_runner,
            preparation_evolution_guard=evolution_guard,
            **(
                _StoryIncomeRecoveryOptions(story_income_recovery=True)
                if recovery
                else _StoryIncomeRecoveryOptions()
            ),
        )
        completed_receipt = receipt
        if recovery:
            # Battle proof is separate from return proof. A failed return never
            # creates a completed funding report or rewrites the retained win.
            verify_party = getattr(getattr(runtime.adapter, "party_guard", None), "verify", None)
            if not callable(verify_party):
                raise RedTrainerFundingError("funding recovery requires its retained party guard")
            verify_party()
            won = runtime.adapter.observe()
            won_ledger = _funding_evolution_ledger(
                evolution_guard, battle_start, won, final_party_species, ledger
            )
            if won_ledger is None:
                raise RedTrainerFundingError("earned funding battle proof changed before return")
            evolved_species = tuple(won.raw.party_species_ids or ())
            if evolved_species != final_party_species:
                final_party_species, ledger = evolved_species, won_ledger
            if (
                won.raw.battle_state
                or won.raw.battle_result != 0
                or not won.input_ready
                or (won.raw.map_id, won.raw.player_y, won.raw.player_x)
                != (target.trainer.map_id, *target.approach.terminal_at)
                or not event_flag_is_set(won.raw.event_flags, target.trainer.event_flag)
                or won.raw.player_money
                != min(
                    999999, before_money + receipt.ordinary_victory_money + receipt.pay_day_money
                )
                or won.raw.bag_items != before_bag
                or tuple(won.raw.party_species_ids or ()) != final_party_species
                or dependency_specimen_ledger(won.collection_observation) != ledger
            ):
                raise RedTrainerFundingError("earned funding battle proof changed before return")
            sink = getattr(runtime, "trainer_funding_event_sink", None)
            if sink is not None:
                sink(
                    {
                        "phase": "trainer_funding",
                        "event": "battle_won",
                        "trainer": asdict(target.trainer),
                        "initial_money": receipt.initial_money,
                        "final_money": receipt.final_money,
                        "payout": receipt.payout,
                        "party_hp": list(won.raw.party_hp or ()),
                    }
                )
            recovery_receipt = _restore_funding_party(router)
        completed_report = GoalExecutionReport(
            actions.actions_executed - action_start,
            runtime.emulator.frame_count - frame_start,
            {
                "trainer_funding": {
                    "map_id": target.trainer.map_id,
                    "sprite_index": target.trainer.sprite_index,
                    "event_flag": target.trainer.event_flag,
                    "quote": asdict(target.quote),
                    "initial_money": receipt.initial_money,
                    "final_money": receipt.final_money,
                    "payout": receipt.payout,
                    "ordinary_victory_money": receipt.ordinary_victory_money,
                    "pay_day_money": receipt.pay_day_money,
                    "actor_terminal_handoff": receipt.actor_terminal_handoff,
                },
                "finite_income": True,
                "funding_approach_replans": [
                    asdict(receipt) for receipt in getattr(route_result, "replans", ())
                ],
                **(
                    {"funding_recovery": recovery_receipt, "whole_party_restore": True}
                    if recovery
                    else {}
                ),
                **(
                    {"party_preparation": preparation.public_dict()}
                    if preparation is not None
                    else {}
                ),
                "battle_authority": (
                    "frozen_learned_trainer"
                    if runtime.trainer_battle_runner is not None
                    else "existing_heuristic_controller"
                ),
                "battle_model_sha256": runtime.trainer_battle_model_sha256,
                "battle_qualification_sha256": getattr(
                    runtime, "trainer_battle_qualification_sha256", None
                ),
                "balls_purchased": 0,
                **(
                    {
                        "funding_transport_surf": True,
                        "funding_verified_surfs": len(surf_actions.receipts),
                    }
                    if surf_actions is not None
                    else {}
                ),
                **(
                    {"funding_transport": {"verified_flights": 1}}
                    if selected_flight is not None
                    else {}
                ),
                **(
                    {
                        "funding_facing_interruption": {
                            "kind": facing_interruption.kind,
                            "resumed_map": facing_interruption.resumed_map,
                            "resumed_at": list(facing_interruption.resumed_at),
                            "details": dict(facing_interruption.details),
                        }
                    }
                    if facing_interruption is not None
                    else {}
                ),
            },
        )
        return completed_report

    def verify(report: GoalExecutionReport) -> GoalVerification:
        current = runtime.adapter.observe()
        final = current.raw
        if approach_terminal is not None:
            if (
                report is completed_report
                and runtime.emulator.save_state_bytes() == approach_terminal
                and _funding_approach_terminal_valid(
                    runtime,
                    current,
                    before_money,
                    before_bag,
                    final_party_species,
                    ledger,
                    target.trainer.event_flag,
                    raw.event_flags,
                )
            ):
                return GoalVerification.failed(GoalFailureReason.EXECUTION_BUDGET_EXHAUSTED)
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        t = target.trainer
        quote = trainer_party_quote(router.world.rom, t.trainer_class, t.trainer_set)
        if (
            completed_report is None
            or completed_receipt is None
            or report is not completed_report
            or quote != target.quote
            or final.battle_state != 0
            # Win is proved before recovery. A legal return can subsequently
            # flee a wild encounter, replacing the volatile last-battle result.
            # Strict no-return funding still requires the retained victory.
            or (
                final.battle_result != 0
                and not (recovery_receipt is not None and final.battle_result == 2)
            )
            or not current.input_ready
            or (
                surf_transport
                and runtime.reader.read_overworld_movement_mode()
                is not OverworldMovementMode.WALKING
            )
            or runtime.reader.read_bottom_dialogue_box_visible()
            or (final.map_id, final.player_y, final.player_x)
            != (
                (recovery_receipt["center_map_id"], 3, 3)
                if recovery_receipt is not None
                else (t.map_id, *target.approach.terminal_at)
            )
            or (
                recovery
                and (
                    recovery_receipt is None
                    or not _raw_party_fully_restored(final)
                    or runtime.emulator.pressed_buttons
                )
            )
            or not event_flag_is_set(final.event_flags, t.event_flag)
            or final.player_money
            != min(
                999999,
                before_money
                + completed_receipt.ordinary_victory_money
                + completed_receipt.pay_day_money,
            )
            or final.bag_items != before_bag
            or tuple(final.party_species_ids or ()) != final_party_species
            or not final.party_hp
            or len(final.party_hp) != len(final_party_species)
            or any(hp <= 0 for hp in final.party_hp)
            or dependency_specimen_ledger(current.collection_observation) != ledger
        ):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()

    binding = ExecutableGoalBinding(
        binding_ref="red-trainer-funding:"
        + canonical_sha256(
            {
                "map": target.trainer.map_id,
                "event": target.trainer.event_flag,
                "money": before_money,
                "quote": asdict(target.quote),
                "origin": original_at,
                **({"surf_transport": True} if surf_transport else {}),
                **({"recovery_contract": "qualified-k-income-nurse-v1"} if recovery else {}),
                **(
                    {"gate_transit": gate_transit.private_dict()}
                    if gate_transit is not None
                    else {}
                ),
                **(
                    {"party_preparation": preparation.public_dict()}
                    if preparation is not None
                    else {}
                ),
                **(
                    {"battle_model_sha256": runtime.trainer_battle_model_sha256}
                    if runtime.trainer_battle_model_sha256 is not None
                    else {}
                ),
                **(
                    {
                        "fly_town": selected_flight.town,
                        "fly_landing": selected_flight.landing,
                        "indoor_departure": selected_flight.departure is not None,
                    }
                    if selected_flight is not None
                    else {}
                ),
            }
        ),
        kind=GoalKind.RESUPPLY,
        resource_quote=GoalResourceQuote(
            before_money,
            0,
            (),
            expected_income=target.quote.expected_money_after(before_money) - before_money,
        ),
        estimated_effort=min(
            1.0,
            0.15
            + (
                len(target.approach.steps)
                + 20 * sum(s.kind == "water_entry" for s in target.approach.steps)
                if surf_transport
                else len(target.approach.steps)
            )
            / 256
            + (0.2 if selected_flight is not None else 0),
        ),
        estimated_risk=0.15,
        execute=execute,
        verify=verify,
    )
    return GoalBindingSet(
        (
            tuple(
                o
                for o in bindings.opportunities
                if o.kind is not GoalKind.RESUPPLY or o.availability is GoalAvailability.AVAILABLE
            )
            + (binding.opportunity,)
        )
        if purchases
        else tuple(
            binding.opportunity if o.kind is GoalKind.RESUPPLY else o
            for o in bindings.opportunities
        ),
        (*bindings.bindings, binding),
        allow_resource_variants=bool(purchases),
    )
