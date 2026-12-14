"""Separate a model-selected story destination from preparation and gym combat."""

from dataclasses import replace
from hashlib import sha256

from .gen1_field_moves import surf_permission
from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_sight import Gen1TrainerSightProjector
from .gen1_traversal import cut_capabilities, surf_capabilities
from .global_router import GlobalRouterError, find_macro_path
from .goal_manager import GoalFailureReason, GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .observation import EventFlag, ItemId, MapId, event_flag_is_set, semantic_facts
from .player_option_story_unit import OptionStoryUnit, planned_route_quote
from .provenance import canonical_sha256
from .red_player_cash_exposure import certified_cash_safe_transition
from .red_player_field_goals import _field_ready
from .red_player_lesson import capture_player_lesson_snapshot
from .red_story_map_frontier import story_frontier_target
from .route_plan import RoutePlanningError

# Adapter identities only. Neither names nor locations enter policy features.
DESTINATIONS = {
    "reach_pewter": int(MapId.PEWTER_CITY),
    "defeat_brock": int(MapId.PEWTER_GYM),
    "reach_cerulean": int(MapId.CERULEAN_CITY),
    "defeat_misty": int(MapId.CERULEAN_GYM),
    "help_bill": int(MapId.BILLS_HOUSE),
    "reach_vermilion": int(MapId.VERMILION_CITY),
    "obtain_cut": int(MapId.SS_ANNE_CAPTAINS_ROOM),
    "defeat_surge": int(MapId.VERMILION_GYM),
    "reach_lavender": int(MapId.LAVENDER_TOWN),
    "reach_celadon": int(MapId.CELADON_CITY),
    "defeat_erika": int(MapId.CELADON_GYM),
    "clear_rocket_hideout": int(MapId.ROCKET_HIDEOUT_B4F),
    "obtain_silph_scope": int(MapId.ROCKET_HIDEOUT_B4F),
    "rescue_fuji": int(MapId.POKEMON_TOWER_7F),
    # Entry boundary of the existing first Silph component, not liberation.
    "liberate_silph": int(MapId.SAFFRON_POKECENTER),
    "reach_saffron": int(MapId.SAFFRON_CITY),
    "reach_fuchsia": int(MapId.FUCHSIA_CITY),
    "obtain_surf": int(MapId.FUCHSIA_POKECENTER),
    "obtain_strength": int(MapId.FUCHSIA_POKECENTER),
    "reach_cinnabar": int(MapId.CINNABAR_ISLAND),
    "obtain_secret_key": int(MapId.POKEMON_MANSION_B1F),
    "defeat_koga": int(MapId.FUCHSIA_GYM),
    "defeat_sabrina": int(MapId.SAFFRON_GYM),
    "defeat_blaine": int(MapId.CINNABAR_GYM),
    "defeat_giovanni": int(MapId.VIRIDIAN_GYM),
    # First League staging only; arrival does not defeat Lorelei.
    "defeat_lorelei": int(MapId.INDIGO_PLATEAU),
}
ARRIVAL_OBJECTIVES = frozenset(
    {
        "reach_pewter",
        "reach_cerulean",
        "reach_vermilion",
        "reach_lavender",
        "reach_celadon",
        "reach_saffron",
        "reach_fuchsia",
        "reach_cinnabar",
    }
)


def story_destination_map(objective_id, raw):
    """Resolve an unfinished native phase, never choose a different objective."""
    destination = DESTINATIONS[objective_id]
    if objective_id == "rescue_fuji":
        events = getattr(raw, "event_flags", None)
        bag = getattr(raw, "bag_items", None)
        if (
            events is not None
            and len(events) * 8 > int(EventFlag.RESCUED_MR_FUJI_WORLD)
            and bag is not None
            and event_flag_is_set(events, int(EventFlag.RESCUED_MR_FUJI))
            and event_flag_is_set(events, int(EventFlag.RESCUED_MR_FUJI_WORLD))
            and not event_flag_is_set(events, int(EventFlag.GOT_POKE_FLUTE))
            and not dict(bag).get(int(ItemId.POKE_FLUTE))
        ):
            # The model may leave to heal after the rescue but before the gift.
            # Both native rescue flags put Fuji at home; do not route back to
            # the now-empty Tower. Arrival still cannot claim the flute.
            destination = int(MapId.MR_FUJIS_HOUSE)
    return destination


class StoryIntermediateBoundaryUnavailable(ValueError):
    """A quoted regional endpoint does not belong to this walking corridor."""

    reason_code = "story_intermediate_boundary_off_corridor"


def _cabin_tm_slot(moves):
    if len(moves)!=4 or 34 in moves or 0 in moves:
        return None
    if moves[0]==33:
        return 1
    if tuple(moves)==(91,5,145,61):
        return 2
    return None

def _cabin_expected(moves):
    slot=_cabin_tm_slot(moves)
    if slot is None:
        raise ValueError('No qualified cabin replacement')
    return tuple(34 if i==slot else m for i,m in enumerate(moves,1))

def _post_rival_cabin_route(runtime, route, raw, start):
    """Qualify the new native route from the exact settled S.S. Anne 2F field."""
    if (
        raw.map_id != int(MapId.SS_ANNE_2F)
        or (raw.player_y, raw.player_x) != (8, 36)
        or raw.party_count != 1
        or raw.first_party_status != 0
        or not start.ready or start.interruption is not None
        or start.mode != "land"
        or raw.ss_anne_departure_pending
        or any(event_flag_is_set(raw.event_flags, int(flag)) for flag in
               (EventFlag.GOT_HM01, EventFlag.RUBBED_CAPTAINS_BACK, EventFlag.SS_ANNE_LEFT))
    ):
        return None
    from .gen1_trainer_sight import trainer_headers
    from .gen1_traversal import map_object_events
    from .red_trainer_sight_engagement import _context

    # The remote trainer is bound by actual ROM identity and live event flags.
    # Its precise sight trigger is independently rebound by the existing leaf on arrival.
    headers = [h for h in trainer_headers(route.rom, {102}, full_event_offsets=True)
               if h.sprite_index == 3]
    trainers = [o for o in map_object_events(route.rom, {102}) if o.object_index == 3
                and o.is_trainer and o.trainer_class == 201 and o.trainer_set == 8]
    if (len(headers) != 1 or len(trainers) != 1
            or event_flag_is_set(raw.event_flags, headers[0].event_flag)):
        return None
    cabin_route, observer, world, _, _, _ = _context(route.rom, runtime.reader)
    live = observer.observe()
    if live != start:
        return None
    try:
        approach = replace(cabin_route, destination_map=102, destination_at=(12, 10))
        outward = approach._initial_plan(world, live)
    except RoutePlanningError:
        return None
    if (outward.macro_path.maps != (96, 95, 102) or outward.terminal_map != 102
            or outward.terminal_at != (12, 10)):
        return None
    return headers[0].event_flag


def story_travel_binding(
    runtime,
    actions,
    *,
    objective_id,
    route,
    intermediate_map=None,
    stop_at_map_boundary=False,
    frontier=False,
    destination_at=None,
    route_destination_at=None,
    certify_cash_approach=True,
    allow_surf=False,
    _offer_cabin_detour=True,
):
    """Plan a legal destination, never auto-train, fight a leader or buy supplies."""
    if objective_id not in DESTINATIONS:
        raise ValueError("undeclared player story destination")
    if type(stop_at_map_boundary) is not bool:
        raise TypeError("map-boundary scope must be explicit")
    if type(certify_cash_approach) is not bool:
        raise TypeError("cash-approach certification scope must be explicit")
    if type(allow_surf) is not bool:
        raise TypeError("story Surf transport scope must be boolean")
    if allow_surf and getattr(route, "allow_surf", False) is not True:
        raise ValueError("story Surf quote requires a Surf-enabled native executor")
    if type(frontier) is not bool or (frontier and intermediate_map is not None):
        raise ValueError("frontier and fixed intermediate scopes differ")
    if destination_at is not None and (
        frontier
        or intermediate_map is not None
        or objective_id in ARRIVAL_OBJECTIVES
        or not isinstance(destination_at, tuple)
        or len(destination_at) != 2
        or any(type(v) is not int or v < 0 for v in destination_at)
    ):
        raise ValueError("local story approach requires an explicit nonarrival target")
    if route_destination_at is not None and (
        destination_at is not None
        or frontier
        or intermediate_map is not None
        or stop_at_map_boundary
        or objective_id in ARRIVAL_OBJECTIVES
        or not isinstance(route_destination_at, tuple)
        or len(route_destination_at) != 2
        or any(type(v) is not int or v < 0 for v in route_destination_at)
    ):
        raise ValueError("exact story route requires an explicit complete nonarrival scope")
    if not _field_ready(runtime):
        return None
    before, lesson = capture_player_lesson_snapshot(runtime)
    graph = runtime.adapter.graph
    objective = graph.objective(objective_id)
    if objective_id not in {o.id for o in graph.available_objectives(before.game_state)}:
        return None
    raw = before.raw
    final_destination = story_destination_map(objective_id, raw)
    if (
        objective_id == "help_bill"
        and raw.map_id == int(MapId.CERULEAN_CITY)
        and not event_flag_is_set(raw.event_flags, int(EventFlag.BEAT_CERULEAN_RIVAL))
    ):
        # The coordinate-triggered rival is not an ordinary sight hazard. Its
        # separately selected combat binding must own this unavoidable gate.
        return None
    if intermediate_map is not None and (
        type(intermediate_map) is not int
        or not 0 <= intermediate_map <= 255
        or intermediate_map == final_destination
    ):
        raise ValueError("intermediate story boundary differs")
    destination = final_destination if intermediate_map is None else intermediate_map
    completes_objective = intermediate_map is None and objective_id in ARRIVAL_OBJECTIVES
    if raw.map_id == destination and destination_at is None:
        return None
    if destination_at is not None and raw.map_id != destination:
        return None
    # The legacy target remains local-only. Cross-map callers opt into a full
    # source-to-coordinate quote, never just replace an unquoted map endpoint.
    if route_destination_at is not None and raw.map_id == destination:
        return None
    exact_at = destination_at if destination_at is not None else route_destination_at
    if (
        not raw.party_hp
        or not any(raw.party_hp)
        or raw.player_money is None
        or raw.bag_items is None
    ):
        return None

    from .red_training_ground_route import RedVermilionGroundTransition

    if (
        not stop_at_map_boundary
        and raw.map_id != destination
        and isinstance(route, RedVermilionGroundTransition)
    ):
        from .red_player_fly import _noncombat_fly_world

        # A complete noncombat quote must respect known future trainer lanes.
        # Keep this projection in the executor and its Cut rebuilds too. A
        # blocked quote leaves frontier travel and combat to separate choices.
        route = replace(route, route_world=_noncombat_fly_world(route.route_world, raw))

    def field_capabilities(raw):
        known = cut_capabilities(raw)
        if allow_surf:
            known |= surf_capabilities(
                raw, surf_allowed=surf_permission(runtime.emulator, raw).allowed
            )
        return known

    observer = Gen1TraversalObserver(
        runtime.reader,
        capability_projector=field_capabilities if allow_surf else cut_capabilities,
        hazard_projector=Gen1TrainerSightProjector(
            route.rom, runtime.reader, full_event_offsets=True
        ),
    )
    try:
        start = observer.observe()
        if (
            isinstance(route, RedVermilionGroundTransition)
            and intermediate_map is None
            and exact_at is None
        ):
            from .red_player_story_fly import story_fly_binding

            flight = story_fly_binding(
                runtime,
                actions,
                objective_id=objective_id,
                final_destination=final_destination,
                route=route,
                start=start,
                before=before,
                lesson=lesson,
                arrival_objective=objective_id in ARRIVAL_OBJECTIVES,
                allow_surf=allow_surf,
            )
            if flight is not None:
                return flight
        if exact_at is not None:
            if raw.map_id == destination and start.at == exact_at:
                return None
            at = exact_at
        if frontier:
            destination, at = story_frontier_target(route.route_world, start, final_destination)
            completes_objective = (
                objective_id in ARRIVAL_OBJECTIVES and destination == final_destination
            )
        if intermediate_map is not None:
            # Topology establishes relevance, not current feasibility. Later
            # obstacles must not prevent a verified earlier regional endpoint.
            corridor = find_macro_path(
                route.route_world.macro_graph,
                start.map_id,
                final_destination,
                last_outside=start.last_outside_map,
            )
            if intermediate_map not in corridor.maps:
                raise StoryIntermediateBoundaryUnavailable("intermediate boundary is not on the planned story route")
        try:
            plan = route.route_world.plan_feasible_to_map(
                start,
                destination,
                **({"goal_at": at} if frontier or exact_at is not None else {}),
            )
        except RoutePlanningError:
            if intermediate_map is None or not stop_at_map_boundary:
                raise
            # A closed shortest corridor can hide a legal longer route to the
            # same prerequisite. Reuse the existing capability-aware frontier
            # only for relevance, then quote its next boundary with REAL
            # occupancy and hazards. Never execute a relaxed/full-route preview.
            destination, at = story_frontier_target(route.route_world, start, destination)
            plan = route.route_world.plan_feasible_to_map(start, destination, goal_at=at)
    except (RoutePlanningError, GlobalRouterError):
        return None
    if exact_at is not None and (plan.terminal_map != destination or plan.terminal_at != exact_at):
        return None
    terminal_at = plan.terminal_at
    # The full plan targets this objective's own endpoint only when it is not
    # a frontier/intermediate leg; otherwise the remaining route stays unknown.
    route_quote = (
        planned_route_quote(raw.map_id, plan)
        if not frontier and intermediate_map is None and destination == final_destination
        else None
    )
    if stop_at_map_boundary:
        # Trainer projections are observed on the CURRENT map. Re-enumerate
        # immediately after a warp/connection, before entering unseen lanes.
        first = next((s for s in plan.steps if s.expected_map != raw.map_id), None)
        if first is not None:
            destination, terminal_at = first.expected_map, first.expected_at
            completes_objective = completes_objective and destination == final_destination
    state = runtime.emulator.save_state_bytes()
    cash_plan = plan
    if stop_at_map_boundary and isinstance(route, RedVermilionGroundTransition):
        cash_plan = route.route_world.plan_feasible_to_map(start, destination, goal_at=terminal_at)
    # Known boarding/dialogue scripts must use the caller's existing bounded
    # dialogue executor, not a certificate that deliberately forbids text.
    # Opting out retains the full-wallet reservation and all native resource
    # checks; it grants no spending, combat or story-completion authority.
    cash_route = (
        certified_cash_safe_transition(route, raw, cash_plan) if certify_cash_approach else None
    )
    used = False
    terminal = None
    field_recovery = None

    def execute():
        nonlocal used, terminal, field_recovery
        if used or runtime.emulator.save_state_bytes() != state or not _field_ready(runtime):
            raise ValueError("story travel is stale or consumed")
        used = True
        a, f = actions.actions_executed, runtime.emulator.frame_count
        from .red_routed_recovery import SettledNativeFieldRecovery
        selected_route = replace(cash_route or route, destination_map=destination, destination_at=terminal_at)
        if isinstance(selected_route, RedVermilionGroundTransition) and selected_route.allow_field_faint_dialogue:
            selected_route = replace(selected_route, stop_on_native_field_faint=True)
        try:
            selected_route(actions, runtime.reader, runtime.emulator)
        except SettledNativeFieldRecovery as recovery:
            from .red_story_field_recovery import certify_story_field_recovery
            field_recovery = certify_story_field_recovery(
                recovery, raw, runtime.reader.read(), state,
                runtime.emulator.save_state_bytes(), objective_id,
            )
        if field_recovery is not None:
            if not _field_ready(runtime):
                raise RuntimeError("native story field recovery did not settle control")
            terminal = runtime.emulator.save_state_bytes()
            return GoalExecutionReport(
                actions.actions_executed - a, runtime.emulator.frame_count - f, field_recovery
            )
        after = runtime.reader.read()
        if (
            not _field_ready(runtime)
            or after.map_id != destination
            or (exact_at is not None and (after.player_y, after.player_x) != terminal_at)
            or (completes_objective and not objective.completion_facts <= semantic_facts(after))
            or after.player_money != raw.player_money
            or after.bag_items != raw.bag_items
            or after.party_species_ids != raw.party_species_ids
            or after.badge_bits != raw.badge_bits
        ):
            raise RuntimeError("story destination or protected resources not verified")
        if completes_objective:
            runtime.observer.latch_verified_facts(objective.completion_facts)
        terminal = runtime.emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - a,
            runtime.emulator.frame_count - f,
            dict(
                objective=objective_id,
                objective_completed=completes_objective,
                intermediate_boundary=intermediate_map,
                observed_map_boundary=destination if stop_at_map_boundary else None,
                support="observed_cartridge_route_and_wild_escape",
                automatic_objectives=[],
                purchases=0,
                trainer_battles=0,
                source_sha256=sha256(state).hexdigest(),
                terminal_sha256=sha256(terminal).hexdigest(),
            ),
        )

    def verify(report):
        if field_recovery is not None:
            if (
                dict(report.evidence) != field_recovery
                or runtime.emulator.save_state_bytes() != terminal
                or not _field_ready(runtime)
            ):
                return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
            return GoalVerification.failed(GoalFailureReason.RECOVERY_REQUIRED)
        after, snapshot = capture_player_lesson_snapshot(runtime)
        if (
            terminal is None
            or runtime.emulator.save_state_bytes() != terminal
            or not _field_ready(runtime)
            or after.raw.map_id != destination
            or (exact_at is not None and (after.raw.player_y, after.raw.player_x) != terminal_at)
            or (completes_objective and not objective.completion_facts <= semantic_facts(after.raw))
            or not set(lesson["completed_objectives"]) <= set(snapshot["completed_objectives"])
            or (completes_objective and objective_id not in snapshot["completed_objectives"])
        ):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()

    original_binding = ExecutableGoalBinding(
        "pokemon.red:story-travel:"
        + canonical_sha256(
            dict(
                objective=objective_id,
                intermediate=intermediate_map,
                stop_at_map_boundary=stop_at_map_boundary,
                frontier=frontier,
                source=sha256(state).hexdigest(),
                **({"certify_cash_approach": False} if not certify_cash_approach else {}),
                **({"allow_surf": True} if allow_surf else {}),
                **(
                    {"route_destination_at": route_destination_at}
                    if route_destination_at is not None
                    else {}
                ),
            )
        ),
        GoalKind.ADVANCE_STORY,
        min(1.0, plan.cost / 3000),
        0.15,
        execute,
        verify,
        maximum_cash_debit=0 if cash_route is not None else None,
        story_objective_ref=objective_id,
        story_approach_only=not completes_objective,
        story_unit=OptionStoryUnit("movement", not completes_objective),
        movement_endpoint_sha256=(canonical_sha256(dict(map=destination, at=list(terminal_at)))
                                  if not completes_objective else None),
        story_route_quote=route_quote,
    )

    if (not _offer_cabin_detour or objective_id != 'obtain_cut' or raw.map_id not in (95, 96)
            or not raw.party_hp or not raw.party_hp[0]
            or runtime.reader.read_ss_anne_rival_script() != 4 or not raw.party_moves
            or _cabin_tm_slot(raw.party_moves[0]) is None
            or (_cabin_tm_slot(raw.party_moves[0])==2 and (raw.map_id!=96 or raw.party_species_ids!=(179,)))
            or not raw.bag_items or len(raw.bag_items) >= 20 or dict(raw.bag_items).get(208)):
        return original_binding
    from .red_battle_practice_cartridge import RedPracticeCartridge
    from .red_field_item import red_field_items, field_item_is_available
    if 34 not in RedPracticeCartridge(route.rom).species(raw.party_species_ids[0]).tmhm_moves:
        return original_binding
    pickups = red_field_items(route.rom,208)
    if len(pickups)!=1 or not field_item_is_available(route.rom,runtime.reader,pickups[0]):
        return original_binding
    post_rival = raw.map_id == int(MapId.SS_ANNE_2F)
    trainer_event = _post_rival_cabin_route(runtime, route, raw, start) if post_rival else None
    if post_rival and trainer_event is None:
        return original_binding
    inner = inner_report = final_report = None

    def try_cabin():
        nonlocal inner, inner_report, final_report
        if inner is not None or runtime.emulator.save_state_bytes() != state:
            raise ValueError('Cabin trial source changed')
        start_actions, start_frames = actions.actions_executed, runtime.emulator.frame_count
        _cabin_detour(runtime,actions,route)
        if post_rival:
            returned = runtime.reader.read()
            if (not _field_ready(runtime) or returned.map_id != raw.map_id
                    or (returned.player_y, returned.player_x) != (raw.player_y, raw.player_x)
                    or not event_flag_is_set(returned.event_flags, trainer_event)
                    or field_item_is_available(route.rom, runtime.reader, pickups[0])
                    or dict(returned.bag_items).get(208, 0)
                    or tuple(returned.party_moves[0]) != _cabin_expected(raw.party_moves[0])):
                raise ValueError('Post-Rival cabin did not settle at the original ready field')
        inner = story_travel_binding(runtime,actions,objective_id=objective_id,route=route,
            intermediate_map=intermediate_map,stop_at_map_boundary=stop_at_map_boundary,
            frontier=frontier,destination_at=destination_at,route_destination_at=route_destination_at,
            certify_cash_approach=certify_cash_approach,allow_surf=allow_surf,_offer_cabin_detour=False)
        if inner is None:
            raise ValueError('Cannot rebind the corridor after the verified return')
        inner_report = inner.execute()
        evidence = dict(inner_report.evidence, source_sha256=sha256(state).hexdigest(),
                        trainer_battles=1, machine_item=208, learned_move=34,
                        support='paid_cabin_trainer_pickup_lesson_and_travel')
        if post_rival:
            evidence['declared_post_rival_cabin_detour'] = dict(
                original_map=96, original_y=8, original_x=36, trainer_class=201,
                trainer_set=8, trainer_event=trainer_event, native_tm_item=208,
                starter_replace_slot=_cabin_tm_slot(raw.party_moves[0]), preserved_move_ids=[m for i,m in enumerate(raw.party_moves[0],1) if i!=_cabin_tm_slot(raw.party_moves[0])],
                model_kept_combat=True)
        final_report = GoalExecutionReport(actions.actions_executed-start_actions,
                                          runtime.emulator.frame_count-start_frames,evidence)
        return final_report

    def verify_cabin(report):
        if (report is not final_report or inner is None or inner_report is None
                or tuple(runtime.reader.read().party_moves[0])!=_cabin_expected(raw.party_moves[0])):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return inner.verify(inner_report)

    suffix = '-controlled-post-rival-tm08' if post_rival else '-paid-tm08-pilot'
    return replace(original_binding, binding_ref=original_binding.binding_ref+suffix,
                   execute=try_cabin,verify=verify_cabin,maximum_cash_debit=raw.player_money)

def _cabin_detour(runtime, actions, route):
    from pathlib import Path
    import json
    import os
    from .red_trainer_sight_engagement import _context, discover_sight_approaches, engage_trainer_sight
    from .red_player_field_item import field_item_resupply_binding, settle_story_interaction
    from .red_machine_teaching import plan_machine_lesson, execute_machine_lesson

    reader, emulator, rom = runtime.reader, runtime.emulator, route.rom
    field, _, _, _, _, _ = _context(rom, reader)
    initial = reader.read()
    phase = 'ship corridor'
    log = Path(os.environ['POKEMON_STUDY_CASE'])/'body-slam-events.jsonl'

    def record(label, **facts):
        raw = reader.read()
        row = dict(label=label, frame=emulator.frame_count, actions=actions.actions_executed,
                   map=raw.map_id, at=[raw.player_y,raw.player_x], wallet=raw.player_money,
                   lead_moves=list(raw.party_moves[0]), hp=list(raw.party_hp),
                   tm08=dict(raw.bag_items).get(208,0),
                   state_sha256=sha256(emulator.save_state_bytes()).hexdigest(), **facts)
        with log.open('a') as stream:
            stream.write(json.dumps(row,sort_keys=True)+'\n')
    try:
        record('depart')
        phase = 'walk to cabin'
        replace(field,destination_map=102,destination_at=(12,10))(actions,reader,emulator)
        phase = 'engage cabin trainer'
        approaches = [a for a in discover_sight_approaches(rom,reader)
                      if a.trainer.sprite_index==3 and a.trainer.trainer_class==201
                      and a.trainer.trainer_set==8 and a.prefix_steps==0]
        if len(approaches)!=1:
            raise ValueError('Cabin trainer has no unique live approach')
        fight = engage_trainer_sight(emulator,reader,actions,rom=rom,approach=approaches[0])
        record('trainer engaged',identity=fight['trainer_identity'])
        phase = 'native learned battle'
        battle = _cabin_battler(runtime,actions)
        if battle is None:
            raise ValueError('Configured player has no ordinary trainer binding here')
        result = battle.execute()
        verdict = battle.verify(result)
        if verdict.status.value!='succeeded' or reader.read().battle_state!=0:
            raise ValueError('Cabin trainer has no verified win: '+str(verdict.status))
        record('trainer settled')
        phase = 'field pickup'
        pickup = field_item_resupply_binding(runtime,actions,route=field,item_id=208,require_complete_quote=True)
        if pickup is None:
            raise ValueError('No complete TM08 pickup quote after the trainer')
        reward = pickup.execute()
        if pickup.verify(reward).status.value!='succeeded' or dict(reader.read().bag_items).get(208)!=1:
            raise ValueError('TM08 pickup unverified')
        record('TM08 collected')
        phase = 'machine lesson'
        slot = _cabin_tm_slot(initial.party_moves[0])
        if slot is None or tuple(reader.read().party_moves[0])!=tuple(initial.party_moves[0]):
            raise ValueError('Cabin move set changed before lesson')
        lesson = plan_machine_lesson(rom,reader,item_id=208,party_slot=1,replace_slot=slot)
        execute_machine_lesson(emulator,actions,reader,lesson,rom=rom)
        if tuple(reader.read().party_moves[0])!=_cabin_expected(initial.party_moves[0]):
            raise ValueError('Body Slam lesson unverified')
        record('Body Slam learned')
        phase = 'return to corridor'
        replace(field,destination_map=initial.map_id,destination_at=(initial.player_y,initial.player_x))(actions,reader,emulator)
        settle_story_interaction(runtime,actions)
        returned = reader.read()
        if (returned.map_id,returned.player_y,returned.player_x)!=(initial.map_id,initial.player_y,initial.player_x):
            raise ValueError('Missing original corridor position')
        record('returned to corridor')
    except Exception as exc:
        record('stopped',phase=phase,error=repr(exc))
        raise
