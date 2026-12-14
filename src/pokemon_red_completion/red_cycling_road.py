"""A legal Cycling Road journey using observed resources and native movement."""

from dataclasses import replace

from .actions import MacroAction, MacroActionKind
from .gen1_field_moves import Gen1FieldMovePort
from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_sight import Gen1TrainerSightProjector
from .local_router import LocalGraph
from .observation import ItemId, MapId, OverworldMovementMode, event_flag_is_set
from .red_pc_storage import face_pc_boundary
from .red_player_field_goals import _field_ready
from .red_snorlax_capture import activate_snorlax, route16_snorlax_target
from .red_training_ground_route import RedVermilionGroundTransition, ground_route_capability_projector
from .route_1_wild import flee_wild
from .route_executor import RouteExecutionError

FAN_CLUB = 0x5A
BIKE_SHOP = 0x42
VOUCHER = 0x2D
BICYCLE = int(ItemId.BICYCLE)
FUCHSIA_ARRIVAL = (MapId.FUCHSIA_CITY, (16, 39))
EASTERN_ROUTE = frozenset(range(int(MapId.ROUTE_12), int(MapId.ROUTE_15) + 1))


def cycling_road_available(runtime):
    """Check the live starting town, Fly, the Flute, and an empty bag slot."""

    raw = runtime.reader.read()
    bag = dict(raw.bag_items or ())
    return (
        raw.map_id == MapId.LAVENDER_TOWN
        and raw.battle_state == 0
        and raw.party_moves
        and any(19 in moves for moves in raw.party_moves)
        and raw.badge_bits is not None
        and bool(raw.badge_bits & (1 << 2))
        and all(town in runtime.reader.read_fly_destinations() for town in
                (MapId.VERMILION_CITY, MapId.CERULEAN_CITY, MapId.CELADON_CITY))
        and bag.get(int(ItemId.POKE_FLUTE), 0) == 1
        and len(bag) < 20
        and not (BICYCLE in bag or VOUCHER in bag)
        and not any(raw.party_status or ())
        and raw.first_party_hp is not None
        and raw.first_party_hp == raw.first_party_max_hp
        and _field_ready(runtime)
    )


def _at(reader):
    raw = reader.read()
    return raw.map_id, (raw.player_y, raw.player_x)


def _cycle(actions, control):
    return actions.execute(MacroAction(MacroActionKind.CYCLING_ROAD_CONTROL, control))


def _ride_downhill(runtime, actions, road):
    reader = runtime.reader
    observer = Gen1TraversalObserver(
        reader, hazard_projector=Gen1TrainerSightProjector(road.rom, reader, full_event_offsets=True),
        capability_projector=ground_route_capability_projector(road, runtime.emulator),
    )
    obstructions = set()
    wild_escapes = 0
    completed_steps = 0
    for _ in range(16):
        native = reader.read()
        if native.battle_state == 1:
            _cycle(actions, "wild_flee")
            wild_escapes += 1
        elif not _field_ready(runtime):
            _cycle(actions, "brake")
        if not _field_ready(runtime) or _at(reader)[0] != MapId.ROUTE_17:
            raise RouteExecutionError("Cycling Road needs a verified Route 17 decision")
        snapshot = observer.observe()
        world = road.route_world.with_current_observation(reader)
        graph = world.local_graphs[snapshot.map_id]
        grass = {(y, x) for y, row in enumerate(world.terrain[snapshot.map_id].grass)
                 for x, grows in enumerate(row) if grows}
        weighted = LocalGraph({
            source: tuple(
                replace(edge, cost=edge.cost + 12) if edge.target in grass else edge
                for edge in edges
                if (source, edge.target) not in obstructions
            )
            for source, edges in graph.edges.items()
        })
        world = replace(world, local_graphs={**world.local_graphs, snapshot.map_id: weighted})
        plan = world.plan_feasible_to_map(snapshot, int(MapId.ROUTE_18))
        if plan.macro_path.maps != (int(MapId.ROUTE_17), int(MapId.ROUTE_18)):
            raise RouteExecutionError("Cycling Road slope plan left its legal road")
        for step in plan.steps:
            start = (step.source_map, step.source_at)
            finish = (step.expected_map, step.expected_at)
            if step.action_kind is not MacroActionKind.MOVE or _at(reader) != start:
                raise RouteExecutionError("Cycling Road step lost its observed origin")
            _cycle(actions, step.action)
            landing = _at(reader)
            if landing == finish:
                completed_steps += 1
                if not _field_ready(runtime):
                    break
                continue
            if reader.read().battle_state == 1:
                break
            if step.stays_on_map and landing == start and _field_ready(runtime):
                obstructions.add((step.source_at,step.expected_at))
                break
            raise RouteExecutionError(f"Cycling Road landed at {landing} instead of {finish}")
        if _at(reader)[0] == MapId.ROUTE_18 and _field_ready(runtime):
            return completed_steps, wild_escapes
    raise RouteExecutionError("Cycling Road exhausted its bounded slope replans")


def run_cycling_road_to_fuchsia(runtime, actions, *, rom, record=None):
    """Earn the Bicycle and reach Fuchsia by the western road from Lavender."""

    if not cycling_road_available(runtime):
        raise ValueError("Cycling Road starting resources differ")
    emulator, reader = runtime.emulator, runtime.reader
    base = replace(RedVermilionGroundTransition.from_rom(rom), full_event_offsets=True, observe_terrain=True)
    road = replace(base, maximum_scripted_dialogues=4, excluded_maps=EASTERN_ROUTE)
    original = reader.read()
    bag = dict(original.bag_items)
    custody = reader.read_pc_items(), reader.read_all_box_states(), reader.read_pokedex_state().owned_species
    movement = Gen1FieldMovePort(actions, reader, emulator)
    target = route16_snorlax_target(rom)
    boundaries = []

    def mark(name):
        point = dict(phase=name, map=int(_at(reader)[0]), at=_at(reader)[1], frames=emulator.frame_count)
        boundaries.append(point)
        if record is not None:
            record("cycling-road-native-boundary", point)

    def go(route, map_id, at):
        replace(route, destination_map=int(map_id), destination_at=at)(actions, reader, emulator)
        if _at(reader) != (map_id, at) or not _field_ready(runtime):
            raise RouteExecutionError(f"Cycling Road approach missed {(map_id, at)}")

    def pulse(kind, frames=60):
        actions.execute(MacroAction(kind))
        actions.execute(MacroAction(MacroActionKind.WAIT, repeat=frames))

    def exchange(index, at, expected, label):
        face_pc_boundary(actions, reader, "right")
        found = [o for o in reader.read_current_map_objects() if o.sprite_index == index and o.visible]
        if len(found) != 1 or found[0].at != at:
            raise RouteExecutionError(f"Cycling Road cannot verify the {label} NPC")
        pulse(MacroActionKind.INTERACT, 120)
        for _ in range(66):
            if _field_ready(runtime):
                break
            pulse(MacroActionKind.CONFIRM)
        if not _field_ready(runtime) or dict(reader.read().bag_items) != expected:
            raise RouteExecutionError(f"Cycling Road could not verify the {label} exchange")
        mark(label)

    movement.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:vermilion_city"))
    go(base, FAN_CLUB, (1, 2))
    exchange(5, (1, 3), bag | {VOUCHER: 1}, "voucher")
    go(base, MapId.VERMILION_CITY, (4, 11))
    movement.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:cerulean_city"))
    go(base, BIKE_SHOP, (2, 4))
    exchange(1, (2, 6), bag | {BICYCLE: 1}, "bicycle")
    go(base, MapId.CERULEAN_CITY, (26, 13))
    movement.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:celadon_city"))

    stance = (target.at[0], target.at[1] + 1)
    go(base, target.map_id, stance)
    if not event_flag_is_set(reader.read().event_flags, target.event_flag):
        obstacles = [o for o in reader.read_current_map_objects() if o.sprite_index == target.object_index and o.visible]
        if len(obstacles) != 1 or obstacles[0].at != target.at:
            raise RouteExecutionError("Cycling Road cannot verify the Route 16 Snorlax")
        face_pc_boundary(actions, reader, "left")
        activate_snorlax(actions, reader, emulator)
        for _ in range(64):
            wild = reader.read()
            if wild.map_id != target.map_id or wild.battle_state not in (0, 1):
                raise RouteExecutionError("Cycling Road left the Snorlax encounter")
            if wild.battle_state == 1:
                break
            pulse(MacroActionKind.CONFIRM, 120)
        else:
            raise RouteExecutionError("Cycling Road did not observe the native encounter")
        from .battle_runtime import advance_battle_to_policy_boundary

        advance_battle_to_policy_boundary(
            reader, actions, expected_map=target.map_id, expected_battle_state=1, label="Route 16 Snorlax",
        )
        wild = reader.read()
        identity = reader.read_wild_capture_identity()
        if identity is None or identity.original_species_id != target.internal_species or wild.enemy_level != target.level:
            raise RouteExecutionError("Cycling Road native opponent differs")
        flee_wild(
            actions, reader, wild, expected_map_id=target.map_id, route_name="Route 16 Snorlax",
            stabilization_frames=120, error_type=RouteExecutionError,
        )
        for _ in range(40):
            if _field_ready(runtime) and event_flag_is_set(reader.read().event_flags, target.event_flag):
                break
            pulse(MacroActionKind.CANCEL, 120)
        else:
            raise RouteExecutionError("Cycling Road failed to settle the Route 16 event")
        mark("road_open")

    approach = replace(road, route_world=road.route_world.with_current_observation(reader))
    try:
        go(approach, MapId.ROUTE_17, (1, 7))
    except RouteExecutionError:
        native = reader.read()
        if (
            native.map_id != MapId.ROUTE_17 or not 0 <= native.player_y <= 20
            or reader.read_overworld_movement_mode() != OverworldMovementMode.BIKING
        ):
            raise
        # The ordinary connection settle advances the forced slope. Continue
        # from the actual location while the acquired Bicycle remains mounted.
        mark("downhill_entry")
    steps, wild_escapes = _ride_downhill(runtime, actions, road)
    mark("route18")
    last = replace(road, route_world=road.route_world.with_current_observation(reader))
    go(last, *FUCHSIA_ARRIVAL)
    after = reader.read()
    if (
        after.badge_bits != original.badge_bits or after.player_money != original.player_money
        or dict(after.bag_items) != bag | {BICYCLE: 1}
        or (reader.read_pc_items(), reader.read_all_box_states(), reader.read_pokedex_state().owned_species) != custody
        or any(getattr(after, field) != getattr(original, field) for field in
               ("party_levels", "party_species_ids", "party_status", "party_hp", "party_moves", "party_pp"))
    ):
        raise RouteExecutionError("Cycling Road arrived with a changed protected resource")
    mark("fuchsia")
    return dict(boundaries=boundaries, slope_steps=steps, wild_escapes=wild_escapes, bicycle=BICYCLE)




def cycling_road_story_binding(runtime, actions, *, rom, observed_actions):
    """Expose the qualified native route as one ordinary story opportunity."""

    from hashlib import sha256

    from .goal_manager import GoalFailureReason, GoalKind
    from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
    from .observation import semantic_facts
    from .player_option_story_unit import OptionStoryUnit
    from .red_player_lesson import capture_player_lesson_snapshot

    if not cycling_road_available(runtime):
        return None
    if type(observed_actions) is not int or observed_actions <= 0:
        raise ValueError("Cycling Road effort requires a measured action count")
    before, original = capture_player_lesson_snapshot(runtime)
    objective = runtime.adapter.graph.objective("reach_fuchsia")
    if objective.id not in {item.id for item in runtime.adapter.graph.available_objectives(before.game_state)}:
        return None

    start = runtime.emulator.save_state_bytes()
    source = sha256(start).hexdigest()
    terminal = None
    used = False

    def play():
        nonlocal used, terminal
        if used or runtime.emulator.save_state_bytes() != start or not _field_ready(runtime):
            raise ValueError("Cycling Road story option is stale or consumed")
        used = True
        before_actions, before_frames = actions.actions_executed, runtime.emulator.frame_count
        record = getattr(actions,"record_diagnostic_event",None)
        trip = run_cycling_road_to_fuchsia(runtime, actions, rom=rom, record=record)
        after = runtime.reader.read()
        if not objective.completion_facts <= semantic_facts(after):
            raise RouteExecutionError("Cycling Road arrival has no native Fuchsia location fact")
        runtime.observer.latch_verified_facts(objective.completion_facts)
        terminal = runtime.emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - before_actions, runtime.emulator.frame_count - before_frames,
            dict(
                **trip, objective=objective.id, objective_completed=True, purchases=0,
                trainer_battles=0, observed_map_boundary=int(MapId.FUCHSIA_CITY),
                support="observed_cycling_road_and_wild_escape", source_sha256=source,
                terminal_sha256=sha256(terminal).hexdigest(),
            ),
        )

    def verify(report):
        _, after = capture_player_lesson_snapshot(runtime)
        if (
            terminal is None or runtime.emulator.save_state_bytes() != terminal or not _field_ready(runtime)
            or _at(runtime.reader) != FUCHSIA_ARRIVAL or report.evidence.get("objective") != objective.id
            or objective.id not in after["completed_objectives"]
            or not set(original["completed_objectives"]) <= set(after["completed_objectives"])
        ):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()

    return ExecutableGoalBinding(
        "pokemon.red:cycling-road:" + source, GoalKind.ADVANCE_STORY,
        min(1.0, observed_actions/3000), 0.15, play, verify,
        story_objective_ref=objective.id, story_unit=OptionStoryUnit("movement",False),
    )
