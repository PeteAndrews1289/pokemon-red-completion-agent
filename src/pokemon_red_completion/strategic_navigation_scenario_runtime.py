"""Plan, execute and strictly reload one short strategic rehearsal."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

from pokemon_red_completion.actions import MacroAction
from pokemon_red_completion.gen1_cut import (
    CUT_PASSAGE_TILES,
    CutTraversalError,
    plan_cut_candidate_in_graphs,
    staged_cut_path,
)
from pokemon_red_completion.gen1_forced_motion import apply_forced_motion, spinner_sequences
from pokemon_red_completion.gen1_maps import macro_graph_from_nodes, map_graph
from pokemon_red_completion.gen1_story_routing import (
    GEN1_STORY_PASSAGE_REQUIREMENTS,
    apply_gen1_cinnabar_gym_requirement,
    apply_gen1_league_reverse_exit_requirements,
    apply_gen1_pewter_exit_requirement,
    apply_gen1_seafoam_current_requirements,
    apply_gen1_story_requirements,
    gen1_story_static_object_blockers,
)
from pokemon_red_completion.gen1_terrain import (
    Terrain,
    Tileset,
    terrain_from_blocks,
    terrain_with_block,
    tilesets,
    walkable_world,
    water_tilesets,
)
from pokemon_red_completion.gen1_traversal import (
    CUT_CAPABILITY,
    LAND_MODE,
    TraversalRules,
    map_object_events,
    surf_local_graph,
    traversal_rules,
)
from pokemon_red_completion.global_router import (
    GlobalRouterError,
    MacroGraph,
    find_macro_path,
)
from pokemon_red_completion.local_router import LocalGraph, LocalPath, without_coordinates
from pokemon_red_completion.observation import CurrentMapBlocks, MapId, PokemonRedStateReader
from pokemon_red_completion.private_artifacts import PrivateArtifactRoot
from pokemon_red_completion.red_trajectory import POKEMON_RED_GAME_ID
from pokemon_red_completion.route_executor import (
    DEFAULT_ROUTE_EXECUTION_LIMITS,
    InterruptionHandler,
    ReplanRequest,
    RouteActionPort,
    RouteExecutionLimits,
    RouteExecutionReport,
    RouteReplanner,
    RouteResourceManager,
    TraversalObserver,
    TraversalSnapshot,
)
from pokemon_red_completion.route_plan import (
    RoutePlan,
    RoutePlanningError,
    plan_route,
    without_macro_departures,
    without_warp_transit,
)
from pokemon_red_completion.semantic_traversal import apply_local_passage_requirements
from pokemon_red_completion.strategic_navigation import (
    DestinationUnavailableReason,
    StrategicNavigationTag,
)
from pokemon_red_completion.strategic_navigation_binding import DestinationRouteBinding
from pokemon_red_completion.strategic_navigation_dataset import (
    CollectedStrategicNavigationDataset,
    StrategicNavigationDatasetError,
    load_assigned_strategic_navigation_episode,
)
from pokemon_red_completion.strategic_navigation_protocol import (
    StrategicNavigationScenarioAssignment,
    StrategicNavigationScenarioRehearsalAssignment,
)
from pokemon_red_completion.strategic_navigation_runtime import (
    execute_strategic_navigation_route,
)
from pokemon_red_completion.strategic_navigation_scenario_routes import (
    STRATEGIC_SCENARIO_ORIGIN_MAPS,
    ScenarioObjectiveDestinationSpec,
)
from pokemon_red_completion.strategic_navigation_scenarios import (
    StrategicNavigationScenario,
)
from pokemon_red_completion.strategic_navigation_trajectory import (
    StrategicNavigationTrajectoryObserver,
)
from pokemon_red_completion.trajectory import (
    RecordingExecutor,
    SnapshotProvider,
    SparseEvent,
)
from pokemon_red_completion.trajectory_io import EpisodeTrajectorySink


class StrategicScenarioRuntimeError(RuntimeError):
    """Raised before a rehearsal can overstate a branch or durable result."""


def _without_unwired_celadon_elevator(graph: MacroGraph) -> MacroGraph:
    """Retain stairs, not the lift's script-mutated placeholder destination.

    The Mart lift exits to its selected/current floor, not always the ROM's
    first-floor placeholder. Ordinary walking has no floor-selection skill.
    Keep its trigger metadata so a local walk cannot accidentally enter it.
    """
    elevator = int(MapId.CELADON_MART_ELEVATOR)
    # The keyed Hideout lift has a separately verified floor-menu binding.
    # Keep inbound approaches for that binding, but ordinary walking cannot
    # assume the ROM's B1 placeholder is its script-mutated exit destination.
    keyed_elevator = int(MapId.ROCKET_HIDEOUT_ELEVATOR)
    return replace(graph, edges={
        source: () if source in (elevator, keyed_elevator) else tuple(
            edge for edge in edges if edge.target_map != elevator
        )
        for source, edges in graph.edges.items()
    })


STRATEGIC_SCENARIO_MAXIMUM_FLEES = 32


def bind_scenario_interruption_limits(
    limits: RouteExecutionLimits,
    *,
    maximum_flees: int,
    maximum_trainer_battles: int,
) -> RouteExecutionLimits:
    """Bind the route-wide cap to both independently bounded interruption types."""

    if not isinstance(limits, RouteExecutionLimits):
        raise TypeError("scenario limits must be RouteExecutionLimits")
    for name, value in (
        ("maximum_flees", maximum_flees),
        ("maximum_trainer_battles", maximum_trainer_battles),
    ):
        if type(value) is not int or value < 0:  # noqa: E721
            raise ValueError(f"{name} must be a non-negative integer")
    return replace(
        limits,
        max_interruptions=max(1, maximum_flees + maximum_trainer_battles),
    )


@dataclass(frozen=True, slots=True)
class SameDestinationRoutePair:
    """A shortest route and a deterministic, strictly costlier detour."""

    shortest: RoutePlan
    detour: RoutePlan
    excluded_step_ordinal: int
    excluded_map: int
    excluded_at: tuple[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.shortest, RoutePlan) or not isinstance(
            self.detour, RoutePlan
        ):
            raise TypeError("same-destination routes must be RoutePlan values")
        if type(self.excluded_step_ordinal) is not int or not (  # noqa: E721
            1 <= self.excluded_step_ordinal <= len(self.shortest.steps)
        ):
            raise ValueError("excluded route step ordinal is invalid")
        excluded = self.shortest.steps[self.excluded_step_ordinal - 1]
        if (
            not excluded.can_discover_blocker
            or excluded.source_map != self.excluded_map
            or excluded.expected_at != self.excluded_at
        ):
            raise ValueError("excluded route coordinate differs from the shortest plan")
        if (
            self.shortest.macro_path.maps[0],
            self.shortest.start_at,
            self.shortest.start_mode,
        ) != (
            self.detour.macro_path.maps[0],
            self.detour.start_at,
            self.detour.start_mode,
        ):
            raise ValueError("same-destination routes do not share one start")
        if (
            self.shortest.terminal_map,
            self.shortest.terminal_at,
            self.shortest.terminal_mode,
        ) != (
            self.detour.terminal_map,
            self.detour.terminal_at,
            self.detour.terminal_mode,
        ):
            raise ValueError("same-destination routes do not share one terminal")
        if self.detour.cost <= self.shortest.cost:
            raise ValueError("same-destination detour is not strictly costlier")
        if self.detour.actions == self.shortest.actions:
            raise ValueError("same-destination routes are not behaviorally distinct")


def _native_silph_elevator_exit(graph, rom, reader, raw):
    """Resolve only the currently observed,already selected lift return floor."""
    from .gen1_maps import PassageKind
    from .global_router import MacroEdge

    elevator = int(MapId.SILPH_CO_ELEVATOR)
    if raw.map_id != elevator:
        # A selected return is not a promise about a future elevator visit.
        if graph.edges.get(elevator):
            return without_macro_departures(graph, elevator)
        return graph
    maps = map_graph(rom)
    source = maps[elevator]
    scripted = tuple(p for p in source.passages if p.kind is PassageKind.SCRIPTED)
    rows = reader.read_retained_warp_entries()
    if (not scripted or len(rows) != len(scripted)
            or {row.at for row in rows} != {p.at for p in scripted}
            or len({row.at for row in rows}) != len(rows)
            or len({(row.destination_map, row.destination_warp_index) for row in rows}) != 1):
        raise ValueError("native Silph elevator warp table lacks cartridge provenance")
    selected = rows[0]
    destination = maps.get(selected.destination_map)
    index = selected.destination_warp_index
    if (destination is None or type(index) is not int or index < 0
            or destination.warp_arrivals is None
            or index >= len(destination.warp_locations)
            or index >= len(destination.warp_arrivals)
            or not any(p.to_map == elevator and p.at == destination.warp_locations[index]
                       for p in destination.passages)):
        raise ValueError("native Silph elevator destination is not its reciprocal floor door")
    by_at = {row.at: row for row in rows}
    edges = tuple(MacroEdge(
        target_map=by_at[p.at].destination_map, kind="warp", at=p.at,
        # Macro edges declare the destination trigger; route_plan resolves its
        # cartridge-decoded automatic arrival step exactly once.
        arrival_at=destination.warp_locations[index], exit_action=p.exit_action,
        destination_warp_index=index,
    ) for p in scripted)
    return replace(graph, edges={**graph.edges, elevator: edges})


@dataclass(frozen=True, slots=True)
class StrategicScenarioRouteWorld:
    """Immutable cartridge-derived routing inputs shared by all candidates."""

    macro_graph: MacroGraph
    local_graphs: Mapping[int, LocalGraph]
    rom: bytes
    terrain: Mapping[int, Terrain]
    rules: TraversalRules
    tilesets: Mapping[int, Tileset]
    water_tilesets: frozenset[int]
    object_blockers: Mapping[int, frozenset[tuple[int, int]]]
    forced_movements: Mapping[int, Mapping[tuple[int, int], tuple[tuple[int, int], ...]]] = field(
        default_factory=dict
    )

    @classmethod
    def from_rom(cls, rom: bytes) -> StrategicScenarioRouteWorld:
        if not isinstance(rom, bytes) or not rom:
            raise ValueError("scenario routing requires immutable ROM bytes")
        maps = map_graph(rom)
        rules = traversal_rules(rom, maps)
        terrain = walkable_world(rom)
        sets = tilesets(rom)
        surf_sets = water_tilesets(rom)
        blockers = {
            map_id: gen1_story_static_object_blockers(
                map_id,
                (event.at for event in map_object_events(rom, {map_id})),
            )
            for map_id in terrain
        }
        motion = {map_id: spinner_sequences(rom, map_id) for map_id in terrain}
        local_graphs = apply_gen1_story_requirements(
            {
                map_id: apply_forced_motion(
                    surf_local_graph(local, rules, blocked=blockers[map_id]),
                    motion[map_id],
                    forbidden=maps[map_id].warp_locations,
                )
                for map_id, local in terrain.items()
            }
        )
        from .gen1_seafoam import apply_seafoam_hole_guards

        local_graphs = apply_seafoam_hole_guards(rom, local_graphs)
        return cls(
            _without_unwired_celadon_elevator(macro_graph_from_nodes(maps)),
            local_graphs,
            rom,
            terrain,
            rules,
            sets,
            surf_sets,
            blockers,
            motion,
        )

    def _graph_for_terrain(self, terrain: Terrain) -> LocalGraph:
        """Rebuild one predicted grid without dropping global requirements."""

        map_id = terrain.map_id
        graph = surf_local_graph(
            terrain,
            self.rules,
        )
        requirements = tuple(
            requirement
            for requirement in GEN1_STORY_PASSAGE_REQUIREMENTS
            if requirement.map_id == map_id
        )
        if requirements:
            graph = apply_local_passage_requirements(
                {map_id: graph},
                requirements,
            )[map_id]
        graph = apply_gen1_cinnabar_gym_requirement({map_id: graph})[map_id]
        graph = apply_gen1_pewter_exit_requirement({map_id: graph})[map_id]
        graph = apply_gen1_seafoam_current_requirements({map_id: graph})[map_id]
        graph = apply_gen1_league_reverse_exit_requirements({map_id: graph})[map_id]
        from .gen1_seafoam import apply_seafoam_hole_guards

        graph = apply_seafoam_hole_guards(self.rom, {map_id: graph})[map_id]
        # Bind semantic gates to geometry before occupancy removes edges. A
        # present guard may stand ON a gated tile; that is not stale geometry.
        # Removing the guard later must expose the same still-gated edges.
        blocked = self.object_blockers[map_id]
        graph = without_coordinates(graph, blocked)
        graph = LocalGraph({
            at: tuple(edge for edge in edges if edge.transient not in blocked)
            for at, edges in graph.edges.items()
        })
        return apply_forced_motion(
            graph, self.forced_movements.get(map_id, {}),
            forbidden=self.macro_graph.warp_locations.get(map_id, ()),
        )

    def with_current_blocks(self, blocks: CurrentMapBlocks) -> StrategicScenarioRouteWorld:
        """Overlay only an observed active map; preserve every traversal requirement.

        Cartridge geometry is an initial layout, not the state of a door after
        its script opens it. This does not predict changes in unobserved rooms.
        """
        if not isinstance(blocks, CurrentMapBlocks) or blocks.map_id not in self.terrain:
            raise ValueError("current terrain needs an observed cartridge map")
        current = terrain_from_blocks(
            self.rom, blocks.map_id, blocks.rows, self.tilesets,
            water_set_ids=self.water_tilesets,
        )
        return replace(
            self, terrain={**self.terrain, blocks.map_id: current},
            local_graphs={**self.local_graphs, blocks.map_id: self._graph_for_terrain(current)},
        )

    def with_current_observation(
        self, reader: PokemonRedStateReader
    ) -> StrategicScenarioRouteWorld:
        """Overlay live terrain and map-wide occupancy at a settled field boundary.

        Cartridge objects describe the initial layout. Removed guards and moved
        boulders must not remain permanent walls. Only the active map's complete
        toggle-aware object table replaces those blockers; off-screen present
        objects still block. Unvisited maps and all passage/field requirements
        stay unchanged. The executor must continue checking live movement.
        """
        before = reader.read()
        if (
            not before.game_started
            or before.battle_state != 0
            or before.map_id not in self.terrain
            or not reader.read_input_readiness().ready
            or reader.read_bottom_dialogue_box_visible()
            or reader.trainer_engagement_active()
        ):
            raise ValueError("current routing observation needs a settled field boundary")
        blocks = reader.read_current_map_blocks()
        objects = reader.read_current_map_objects()
        if blocks.map_id != before.map_id or reader.read() != before:
            raise ValueError("current routing observation changed during projection")
        occupied = frozenset(item.at for item in objects)
        if len(occupied) != len(objects) or len({o.sprite_index for o in objects}) != len(objects):
            raise ValueError("current routing observation repeats an object")
        observed = replace(
            self, object_blockers={**self.object_blockers, blocks.map_id: occupied}
        )
        observed = observed.with_current_blocks(blocks)
        graph = _native_silph_elevator_exit(observed.macro_graph, self.rom, reader, before)
        if before.map_id == int(MapId.SILPH_CO_ELEVATOR) and reader.read() != before:
            raise ValueError("native scripted exit changed during observation")
        return replace(observed, macro_graph=graph) if graph is not observed.macro_graph else observed

    def _staged_cut_plan(
        self,
        start: TraversalSnapshot,
        goal_map: int,
        *,
        goal_at: tuple[int, int] | None = None,
        blocked: Mapping[int, frozenset[tuple[int, int]]] | None = None,
        candidate_map_ids: frozenset[int] | None = None,
    ) -> RoutePlan:
        """Find the cheapest route enabled by exactly one explicit Cut action."""

        if CUT_CAPABILITY not in start.capabilities:
            raise RoutePlanningError("the observed party cannot use Cut")
        unavailable = (
            {start.map_id: start.occupied}
            if blocked is None
            else blocked
        )
        replacements = {swap.before: swap.after for swap in self.rules.cut_block_swaps}
        candidates: list[tuple[RoutePlan, int, tuple[int, int]]] = []
        for map_id, terrain in self.terrain.items():
            if candidate_map_ids is not None and map_id not in candidate_map_ids:
                continue
            if terrain.blocks is None:
                continue
            eligible_tiles = CUT_PASSAGE_TILES.get(terrain.tileset, frozenset())
            blocks = sorted(
                {
                    (y // 2, x // 2)
                    for y, row in enumerate(terrain.tiles)
                    for x, tile in enumerate(row)
                    if tile in eligible_tiles and terrain.blocks[y // 2][x // 2] in replacements
                }
            )
            for block_at in blocks:
                before_block = terrain.blocks[block_at[0]][block_at[1]]
                predicted = terrain_with_block(
                    self.rom,
                    terrain,
                    block_at,
                    replacements[before_block],
                    self.tilesets,
                    water_set_ids=self.water_tilesets,
                )
                predicted_graphs = dict(self.local_graphs)
                predicted_graphs[map_id] = self._graph_for_terrain(predicted)
                try:
                    hypothetical = plan_route(
                        self.macro_graph,
                        predicted_graphs,
                        start.map_id,
                        start.at,
                        goal_map,
                        blocked=unavailable,
                        capabilities=start.capabilities,
                        last_outside=start.last_outside_map,
                        start_mode=start.mode,
                        goal_at=goal_at,
                    )
                except RoutePlanningError:
                    continue

                local_uses: list[tuple[int | None, LocalPath]] = [
                    (index, segment.approach)
                    for index, segment in enumerate(hypothetical.segments)
                    if segment.source_map == map_id
                ]
                if (
                    hypothetical.terminal_map == map_id
                    and hypothetical.terminal_approach is not None
                ):
                    local_uses.append((None, hypothetical.terminal_approach))
                for segment_index, local_use in local_uses:
                    map_blocked = unavailable.get(map_id, frozenset())
                    before_graph = without_warp_transit(
                        without_coordinates(
                            self.local_graphs[map_id],
                            map_blocked,
                        ),
                        self.macro_graph.warp_locations.get(map_id, ()),
                        start_at=local_use.coordinates[0],
                    )

                    def graph_builder(
                        changed: Terrain,
                        *,
                        blocked: frozenset[tuple[int, int]] = map_blocked,
                        warp_locations: tuple[tuple[int, int], ...] = (
                            self.macro_graph.warp_locations.get(map_id, ())
                        ),
                        local_start: tuple[int, int] = local_use.coordinates[0],
                    ) -> LocalGraph:
                        return without_warp_transit(
                            without_coordinates(
                                self._graph_for_terrain(changed),
                                blocked,
                            ),
                            warp_locations,
                            start_at=local_start,
                        )

                    try:
                        cut = plan_cut_candidate_in_graphs(
                            self.rom,
                            terrain,
                            self.rules,
                            self.tilesets,
                            local_use.coordinates[0],
                            local_use.coordinates[-1],
                            capabilities=start.capabilities,
                            before_graph=before_graph,
                            graph_builder=graph_builder,
                            start_mode=local_use.modes[0],
                            field_mode=LAND_MODE,
                            goal_mode=local_use.modes[-1],
                            required_block_at=block_at,
                            water_set_ids=self.water_tilesets,
                        )
                    except CutTraversalError:
                        continue
                    staged = staged_cut_path(cut)
                    if segment_index is None:
                        candidate = replace(
                            hypothetical,
                            terminal_approach=staged,
                            terminal_at=staged.coordinates[-1],
                            terminal_mode=staged.modes[-1],
                        )
                    else:
                        segments = list(hypothetical.segments)
                        segments[segment_index] = replace(
                            segments[segment_index],
                            approach=staged,
                        )
                        candidate = replace(hypothetical, segments=tuple(segments))
                    candidates.append((candidate, map_id, block_at))
        if not candidates:
            raise RoutePlanningError(
                f"no staged Cut route from map {start.map_id} to map {goal_map}"
            )
        return min(
            candidates,
            key=lambda item: (
                item[0].cost,
                item[1],
                item[2],
                item[0].actions,
            ),
        )[0]

    def _plan_candidate(
        self,
        start: TraversalSnapshot,
        goal_map: int,
        *,
        goal_at: tuple[int, int] | None = None,
        blocked: Mapping[int, frozenset[tuple[int, int]]] | None = None,
    ) -> RoutePlan:
        elevator = int(MapId.SILPH_CO_ELEVATOR)
        if start.map_id != elevator and self.macro_graph.edges.get(elevator):
            scoped = replace(self, macro_graph=without_macro_departures(self.macro_graph, elevator))
            return scoped._plan_candidate(start, goal_map, goal_at=goal_at, blocked=blocked)
        try:
            return plan_route(
                self.macro_graph,
                self.local_graphs,
                start.map_id,
                start.at,
                goal_map,
                blocked=({start.map_id: start.occupied} if blocked is None else blocked),
                capabilities=start.capabilities,
                last_outside=start.last_outside_map,
                start_mode=start.mode,
                goal_at=goal_at,
            )
        except RoutePlanningError:
            return self._staged_cut_plan(
                start,
                goal_map,
                goal_at=goal_at,
                blocked=blocked,
            )

    def plan_bindings(
        self,
        specs: tuple[ScenarioObjectiveDestinationSpec, ...],
        start: TraversalSnapshot,
    ) -> tuple[DestinationRouteBinding, ...]:
        """Plan every candidate and retain semantic failures without selecting."""

        if not isinstance(specs, tuple) or len(specs) < 2:
            raise StrategicScenarioRuntimeError(
                "scenario routing requires at least two immutable destination specs"
            )
        bindings: list[DestinationRouteBinding] = []
        for spec in specs:
            if not isinstance(spec, ScenarioObjectiveDestinationSpec):
                raise TypeError("scenario destination specs contain an invalid value")
            try:
                plan = self._plan_candidate(start, spec.goal_map.value)
            except RoutePlanningError:
                bindings.append(
                    DestinationRouteBinding.unavailable(
                        spec.destination_ref,
                        spec.semantic_tags,
                        DestinationUnavailableReason.PLANNER_NO_ROUTE,
                    )
                )
            else:
                bindings.append(
                    DestinationRouteBinding.available(
                        spec.destination_ref,
                        spec.semantic_tags,
                        plan,
                    )
                )
        return tuple(bindings)

    def plan_to_any_map(
        self,
        start: TraversalSnapshot,
        goal_maps: frozenset[int],
    ) -> RoutePlan:
        """Choose the cheapest deterministic route to one declared origin map."""

        if not isinstance(start, TraversalSnapshot):
            raise TypeError("scenario relocation start must be a traversal snapshot")
        if (
            not isinstance(goal_maps, frozenset)
            or not goal_maps
            or any(type(item) is not int or item < 0 for item in goal_maps)  # noqa: E721
        ):
            raise TypeError("scenario relocation goals must be non-negative map IDs")
        candidates: list[RoutePlan] = []
        for goal_map in sorted(goal_maps):
            try:
                candidates.append(self._plan_candidate(start, goal_map))
            except RoutePlanningError:
                continue
        if not candidates:
            raise RoutePlanningError("no route reaches a declared scenario origin")
        return min(
            candidates,
            key=lambda plan: (
                plan.cost,
                plan.terminal_map,
                plan.terminal_at,
                plan.actions,
            ),
        )

    def plan_to_map(
        self,
        start: TraversalSnapshot,
        goal_map: int,
        *,
        goal_at: tuple[int, int] | None = None,
    ) -> RoutePlan:
        """Plan one explicit construction relocation, optionally to a coordinate."""

        if not isinstance(start, TraversalSnapshot):
            raise TypeError("scenario relocation start must be a traversal snapshot")
        if type(goal_map) is not int or goal_map < 0:  # noqa: E721
            raise TypeError("scenario relocation goal must be a non-negative map ID")
        return self._plan_candidate(start, goal_map, goal_at=goal_at)

    def plan_feasible_to_map(self, start: TraversalSnapshot, goal_map: int, *,
                              goal_at: tuple[int, int] | None = None) -> RoutePlan:
        try:
            return self._ordinary_feasible_plan(start, goal_map, goal_at=goal_at)
        except RoutePlanningError as original:
            # The bounded native planner can route either side of the sea
            # crossing but misses the combined land and water corridor.
            from .starter_route22_mansion_workshop import target_at_opening, CINNABAR, VIRIDIAN, AT
            scope = target_at_opening()
            if (scope is None or scope.home in (VIRIDIAN, CINNABAR) or goal_at != AT
                    or {start.map_id,goal_map} != {scope.home,CINNABAR} or start.at != AT):
                raise
            from .red_living_dex_provider_plan import red_living_dex_route_terminal_snapshot
            from .global_router import MacroPath
            from .observation import MapId
            pivot = int(MapId.VIRIDIAN_CITY)
            prefix = self._ordinary_feasible_plan(start,pivot)
            if prefix.terminal_approach is not None:
                raise
            crossing = red_living_dex_route_terminal_snapshot(self,start,prefix)
            suffix = self._ordinary_feasible_plan(crossing,goal_map,goal_at=goal_at)
            if (goal_map in prefix.macro_path.maps or start.map_id in suffix.macro_path.maps
                    or prefix.terminal_map != pivot or suffix.terminal_map != goal_map
                    or suffix.terminal_at != goal_at or suffix.start_at != prefix.terminal_at
                    or suffix.start_mode != prefix.terminal_mode):
                raise
            combined = RoutePlan(
                MacroPath(prefix.macro_path.maps + suffix.macro_path.maps[1:],
                          prefix.macro_path.edges + suffix.macro_path.edges),
                prefix.start_at, prefix.start_mode, prefix.segments + suffix.segments,
                suffix.terminal_approach, suffix.terminal_at, suffix.terminal_mode,
            )
            terminal = red_living_dex_route_terminal_snapshot(self,start,combined)
            if (terminal.map_id,terminal.at) != (goal_map,goal_at) or combined.cost != prefix.cost+suffix.cost:
                raise original
            return combined

    def _ordinary_feasible_plan(
        self, start: TraversalSnapshot, goal_map: int, *,
        goal_at: tuple[int, int] | None = None,
    ) -> RoutePlan:
        """Quote ordinary travel, or two Cut passages across one observed exit.

        An interior and its outside approach can each contain a Cut passage.
        Reuse the bounded one-Cut composer on either side of a directly declared
        native return. This is a finite mechanical split of the same destination,
        not a new waypoint policy or an all-map multi-Cut search. Live execution
        still observes each transition and applies the ordinary field-move guard.
        """
        try:
            return self._bounded_single_cut_plan(start, goal_map, goal_at=goal_at)
        except RoutePlanningError as original:
            outside = start.last_outside_map
            if (CUT_CAPABILITY not in start.capabilities
                or start.map_id in self.macro_graph.outside_nodes
                or outside not in self.macro_graph.outside_nodes
                or goal_map in (start.map_id, outside)
                or not any(edge.kind == "return" for edge in
                           self.macro_graph.edges.get(start.map_id, ()))):
                raise
            try:
                prefix = self._bounded_single_cut_plan(start, outside)
                if (prefix.macro_path.maps != (start.map_id, outside)
                    or prefix.terminal_approach is not None
                    or sum(a.startswith("cut:") for a in prefix.actions) != 1):
                    raise original
                onward = replace(start, map_id=outside, at=prefix.terminal_at,
                    mode=prefix.terminal_mode, last_outside_map=outside,
                    occupied=frozenset(), hazards=())
                suffix = self._bounded_single_cut_plan(onward, goal_map, goal_at=goal_at)
                if (start.map_id in suffix.macro_path.maps
                    or suffix.terminal_map != goal_map
                    or sum(a.startswith("cut:") for a in suffix.actions) != 1):
                    raise original
                from .global_router import MacroPath

                return RoutePlan(
                    MacroPath(prefix.macro_path.maps + suffix.macro_path.maps[1:],
                              prefix.macro_path.edges + suffix.macro_path.edges),
                    prefix.start_at, prefix.start_mode, prefix.segments + suffix.segments,
                    suffix.terminal_approach, suffix.terminal_at, suffix.terminal_mode,
                )
            except RoutePlanningError as error:
                if error is original:
                    raise
                raise original from error

    def _bounded_single_cut_plan(
        self,
        start: TraversalSnapshot,
        goal_map: int,
        *,
        goal_at: tuple[int, int] | None = None,
    ) -> RoutePlan:
        """Find one bounded cartridge route without an all-map Cut search.

        ``plan_to_map`` retains the stronger historical behavior: if Cut is
        required it searches every cartridge Cut block and returns the
        cheapest complete candidate.  Prospective setup only needs a genuine
        deterministic transport, not a globally minimal one.  This bounded
        variant first tries the ordinary composed router, then considers Cut
        blocks only on the topology-shortest map corridor.  It returns a fully
        typed executable :class:`RoutePlan` or fails closed; it never falls
        back to scanning unrelated maps.
        """

        if not isinstance(start, TraversalSnapshot):
            raise TypeError("scenario relocation start must be a traversal snapshot")
        if type(goal_map) is not int or goal_map < 0:  # noqa: E721
            raise TypeError("scenario relocation goal must be a non-negative map ID")
        elevator = int(MapId.SILPH_CO_ELEVATOR)
        if start.map_id != elevator and self.macro_graph.edges.get(elevator):
            scoped = replace(self, macro_graph=without_macro_departures(self.macro_graph, elevator))
            return scoped._bounded_single_cut_plan(start, goal_map, goal_at=goal_at)
        # A prospective approach has no authority to resolve a trainer fight.
        # Reserve the complete observed sight lanes, not only solid objects or
        # the final interaction tile. Execution still rechecks changing hazards.
        blocked = {start.map_id: start.occupied | frozenset(h.at for h in start.hazards)}
        try:
            return plan_route(
                self.macro_graph,
                self.local_graphs,
                start.map_id,
                start.at,
                goal_map,
                blocked=blocked,
                capabilities=start.capabilities,
                last_outside=start.last_outside_map,
                start_mode=start.mode,
                goal_at=goal_at,
            )
        except RoutePlanningError:
            try:
                corridor = find_macro_path(
                    self.macro_graph,
                    start.map_id,
                    goal_map,
                    last_outside=start.last_outside_map,
                )
            except GlobalRouterError as error:
                raise RoutePlanningError(
                    f"no bounded macro corridor from map {start.map_id} to map {goal_map}"
                ) from error
            try:
                return self._staged_cut_plan(
                    start,
                    goal_map,
                    goal_at=goal_at,
                    blocked=blocked,
                    candidate_map_ids=frozenset(corridor.maps),
                )
            except RoutePlanningError as error:
                raise RoutePlanningError(
                    f"no bounded feasible route from map {start.map_id} to map {goal_map}"
                ) from error

    def plan_same_destination_pair(
        self,
        start: TraversalSnapshot,
        goal_map: int,
        *,
        goal_at: tuple[int, int] | None = None,
    ) -> SameDestinationRoutePair:
        """Plan a shortest route and the cheapest strictly longer valid detour.

        The detour is generated by excluding one walk coordinate from the
        shortest plan during planning.  The exclusion is only a construction
        constraint: both returned plans remain executable candidates in the
        unchanged world, share an exact terminal, and are chosen before any
        candidate outcome is observed.
        """

        shortest = self.plan_to_map(start, goal_map, goal_at=goal_at)
        occupied: dict[int, frozenset[tuple[int, int]]] = {
            start.map_id: start.occupied
        }
        alternatives: list[SameDestinationRoutePair] = []
        for ordinal, step in enumerate(shortest.steps, start=1):
            if not step.can_discover_blocker:
                continue
            blocked = dict(occupied)
            blocked[step.source_map] = blocked.get(
                step.source_map,
                frozenset(),
            ).union({step.expected_at})
            try:
                detour = self._plan_candidate(
                    start,
                    goal_map,
                    goal_at=goal_at,
                    blocked=blocked,
                )
            except RoutePlanningError:
                continue
            if (
                detour.cost <= shortest.cost
                or detour.actions == shortest.actions
                or (
                    detour.terminal_map,
                    detour.terminal_at,
                    detour.terminal_mode,
                )
                != (
                    shortest.terminal_map,
                    shortest.terminal_at,
                    shortest.terminal_mode,
                )
            ):
                continue
            alternatives.append(
                SameDestinationRoutePair(
                    shortest=shortest,
                    detour=detour,
                    excluded_step_ordinal=ordinal,
                    excluded_map=step.source_map,
                    excluded_at=step.expected_at,
                )
            )
        if not alternatives:
            raise RoutePlanningError(
                "no strictly costlier same-destination route candidate exists"
            )
        return min(
            alternatives,
            key=lambda pair: (
                pair.detour.cost,
                len(pair.detour.steps),
                pair.excluded_step_ordinal,
                pair.detour.actions,
            ),
        )

    def replanner(self) -> RouteReplanner:
        """Recompute the same declared goal after a measured live blocker."""

        def replan(request: ReplanRequest) -> RoutePlan:
            current = request.current
            return self._plan_candidate(
                current,
                request.goal_map,
                blocked=request.blocked,
                goal_at=request.goal_at,
            )

        return replan


def require_executable_scenario_bindings(
    scenario: StrategicNavigationScenario,
    specs: tuple[ScenarioObjectiveDestinationSpec, ...],
    bindings: tuple[DestinationRouteBinding, ...],
) -> str:
    """Fail before opening a one-shot episode unless the branch is genuine."""

    if not isinstance(scenario, StrategicNavigationScenario):
        raise TypeError("scenario must be a StrategicNavigationScenario")
    if len(specs) != len(bindings) or len(bindings) < 2:
        raise StrategicScenarioRuntimeError(
            "scenario candidate binding count differs from its registry"
        )
    if tuple(item.objective_id for item in specs) != scenario.candidate_objective_ids:
        raise StrategicScenarioRuntimeError(
            "scenario candidate binding order differs from its registry"
        )
    if any(
        binding.destination_ref != spec.destination_ref
        or binding.semantic_tags != spec.semantic_tags
        for spec, binding in zip(specs, bindings, strict=True)
    ):
        raise StrategicScenarioRuntimeError(
            "scenario candidate binding identity differs"
        )
    unavailable = tuple(
        spec.objective_id
        for spec, binding in zip(specs, bindings, strict=True)
        if binding.plan is None
    )
    if unavailable:
        raise StrategicScenarioRuntimeError(
            "scenario rehearsal has an unavailable declared candidate"
        )
    selected_index = scenario.candidate_objective_ids.index(
        scenario.teacher_objective_id
    )
    return bindings[selected_index].destination_ref


@dataclass(frozen=True, slots=True)
class StrategicScenarioRehearsalResult:
    report: RouteExecutionReport
    dataset: CollectedStrategicNavigationDataset
    episode_summary: Mapping[str, object]

    def public_dict(self) -> dict[str, object]:
        return {
            "schema": "strategic-navigation-scenario-rehearsal-result-v1",
            "status": "complete",
            "episode": dict(self.episode_summary),
            "dataset": self.dataset.public_summary(),
            "route": {
                "acknowledged_steps": len(self.report.executed_steps),
                "interruptions": len(self.report.interruptions),
                "movement_requests": self.report.movement_requests,
                "replans": len(self.report.replans),
                "wait_actions": self.report.wait_actions,
            },
        }


InterruptionHandlerFactory = Callable[
    [RecordingExecutor[MacroAction, object]], InterruptionHandler | None
]


def record_strategic_scenario_rehearsal(
    private_root: PrivateArtifactRoot,
    *,
    assignment: StrategicNavigationScenarioAssignment
    | StrategicNavigationScenarioRehearsalAssignment,
    scenario: StrategicNavigationScenario,
    metadata: Mapping[str, object],
    snapshot_provider: SnapshotProvider,
    action_delegate: RouteActionPort,
    traversal_observer: TraversalObserver,
    bindings: tuple[DestinationRouteBinding, ...],
    selected_destination_ref: str,
    origin_region_ref: str | None = None,
    interruption_handler_factory: InterruptionHandlerFactory | None = None,
    replanner: RouteReplanner | None = None,
    resource_manager: RouteResourceManager | None = None,
    limits: RouteExecutionLimits = DEFAULT_ROUTE_EXECUTION_LIMITS,
) -> StrategicScenarioRehearsalResult:
    """Durably join one record-before-act choice and exactly one outcome."""

    if not isinstance(private_root, PrivateArtifactRoot):
        raise TypeError("private_root must be a PrivateArtifactRoot")
    if not isinstance(
        assignment,
        (StrategicNavigationScenarioAssignment, StrategicNavigationScenarioRehearsalAssignment),
    ):
        raise TypeError("assignment must be a strategic scenario assignment")
    if assignment.scenario_id != scenario.scenario_id:
        raise StrategicScenarioRuntimeError(
            "scenario rehearsal assignment differs from requested scenario"
        )
    expected_refs = tuple(
        f"pokemon.red:objective:{objective_id}:approach"
        for objective_id in scenario.candidate_objective_ids
    )
    if tuple(binding.destination_ref for binding in bindings) != expected_refs:
        raise StrategicScenarioRuntimeError(
            "scenario rehearsal bindings differ from the preregistered candidates"
        )
    expected_selected = (
        f"pokemon.red:objective:{scenario.teacher_objective_id}:approach"
    )
    if selected_destination_ref != expected_selected:
        raise StrategicScenarioRuntimeError(
            "scenario rehearsal selection differs from the preregistered teacher"
        )
    resolved_origin_region_ref = (
        f"pokemon.red:region:{scenario.origin_region}"
        if origin_region_ref is None
        else origin_region_ref
    )
    origin_prefix = "pokemon.red:region:"
    if (
        not isinstance(resolved_origin_region_ref, str)
        or not resolved_origin_region_ref.startswith(origin_prefix)
        or resolved_origin_region_ref.removeprefix(origin_prefix)
        not in STRATEGIC_SCENARIO_ORIGIN_MAPS
    ):
        raise StrategicScenarioRuntimeError(
            "scenario rehearsal origin region is unsupported"
        )
    expected_metadata = assignment.episode_metadata()
    for key in ("collection", "policy", "source", "source_bundle_sha256", "split"):
        if metadata.get(key) != expected_metadata[key]:
            raise StrategicScenarioRuntimeError(
                "scenario rehearsal metadata differs from its assignment"
            )

    writer = private_root.begin_episode(assignment.episode_id)
    with writer:
        sink = EpisodeTrajectorySink(
            writer,
            episode_id=assignment.episode_id,
            game_id=POKEMON_RED_GAME_ID,
        )
        sink.write_episode_header(metadata=metadata)
        recorder: RecordingExecutor[MacroAction, object] = RecordingExecutor(
            delegate=action_delegate,
            snapshot_provider=snapshot_provider,
            sink=sink,
            episode_id=assignment.episode_id,
        )
        trajectory = StrategicNavigationTrajectoryObserver(
            assignment=assignment,
            snapshot_provider=snapshot_provider,
            recorder=recorder,
            sink=sink,
        )
        interruption_handler = (
            interruption_handler_factory(recorder)
            if interruption_handler_factory is not None
            else None
        )
        report = execute_strategic_navigation_route(
            trajectory,
            semantic_need_tags=(
                StrategicNavigationTag.ADVANCE_STORY,
                StrategicNavigationTag.REACH_NEXT_CHALLENGE,
            ),
            origin_semantic_tags=(
                StrategicNavigationTag.OVERWORLD,
                StrategicNavigationTag.SAFE_HUB,
            ),
            origin_region_ref=resolved_origin_region_ref,
            bindings=bindings,
            selected_destination_ref=selected_destination_ref,
            actions=recorder,
            traversal_observer=traversal_observer,
            interruption_handler=interruption_handler,
            replanner=replanner,
            resource_manager=resource_manager,
            limits=limits,
        )
        trajectory.require_settled()
        if recorder.recording_failures:
            raise StrategicScenarioRuntimeError(
                "scenario trajectory instrumentation failed"
            )
        sink.record_event(
            SparseEvent(
                event_id=f"{assignment.episode_id}:terminal",
                episode_id=assignment.episode_id,
                step_index=recorder.next_step_index,
                kind="terminal",
                payload={
                    "status": "complete",
                    "scenario_rehearsal_complete": True,
                    "strategic_decisions": 1,
                    "strategic_outcomes": 1,
                },
            )
        )
        sink.finalize()

    dataset = load_assigned_strategic_navigation_episode(
        private_root.open_episode(assignment.episode_id),
        assignment=assignment,
    )
    if (
        len(dataset.examples) != 1
        or dataset.examples[0].outcome_status.value != "succeeded"
    ):
        raise StrategicNavigationDatasetError(
            "completed scenario rehearsal failed strict trajectory reload"
        )
    return StrategicScenarioRehearsalResult(
        report=report,
        dataset=dataset,
        episode_summary=writer.summary.public_dict(),
    )
