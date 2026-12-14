"""Bounded Generation I planning over player-and-boulder state.

Strength does not unlock a durable map edge. Each push changes the puzzle, and
Red's engine requires two internal directional checks before it moves the
boulder. One frame-safe held pulse spans both checks: the boulder advances one
square while the player stays put. This module therefore searches explicit
``(player, boulders)`` states and retains the engine's two-attempt push cost.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.gen1_terrain import Terrain
from pokemon_red_completion.gen1_traversal import (
    STRENGTH_CAPABILITY,
    Direction,
    TraversalRules,
    local_graph,
    strength_capabilities,
)
from pokemon_red_completion.local_router import LocalEdge, LocalGraph
from pokemon_red_completion.observation import (
    CurrentStrengthBoulder,
    PokemonRedStateReader,
    RamAddress,
    RawGameState,
    ReadOnlyMemory,
)
from pokemon_red_completion.route_executor import (
    InterruptionHandler,
    InterruptionReceipt,
    ResourceRenewalReceipt,
    RouteActionPort,
    RouteResourceManager,
    TraversalObserver,
)

Coordinate = tuple[int, int]
STAIRS_TILE = 0x15
STRENGTH_PUSH_COST = 2
STRENGTH_ACTIVE_MASK = 1 << 0
BOULDER_DUST_MASK = 1 << 1
PUSHED_BOULDER_MASK = 1 << 7


class StrengthPlanningError(RuntimeError):
    """Raised when a bounded truthful Strength plan cannot be produced."""


@dataclass(frozen=True, slots=True, order=True)
class StrengthBoulder:
    sprite_index: int
    at: Coordinate

    def __post_init__(self) -> None:
        if not 1 <= self.sprite_index <= 15:
            raise ValueError("a boulder sprite index must be between 1 and 15")


@dataclass(frozen=True, slots=True)
class StrengthState:
    player_at: Coordinate
    boulders: tuple[StrengthBoulder, ...]

    def __post_init__(self) -> None:
        if self.boulders != tuple(sorted(self.boulders)):
            raise ValueError("Strength boulders must be sorted by sprite index")
        indices = tuple(item.sprite_index for item in self.boulders)
        coordinates = tuple(item.at for item in self.boulders)
        if len(indices) != len(set(indices)):
            raise ValueError("Strength boulder sprite indices must be unique")
        if len(coordinates) != len(set(coordinates)):
            raise ValueError("Strength boulder coordinates must be unique")
        if self.player_at in coordinates:
            raise ValueError("the player cannot occupy a boulder coordinate")

    @classmethod
    def from_observation(
        cls,
        player_at: Coordinate,
        boulders: Collection[CurrentStrengthBoulder],
    ) -> StrengthState:
        return cls(
            player_at=player_at,
            boulders=tuple(
                sorted(
                    StrengthBoulder(item.sprite_index, item.at)
                    for item in boulders
                )
            ),
        )

    @property
    def occupied(self) -> frozenset[Coordinate]:
        return frozenset(item.at for item in self.boulders)


@dataclass(frozen=True, slots=True)
class StrengthGoal:
    boulder_at: Coordinate
    boulder_index: int | None = None
    player_at: Coordinate | None = None
    remove_boulder: bool = False

    def __post_init__(self) -> None:
        if self.remove_boulder and self.boulder_index is None:
            raise ValueError("a disappearing Strength goal must name its boulder")

    def satisfied_by(self, state: StrengthState) -> bool:
        if self.player_at is not None and state.player_at != self.player_at:
            return False
        if self.remove_boulder:
            return all(
                item.sprite_index != self.boulder_index for item in state.boulders
            )
        return any(
            item.at == self.boulder_at
            and (self.boulder_index is None or item.sprite_index == self.boulder_index)
            for item in state.boulders
        )


@dataclass(frozen=True, slots=True)
class StrengthStep:
    kind: str
    direction: Direction
    source: StrengthState
    result: StrengthState
    boulder_index: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"walk", "push", "drop"}:
            raise ValueError("a Strength step must be a walk, push, or drop")
        if (self.kind in {"push", "drop"}) != (self.boulder_index is not None):
            raise ValueError("only a push or drop step names a boulder")

    @property
    def cost(self) -> int:
        return STRENGTH_PUSH_COST if self.kind == "push" else 1


@dataclass(frozen=True, slots=True)
class StrengthPlan:
    states: tuple[StrengthState, ...]
    steps: tuple[StrengthStep, ...]
    cost: int
    explored_states: int

    def __post_init__(self) -> None:
        if len(self.states) != len(self.steps) + 1:
            raise ValueError("a Strength plan needs one more state than step")
        if sum(step.cost for step in self.steps) != self.cost:
            raise ValueError("a Strength plan cost must equal its steps")


@dataclass(frozen=True, slots=True)
class StrengthExecutionTiming:
    # One push includes the engine's dust animation. At 60 frames the target
    # boulder is transiently unavailable; 120 reaches restored sprite state.
    settle_frames: int = 120
    max_step_attempts: int = 4
    max_readiness_waits: int = 12
    walk_poll_frames: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("settle_frames", self.settle_frames),
            ("max_step_attempts", self.max_step_attempts),
            ("max_readiness_waits", self.max_readiness_waits),
        ):
            if type(value) is not int or value <= 0:  # noqa: E721
                raise ValueError(f"{name} must be a positive integer")
        if self.walk_poll_frames is not None and (
            type(self.walk_poll_frames) is not int
            or not 0 < self.walk_poll_frames <= self.settle_frames
        ):
            raise ValueError("walk polling must fit the native settlement budget")


DEFAULT_STRENGTH_EXECUTION_TIMING = StrengthExecutionTiming()


@dataclass(frozen=True, slots=True)
class StrengthPushReceipt:
    ordinal: int
    direction: Direction
    boulder_index: int
    player_before: Coordinate
    player_after: Coordinate
    boulder_before: Coordinate
    boulder_after: Coordinate
    boulder_removed: bool
    player_stationary: bool
    boulder_dust_observed: bool
    pushed_flag_observed: bool
    engine_attempt_cost: int
    interrupted_attempts: int = 0
    facing_adjustments: int = 0

    @property
    def engine_acknowledged(self) -> bool:
        return self.boulder_dust_observed or self.pushed_flag_observed


@dataclass(frozen=True, slots=True)
class StrengthExecutionReport:
    plan: StrengthPlan
    terminal: StrengthState
    acknowledged_steps: int
    controller_inputs: int
    wait_actions: int
    pushes: tuple[StrengthPushReceipt, ...]
    resource_renewals: tuple[ResourceRenewalReceipt, ...] = ()
    interruptions: tuple[InterruptionReceipt, ...] = ()

    @property
    def passed(self) -> bool:
        return self.terminal == self.plan.states[-1]


@dataclass(slots=True)
class Gen1StrengthExecutor:
    """Execute one planned puzzle while proving every live state transition."""

    actions: RouteActionPort
    reader: PokemonRedStateReader
    memory: ReadOnlyMemory
    timing: StrengthExecutionTiming = DEFAULT_STRENGTH_EXECUTION_TIMING
    resource_manager: RouteResourceManager | None = None
    resource_observer: TraversalObserver | None = None
    interruption_handler: InterruptionHandler | None = None
    interruption_observer: TraversalObserver | None = None
    allow_verified_wild_hp_loss: bool = False
    push_receipts: list[StrengthPushReceipt] = field(default_factory=list, init=False)
    resource_receipts: list[ResourceRenewalReceipt] = field(default_factory=list, init=False)
    interruption_receipts: list[InterruptionReceipt] = field(default_factory=list, init=False)
    _inputs: int = field(default=0, init=False)
    _waits: int = field(default=0, init=False)
    _verified_party_vitals: tuple[tuple[int, ...], tuple[int, ...]] | None = field(default=None, init=False)

    def execute(self, plan: StrengthPlan) -> StrengthExecutionReport:
        if type(self.allow_verified_wild_hp_loss) is not bool:
            raise StrengthPlanningError("Strength wild HP permission must be boolean")
        self._verified_party_vitals = None
        if (self.interruption_handler is None) != (self.interruption_observer is None):
            raise StrengthPlanningError("Strength interruption recovery needs handler and observer")
        if (self.resource_manager is None) != (self.resource_observer is None):
            raise StrengthPlanningError(
                "Strength resource management needs both manager and observer"
            )
        before_raw = self.reader.read()
        map_id = _require_live_overworld(before_raw)
        protected = _protected_state(before_raw)
        if not self.memory.read_u8(RamAddress.STATUS_FLAGS_1) & STRENGTH_ACTIVE_MASK:
            raise StrengthPlanningError("Strength execution requires the active field flag")
        if self._observe_state(map_id) != plan.states[0]:
            raise StrengthPlanningError("live Strength state does not match the plan start")

        for ordinal, step in enumerate(plan.steps, start=1):
            protected = self._renew_resource(map_id, step.source, protected)
            self._wait_ready(map_id, step.source, protected)
            if step.kind == "walk":
                self._execute_walk(map_id, ordinal, step, protected)
            else:
                self._execute_boulder_step(map_id, ordinal, step, protected)
        terminal = self._observe_state(map_id)
        protected = self._renew_resource(map_id, terminal, protected)
        self._wait_terminal_ready(map_id, terminal, protected)
        return StrengthExecutionReport(
            plan=plan,
            terminal=terminal,
            acknowledged_steps=len(plan.steps),
            controller_inputs=self._inputs,
            wait_actions=self._waits,
            pushes=tuple(self.push_receipts),
            resource_renewals=tuple(self.resource_receipts),
            interruptions=tuple(self.interruption_receipts),
        )

    def _settle_wild(self, map_id, protected):
        """Bounded escape; optional lead damage requires the native flee proof.

        PP, reserves, statuses, bag and puzzle state stay exact. No healing,
        faint, trainer or arbitrary dialogue can use the damage exception.
        """
        raw = self.reader.read()
        if raw.battle_state != 1:
            return
        if self.interruption_handler is None or self.interruption_observer is None:
            raise StrengthPlanningError("Strength execution entered a battle")
        self._require_protected(raw, protected)
        before = self.interruption_observer.observe()
        if (before.interruption != "wild_battle" or before.map_id != map_id
                or before.at != (raw.player_y, raw.player_x)):
            raise StrengthPlanningError("Strength wild observation changed its boundary")
        receipt = self.interruption_handler.handle(before)
        self.interruption_receipts.append(receipt)
        after = self.interruption_observer.observe()
        if (receipt.kind != "wild_battle" or receipt.resumed_map != map_id
                or receipt.resumed_at != before.at or not after.ready
                or after.interruption is not None or after.map_id != map_id
                or after.at != before.at or self.reader.read().battle_state != 0):
            raise StrengthPlanningError("Strength wild escape did not restore the exact boundary")
        settled = self.reader.read()
        details = receipt.details
        if self.allow_verified_wild_hp_loss and details.get("hp_scope") == "whole_party":
            before_hp, after_hp = raw.party_hp, settled.party_hp
            status_changes = tuple(
                (i, old, new) for i, (old, new) in enumerate(
                    zip(raw.party_status, settled.party_status), 1
                ) if old != new
            )
            if (
                details.get("verified") is not True or details.get("party_faints_allowed") is not True
                or not before_hp or len(before_hp) != len(after_hp) or not any(after_hp)
                or len(raw.party_status) != len(settled.party_status)
                or any(not 0 <= new <= old for old, new in zip(before_hp, after_hp))
                or details.get("initial_hp") != sum(before_hp) or details.get("final_hp") != sum(after_hp)
                or tuple(details.get("new_fainted_slots", ())) != tuple(
                    i for i, (old, new) in enumerate(zip(before_hp, after_hp), 1) if old and not new
                )
                or tuple(tuple(change) for change in details.get("native_status_changes", ())) != status_changes
            ):
                raise StrengthPlanningError("Strength party change lacks the exact verified flee proof")
            self._verified_party_vitals = (settled.party_hp, settled.party_status)
        elif self.allow_verified_wild_hp_loss and settled.party_hp != raw.party_hp:
            details = receipt.details
            if (
                not raw.party_hp or not settled.party_hp
                or len(raw.party_hp) != len(settled.party_hp)
                or raw.party_hp[1:] != settled.party_hp[1:]
                or not 0 < settled.party_hp[0] < raw.party_hp[0]
                or details.get("verified") is not True
                or details.get("hp_scope") != "first_party_member"
                or details.get("initial_hp") != raw.party_hp[0]
                or details.get("final_hp") != settled.party_hp[0]
            ):
                raise StrengthPlanningError("Strength HP loss lacks the exact verified flee proof")
            # Adopt only this proven loss. Every other field remains protected,
            # and subsequent overworld inputs cannot invent further HP changes.
            self._verified_party_vitals = (settled.party_hp, raw.party_status)
        self._require_protected(settled, protected)

    def _protected_after_flee(self, expected):
        if self._verified_party_vitals is None:
            return expected
        return (expected[0], *self._verified_party_vitals, *expected[3:])

    def _require_protected(self, raw, expected):
        _require_protected(raw, self._protected_after_flee(expected))

    def _renew_resource(
        self,
        map_id: int,
        expected: StrengthState,
        protected: tuple[object, ...],
    ) -> tuple[object, ...]:
        if self.resource_manager is None or self.resource_observer is None:
            return protected
        snapshot = self.resource_observer.observe()
        if snapshot.map_id != map_id or snapshot.at != expected.player_at:
            raise StrengthPlanningError("resource observation changed the Strength boundary")
        receipt = self.resource_manager.renew_if_needed(snapshot)
        if receipt is None:
            return protected
        observed = self.resource_observer.observe()
        if (
            (receipt.map_id, receipt.at) != (map_id, expected.player_at)
            or (observed.map_id, observed.at) != (map_id, expected.player_at)
            or observed.interruption is not None
        ):
            raise StrengthPlanningError("resource renewal changed the Strength boundary")
        resource = next(
            (item for item in observed.resources if item.kind == receipt.kind),
            None,
        )
        if resource is None or resource.remaining != receipt.after_remaining:
            raise StrengthPlanningError("resource renewal receipt disagrees with observation")
        after = self.reader.read()
        _require_protected_except_bag(after, self._protected_after_flee(protected))
        self.resource_receipts.append(receipt)
        return _protected_state(after)

    def _execute_walk(
        self,
        map_id: int,
        ordinal: int,
        step: StrengthStep,
        protected: tuple[object, ...],
    ) -> None:
        for _ in range(self.timing.max_step_attempts):
            self.actions.execute(MacroAction(MacroActionKind.MOVE, step.direction.value))
            self._inputs += 1
            current = self._settle_walk(map_id, step.result, protected)
            if current == step.result:
                return
            if current != step.source:
                raise StrengthPlanningError("walk changed a different Strength state")
        raise StrengthPlanningError(
            f"walk step {ordinal} {step.direction.value} from {step.source.player_at} "
            "exhausted its acknowledgement budget"
        )

    def _execute_boulder_step(
        self,
        map_id: int,
        ordinal: int,
        step: StrengthStep,
        protected: tuple[object, ...],
    ) -> None:
        assert step.boulder_index is not None
        before_boulder = _boulder_at(step.source, step.boulder_index)
        dy, dx = step.direction.delta
        after_boulder = before_boulder[0] + dy, before_boulder[1] + dx
        removed = step.kind == "drop"
        if removed:
            if any(
                item.sprite_index == step.boulder_index for item in step.result.boulders
            ):
                raise StrengthPlanningError("a Strength drop retained its boulder")
        elif _boulder_at(step.result, step.boulder_index) != after_boulder:
            raise StrengthPlanningError("a Strength push has an invalid planned destination")

        interrupted_attempts = 0
        facing_adjustments = 0
        read_facing = getattr(self.reader, "read_player_facing", None)
        for _ in range(self.timing.max_step_attempts):
            interruptions_before = len(self.interruption_receipts)
            facing_before = read_facing() if read_facing is not None else None
            pushed_before = bool(
                self.memory.read_u8(RamAddress.MISC_FLAGS) & PUSHED_BOULDER_MASK
            )
            self.actions.execute(MacroAction(MacroActionKind.MOVE, step.direction.value))
            self._inputs += 1
            self._settle_wild(map_id, protected)
            immediate_raw = self.reader.read()
            if immediate_raw.map_id != map_id or immediate_raw.battle_state not in {0, None}:
                raise StrengthPlanningError("Strength push left the controllable overworld")
            self._require_protected(immediate_raw, protected)
            immediate_flags = self.memory.read_u8(RamAddress.MISC_FLAGS)
            boulder_dust = bool(immediate_flags & BOULDER_DUST_MASK)
            pushed_flag = bool(immediate_flags & PUSHED_BOULDER_MASK)
            self.actions.execute(
                MacroAction(MacroActionKind.WAIT, repeat=self.timing.settle_frames)
            )
            self._waits += 1
            after_push = self._checked_state(map_id, protected)
            pushed_flag = pushed_flag or bool(
                self.memory.read_u8(RamAddress.MISC_FLAGS) & PUSHED_BOULDER_MASK
            )
            if after_push == step.result:
                break
            # A pulse may only turn the player toward the adjacent boulder.
            # Require that actual facing transition, unchanged puzzle/resources
            # and no new push acknowledgement; Red may retain the previous
            # push bit while this pulse only changes facing. A newly raised
            # bit, dust, or an unexplained blocked push is not a retry license.
            turned = (
                read_facing is not None
                and facing_before is not None
                and facing_before != step.direction.value
                and read_facing() == step.direction.value
            )
            interrupted = len(self.interruption_receipts) > interruptions_before
            unexplained_push = pushed_flag and not (pushed_before and turned)
            if (after_push != step.source or boulder_dust or unexplained_push
                    or not (interrupted or turned)
                    or not self.memory.read_u8(RamAddress.STATUS_FLAGS_1) & STRENGTH_ACTIVE_MASK):
                raise StrengthPlanningError(
                    f"Strength push step {ordinal} did not make the exact state transition"
                )
            interrupted_attempts += int(interrupted)
            facing_adjustments += int(turned)
            self._wait_ready(map_id, step.source, protected)
        else:
            raise StrengthPlanningError(
                f"Strength push step {ordinal} exhausted its interrupted-push budget"
            )
        if not (boulder_dust or pushed_flag):
            raise StrengthPlanningError(
                f"Strength push step {ordinal} lacked an engine push acknowledgement"
            )
        self.push_receipts.append(
            StrengthPushReceipt(
                ordinal=ordinal,
                direction=step.direction,
                boulder_index=step.boulder_index,
                player_before=step.source.player_at,
                player_after=step.result.player_at,
                boulder_before=before_boulder,
                boulder_after=after_boulder,
                boulder_removed=removed,
                player_stationary=step.source.player_at == step.result.player_at,
                boulder_dust_observed=boulder_dust,
                pushed_flag_observed=pushed_flag,
                engine_attempt_cost=STRENGTH_PUSH_COST,
                interrupted_attempts=interrupted_attempts,
                facing_adjustments=facing_adjustments,
            )
        )

    def _settle_walk(
        self,
        map_id: int,
        expected: StrengthState,
        protected: tuple[object, ...],
    ) -> StrengthState:
        remaining = self.timing.settle_frames
        poll = self.timing.walk_poll_frames
        while poll is not None and remaining:
            raw = self.reader.read()
            if raw.battle_state != 0 or raw.map_id != map_id:
                break
            if (
                (raw.player_y, raw.player_x) == expected.player_at
                and self.reader.read_input_readiness().ready
            ):
                return self._checked_state(map_id, protected)
            frames = min(poll, remaining)
            self.actions.execute(MacroAction(MacroActionKind.WAIT, repeat=frames))
            self._waits += 1
            remaining -= frames
        if remaining:
            self.actions.execute(MacroAction(MacroActionKind.WAIT, repeat=remaining))
            self._waits += 1
        return self._checked_state(map_id, protected)

    def _wait_ready(
        self,
        map_id: int,
        expected: StrengthState,
        protected: tuple[object, ...],
    ) -> None:
        for _ in range(self.timing.max_readiness_waits + 1):
            self._settle_wild(map_id, protected)
            raw = self.reader.read()
            self._require_protected(raw, protected)
            if raw.battle_state not in {0, None}:
                raise StrengthPlanningError("Strength execution entered a battle")
            if self._observe_state(map_id) != expected:
                raise StrengthPlanningError("Strength state changed while waiting for readiness")
            if self.reader.read_input_readiness().ready:
                return
            self.actions.execute(
                MacroAction(MacroActionKind.WAIT, repeat=self.timing.settle_frames)
            )
            self._waits += 1
        raise StrengthPlanningError("Strength execution exhausted its readiness budget")

    def _wait_terminal_ready(
        self,
        map_id: int,
        expected: StrengthState,
        protected: tuple[object, ...],
    ) -> None:
        for _ in range(self.timing.max_readiness_waits + 1):
            current = self._checked_state(map_id, protected)
            if current != expected:
                raise StrengthPlanningError(
                    "Strength terminal state changed while waiting for readiness"
                )
            if self.reader.read_input_readiness().ready:
                return
            self.actions.execute(
                MacroAction(MacroActionKind.WAIT, repeat=self.timing.settle_frames)
            )
            self._waits += 1
        raise StrengthPlanningError("Strength terminal state did not restore input readiness")

    def _checked_state(
        self,
        map_id: int,
        protected: tuple[object, ...],
    ) -> StrengthState:
        self._settle_wild(map_id, protected)
        raw = self.reader.read()
        if raw.battle_state not in {0, None}:
            raise StrengthPlanningError("Strength execution entered a battle")
        self._require_protected(raw, protected)
        if not self.memory.read_u8(RamAddress.STATUS_FLAGS_1) & STRENGTH_ACTIVE_MASK:
            raise StrengthPlanningError("Strength active field flag disappeared")
        return self._observe_state(map_id)

    def _observe_state(self, map_id: int) -> StrengthState:
        raw = self.reader.read()
        if raw.map_id != map_id or raw.player_y is None or raw.player_x is None:
            raise StrengthPlanningError("Strength execution changed maps or lost position")
        return StrengthState.from_observation(
            (raw.player_y, raw.player_x),
            self.reader.read_current_strength_boulders(),
        )


def plan_strength(
    terrain: Terrain,
    rules: TraversalRules,
    initial: StrengthState,
    goal: StrengthGoal,
    raw: RawGameState,
    *,
    blocked: Collection[Coordinate] = (),
    forbidden_player_coordinates: Collection[Coordinate] = (),
    forbidden_player_edges: Collection[tuple[Coordinate, str]] = (),
    max_states: int = 100_000,
    push_macros: bool = False,
) -> StrengthPlan:
    """Find the cheapest bounded sequence that puts a boulder on ``goal``.

    ``blocked`` is for non-boulder dynamic objects. The current boulders must
    remain in ``initial`` so the search can move them instead of deleting their
    outgoing terrain. Only ordinary one-square walk edges can push a boulder;
    ledges, stairs and title-specific field transitions are rejected.
    """

    if type(max_states) is not int or max_states <= 0:  # noqa: E721
        raise ValueError("max_states must be a positive integer")
    if type(push_macros) is not bool:
        raise ValueError("push_macros must be boolean")
    if STRENGTH_CAPABILITY not in strength_capabilities(raw):
        raise StrengthPlanningError("Strength requires Rainbow Badge and a living move holder")
    if raw.map_id != terrain.map_id:
        raise StrengthPlanningError(
            f"observed map {raw.map_id} does not match terrain map {terrain.map_id}"
        )
    observed_at = raw.player_y, raw.player_x
    if None in observed_at or observed_at != initial.player_at:
        raise StrengthPlanningError("Strength planning start does not match the player")
    if not terrain.can_stand(*initial.player_at):
        raise StrengthPlanningError("Strength planning starts outside standable terrain")
    if not terrain.can_stand(*goal.boulder_at):
        raise StrengthPlanningError("Strength goal is outside standable terrain")
    if goal.remove_boulder and all(
        item.sprite_index != goal.boulder_index for item in initial.boulders
    ):
        raise StrengthPlanningError("disappearing Strength goal boulder is not present")
    unavailable = frozenset(blocked)
    # A player may start on an arrival warp, but must never walk back onto it.
    # Solid blockers cannot express this because they reject the initial state.
    forbidden = frozenset(forbidden_player_coordinates)
    forbidden_edges = frozenset(forbidden_player_edges)
    if initial.player_at in unavailable or initial.occupied & unavailable:
        raise StrengthPlanningError("non-boulder occupancy overlaps the initial Strength state")

    graph = local_graph(terrain, rules, blocked=unavailable)
    if goal.satisfied_by(initial):
        return StrengthPlan((initial,), (), 0, 1)
    if push_macros:
        return _plan_push_macros(
            terrain, graph, initial, goal, forbidden, forbidden_edges, max_states
        )

    frontier: list[tuple[int, int, StrengthState]] = [(0, 0, initial)]
    best_cost = {initial: 0}
    came_from: dict[StrengthState, tuple[StrengthState, StrengthStep]] = {}
    sequence = 1
    explored = 0
    while frontier:
        cost, _, current = heapq.heappop(frontier)
        if cost != best_cost.get(current):
            continue
        explored += 1
        if explored > max_states:
            raise StrengthPlanningError(
                f"Strength search exceeded its {max_states}-state bound"
            )
        if goal.satisfied_by(current):
            return _reconstruct(came_from, initial, current, cost, explored)
        for step in _neighbors(terrain, graph, current, goal):
            following = step.result
            if following.player_at != current.player_at and following.player_at in forbidden:
                continue
            if any((at, step.direction.value) in forbidden_edges
                   for at in (current.player_at, following.player_at)):
                continue
            candidate = cost + step.cost
            if candidate >= best_cost.get(following, candidate + 1):
                continue
            best_cost[following] = candidate
            came_from[following] = current, step
            heapq.heappush(frontier, (candidate, sequence, following))
            sequence += 1
    raise StrengthPlanningError(
        f"no legal Strength plan reaches boulder coordinate {goal.boulder_at}"
    )


def _plan_push_macros(terrain, graph, initial, goal, forbidden, forbidden_edges, max_states):
    """Compress only walking, not puzzle state or controller semantics.

    Each edge is a shortest legal walk to a push stance plus one original push.
    Keep the exact player coordinate after each push (Red does not move it).
    This preserves minimum total step cost, unlike minimizing pushes or merging
    every reachable player position. Walking-only terminal goals remain edges.
    The expansion cap counts settled macro states, not a larger step allowance.
    """
    # Relax only other boulders and access to push stances, not static geometry.
    # Reverse push distance is an admissible lower bound and identifies boulder
    # dead ends without guessing a native solution or removing any obstacle.
    distances = {goal.boulder_at: 0}
    reverse_queue = [(0, goal.boulder_at)]
    while reverse_queue:
        distance, beyond = heapq.heappop(reverse_queue)
        if distance != distances[beyond]:
            continue
        if terrain.tiles[beyond[0]][beyond[1]] == STAIRS_TILE:
            continue
        for direction in Direction:
            dy, dx = direction.delta
            adjacent = beyond[0] - dy, beyond[1] - dx
            stance = adjacent[0] - dy, adjacent[1] - dx
            if (not terrain.can_stand(*stance)
                    or _walk_edge(graph, adjacent, beyond, direction) is None):
                continue
            step_cost = 1 if goal.remove_boulder and beyond == goal.boulder_at else 2
            candidate = distance + step_cost
            if candidate < distances.get(adjacent, math.inf):
                distances[adjacent] = candidate
                heapq.heappush(reverse_queue, (candidate, adjacent))

    def lower_bound(state):
        candidates = [b for b in state.boulders
                      if goal.boulder_index is None or b.sprite_index == goal.boulder_index]
        # Red leaves the player stationary. Between n pushes of the selected
        # boulder, at least n-1 walks are mandatory, in addition to reaching its
        # first adjacent stance. Other boulders cannot make these walks vanish.
        bounds = []
        for boulder in candidates:
            distance = distances.get(boulder.at, math.inf)
            if distance == 0:
                bounds.append(0)
                continue
            pushes = (distance + int(goal.remove_boulder)) / 2
            approach = max(0, abs(state.player_at[0] - boulder.at[0])
                           + abs(state.player_at[1] - boulder.at[1]) - 1)
            bounds.append(distance + max(0, pushes - 1) + approach)
        push_cost = (0 if goal.remove_boulder and not candidates else
                     min(bounds, default=math.inf))
        walk_cost = (0 if goal.player_at is None else
                     abs(state.player_at[0] - goal.player_at[0])
                     + abs(state.player_at[1] - goal.player_at[1]))
        # The required final-player walk may overlap the mandatory push walks.
        return max(push_cost, walk_cost)

    def allowed(step):
        return not (
            (step.result.player_at != step.source.player_at
             and step.result.player_at in forbidden)
            or any((at, step.direction.value) in forbidden_edges
                   for at in (step.source.player_at, step.result.player_at))
        )

    walking = {
        at: tuple((edge.target, Direction(edge.action)) for edge in edges
                  if edge.kind == "walk" and not edge.requirements
                  and edge.target not in forbidden
                  and not any((point, edge.action) in forbidden_edges
                              for point in (at, edge.target)))
        for at, edges in graph.edges.items()
    }

    best = {initial: 0}
    parents = {}
    frontier = [(lower_bound(initial), 0, 0, initial)]
    sequence = explored = 0
    while frontier:
        estimate, cost, _, state = heapq.heappop(frontier)
        if not math.isfinite(estimate):
            break
        if cost != best.get(state):
            continue
        explored += 1
        if explored > max_states:
            raise StrengthPlanningError(f"Strength search exceeded its {max_states}-state bound")
        if goal.satisfied_by(state):
            segments = []
            current = state
            while current != initial:
                previous, segment = parents[current]
                segments.append(segment)
                current = previous
            steps = tuple(step for segment in reversed(segments) for step in segment)
            return StrengthPlan((initial, *(step.result for step in steps)), steps, cost, explored)

        # Breadth-first closure is exact because each permitted walk costs one.
        paths = {state.player_at: None}
        queue = deque([state.player_at])
        occupied = state.occupied
        while queue:
            at = queue.popleft()
            for target, direction in walking.get(at, ()):
                if target not in occupied and target not in paths:
                    paths[target] = at, direction
                    queue.append(target)
        stances = {goal.player_at} if goal.player_at in paths else set()
        for boulder in state.boulders:
            for direction in Direction:
                dy, dx = direction.delta
                at = boulder.at[0] - dy, boulder.at[1] - dx
                if at in paths:
                    stances.add(at)
        for at in sorted(stances):
            standing = StrengthState(at, state.boulders)
            reverse_path = []
            cursor = at
            while paths[cursor] is not None:
                previous, direction = paths[cursor]
                reverse_path.append(StrengthStep(
                    "walk", direction, StrengthState(previous, state.boulders),
                    StrengthState(cursor, state.boulders)))
                cursor = previous
            path = tuple(reversed(reverse_path))
            successors = []
            if path and goal.satisfied_by(standing):
                successors.append((standing, path))
            for step in _neighbors(terrain, graph, standing, goal):
                if not allowed(step):
                    continue
                if step.kind == "walk":
                    continue
                else:
                    successors.append((step.result, (*path, step)))
            for following, segment in successors:
                candidate = cost + sum(step.cost for step in segment)
                if candidate >= best.get(following, candidate + 1):
                    continue
                bound = lower_bound(following)
                if not math.isfinite(bound):
                    continue
                best[following] = candidate
                parents[following] = state, segment
                sequence += 1
                heapq.heappush(frontier,
                               (candidate + bound, candidate, sequence, following))
    raise StrengthPlanningError(
        f"no legal Strength plan reaches boulder coordinate {goal.boulder_at}"
    )


def _neighbors(
    terrain: Terrain,
    graph: LocalGraph,
    state: StrengthState,
    goal: StrengthGoal,
) -> tuple[StrengthStep, ...]:
    by_coordinate = {item.at: item for item in state.boulders}
    found: list[StrengthStep] = []
    for direction in Direction:
        dy, dx = direction.delta
        adjacent = state.player_at[0] + dy, state.player_at[1] + dx
        boulder = by_coordinate.get(adjacent)
        if boulder is None:
            edge = _walk_edge(graph, state.player_at, adjacent, direction)
            if edge is None or adjacent in state.occupied:
                continue
            following = StrengthState(adjacent, state.boulders)
            found.append(StrengthStep("walk", direction, state, following))
            continue

        beyond = adjacent[0] + dy, adjacent[1] + dx
        if (
            not terrain.can_stand(*beyond)
            or beyond in state.occupied
            or terrain.tiles[beyond[0]][beyond[1]] == STAIRS_TILE
        ):
            continue
        if _walk_edge(graph, adjacent, beyond, direction) is None:
            continue
        drops_at_goal = (
            goal.remove_boulder
            and boulder.sprite_index == goal.boulder_index
            and beyond == goal.boulder_at
        )
        if drops_at_goal:
            moved = tuple(
                item
                for item in state.boulders
                if item.sprite_index != boulder.sprite_index
            )
        else:
            moved = tuple(
                sorted(
                    StrengthBoulder(item.sprite_index, beyond)
                    if item.sprite_index == boulder.sprite_index
                    else item
                    for item in state.boulders
                )
            )
        # Red moves the boulder but not the player. A repeated push therefore
        # needs a separate ordinary walk into the newly vacated square.
        following = StrengthState(state.player_at, moved)
        found.append(
            StrengthStep(
                "drop" if drops_at_goal else "push",
                direction,
                state,
                following,
                boulder.sprite_index,
            )
        )
    return tuple(found)


def _walk_edge(
    graph: LocalGraph,
    source: Coordinate,
    target: Coordinate,
    direction: Direction,
) -> LocalEdge | None:
    return next(
        (
            edge
            for edge in graph.neighbors(source)
            if edge.target == target
            and edge.kind == "walk"
            and edge.action == direction.value
            and not edge.requirements
        ),
        None,
    )


def _reconstruct(
    came_from: Mapping[StrengthState, tuple[StrengthState, StrengthStep]],
    initial: StrengthState,
    goal: StrengthState,
    cost: int,
    explored: int,
) -> StrengthPlan:
    states = [goal]
    steps: list[StrengthStep] = []
    current = goal
    while current != initial:
        previous, step = came_from[current]
        states.append(previous)
        steps.append(step)
        current = previous
    return StrengthPlan(
        states=tuple(reversed(states)),
        steps=tuple(reversed(steps)),
        cost=cost,
        explored_states=explored,
    )


def _require_live_overworld(raw: RawGameState) -> int:
    if (
        not raw.game_started
        or raw.map_id is None
        or raw.player_y is None
        or raw.player_x is None
        or raw.battle_state != 0
    ):
        raise StrengthPlanningError("Strength execution needs a controllable overworld state")
    return raw.map_id


def _protected_state(raw: RawGameState) -> tuple[object, ...]:
    return (
        raw.party_count,
        raw.party_hp,
        raw.party_status,
        raw.party_moves,
        raw.party_pp,
        raw.party_species_ids,
        raw.party_levels,
        raw.player_money,
        raw.badge_bits,
        raw.bag_items,
    )


def _require_protected(raw: RawGameState, expected: tuple[object, ...]) -> None:
    if _protected_state(raw) != expected:
        raise StrengthPlanningError("Strength execution changed protected party or bag state")


def _require_protected_except_bag(
    raw: RawGameState,
    expected: tuple[object, ...],
) -> None:
    if _protected_state(raw)[:-1] != expected[:-1]:
        raise StrengthPlanningError("resource renewal changed protected party state")


def _boulder_at(state: StrengthState, sprite_index: int) -> Coordinate:
    try:
        return next(
            item.at for item in state.boulders if item.sprite_index == sprite_index
        )
    except StopIteration as error:
        raise StrengthPlanningError(
            f"Strength state lacks planned boulder sprite {sprite_index}"
        ) from error
