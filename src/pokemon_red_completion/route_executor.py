"""Closed-loop execution for game-neutral coordinate route plans.

A route step is complete only when observation acknowledges its requested
coordinate or map transition. Sending a controller input is not evidence that
the game consumed it. Unchanged safe state is retried under a finite budget;
ordinary blocked walks may instead add a live blocker and request a new plan.
Interruptions are delegated through a typed adapter, so Pokémon battles do not
leak into the routing core.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.global_router import Coordinate
from pokemon_red_completion.route_plan import RoutePlan, RoutePlanningError, RouteStep



_interrupted_step: ContextVar[RouteStep | None] = ContextVar("interrupted_route_step", default=None)


def interrupted_route_step() -> RouteStep | None:
    """Return the movement whose attempted execution triggered this handler."""
    return _interrupted_step.get()


class RouteExecutionFailureReason(StrEnum):
    """Portable reason attached to a measured partial route failure."""

    INTERRUPTION_UNRECOVERED = "interruption_unrecovered"
    INTERRUPTION_BUDGET_EXHAUSTED = "interruption_budget_exhausted"
    PLANNER_NO_ROUTE = "planner_no_route"
    RESOURCE_UNAVAILABLE = "resource_unavailable"
    STEP_ACKNOWLEDGEMENT_EXHAUSTED = "step_acknowledgement_exhausted"
    TERMINAL_STATE_MISMATCH = "terminal_state_mismatch"
    WORLD_STATE_DIVERGED = "world_state_diverged"


class RouteExecutionError(RuntimeError):
    """Raised with measured evidence when a route fails closed."""

    def __init__(
        self,
        message: str,
        *,
        reason: RouteExecutionFailureReason = (RouteExecutionFailureReason.WORLD_STATE_DIVERGED),
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.failure: RouteExecutionFailureReport | None = None

    def attach_failure(self, failure: RouteExecutionFailureReport) -> None:
        if self.failure is not None:
            raise RuntimeError("route execution failure evidence is already attached")
        self.failure = failure


class RouteActionInterrupted(RuntimeError):
    """A compound action yielded to a live interruption, not a failed step.

    The observer must independently confirm the exact interruption kind. The
    route's existing handler, budgets and coordinate proof retain authority.
    """

    def __init__(self, interruption: str) -> None:
        if not isinstance(interruption, str) or not interruption:
            raise ValueError("a compound interruption needs its observed kind")
        super().__init__(f"compound route action entered {interruption}")
        self.interruption = interruption


@dataclass(frozen=True, slots=True)
class TraversalResource:
    """One observed step-bounded resource used while a route is executing."""

    kind: str
    remaining: int | None
    carried_units: int | None

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("a traversal resource needs a kind")
        for name, value in (
            ("remaining", self.remaining),
            ("carried_units", self.carried_units),
        ):
            if value is not None and (type(value) is not int or value < 0):  # noqa: E721
                raise ValueError(f"{name} must be a non-negative integer or unknown")


@dataclass(frozen=True, slots=True)
class TraversalSnapshot:
    """The minimum live state the generic executor is allowed to consume."""

    map_id: int
    at: Coordinate
    ready: bool
    interruption: str | None = None
    mode: str | None = None
    occupied: frozenset[Coordinate] = frozenset()
    hazards: tuple[TraversalHazard, ...] = ()
    capabilities: frozenset[str] = frozenset()
    resources: tuple[TraversalResource, ...] = ()
    last_outside_map: int | None = None


@dataclass(frozen=True, slots=True)
class TraversalHazard:
    """A temporary semantic route constraint that is not solid occupancy."""

    at: Coordinate
    kind: str

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("a traversal hazard needs a kind")


@dataclass(frozen=True, slots=True)
class InterruptionReceipt:
    """Evidence that a title adapter restored overworld control."""

    kind: str
    resumed_map: int
    resumed_at: Coordinate
    details: Mapping[str, object] = field(default_factory=dict)
    allows_relocation: bool = False
    allows_map_transition: bool = False

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("an interruption receipt needs a kind")
        if type(self.allows_relocation) is not bool:
            raise ValueError("interruption relocation permission must be boolean")
        if type(self.allows_map_transition) is not bool:
            raise ValueError("interruption map transition permission must be boolean")
        source_map = self.details.get("source_map")
        if self.allows_map_transition and (
            not self.allows_relocation
            or self.details.get("verified") is not True
            or type(source_map) is not int
            or source_map < 0
            or source_map == self.resumed_map
        ):
            raise ValueError("map transition requires a verified declared relocation")


class RouteActionPort(Protocol):
    def execute(self, action: MacroAction) -> object: ...


class TraversalObserver(Protocol):
    def observe(self) -> TraversalSnapshot: ...


class InterruptionHandler(Protocol):
    def handle(self, interruption: TraversalSnapshot) -> InterruptionReceipt: ...


class FieldBoundaryObserver(Protocol):
    """Optional stateful-handler contract; every composing wrapper forwards it.

    Call only after a verified mechanic returns settled native field control.
    Reading a traversal observation alone must never replace pre-event evidence.
    Stateless adapters need no implementation. Stateful owners validate readiness
    before replacing their baseline; forwarding must not bypass those checks.
    """

    def observe_native_field_boundary(self) -> None: ...


def observe_native_field_boundary(handler: InterruptionHandler) -> None:
    """Notify a stateful owner through the same chain that handles interruptions."""
    observe = getattr(handler, "observe_native_field_boundary", None)
    if callable(observe):
        observe()


@dataclass(frozen=True, slots=True)
class ResourceRenewalReceipt:
    """Evidence that a depleted route resource was restored in place."""

    kind: str
    map_id: int
    at: Coordinate
    before_remaining: int
    after_remaining: int
    units_consumed: int
    details: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.kind:
            raise ValueError("a resource renewal needs a kind")
        if self.before_remaining != 0:
            raise ValueError("a resource may be renewed only at its observed zero boundary")
        if type(self.after_remaining) is not int or self.after_remaining <= 0:  # noqa: E721
            raise ValueError("a renewal must restore a positive remaining amount")
        if type(self.units_consumed) is not int or self.units_consumed <= 0:  # noqa: E721
            raise ValueError("a renewal must consume a positive carried quantity")


class RouteResourceManager(Protocol):
    def renew_if_needed(
        self,
        current: TraversalSnapshot,
    ) -> ResourceRenewalReceipt | None: ...


@dataclass(frozen=True, slots=True)
class ReplanRequest:
    """Current truth and accumulated blockers supplied to a route planner."""

    current: TraversalSnapshot
    goal_map: int
    goal_at: Coordinate
    blocked: Mapping[int, frozenset[Coordinate]]
    ordinal: int


class RouteReplanner(Protocol):
    def __call__(self, request: ReplanRequest) -> RoutePlan: ...


@dataclass(frozen=True, slots=True)
class RouteExecutionLimits:
    max_step_attempts: int = 8
    max_readiness_waits: int = 16
    max_interruptions: int = 8
    max_replans: int = 4
    max_resource_renewals: int = 8
    replan_after_unchanged: int = 2
    retry_wait_frames: int = 24
    readiness_wait_frames: int = 24
    transition_settle_frames: int = 120
    transition_ready_probe_frames: int | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("max_step_attempts", self.max_step_attempts),
            ("max_readiness_waits", self.max_readiness_waits),
            ("max_interruptions", self.max_interruptions),
            ("max_replans", self.max_replans),
            ("max_resource_renewals", self.max_resource_renewals),
            ("replan_after_unchanged", self.replan_after_unchanged),
            ("retry_wait_frames", self.retry_wait_frames),
            ("readiness_wait_frames", self.readiness_wait_frames),
            ("transition_settle_frames", self.transition_settle_frames),
        ):
            if type(value) is not int or value <= 0:  # noqa: E721
                raise ValueError(f"{name} must be a positive integer")
        probe_frames = self.transition_ready_probe_frames
        if probe_frames is not None and (
            type(probe_frames) is not int or not 0 < probe_frames < self.transition_settle_frames
        ):
            raise ValueError("transition readiness probe must be shorter than the ordinary settle")
        if self.replan_after_unchanged > self.max_step_attempts:
            raise ValueError("replanning cannot begin after the step-attempt budget")


DEFAULT_ROUTE_EXECUTION_LIMITS = RouteExecutionLimits()


@dataclass(frozen=True, slots=True)
class ExecutedRouteStep:
    step: RouteStep
    movement_requests: int
    interruption_count: int


@dataclass(frozen=True, slots=True)
class RouteReplanReceipt:
    """Why a candidate changed; only settled failed steps become durable."""

    ordinal: int
    map_id: int
    at: Coordinate
    # Kept for schema compatibility with the first route evidence. For a
    # ``visible_object`` receipt this is the temporary occupied coordinate
    # that caused the replan, not a permanently blacklisted square.
    newly_blocked: Coordinate
    replacement_steps: int
    reason: str = "settled_failed_step"


@dataclass(frozen=True, slots=True)
class RouteExecutionReport:
    initial_plan: RoutePlan
    terminal: TraversalSnapshot
    executed_steps: tuple[ExecutedRouteStep, ...]
    interruptions: tuple[InterruptionReceipt, ...]
    replans: tuple[RouteReplanReceipt, ...]
    movement_requests: int
    wait_actions: int
    resource_renewals: tuple[ResourceRenewalReceipt, ...] = ()

    @property
    def passed(self) -> bool:
        return (
            self.terminal.map_id == self.initial_plan.terminal_map
            and self.terminal.at == self.initial_plan.terminal_at
            and (
                self.initial_plan.terminal_mode is None
                or self.terminal.mode == self.initial_plan.terminal_mode
            )
            and self.terminal.interruption is None
        )


@dataclass(frozen=True, slots=True)
class RouteExecutionFailureReport:
    """Measured progress retained when route execution raises."""

    initial_plan: RoutePlan
    reason: RouteExecutionFailureReason
    last_observation: TraversalSnapshot | None
    executed_steps: tuple[ExecutedRouteStep, ...]
    interruptions: tuple[InterruptionReceipt, ...]
    replans: tuple[RouteReplanReceipt, ...]
    movement_requests: int
    wait_actions: int
    resource_renewals: tuple[ResourceRenewalReceipt, ...] = ()


@dataclass(slots=True)
class _RouteExecutionTrace:
    initial_plan: RoutePlan
    last_observation: TraversalSnapshot | None = None
    executed_steps: list[ExecutedRouteStep] = field(default_factory=list)
    interruptions: list[InterruptionReceipt] = field(default_factory=list)
    replans: list[RouteReplanReceipt] = field(default_factory=list)
    movement_requests: int = 0
    wait_actions: int = 0
    resource_renewals: list[ResourceRenewalReceipt] = field(default_factory=list)

    def failure_report(
        self,
        reason: RouteExecutionFailureReason,
    ) -> RouteExecutionFailureReport:
        return RouteExecutionFailureReport(
            initial_plan=self.initial_plan,
            reason=reason,
            last_observation=self.last_observation,
            executed_steps=tuple(self.executed_steps),
            interruptions=tuple(self.interruptions),
            replans=tuple(self.replans),
            movement_requests=self.movement_requests,
            wait_actions=self.wait_actions,
            resource_renewals=tuple(self.resource_renewals),
        )


@dataclass(slots=True)
class _TracingTraversalObserver:
    delegate: TraversalObserver
    trace: _RouteExecutionTrace

    def observe(self) -> TraversalSnapshot:
        current = self.delegate.observe()
        self.trace.last_observation = current
        return current


def execute_route(
    plan: RoutePlan,
    actions: RouteActionPort,
    observer: TraversalObserver,
    *,
    interruption_handler: InterruptionHandler | None = None,
    replanner: RouteReplanner | None = None,
    resource_manager: RouteResourceManager | None = None,
    limits: RouteExecutionLimits = DEFAULT_ROUTE_EXECUTION_LIMITS,
) -> RouteExecutionReport:
    """Execute until every movement is acknowledged or a bound fails closed."""

    trace = _RouteExecutionTrace(plan)
    traced_observer = _TracingTraversalObserver(observer, trace)
    try:
        return _execute_route(
            plan,
            actions,
            traced_observer,
            interruption_handler=interruption_handler,
            replanner=replanner,
            resource_manager=resource_manager,
            limits=limits,
            trace=trace,
        )
    except RouteExecutionError as error:
        error.attach_failure(trace.failure_report(error.reason))
        raise
    except RoutePlanningError as error:
        wrapped = RouteExecutionError(
            "route replanning found no candidate",
            reason=RouteExecutionFailureReason.PLANNER_NO_ROUTE,
        )
        wrapped.attach_failure(trace.failure_report(wrapped.reason))
        raise wrapped from error


def _execute_route(
    plan: RoutePlan,
    actions: RouteActionPort,
    observer: TraversalObserver,
    *,
    interruption_handler: InterruptionHandler | None,
    replanner: RouteReplanner | None,
    resource_manager: RouteResourceManager | None,
    limits: RouteExecutionLimits,
    trace: _RouteExecutionTrace,
) -> RouteExecutionReport:
    """Execute one route while updating the caller-owned failure trace."""

    current = observer.observe()
    trace.last_observation = current
    _require_position(
        current,
        plan.macro_path.maps[0],
        plan.start_at,
        "route start",
        mode=plan.start_mode,
    )
    pending = list(plan.steps)
    executed = trace.executed_steps
    interruptions = trace.interruptions
    replans = trace.replans
    renewals = trace.resource_renewals
    blocked: dict[int, frozenset[Coordinate]] = {}

    observed_replans = len(replans)
    while pending:
        if len(replans) != observed_replans:
            # A replanner may wait for a roaming object to vacate the goal.
            # Validate its replacement against current truth before more input.
            current = observer.observe()
            trace.last_observation = current
            observed_replans = len(replans)
        step = pending[0]
        _require_position(
            current,
            step.source_map,
            step.source_at,
            "step source",
            mode=step.source_mode,
        )
        if resource_manager is not None:
            current, renewal = _renew_resource(
                current,
                observer,
                resource_manager,
            )
            trace.last_observation = current
            if renewal is not None:
                if len(renewals) >= limits.max_resource_renewals:
                    raise RouteExecutionError(
                        "route exceeded its resource-renewal budget",
                        reason=RouteExecutionFailureReason.RESOURCE_UNAVAILABLE,
                    )
                renewals.append(renewal)
        current, new_receipts, waits = _wait_until_ready(
            current,
            actions,
            observer,
            interruption_handler,
            limits,
            used_interruptions=len(interruptions),
            trace=trace,
        )
        trace.last_observation = current
        interruptions.extend(new_receipts)
        trace.wait_actions += waits
        _require_position(
            current,
            step.source_map,
            step.source_at,
            "ready step source",
            mode=step.source_mode,
        )

        if step.kind == "forced_motion":
            traversed = (*step.via, step.expected_at)
            obstruction = next(
                (
                    at
                    for at in traversed
                    if at in current.occupied or _hazard_at(current, at) is not None
                ),
                None,
            )
            if obstruction is not None:
                # No opportunistic battle resolution inside an uncontrollable
                # motion chain, even if a handler supports ordinary trainer sight.
                if replanner is None or len(replans) >= limits.max_replans:
                    raise RouteExecutionError("forced-motion path has a live obstruction")
                constraints = dict(blocked)
                constraints[current.map_id] = constraints.get(current.map_id, frozenset()) | (
                    current.occupied | frozenset(h.at for h in current.hazards)
                )
                replacement, replan_receipt = _request_replacement(
                    plan,
                    current,
                    constraints,
                    len(replans) + 1,
                    obstruction,
                    "forced_motion_obstruction",
                    replanner,
                )
                replans.append(replan_receipt)
                pending = list(replacement.steps)
                continue

        if (
            step.can_discover_blocker
            and step.expected_at in current.occupied
            and replanner is not None
            and len(replans) < limits.max_replans
        ):
            ordinal = len(replans) + 1
            replacement, replan_receipt = _request_replacement(
                plan,
                current,
                _with_live_constraints(blocked, current, interruption_handler),
                ordinal,
                step.expected_at,
                "visible_object",
                replanner,
            )
            replans.append(replan_receipt)
            pending = list(replacement.steps)
            continue

        hazard = _hazard_at(current, step.expected_at)
        if (
            step.can_discover_blocker
            and hazard is not None
            and not _handler_resolves_hazard(interruption_handler, hazard)
            and replanner is not None
            and len(replans) < limits.max_replans
        ):
            ordinal = len(replans) + 1
            replacement, replan_receipt = _request_replacement(
                plan,
                current,
                _with_live_constraints(blocked, current, interruption_handler),
                ordinal,
                step.expected_at,
                hazard.kind,
                replanner,
            )
            replans.append(replan_receipt)
            pending = list(replacement.steps)
            continue

        attempts = 0
        step_interruptions = 0
        replaced = False
        handled_hazard = (
            hazard
            if hazard is not None and _handler_resolves_hazard(interruption_handler, hazard)
            else None
        )
        while True:
            relocation_receipt = None
            if step.kind == "forced_motion" and any(
                at in current.occupied or _hazard_at(current, at) is not None
                for at in (*step.via, step.expected_at)
            ):
                raise RouteExecutionError("forced-motion path acquired a live obstruction")
            _require_interruption_capacity(len(interruptions), limits)
            yielded_interruption = None
            try:
                actions.execute(step.macro_action)
            except RouteActionInterrupted as interrupted:
                yielded_interruption = interrupted.interruption
            trace.movement_requests += 1
            attempts += 1
            observed = observer.observe()
            trace.last_observation = observed
            if yielded_interruption is not None and observed.interruption != yielded_interruption:
                raise RouteExecutionError(
                    "compound action interruption lacks matching live observation",
                    reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                )

            if (
                step.kind == "water_exit"
                and step.stays_on_map
                and step.source_mode == "water"
                and step.expected_mode == "land"
                and observed.map_id == step.source_map
                and observed.at == step.source_at
                and observed.mode == step.expected_mode
                and not observed.ready
                and observed.interruption is None
            ):
                # Red publishes walking mode before its dismount animation
                # advances the coordinate. This is not an acknowledged step
                # or a new MOVE. Wait finitely on the declared two endpoints;
                # the ordinary exact terminal check below still owns success.
                for _ in range(limits.max_readiness_waits):
                    _wait(actions, limits.readiness_wait_frames)
                    trace.wait_actions += 1
                    observed = observer.observe()
                    trace.last_observation = observed
                    if (
                        observed.map_id != step.expected_map
                        or observed.at not in {step.source_at, step.expected_at}
                        or observed.mode != step.expected_mode
                        or observed.interruption is not None
                    ):
                        raise RouteExecutionError("water exit left its declared animation")
                    if observed.ready:
                        break

            if step.kind == "forced_motion":
                # The first arrow can briefly look input-ready before its map
                # script starts. Wait at least once, never issue a second MOVE
                # inside the chain, and require the exact settled endpoint.
                entered = observed.at != step.source_at
                # A decoded chain spans several ordinary tile transitions.
                # Keep the per-tile wait bound and the enclosing route budgets,
                # rather than timing a long spinner as one short walk.
                motion_wait_limit = limits.max_readiness_waits * max(1, len(step.via))
                for wait_index in range(motion_wait_limit + 1):
                    if observed.interruption is not None:
                        raise RouteExecutionError(
                            "forced motion entered an unexpected interruption",
                            reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                        )
                    if (
                        observed.map_id != step.expected_map
                        or (observed.at not in (step.source_at, *step.via, step.expected_at))
                        or observed.mode != step.expected_mode
                    ):
                        raise RouteExecutionError("forced motion left its declared path")
                    if entered and observed.at == step.source_at:
                        raise RouteExecutionError("forced motion returned to its source")
                    entered = entered or observed.at != step.source_at
                    if (
                        wait_index
                        and observed.ready
                        and observed.at
                        in {
                            step.source_at,
                            step.expected_at,
                        }
                    ):
                        break
                    if wait_index == motion_wait_limit:
                        raise RouteExecutionError("forced motion did not settle at its endpoint")
                    _wait(actions, limits.readiness_wait_frames)
                    trace.wait_actions += 1
                    observed = observer.observe()
                    trace.last_observation = observed

            if (
                handled_hazard is not None
                and observed.interruption is None
                and _matches(
                    observed,
                    step.expected_map,
                    step.expected_at,
                    mode=step.expected_mode,
                )
            ):
                # Generation I trainer sight moves the player first and starts
                # its engagement script a few frames later.  A handler may
                # explicitly accept that semantic hazard; give the declared
                # interruption one bounded settle before acknowledging the
                # movement that entered it.
                _require_interruption_capacity(len(interruptions), limits)
                _wait(actions, limits.transition_settle_frames)
                trace.wait_actions += 1
                observed = observer.observe()
                trace.last_observation = observed

            while observed.interruption is not None:
                if len(interruptions) >= limits.max_interruptions:
                    raise RouteExecutionError(
                        "route exceeded its interruption budget",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )
                if interruption_handler is None:
                    raise RouteExecutionError(
                        f"unhandled route interruption {observed.interruption!r}",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )
                token = _interrupted_step.set(step)
                try:
                    receipt = interruption_handler.handle(observed)
                finally:
                    _interrupted_step.reset(token)
                relocation_receipt = receipt
                interruptions.append(receipt)
                step_interruptions += 1
                observed = observer.observe()
                trace.last_observation = observed
                if observed.interruption is not None and not _pending_verified_interruption(
                    receipt, observed
                ):
                    raise RouteExecutionError(
                        "interruption handler did not restore traversal",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )
                if (receipt.resumed_map, receipt.resumed_at) != (
                    observed.map_id,
                    observed.at,
                ):
                    raise RouteExecutionError(
                        "interruption receipt disagrees with resumed observation",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )

            crossed_map_before_coordinates = (
                not step.stays_on_map and observed.map_id == step.expected_map
            )
            crossed_coordinates_before_map = (
                not step.stays_on_map
                and not observed.ready
                and observed.map_id == step.source_map
                and observed.at == step.expected_at
                and (step.source_mode is None or observed.mode == step.source_mode)
            )
            declared_transient = (
                step.transient_at is not None
                and observed.map_id == step.source_map
                and observed.at == step.transient_at
                and observed.mode == step.source_mode
            )
            same_map_warp = step.kind in {"warp", "return"} and step.stays_on_map
            if (
                crossed_map_before_coordinates
                or crossed_coordinates_before_map
                or declared_transient
                or same_map_warp
            ):
                # A title adapter may declare an intermediate coordinate for a
                # single input (Gen I ledges publish the jumped tile first).
                # Map transitions can likewise publish the destination map
                # before coordinates settle, or destination coordinates before
                # the map id while control is still blocked. Same-map warps have no map-id
                # change to announce that animation, but still need settling.
                # Neither is an acknowledgement
                # until one bounded wait exposes the exact terminal state.
                _require_interruption_capacity(len(interruptions), limits)
                settle_frames = limits.transition_settle_frames
                probe_frames = limits.transition_ready_probe_frames
                if (
                    probe_frames is not None
                    and crossed_map_before_coordinates
                    and handled_hazard is None
                    and _settled_transition_landing(observed, step)
                ):
                    _wait(actions, probe_frames)
                    trace.wait_actions += 1
                    observed = observer.observe()
                    settle_frames = (
                        0 if _settled_transition_landing(observed, step)
                        else settle_frames - probe_frames
                    )
                if settle_frames:
                    _wait(actions, settle_frames)
                    trace.wait_actions += 1
                    observed = observer.observe()
                trace.last_observation = observed
                while observed.interruption is not None:
                    if len(interruptions) >= limits.max_interruptions:
                        raise RouteExecutionError(
                            "route exceeded its interruption budget",
                            reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                        )
                    if interruption_handler is None:
                        raise RouteExecutionError(
                            f"unhandled route interruption {observed.interruption!r}",
                            reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                        )
                    receipt = interruption_handler.handle(observed)
                    relocation_receipt = receipt
                    interruptions.append(receipt)
                    step_interruptions += 1
                    observed = observer.observe()
                    trace.last_observation = observed
                    if observed.interruption is not None and not _pending_verified_interruption(
                        receipt, observed
                    ):
                        raise RouteExecutionError(
                            "interruption handler did not restore traversal",
                            reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                        )
                    if (receipt.resumed_map, receipt.resumed_at) != (
                        observed.map_id,
                        observed.at,
                    ):
                        raise RouteExecutionError(
                            "interruption receipt disagrees with resumed observation",
                            reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                        )

            if declared_transient and not observed.ready and observed.interruption is None:
                # A declared ledge/transition may still be animating after the
                # first settle (for example alongside a native poison flash).
                # Only WAIT until readiness; exact destination acknowledgement
                # below remains mandatory and no movement is retried mid-step.
                observed, new_receipts, waits = _wait_until_ready(
                    observed,
                    actions,
                    observer,
                    interruption_handler,
                    limits,
                    used_interruptions=len(interruptions),
                    trace=trace,
                )
                trace.last_observation = observed
                interruptions.extend(new_receipts)
                step_interruptions += len(new_receipts)
                trace.wait_actions += waits

            if _matches(
                observed,
                step.expected_map,
                step.expected_at,
                mode=step.expected_mode,
            ):
                current = observed
                executed.append(
                    ExecutedRouteStep(
                        step=step,
                        movement_requests=attempts,
                        interruption_count=step_interruptions,
                    )
                )
                pending.pop(0)
                break

            if not _matches(
                observed,
                step.source_map,
                step.source_at,
                mode=step.source_mode,
            ):
                # Only an explicitly declared, observed interruption landing may
                # invalidate the coordinate of a step. Do not acknowledge that
                # step or invent a permanent blocker: replan to the SAME goal.
                # Unexplained drift, cross-map/mode changes, stale receipts and
                # exhausted budgets still fail closed.
                if (
                    relocation_receipt is not None
                    and relocation_receipt.allows_relocation
                    and (relocation_receipt.resumed_map, relocation_receipt.resumed_at)
                    == (observed.map_id, observed.at)
                    and observed.ready
                    and observed.interruption is None
                    and (
                        observed.map_id == step.expected_map
                        or (
                            relocation_receipt.allows_map_transition
                            and relocation_receipt.details.get("source_map") == step.expected_map
                        )
                    )
                    and observed.mode == step.expected_mode
                    and replanner is not None
                    and len(replans) < limits.max_replans
                ):
                    current = observed
                    replacement, replan_receipt = _request_replacement(
                        plan,
                        current,
                        _with_live_constraints(blocked, current, interruption_handler),
                        len(replans) + 1,
                        step.expected_at,
                        "declared_interruption_landing",
                        replanner,
                    )
                    replans.append(replan_receipt)
                    pending = list(replacement.steps)
                    replaced = True
                    break
                raise RouteExecutionError(
                    f"route drifted after {step.action}: expected "
                    f"{(step.expected_map, step.expected_at)}, observed "
                    f"{(observed.map_id, observed.at)}"
                )
            current = observed

            _require_interruption_capacity(len(interruptions), limits)
            _wait(actions, limits.retry_wait_frames)
            trace.wait_actions += 1
            current = observer.observe()
            trace.last_observation = current
            current, new_receipts, waits = _wait_until_ready(
                current,
                actions,
                observer,
                interruption_handler,
                limits,
                used_interruptions=len(interruptions),
                trace=trace,
            )
            trace.last_observation = current
            interruptions.extend(new_receipts)
            step_interruptions += len(new_receipts)
            trace.wait_actions += waits
            if _matches(
                current,
                step.expected_map,
                step.expected_at,
                mode=step.expected_mode,
            ):
                executed.append(
                    ExecutedRouteStep(
                        step=step,
                        movement_requests=attempts,
                        interruption_count=step_interruptions,
                    )
                )
                pending.pop(0)
                break
            _require_position(
                current,
                step.source_map,
                step.source_at,
                "step retry",
                mode=step.source_mode,
            )

            if (
                step.can_discover_blocker
                and step.expected_at in current.occupied
                and replanner is not None
                and len(replans) < limits.max_replans
            ):
                ordinal = len(replans) + 1
                replacement, replan_receipt = _request_replacement(
                    plan,
                    current,
                    _with_live_constraints(blocked, current, interruption_handler),
                    ordinal,
                    step.expected_at,
                    "visible_object",
                    replanner,
                )
                replans.append(replan_receipt)
                pending = list(replacement.steps)
                replaced = True
                break

            hazard = _hazard_at(current, step.expected_at)
            if (
                step.can_discover_blocker
                and hazard is not None
                and not _handler_resolves_hazard(interruption_handler, hazard)
                and replanner is not None
                and len(replans) < limits.max_replans
            ):
                ordinal = len(replans) + 1
                replacement, replan_receipt = _request_replacement(
                    plan,
                    current,
                    _with_live_constraints(blocked, current, interruption_handler),
                    ordinal,
                    step.expected_at,
                    hazard.kind,
                    replanner,
                )
                replans.append(replan_receipt)
                pending = list(replacement.steps)
                replaced = True
                break
            if hazard is not None and _handler_resolves_hazard(interruption_handler, hazard):
                handled_hazard = hazard

            # Only infer a live blocker after the input has had a bounded
            # chance to finish.  Gen I can leave the source coordinates
            # visible while a walk animation is in flight; replanning before
            # this settle would incorrectly blacklist a reachable square.
            if (
                step.can_discover_blocker
                and replanner is not None
                and attempts >= limits.replan_after_unchanged
                and len(replans) < limits.max_replans
            ):
                map_blocked = blocked.get(step.source_map, frozenset()) | {step.expected_at}
                blocked[step.source_map] = frozenset(map_blocked)
                ordinal = len(replans) + 1
                replacement, replan_receipt = _request_replacement(
                    plan,
                    current,
                    _with_live_constraints(blocked, current, interruption_handler),
                    ordinal,
                    step.expected_at,
                    "settled_failed_step",
                    replanner,
                )
                replans.append(replan_receipt)
                pending = list(replacement.steps)
                replaced = True
                break

            if attempts >= limits.max_step_attempts:
                raise RouteExecutionError(
                    f"route step {step.action} at {step.source_at} exceeded "
                    f"{limits.max_step_attempts} attempts",
                    reason=(RouteExecutionFailureReason.STEP_ACKNOWLEDGEMENT_EXHAUSTED),
                )

        if replaced:
            continue

    if resource_manager is not None:
        current, renewal = _renew_resource(
            current,
            observer,
            resource_manager,
        )
        trace.last_observation = current
        if renewal is not None:
            if len(renewals) >= limits.max_resource_renewals:
                raise RouteExecutionError(
                    "route exceeded its resource-renewal budget",
                    reason=RouteExecutionFailureReason.RESOURCE_UNAVAILABLE,
                )
            renewals.append(renewal)
    current, new_receipts, waits = _wait_until_ready(
        current,
        actions,
        observer,
        interruption_handler,
        limits,
        used_interruptions=len(interruptions),
        trace=trace,
    )
    trace.last_observation = current
    interruptions.extend(new_receipts)
    trace.wait_actions += waits
    if not _matches(current, plan.terminal_map, plan.terminal_at, mode=plan.terminal_mode):
        raise RouteExecutionError(
            "route terminal did not match the declared goal",
            reason=RouteExecutionFailureReason.TERMINAL_STATE_MISMATCH,
        )
    report = RouteExecutionReport(
        initial_plan=plan,
        terminal=current,
        executed_steps=tuple(executed),
        interruptions=tuple(interruptions),
        replans=tuple(replans),
        movement_requests=trace.movement_requests,
        wait_actions=trace.wait_actions,
        resource_renewals=tuple(renewals),
    )
    if not report.passed:
        raise RouteExecutionError(
            "route report failed its terminal contract",
            reason=RouteExecutionFailureReason.TERMINAL_STATE_MISMATCH,
        )
    return report


def _renew_resource(
    current: TraversalSnapshot,
    observer: TraversalObserver,
    manager: RouteResourceManager,
) -> tuple[TraversalSnapshot, ResourceRenewalReceipt | None]:
    try:
        receipt = manager.renew_if_needed(current)
    except RouteExecutionError as error:
        raise RouteExecutionError(
            str(error),
            reason=RouteExecutionFailureReason.RESOURCE_UNAVAILABLE,
        ) from error
    if receipt is None:
        return current, None
    observed = observer.observe()
    if (receipt.map_id, receipt.at) != (current.map_id, current.at):
        raise RouteExecutionError(
            "resource receipt disagrees with its source position",
            reason=RouteExecutionFailureReason.RESOURCE_UNAVAILABLE,
        )
    if (observed.map_id, observed.at) != (current.map_id, current.at):
        raise RouteExecutionError(
            "resource renewal moved the player",
            reason=RouteExecutionFailureReason.RESOURCE_UNAVAILABLE,
        )
    if observed.interruption is not None:
        raise RouteExecutionError(
            "resource renewal left an active interruption",
            reason=RouteExecutionFailureReason.RESOURCE_UNAVAILABLE,
        )
    resource = next((item for item in observed.resources if item.kind == receipt.kind), None)
    if resource is None or resource.remaining != receipt.after_remaining:
        raise RouteExecutionError(
            "resource receipt disagrees with renewed observation",
            reason=RouteExecutionFailureReason.RESOURCE_UNAVAILABLE,
        )
    return observed, receipt


def _with_live_constraints(
    durable: Mapping[int, frozenset[Coordinate]],
    current: TraversalSnapshot,
    interruption_handler: InterruptionHandler | None = None,
) -> dict[int, frozenset[Coordinate]]:
    # Replanning must honor the same explicit hazard capability as execution.
    # A trainer's sight is not a wall when the owned handler can resolve it.
    # Occupied squares and measured durable blockers are never relaxed.
    combined = dict(durable)
    current_constraints = current.occupied | frozenset(
        item.at
        for item in current.hazards
        if not _handler_resolves_hazard(interruption_handler, item)
    )
    if current_constraints:
        combined[current.map_id] = combined.get(current.map_id, frozenset()) | current_constraints
    return combined


def _hazard_at(snapshot: TraversalSnapshot, at: Coordinate) -> TraversalHazard | None:
    return next((item for item in snapshot.hazards if item.at == at), None)


def _handler_resolves_hazard(
    handler: InterruptionHandler | None,
    hazard: TraversalHazard,
) -> bool:
    """Require an explicit handler capability before entering a known hazard."""

    if handler is None:
        return False
    kinds: object = getattr(handler, "handled_hazard_kinds", frozenset())
    return isinstance(kinds, frozenset) and hazard.kind in kinds


def _request_replacement(
    plan: RoutePlan,
    current: TraversalSnapshot,
    blocked: Mapping[int, frozenset[Coordinate]],
    ordinal: int,
    newly_blocked: Coordinate,
    reason: str,
    replanner: RouteReplanner,
) -> tuple[RoutePlan, RouteReplanReceipt]:
    replacement = replanner(
        ReplanRequest(
            current=current,
            goal_map=plan.terminal_map,
            goal_at=plan.terminal_at,
            blocked=dict(blocked),
            ordinal=ordinal,
        )
    )
    _require_position(
        current,
        replacement.macro_path.maps[0],
        replacement.start_at,
        "replacement route start",
        mode=replacement.start_mode,
    )
    if (
        replacement.terminal_map != plan.terminal_map
        or replacement.terminal_at != plan.terminal_at
        or replacement.terminal_mode != plan.terminal_mode
    ):
        raise RouteExecutionError("replacement route changed the declared goal")
    return replacement, RouteReplanReceipt(
        ordinal=ordinal,
        map_id=current.map_id,
        at=current.at,
        newly_blocked=newly_blocked,
        replacement_steps=len(replacement.steps),
        reason=reason,
    )


def _require_interruption_capacity(used: int, limits: RouteExecutionLimits) -> None:
    """Do not initiate another input after the last budgeted interruption.

    Exact terminal observations still complete without another action. An unsafe
    observation is not made safe by this guard; the caller must retain and check it.
    """
    if used >= limits.max_interruptions:
        raise RouteExecutionError(
            "route interruption budget exhausted before further input",
            reason=RouteExecutionFailureReason.INTERRUPTION_BUDGET_EXHAUSTED,
        )


def _pending_verified_interruption(
    receipt: InterruptionReceipt,
    observed: TraversalSnapshot,
) -> bool:
    """Allow only a successor explicitly observed by the mechanic adapter.

    Every successor still needs its own bounded handler receipt and identical
    observed landing. Unclaimed interruption types retain the old failure.
    """
    return (
        observed.interruption is not None
        and receipt.details.get("verified") is True
        and receipt.details.get("pending_interruption_kind") == observed.interruption
    )


def _wait_until_ready(
    initial: TraversalSnapshot,
    actions: RouteActionPort,
    observer: TraversalObserver,
    interruption_handler: InterruptionHandler | None,
    limits: RouteExecutionLimits,
    *,
    used_interruptions: int,
    trace: _RouteExecutionTrace | None = None,
) -> tuple[TraversalSnapshot, tuple[InterruptionReceipt, ...], int]:
    current = initial
    receipts: list[InterruptionReceipt] = []
    waits = 0
    try:
        for _ in range(limits.max_readiness_waits + 1):
            if current.interruption is not None:
                if used_interruptions + len(receipts) >= limits.max_interruptions:
                    raise RouteExecutionError(
                        "route exceeded its interruption budget",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )
                if interruption_handler is None:
                    raise RouteExecutionError(
                        f"unhandled route interruption {current.interruption!r}",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )
                receipt = interruption_handler.handle(current)
                receipts.append(receipt)
                current = observer.observe()
                if current.interruption is not None and not _pending_verified_interruption(
                    receipt, current
                ):
                    raise RouteExecutionError(
                        "interruption handler did not restore traversal",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )
                if (receipt.resumed_map, receipt.resumed_at) != (
                    current.map_id,
                    current.at,
                ):
                    raise RouteExecutionError(
                        "interruption receipt disagrees with resumed observation",
                        reason=RouteExecutionFailureReason.INTERRUPTION_UNRECOVERED,
                    )
                continue
            if current.ready:
                return current, tuple(receipts), waits
            _require_interruption_capacity(used_interruptions + len(receipts), limits)
            _wait(actions, limits.readiness_wait_frames)
            waits += 1
            current = observer.observe()
        raise RouteExecutionError("route never regained input readiness")
    except RouteExecutionError:
        # A failed readiness wait must retain already resolved interruptions.
        if trace is not None:
            trace.interruptions.extend(receipts)
            trace.wait_actions += waits
        raise


def _wait(actions: RouteActionPort, frames: int) -> None:
    actions.execute(MacroAction(MacroActionKind.WAIT, repeat=frames))


def _settled_transition_landing(snapshot: TraversalSnapshot, step: RouteStep) -> bool:
    return (
        snapshot.ready
        and snapshot.interruption is None
        and _matches(snapshot, step.expected_map, step.expected_at, mode=step.expected_mode)
        and not any(hazard.at == snapshot.at for hazard in snapshot.hazards)
    )


def _matches(
    snapshot: TraversalSnapshot,
    map_id: int,
    at: Coordinate,
    *,
    mode: str | None = None,
) -> bool:
    return (
        snapshot.map_id == map_id and snapshot.at == at and (mode is None or snapshot.mode == mode)
    )


def _require_position(
    snapshot: TraversalSnapshot,
    map_id: int,
    at: Coordinate,
    label: str,
    *,
    mode: str | None = None,
) -> None:
    if not _matches(snapshot, map_id, at, mode=mode):
        raise RouteExecutionError(
            f"{label} expected {(map_id, at, mode)}, observed "
            f"{(snapshot.map_id, snapshot.at, snapshot.mode)}"
        )
