"""Closed-loop execution for adaptive, semantically observed trainer battles.

This module deliberately stays above :class:`FrameSafeExecutor`: it emits only
qualified macro-actions and consumes only the public semantic state exposed by
the revision-pinned observation adapter.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.battle_actions import BattleBoostStat
from pokemon_red_completion.battle_runtime_diagnostics import (
    BattleRuntimeDiagnostic,
    diagnose_battle_runtime,
    trace_action,
    trace_menu,
    trace_phase,
    trace_selection,
    trace_state,
)
from pokemon_red_completion.battle_schedule import (
    BattleStartScheduleController,
    bound_battle_start_schedule,
)
from pokemon_red_completion.collection_protocol import BattleStartOffset
from pokemon_red_completion.observation import (
    BattleMenuPhase,
    BattleMenuState,
    InputReadiness,
    RawGameState,
)

_WILD_BATTLE_STATE = 1
_TRAINER_BATTLE_STATE = 2
_FIGHT_COMMAND = 0
_CURRENT_PP_MASK = 0x3F
_MIN_MOVE_SLOT = 1
_MAX_MOVE_SLOT = 4
_OBJECTIVE_ID = re.compile(r"^[a-z][a-z0-9_]*$")
_BATTLE_PLAN_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,95}$")
_SEMANTIC_REF = re.compile(r"^[a-z0-9][a-z0-9._:-]{0,159}$")
_ACTIVE_BATTLE_STATE: ContextVar[int] = ContextVar(
    "pokemon_red_active_battle_state", default=_TRAINER_BATTLE_STATE
)


class BattleActionExecutor(Protocol):
    """The macro-action surface provided by ``FrameSafeExecutor``."""

    def execute(self, action: MacroAction) -> object: ...


class BattleStateReader(Protocol):
    """Semantic subset of ``PokemonRedStateReader`` used by the controller."""

    def read(self) -> RawGameState: ...

    def read_battle_menu_state(self, raw: RawGameState) -> BattleMenuState: ...

    def read_input_readiness(self) -> InputReadiness: ...


class MoveSlotPolicy(Protocol):
    """Legacy pure policy that chooses a one-based move slot from raw state."""

    def __call__(self, state: RawGameState, /) -> int: ...


class MoveDecisionSink(Protocol):
    """Non-authoritative observer of one validated move selection."""

    def __call__(self, state: RawGameState, slot: int, /) -> None: ...


class MoveDecisionGuard(Protocol):
    """Fail-closed semantic precondition checked before any policy selects."""

    def __call__(self, state: RawGameState, /) -> None: ...


class BattleGoal(StrEnum):
    """Game-neutral outcome requested by the actor for one battle."""

    WIN = "win"


class RequiredMovePolicy(StrEnum):
    """Whether the actor may rank any usable move or must use one declared move."""

    ANY_USABLE = "any_usable"
    EXACT_REQUIRED = "exact_required"


class BattleResourcePolicy(StrEnum):
    """Actor-visible resource policy for one battle."""

    NO_ADDITIONAL_CONSTRAINT = "none"
    BOUNDED_RECOVERY = "bounded_recovery"


class BattleRecoveryCapability(StrEnum):
    """Game-neutral recovery effects one bound executor can legally perform."""

    RESTORE_HP = "restore_hp"
    REVIVE_FAINTED = "revive_fainted"
    CURE_SLEEP = "cure_sleep"
    CURE_PARALYSIS = "cure_paralysis"
    CURE_POISON = "cure_poison"
    CURE_BURN = "cure_burn"
    CURE_FREEZE = "cure_freeze"
    CURE_ANY_STATUS = "cure_any_status"


class BattleSwitchCapability(StrEnum):
    """Game-neutral switch effects one bound executor can safely perform."""

    DIRECT = "direct"
    RESET_STAT_STAGES = "reset_stat_stages"
    TEMPORARY_ROLE_PIVOT = "temporary_role_pivot"
    PROTECTED_RECOVERY = "protected_recovery"


@dataclass(frozen=True, slots=True)
class BattleIntent:
    """Inference-available objective and constraints for a battle policy."""

    objective_id: str
    battle_plan_id: str
    goal: BattleGoal = BattleGoal.WIN
    required_move_policy: RequiredMovePolicy = RequiredMovePolicy.ANY_USABLE
    required_move_ref: str | None = None
    resource_policy: BattleResourcePolicy = BattleResourcePolicy.NO_ADDITIONAL_CONSTRAINT
    recovery_capabilities: frozenset[BattleRecoveryCapability] = frozenset()
    boost_capabilities: frozenset[BattleBoostStat] = frozenset()
    boost_use_limits: tuple[tuple[BattleBoostStat, int], ...] = ()
    switch_capabilities: frozenset[BattleSwitchCapability] = frozenset()
    switch_limit: int | None = None
    required_boost_before_first_move: BattleBoostStat | None = None
    minimum_hp_before_move: int | None = None
    require_status_clear_before_move: bool = False
    require_move_before_first_switch: bool = False
    require_move_between_switches: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.objective_id, str)
            or _OBJECTIVE_ID.fullmatch(self.objective_id) is None
        ):
            raise ValueError("objective_id must be a lowercase semantic objective id")
        if (
            not isinstance(self.battle_plan_id, str)
            or _BATTLE_PLAN_ID.fullmatch(self.battle_plan_id) is None
        ):
            raise ValueError("battle_plan_id must be a safe public battle identity")
        if not isinstance(self.goal, BattleGoal):
            raise TypeError("goal must be a BattleGoal")
        if not isinstance(self.required_move_policy, RequiredMovePolicy):
            raise TypeError("required_move_policy must be a RequiredMovePolicy")
        if self.required_move_policy is RequiredMovePolicy.ANY_USABLE:
            if self.required_move_ref is not None:
                raise ValueError("an unconstrained battle intent cannot name a required move")
        elif (
            not isinstance(self.required_move_ref, str)
            or _SEMANTIC_REF.fullmatch(self.required_move_ref) is None
        ):
            raise ValueError("an exact battle intent requires a safe semantic move reference")
        if not isinstance(self.resource_policy, BattleResourcePolicy):
            raise TypeError("resource_policy must be a BattleResourcePolicy")
        if not isinstance(self.recovery_capabilities, frozenset) or any(
            not isinstance(value, BattleRecoveryCapability) for value in self.recovery_capabilities
        ):
            raise TypeError("recovery_capabilities must contain recovery capabilities")
        if (
            self.recovery_capabilities
            and self.resource_policy is not BattleResourcePolicy.BOUNDED_RECOVERY
        ):
            raise ValueError("recovery capabilities require bounded recovery policy")
        if not isinstance(self.boost_capabilities, frozenset) or any(
            not isinstance(value, BattleBoostStat) for value in self.boost_capabilities
        ):
            raise TypeError("boost_capabilities must contain boost stats")
        if (
            not isinstance(self.boost_use_limits, tuple)
            or any(
                not isinstance(value, tuple)
                or len(value) != 2
                or not isinstance(value[0], BattleBoostStat)
                or type(value[1]) is not int  # noqa: E721
                or value[1] < 1
                for value in self.boost_use_limits
            )
            or len({stat for stat, _limit in self.boost_use_limits}) != len(self.boost_use_limits)
        ):
            raise TypeError("boost_use_limits must contain unique positive typed limits")
        if any(stat not in self.boost_capabilities for stat, _limit in self.boost_use_limits):
            raise ValueError("boost use limits require matching executor capabilities")
        if not isinstance(self.switch_capabilities, frozenset) or any(
            not isinstance(value, BattleSwitchCapability) for value in self.switch_capabilities
        ):
            raise TypeError("switch_capabilities must contain switch capabilities")
        if self.switch_limit is not None and (
            type(self.switch_limit) is not int or self.switch_limit < 1  # noqa: E721
        ):
            raise TypeError("switch_limit must be a positive integer or None")
        if self.switch_limit is not None and not self.switch_capabilities:
            raise ValueError("switch limit requires a switch executor capability")
        if self.required_boost_before_first_move is not None:
            if not isinstance(self.required_boost_before_first_move, BattleBoostStat):
                raise TypeError("required pre-move boost must be a boost stat or None")
            if self.required_boost_before_first_move not in self.boost_capabilities:
                raise ValueError("required pre-move boost requires a matching executor capability")
            if dict(self.boost_use_limits).get(self.required_boost_before_first_move, 0) < 1:
                raise ValueError("required pre-move boost requires a matching use budget")
        if self.minimum_hp_before_move is not None and (
            type(self.minimum_hp_before_move) is not int  # noqa: E721
            or self.minimum_hp_before_move < 1
        ):
            raise TypeError("minimum_hp_before_move must be a positive integer or None")
        if (
            self.minimum_hp_before_move is not None
            and BattleRecoveryCapability.RESTORE_HP not in self.recovery_capabilities
        ):
            raise ValueError("minimum move HP requires an HP recovery capability")
        if not isinstance(self.require_status_clear_before_move, bool):
            raise TypeError("require_status_clear_before_move must be a bool")
        status_recovery_capabilities = frozenset(
            {
                BattleRecoveryCapability.CURE_SLEEP,
                BattleRecoveryCapability.CURE_PARALYSIS,
                BattleRecoveryCapability.CURE_POISON,
                BattleRecoveryCapability.CURE_BURN,
                BattleRecoveryCapability.CURE_FREEZE,
                BattleRecoveryCapability.CURE_ANY_STATUS,
            }
        )
        if (
            self.require_status_clear_before_move
            and not self.recovery_capabilities & status_recovery_capabilities
        ):
            raise ValueError("status-clear move constraint requires a status recovery capability")
        if not isinstance(self.require_move_before_first_switch, bool):
            raise TypeError("require_move_before_first_switch must be a bool")
        if self.require_move_before_first_switch and not self.switch_capabilities:
            raise ValueError("initial switch residency requires a switch executor capability")
        if not isinstance(self.require_move_between_switches, bool):
            raise TypeError("require_move_between_switches must be a bool")
        if self.require_move_between_switches and not self.switch_capabilities:
            raise ValueError("switch residency requires a switch executor capability")


@dataclass(frozen=True, slots=True)
class BattlePolicyObservation:
    """Raw battle evidence paired with the planner intent available at inference."""

    state: RawGameState
    intent: BattleIntent | None

    def __post_init__(self) -> None:
        if not isinstance(self.state, RawGameState):
            raise TypeError("state must be a RawGameState")
        if self.intent is not None and not isinstance(self.intent, BattleIntent):
            raise TypeError("intent must be a BattleIntent or None")


@dataclass(frozen=True, slots=True)
class BattleTurnExecution:
    """Observed boundary of exactly one selected battle turn.

    This is deliberately a Red-adapter result rather than a learner target.
    The controller reports only the mechanically proved fact that the selected
    move spent PP (or was observably replaced after executing).  The cartridge
    states let an independent outcome projector decide what changed and whether
    that result was good or bad.
    """

    initial_state: RawGameState
    final_state: RawGameState
    selected_slot: int
    actions_executed: int
    frames_executed: int
    move_executed: bool
    pre_attack_frames: int = 0
    terminal_enemy_roster_hp: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.initial_state, RawGameState) or not isinstance(
            self.final_state, RawGameState
        ):
            raise TypeError("battle turn states must be RawGameState values")
        if (
            type(self.selected_slot) is not int  # noqa: E721
            or not _MIN_MOVE_SLOT <= self.selected_slot <= _MAX_MOVE_SLOT
        ):
            raise ValueError("selected_slot must be a one-based move slot")
        if type(self.actions_executed) is not int or self.actions_executed < 1:  # noqa: E721
            raise ValueError("actions_executed must be a positive integer")
        if type(self.frames_executed) is not int or self.frames_executed < 1:  # noqa: E721
            raise ValueError("frames_executed must be a positive integer")
        if type(self.move_executed) is not bool:  # noqa: E721
            raise TypeError("move_executed must be a bool")
        if (
            type(self.pre_attack_frames) is not int  # noqa: E721
            or not 0 <= self.pre_attack_frames <= self.frames_executed
        ):
            raise ValueError("pre_attack_frames must fit inside the execution frame count")
        if self.terminal_enemy_roster_hp is not None and (
            not isinstance(self.terminal_enemy_roster_hp, tuple)
            or not 1 <= len(self.terminal_enemy_roster_hp) <= 6
            or any(type(hp) is not int or hp < 0 for hp in self.terminal_enemy_roster_hp)  # noqa: E721
        ):
            raise ValueError("terminal enemy roster HP is invalid")


@dataclass(frozen=True, slots=True)
class BattlePolicyBoundary:
    """A live MAIN-menu state reached before any move policy was queried."""

    state: RawGameState
    actions_executed: int
    frames_executed: int

    def __post_init__(self) -> None:
        if not isinstance(self.state, RawGameState):
            raise TypeError("battle policy boundary state must be a RawGameState")
        for name in ("actions_executed", "frames_executed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:  # noqa: E721
                raise ValueError(f"{name} must be a non-negative integer")
        if (self.actions_executed == 0) is not (self.frames_executed == 0):
            raise ValueError("battle policy boundary action and frame evidence disagree")


class IntentAwareMoveSlotPolicy(Protocol):
    """Policy interface for learned rankers that consume planner constraints."""

    def choose_move(self, observation: BattlePolicyObservation, /) -> int: ...


class BattlePolicyOverride(Protocol):
    """Deployment policy that may defer one decision to the routed teacher."""

    def choose_move(
        self,
        observation: BattlePolicyObservation,
        fallback: Callable[[], int],
        /,
    ) -> int: ...


class BattleDecisionObserver(Protocol):
    """Encode a validated policy choice without persisting privileged raw state."""

    def note_instrumentation_failure(self) -> None: ...

    def battle_started(self, *, intent: BattleIntent | None) -> None: ...

    def battle_finished(self) -> None: ...

    def decision_scope(
        self,
        *,
        policy_state: RawGameState,
        policy_menu: BattleMenuState,
        selected_slot: int,
        intent: BattleIntent | None,
    ) -> AbstractContextManager[None]: ...


class BattleScheduleObserver(Protocol):
    """Record collection-harness applications without action authority."""

    def note_instrumentation_failure(self) -> None: ...

    def offset_applied(
        self,
        *,
        intent: BattleIntent,
        offset: BattleStartOffset,
        before_state: RawGameState,
        before_menu: BattleMenuState,
        after_state: RawGameState,
        after_menu: BattleMenuState,
    ) -> None: ...


_BATTLE_DECISION_OBSERVER: ContextVar[BattleDecisionObserver | None] = ContextVar(
    "pokemon_red_battle_decision_observer",
    default=None,
)
_BATTLE_SCHEDULE_OBSERVER: ContextVar[BattleScheduleObserver | None] = ContextVar(
    "pokemon_red_battle_schedule_observer",
    default=None,
)
_BATTLE_POLICY_OVERRIDE: ContextVar[BattlePolicyOverride | None] = ContextVar(
    "pokemon_red_battle_policy_override",
    default=None,
)


def battle_policy_override_active() -> bool:
    """Report whether a learned deployment policy currently owns move selection."""

    return _BATTLE_POLICY_OVERRIDE.get() is not None


class BattleRuntimeError(RuntimeError):
    """Raised when a trainer battle loses required semantic evidence."""

    battle_runtime_diagnostic: BattleRuntimeDiagnostic | None = None


class ActiveBattlerFaintedError(BattleRuntimeError):
    """The native active battler fainted;callers may own scoped recovery."""


class BattleRuntimeTimeoutError(BattleRuntimeError):
    """Raised when a battle does not finish inside its bounded pulse budget."""


@dataclass(frozen=True, slots=True)
class BattleRuntimeTiming:
    """Frame waits and finite retry budgets for one adaptive trainer battle."""

    # None denotes an inherited default. Explicit caller timings keep their value.
    dialogue_wait_frames: int | None = None
    menu_wait_frames: int | None = None
    attack_wait_frames: int | None = None
    completion_wait_frames: int = 1
    max_runtime_pulses: int = 360
    max_main_navigation_pulses: int = 4
    max_move_menu_transition_pulses: int = 4
    max_move_navigation_pulses: int = 4
    max_pp_confirmation_pulses: int = 12
    max_attack_confirmation_pulses: int = 3
    max_post_attack_transition_pulses: int = 12
    max_sleep_recovery_pulses: int = 48
    max_sleep_reapplications: int = 2
    max_sleep_turns_per_decision: int = 21
    required_ready_reads: int = 2

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        if value is None and name in _PHASE_WAITS:
            from . import league_pacing_phase
            return _PHASE_WAITS[name][int(not league_pacing_phase.fuji_reached or league_pacing_phase.active)]
        return value

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


_PHASE_WAITS = {"dialogue_wait_frames": (180, 90), "menu_wait_frames": (120, 30),
                "attack_wait_frames": (180, 90)}
DEFAULT_BATTLE_RUNTIME_TIMING = BattleRuntimeTiming()


def recovery_action_due(
    *,
    hp: int,
    status: int,
    safe_hp: int,
    decisions_made: int,
    last_recovery_decision: int,
) -> bool:
    """Require one actor decision between consecutive recovery-item turns."""

    return (hp < safe_hp or bool(status)) and decisions_made != last_recovery_decision


@contextmanager
def bind_battle_decision_observer(
    observer: BattleDecisionObserver,
) -> Iterator[None]:
    """Install one concurrency-local observer for the duration of a recorded run."""

    for method_name in ("battle_started", "battle_finished", "decision_scope"):
        method = getattr(observer, method_name, None)
        if not callable(method):
            raise TypeError(f"observer must provide {method_name}")
    if not callable(getattr(observer, "note_instrumentation_failure", None)):
        raise TypeError("observer must provide note_instrumentation_failure")
    token = _BATTLE_DECISION_OBSERVER.set(observer)
    try:
        yield
    finally:
        _BATTLE_DECISION_OBSERVER.reset(token)


@contextmanager
def bind_battle_schedule_observer(
    observer: BattleScheduleObserver,
) -> Iterator[None]:
    """Install one private metadata observer for schedule attestations."""

    for method_name in ("note_instrumentation_failure", "offset_applied"):
        if not callable(getattr(observer, method_name, None)):
            raise TypeError(f"schedule observer must provide {method_name}")
    if _BATTLE_SCHEDULE_OBSERVER.get() is not None:
        raise BattleRuntimeError("a battle schedule observer is already bound")
    token = _BATTLE_SCHEDULE_OBSERVER.set(observer)
    try:
        yield
    finally:
        _BATTLE_SCHEDULE_OBSERVER.reset(token)


@contextmanager
def bind_battle_policy_override(policy: BattlePolicyOverride) -> Iterator[None]:
    """Install one model-assisted policy above every adaptive battle runtime."""

    if not callable(getattr(policy, "choose_move", None)):
        raise TypeError("battle policy override must provide choose_move")
    if _BATTLE_POLICY_OVERRIDE.get() is not None:
        raise BattleRuntimeError("a battle policy override is already bound")
    token = _BATTLE_POLICY_OVERRIDE.set(policy)
    try:
        yield
    finally:
        _BATTLE_POLICY_OVERRIDE.reset(token)


class _MeasuredTurnExecutor:
    """Count the exact controller work reported by ``FrameSafeExecutor``."""

    def __init__(self, delegate: BattleActionExecutor) -> None:
        self._delegate = delegate
        self.actions_executed = 0
        self.frames_executed = 0

    def execute(self, action: MacroAction) -> object:
        result = self._delegate.execute(action)
        frames = getattr(result, "frames", None)
        if type(frames) is not int or frames < 1:  # noqa: E721
            raise BattleRuntimeError(
                "bounded battle-turn execution requires exact positive frame evidence."
            )
        self.actions_executed += 1
        self.frames_executed += frames
        return result


@diagnose_battle_runtime
def advance_battle_to_policy_boundary(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    expected_battle_state: int,
    timing: BattleRuntimeTiming = DEFAULT_BATTLE_RUNTIME_TIMING,
    label: str = "battle policy boundary",
) -> BattlePolicyBoundary:
    """Advance battle-introduction dialogue to MAIN without selecting a move."""

    if (
        not isinstance(expected_map, int)
        or isinstance(expected_map, bool)
        or not 0 <= expected_map <= 0xFF
    ):
        raise ValueError("expected_map must be an unsigned one-byte map id")
    if expected_battle_state not in {_WILD_BATTLE_STATE, _TRAINER_BATTLE_STATE}:
        raise ValueError("expected_battle_state must identify a wild or trainer battle")
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string")

    measured = _MeasuredTurnExecutor(executor)
    token = _ACTIVE_BATTLE_STATE.set(expected_battle_state)
    try:
        for _ in range(timing.max_runtime_pulses):
            raw = reader.read()
            # During native send-out, the active slot can still point to a
            # fainted lead. Wait neutrally or acknowledge an authenticated
            # introduction; never mistake send-out for a forced switch.
            if raw.battler_hp == 0 and raw.party_hp and any(raw.party_hp):
                _require_present_turn_state(
                    raw,
                    expected_map=expected_map,
                    label=label,
                    allow_player_faint=True,
                )
                if raw.battle_state != expected_battle_state:
                    raise BattleRuntimeError(f"{label} ended before a policy boundary.")
                menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
                if menu.phase is BattleMenuPhase.UNKNOWN:
                    observer_name = (
                        "wild_introduction_visible"
                        if expected_battle_state == _WILD_BATTLE_STATE
                        else "trainer_introduction_visible"
                    )
                    intro = getattr(reader, observer_name, None)
                    if callable(intro) and intro(raw):
                        _pulse(
                            measured,
                            MacroAction(MacroActionKind.CONFIRM),
                            timing.dialogue_wait_frames,
                        )
                    else:
                        _wait(measured, timing.dialogue_wait_frames)
                    continue
            _require_present_state(raw, expected_map=expected_map, label=label)
            if raw.battle_state != expected_battle_state:
                raise BattleRuntimeError(f"{label} ended before a policy boundary.")
            prompt = getattr(reader, "trainer_switch_prompt_visible", None)
            if (expected_battle_state == _TRAINER_BATTLE_STATE and callable(prompt)
                    and prompt(raw) is True):
                # This newly arrived prompt is already owned by the local
                # battle policy. Do not confirm YES and enter an unowned party menu.
                return BattlePolicyBoundary(state=raw, actions_executed=measured.actions_executed,
                                            frames_executed=measured.frames_executed)
            menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
            if menu.phase is BattleMenuPhase.MAIN:
                if raw.enemy_hp is None or raw.enemy_hp <= 0:
                    raise BattleRuntimeError(f"{label} lacks a live opponent.")
                return BattlePolicyBoundary(
                    state=raw,
                    actions_executed=measured.actions_executed,
                    frames_executed=measured.frames_executed,
                )
            if menu.phase is BattleMenuPhase.MOVE:
                initial_pp = raw.battler_pp
                _pulse(
                    measured,
                    MacroAction(MacroActionKind.CANCEL),
                    timing.menu_wait_frames,
                )
                normalized = reader.read()
                _require_active_trainer_state(
                    normalized,
                    expected_map=expected_map,
                    label=label,
                )
                if normalized.battler_pp != initial_pp:
                    raise BattleRuntimeError(
                        f"{label} changed PP while cancelling an unowned move menu."
                    )
                continue
            _pulse(
                measured,
                MacroAction(MacroActionKind.CONFIRM),
                timing.dialogue_wait_frames,
            )
    finally:
        _ACTIVE_BATTLE_STATE.reset(token)
    raise BattleRuntimeTimeoutError(f"{label} exceeded its bounded introduction pulses.")


@diagnose_battle_runtime
def execute_bounded_battle_move_turn(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    selected_slot: int,
    expected_battle_state: int,
    minimum_pre_attack_frames: int | None = None,
    settle_to_next_decision: bool = False,
    timing: BattleRuntimeTiming = DEFAULT_BATTLE_RUNTIME_TIMING,
    label: str = "bounded battle turn",
) -> BattleTurnExecution:
    """Execute one semantic move choice and observe its bounded result.

    Unlike :func:`run_adaptive_trainer_battle`, this entry point never calls a
    teacher or policy and never continues to the next decision.  It reuses the
    same cursor, PP-decrement, controller-release, and transition gates as the
    qualified full-battle runtime.  The caller owns candidate selection and
    independently converts the returned cartridge states into an outcome.
    """

    if (
        not isinstance(expected_map, int)
        or isinstance(expected_map, bool)
        or not 0 <= expected_map <= 0xFF
    ):
        raise ValueError("expected_map must be an unsigned one-byte map id")
    if expected_battle_state not in {_WILD_BATTLE_STATE, _TRAINER_BATTLE_STATE}:
        raise ValueError("expected_battle_state must identify a wild or trainer battle")
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string")
    if minimum_pre_attack_frames is not None and (
        type(minimum_pre_attack_frames) is not int  # noqa: E721
        or minimum_pre_attack_frames < 1
    ):
        raise ValueError("minimum_pre_attack_frames must be a positive integer or None")
    if not isinstance(settle_to_next_decision, bool):
        raise TypeError("settle_to_next_decision must be a bool")
    if _BATTLE_POLICY_OVERRIDE.get() is not None:
        raise BattleRuntimeError(
            f"{label} cannot run while a global battle-policy override is active."
        )

    token = _ACTIVE_BATTLE_STATE.set(expected_battle_state)
    try:
        initial = reader.read()
        _require_present_state(initial, expected_map=expected_map, label=label)
        if initial.battle_state != expected_battle_state:
            raise BattleRuntimeError(f"{label} must start in battle state {expected_battle_state}.")
        menu = _validated_menu(reader.read_battle_menu_state(initial), label=label)
        if menu.phase is not BattleMenuPhase.MAIN:
            raise BattleRuntimeError(f"{label} must start at the semantic MAIN menu.")
        if initial.enemy_hp is None or initial.enemy_hp <= 0:
            raise BattleRuntimeError(f"{label} lacks a live opponent at the policy boundary.")

        slot = _choose_usable_slot(
            lambda _state: selected_slot,
            initial,
            intent=None,
            label=label,
        )
        if slot != selected_slot:
            raise BattleRuntimeError(f"{label} did not preserve its requested move slot.")
        initial_pp = _current_pp(initial, slot=slot, label=label)
        measured = _MeasuredTurnExecutor(executor)
        observed_pre_attack_frames = 0
        selected_move_submitted = False

        def equalize_and_record_pre_attack_frames() -> None:
            nonlocal observed_pre_attack_frames, selected_move_submitted
            if minimum_pre_attack_frames is not None:
                remaining = minimum_pre_attack_frames - measured.frames_executed
                if remaining < 0:
                    raise BattleRuntimeError(
                        f"{label} exceeded its counterfactual pre-attack frame target."
                    )
                if remaining:
                    measured.execute(MacroAction(MacroActionKind.WAIT, repeat=remaining))
                if measured.frames_executed != minimum_pre_attack_frames:
                    raise BattleRuntimeError(
                        f"{label} could not prove its counterfactual pre-attack frame target."
                    )
            observed_pre_attack_frames = measured.frames_executed
            # This callback is reached only after the requested move cursor is
            # proved, immediately before its confirmation. Early suppressed
            # FIGHT/menu transitions do not acquire this selected-move authority.
            selected_move_submitted = True

        move_executed = _execute_policy_turn(
            reader,
            measured,
            expected_map=expected_map,
            initial_raw=initial,
            initial_menu=menu,
            slot=slot,
            initial_pp=initial_pp,
            required_move_id=None,
            timing=timing,
            label=label,
            before_attack=equalize_and_record_pre_attack_frames,
            allow_player_faint=True,
            return_after_suppressed_turn=settle_to_next_decision,
        )
        if settle_to_next_decision:
            move_executed = _await_next_battle_decision(
                reader,
                measured,
                expected_map=expected_map,
                expected_battle_state=expected_battle_state,
                initial_raw=initial,
                slot=slot,
                move_executed=move_executed,
                allow_delayed_selected_spend=selected_move_submitted,
                timing=timing,
                label=label,
            )
        final = reader.read()
        _require_present_turn_state(
            final,
            expected_map=expected_map,
            label=label,
            allow_player_faint=True,
        )
        if final.battle_state not in {0, expected_battle_state}:
            raise BattleRuntimeError(f"{label} changed to an unsupported battle state.")
        return BattleTurnExecution(
            initial_state=initial,
            final_state=final,
            selected_slot=slot,
            actions_executed=measured.actions_executed,
            frames_executed=measured.frames_executed,
            move_executed=move_executed,
            pre_attack_frames=observed_pre_attack_frames,
            terminal_enemy_roster_hp=(
                _terminal_enemy_roster_hp(reader)
                if expected_battle_state == _TRAINER_BATTLE_STATE and final.battle_state == 0
                else None
            ),
        )
    finally:
        _ACTIVE_BATTLE_STATE.reset(token)


def settle_wild_double_knockout(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    timing: BattleRuntimeTiming = DEFAULT_BATTLE_RUNTIME_TIMING,
) -> RawGameState:
    """Settle a terminal wild double KO after any owned action, including switching."""
    raw = reader.read()
    if not (
        raw.battle_state == _WILD_BATTLE_STATE
        and raw.map_id == expected_map
        and raw.battler_hp == 0
        and raw.enemy_hp == 0
        and raw.party_hp is not None
        and any(hp > 0 for hp in raw.party_hp)
    ):
        raise BattleRuntimeError("wild double KO lacks a terminal encounter with living reserve")
    token = _ACTIVE_BATTLE_STATE.set(_WILD_BATTLE_STATE)
    try:
        _await_next_battle_decision(
            reader,
            executor,
            expected_map=expected_map,
            expected_battle_state=_WILD_BATTLE_STATE,
            initial_raw=raw,
            slot=1,
            move_executed=False,
            timing=timing,
            label="wild double KO",
        )
    finally:
        _ACTIVE_BATTLE_STATE.reset(token)
    final = reader.read()
    if final.battle_state != 0 or final.enemy_hp != 0:
        raise BattleRuntimeError("wild double KO failed to settle its terminal encounter")
    return final


def trainer_double_knockout_roster_pending(
    raw: RawGameState, roster: tuple[int, ...] | None
) -> bool:
    """Referee-only proof that the active KO is the last possible opponent.

    Gen I can leave that member's party HP stale until faint dialogue finishes.
    Never admit an unknown index, malformed roster or another living opponent.
    """
    index = raw.enemy_party_position
    return bool(
        raw.battle_state == _TRAINER_BATTLE_STATE
        and raw.battler_hp == 0
        and raw.enemy_hp == 0
        and raw.party_hp is not None
        and any(hp > 0 for hp in raw.party_hp)
        and roster
        and type(index) is int
        and 0 <= index < len(roster)
        and all(type(hp) is int and hp >= 0 for hp in roster)
        and all(hp == 0 for slot, hp in enumerate(roster) if slot != index)
    )


def settle_trainer_double_knockout(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    timing: BattleRuntimeTiming = DEFAULT_BATTLE_RUNTIME_TIMING,
    allow_pending_active_hp: bool = False,
) -> RawGameState:
    """Finish last-opponent faint text, never choose a reserve for a finished fight."""
    roster_reader = getattr(reader, "read_enemy_party_roster_hp", None)
    if not callable(roster_reader):
        raise BattleRuntimeError("trainer double KO requires observed whole-opponent HP")
    raw = reader.read()
    roster = roster_reader()
    if type(allow_pending_active_hp) is not bool:
        raise BattleRuntimeError("trainer double KO pending-HP support requires a boolean")
    pending = allow_pending_active_hp and trainer_double_knockout_roster_pending(raw, roster)
    if not (
        raw.battle_state == _TRAINER_BATTLE_STATE
        and raw.map_id == expected_map
        and raw.battler_hp == 0
        and raw.enemy_hp == 0
        and raw.party_hp is not None
        and any(hp > 0 for hp in raw.party_hp)
        and roster
        and (all(type(hp) is int and hp == 0 for hp in roster) or pending)
    ):
        raise BattleRuntimeError("trainer double KO lacks a defeated roster and living reserve")
    opponent_index, roster_count = raw.enemy_party_position, len(roster)
    normal_limit = timing.max_post_attack_transition_pulses
    evolution_is_visible = getattr(reader, "read_native_evolution_caption", None)
    # Ordinary terminal text keeps the original bound. A recognized evolution
    # proves a native scene still in progress after the committed last KO.
    continuing_evolution = False
    for pulse in range(normal_limit + 101):
        raw = reader.read()
        observed_roster = roster_reader()
        if raw.map_id != expected_map:
            raise BattleRuntimeError("trainer double KO left its authenticated map")
        if raw.battle_state == 0:
            if pending and (
                raw.enemy_hp != 0
                or not observed_roster
                or len(observed_roster) != roster_count
                or any(type(hp) is not int or hp != 0 for hp in observed_roster)
                or not raw.party_hp
                or not any(hp > 0 for hp in raw.party_hp)
            ):
                raise BattleRuntimeError("trainer double KO terminal did not flush defeated roster")
            return raw
        if (
            raw.battle_state != _TRAINER_BATTLE_STATE
            or raw.battler_hp != 0
            or raw.enemy_hp != 0
            or not observed_roster
            or (
                pending
                and (
                    raw.enemy_party_position != opponent_index
                    or len(observed_roster) != roster_count
                    or not trainer_double_knockout_roster_pending(raw, observed_roster)
                )
            )
            or (not pending and any(type(hp) is not int or hp != 0 for hp in observed_roster))
        ):
            raise BattleRuntimeError("trainer double KO changed its terminal boundary")
        if pulse == normal_limit:
            if not callable(evolution_is_visible) or not evolution_is_visible():
                break
            continuing_evolution = True
        if pulse == normal_limit + 100:
            break
        if continuing_evolution:
            if not any(raw.party_hp or ()) or reader.read_battle_menu_state(raw).phase is not BattleMenuPhase.UNKNOWN:
                raise BattleRuntimeError("trainer double KO evolution changed the observed menu or living reserve")
            if reader.read_bottom_dialogue_box_visible():
                _pulse(executor, MacroAction(MacroActionKind.CONFIRM), 16)
            else:
                _wait(executor, 16)
        else:
            _pulse(executor, MacroAction(MacroActionKind.CONFIRM), timing.attack_wait_frames)
    raise BattleRuntimeError("trainer double KO exceeded its terminal dialogue bound")


def _automatic_trapping_spend_after_enemy_switch(initial, current, *, slot):
    """Observe a cartridge-owned trapping continuation against a newly sent trainer Pokémon."""
    if (initial.battle_state != _TRAINER_BATTLE_STATE or current.battle_state != _TRAINER_BATTLE_STATE
            or initial.player_using_trapping_move is not True
            or type(initial.active_party_index) is not int or initial.active_party_index != current.active_party_index
            or initial.party_species_ids != current.party_species_ids or initial.battler_moves != current.battler_moves):
        return False
    old, new = initial.enemy_party_position, current.enemy_party_position
    roster = current.enemy_party_hp
    if (type(old) is not int or type(new) is not int or old == new or not isinstance(roster, tuple)
            or not (0 <= old < len(roster) and 0 <= new < len(roster)) or not roster[old]
            or not initial.enemy_hp or not current.enemy_hp):
        return False
    moves = initial.battler_moves
    if not moves or not 1 <= slot <= len(moves):
        return False
    from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
    trapping = [index for index, move in enumerate(moves, 1) if move
                and RED_BATTLE_CATALOG.move_effect(pokemon_red_move_ref(move)) == "TRAPPING_EFFECT"]
    return trapping == [slot]


def _automatic_trapping_spent_slot(before, after):
    """Resolve the cartridge's ongoing trap independently of the unsubmitted menu proposal."""
    old, new = before.battler_pp, after.battler_pp
    if not old or not new or len(old) != len(new):
        return None
    changed = [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
    if len(changed) != 1:
        return None
    i = changed[0]
    if old[i] - new[i] != 1 or old[i] & 0xC0 != new[i] & 0xC0:
        return None
    if not _automatic_trapping_spend_after_enemy_switch(before, after, slot=i + 1):
        return None
    old_party, new_party = before.party_pp, after.party_pp
    if not old_party or not new_party or len(old_party) != len(new_party):
        return None
    active = before.active_party_index
    if not 0 <= active < len(old_party) or old_party[active] != old or new_party[active] != new:
        return None
    if any(a != b for k, (a, b) in enumerate(zip(old_party, new_party, strict=True)) if k != active):
        return None
    return i + 1


def _await_next_battle_decision(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    expected_battle_state: int,
    initial_raw: RawGameState,
    slot: int,
    move_executed: bool,
    timing: BattleRuntimeTiming,
    label: str,
    allow_delayed_selected_spend: bool = False,
) -> bool:
    """Finish one submitted action and report its observed selected PP spend."""

    if type(allow_delayed_selected_spend) is not bool:
        raise BattleRuntimeError(f"{label} lacks explicit selected-move settlement authority.")

    allocation_witness = None
    automatic_trapping_slot = None

    def verify_settlement_pp(raw: RawGameState) -> None:
        nonlocal move_executed, allocation_witness, automatic_trapping_slot
        if any(_automatic_level_up_move_allocation(initial_raw, raw, index) for index in range(4)):
            allocation_witness = raw
        if (move_executed or automatic_trapping_slot is not None) and raw.battle_state != 0:
            physical_slot = slot if move_executed else automatic_trapping_slot
            _verify_selected_turn_pp(initial_raw, raw, slot=physical_slot, label=label, automatic_allocation_witness=allocation_witness)
        elif raw.battle_state == expected_battle_state:
            if _original_battler_pp_vector(initial_raw, raw, label=label) == initial_raw.battler_pp:
                return
            if _unspent_level_up_pp_allocation(initial_raw, raw, automatic_allocation_witness=allocation_witness):
                # A trapping continuation can finish a foe without submitting
                # another move. Automatic empty-slot learning allocates PP;
                # it does not prove a selected move spend or a new attack.
                return
            if (
                allow_delayed_selected_spend
                and type(initial_raw.active_party_index) is int
                and 0 <= initial_raw.active_party_index < 6
                and initial_raw.active_party_index == raw.active_party_index
                and initial_raw.battler_moves is not None
                and initial_raw.battler_moves == raw.battler_moves
            ):
                # A submitted move can spend after a transient Disable gate.
                # No new attack is selected here: the existing whole-vector
                # verifier permits exactly its one spend, and remains active
                # after promotion to reject any second or other-slot spend.
                _verify_selected_turn_pp(initial_raw, raw, slot=slot, label=label, automatic_allocation_witness=allocation_witness)
                move_executed = True
            elif not allow_delayed_selected_spend and (spent_slot := _automatic_trapping_spent_slot(initial_raw, raw)) is not None:
                _verify_selected_turn_pp(initial_raw, raw, slot=spent_slot, label=label)
                automatic_trapping_slot = spent_slot
                trace_phase("automatic_trapping_spend_after_enemy_switch")
            else:
                raise BattleRuntimeError(f"{label} changed PP while settling an unspent turn.")

    # Attack progress and a proved final knockout have separate finite text
    # allowances. A late KO must not inherit an already exhausted animation
    # budget. This grants no new attack, replacement choice or live-foe retry.
    normal_limit = timing.max_post_attack_transition_pulses
    terminal_limit = None
    for pulse in range(2 * normal_limit + 1):
        raw = reader.read()
        _require_present_turn_state(
            raw, expected_map=expected_map, label=label, allow_player_faint=True
        )
        # The selected spend was already proved before settlement. Once battle
        # state exits, scripted post-battle healing may restore PP; it is not a
        # second in-battle action and must not be mistaken for one.
        verify_settlement_pp(raw)
        if raw.battle_state == 0:
            return move_executed
        if raw.battle_state != expected_battle_state:
            raise BattleRuntimeError(f"{label} changed to an unsupported battle state.")
        terminal_roster = (
            _terminal_enemy_roster_hp(reader)
            if expected_battle_state == _TRAINER_BATTLE_STATE and raw.enemy_hp == 0
            else None
        )
        final_knockout = raw.enemy_hp == 0 and (
            expected_battle_state == _WILD_BATTLE_STATE
            or (
                isinstance(terminal_roster, tuple)
                and 1 <= len(terminal_roster) <= 6
                and all(type(hp) is int and hp == 0 for hp in terminal_roster)
            )
        )
        if terminal_limit is not None and not final_knockout:
            raise BattleRuntimeError(f"{label} changed terminal knockout while settling.")
        if final_knockout and terminal_limit is None:
            terminal_limit = pulse + normal_limit
        limit = normal_limit if terminal_limit is None else terminal_limit
        if (raw.battler_hp or 0) == 0:
            if (
                expected_battle_state == _WILD_BATTLE_STATE
                and raw.enemy_hp == 0
                and raw.party_hp is not None
                and any(hp > 0 for hp in raw.party_hp)
            ):
                # A wild double KO with a living reserve ends the encounter
                # after faint text; it does not offer a replacement choice.
                # Settle that terminal before asking the model to switch.
                if pulse == limit:
                    break
                _pulse(executor, MacroAction(MacroActionKind.CONFIRM), timing.attack_wait_frames)
                continue
            return move_executed
        if _preserve_moves_at_learning_prompt(reader, executor, raw, timing=timing):
            continue
        if expected_battle_state == _TRAINER_BATTLE_STATE and _trainer_switch_prompt_visible(
            reader, raw
        ):
            # This is a fresh player decision, not dialogue. Confirming here
            # silently chooses YES and can strand the actor in the party menu.
            return move_executed
        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
        if menu.phase is BattleMenuPhase.MAIN:
            # A one-frame MAIN signature can be stale during animation. Verify
            # that the next decision remains available without pressing A.
            _wait(executor, timing.menu_wait_frames)
            stable = reader.read()
            _require_present_turn_state(
                stable, expected_map=expected_map, label=label, allow_player_faint=True
            )
            verify_settlement_pp(stable)
            if stable.battle_state == 0:
                return move_executed
            if (stable.battler_hp or 0) == 0:
                continue
            if (
                _validated_menu(reader.read_battle_menu_state(stable), label=label).phase
                is BattleMenuPhase.MAIN
            ):
                if not move_executed:
                    _unspent_sleep_turn_progress(initial_raw, stable, label=label)
                    _unspent_sleep_turn_progress(raw, stable, label=label)
                return move_executed
        if pulse == limit:
            break
        if menu.phase is BattleMenuPhase.UNKNOWN:
            # The chosen attack already completed. B advances remaining text,
            # but cannot enter FIGHT if its MAIN signature is still transient.
            # A verified final KO has no next opponent/attack choice. B can
            # cancel post-KO evolution. Ordinary trainer send-outs still use
            # the existing guarded prompt path; zero active HP alone is not
            # proof that the trainer's entire party was defeated.
            roster = (
                _terminal_enemy_roster_hp(reader)
                if expected_battle_state == 2 and raw.enemy_hp == 0
                else None
            )
            trainer_finished = (
                isinstance(roster, tuple)
                and 1 <= len(roster) <= 6
                and all(type(hp) is int and hp == 0 for hp in roster)
            )
            action_kind = (
                MacroActionKind.CONFIRM
                if raw.enemy_hp == 0 and (expected_battle_state == 1 or trainer_finished)
                else MacroActionKind.CANCEL
            )
            _pulse(executor, MacroAction(action_kind), timing.attack_wait_frames)
        elif menu.phase is BattleMenuPhase.MOVE:
            raise BattleRuntimeError(f"{label} reached a second move selection before settlement.")
        else:
            raise BattleRuntimeError(f"{label} reached an unsupported turn phase.")
    raise BattleRuntimeError(f"{label} did not reach the next decision boundary.")


@diagnose_battle_runtime
def run_adaptive_trainer_battle(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    move_slot_policy: MoveSlotPolicy,
    *,
    expected_map: int,
    intent: BattleIntent | None = None,
    required_move_id: int | None = None,
    timing: BattleRuntimeTiming = DEFAULT_BATTLE_RUNTIME_TIMING,
    label: str = "trainer battle",
    unknown_cancel_interval: int = 3,
    transient_zero_pp_main_is_dialogue: bool = False,
    consume_battle_start_schedule: bool = True,
    move_decision_guard: MoveDecisionGuard | None = None,
    move_decision_sink: MoveDecisionSink | None = None,
    battle_exit_guard: MoveDecisionGuard | None = None,
    main_menu_intervention: Callable[[RawGameState], bool] | None = None,
) -> RawGameState:
    """Finish one already-active trainer battle with semantic feedback.

    The selected policy is called exactly once for each newly observed main
    battle-menu turn. Its choice is latched while the controller moves to
    FIGHT, proves the requested move cursor, and proves that the selected move
    spent exactly one current PP. ``move_decision_guard`` enforces semantic
    execution preconditions before either policy can act; it never supplies a
    move label. ``move_decision_sink`` observes the validated selection without
    participating in it, so chapter receipts remain complete whether the legacy
    teacher or a bound learned policy chose the move. Unknown menu state is
    treated as dialogue between turns and after a cursor-proven attack
    confirmation, where bounded CONFIRM pulses cover opponent-first attack text,
    level-up text, and move-learning prompts.

    An optional maintenance intervention may consume a confirmed MAIN boundary
    before move selection. It returns True only after handling that boundary,
    uses the supplied metered executor, and owns its semantic postconditions.
    Interventions share this loop's pulse limit and are forbidden with a learned
    policy override. The default path has no intervention.
    """

    if (
        not isinstance(expected_map, int)
        or isinstance(expected_map, bool)
        or not 0 <= expected_map <= 0xFF
    ):
        raise ValueError("expected_map must be an unsigned one-byte map id")
    if not isinstance(label, str) or not label:
        raise ValueError("label must be a non-empty string")
    if (
        not isinstance(unknown_cancel_interval, int)
        or isinstance(unknown_cancel_interval, bool)
        or unknown_cancel_interval <= 0
    ):
        raise ValueError("unknown_cancel_interval must be a positive integer")
    if not isinstance(transient_zero_pp_main_is_dialogue, bool):
        raise TypeError("transient_zero_pp_main_is_dialogue must be a bool")
    if not isinstance(consume_battle_start_schedule, bool):
        raise TypeError("consume_battle_start_schedule must be a bool")
    if move_decision_guard is not None and not callable(move_decision_guard):
        raise TypeError("move_decision_guard must be callable or None")
    if battle_exit_guard is not None and not callable(battle_exit_guard):
        raise TypeError("battle_exit_guard must be callable or None")
    if move_decision_sink is not None and not callable(move_decision_sink):
        raise TypeError("move_decision_sink must be callable or None")
    if main_menu_intervention is not None:
        if not callable(main_menu_intervention):
            raise TypeError("main_menu_intervention must be callable or None")
        if battle_policy_override_active():
            raise BattleRuntimeError("maintenance intervention cannot override a learned actor")
    if required_move_id is not None and (
        not isinstance(required_move_id, int)
        or isinstance(required_move_id, bool)
        or not 1 <= required_move_id <= 0xFF
    ):
        raise ValueError("required_move_id must be a non-zero one-byte move id")
    if intent is not None and not isinstance(intent, BattleIntent):
        raise TypeError("intent must be a BattleIntent or None")
    if intent is not None:
        exact_required = intent.required_move_policy is RequiredMovePolicy.EXACT_REQUIRED
        if exact_required is not (required_move_id is not None):
            raise ValueError("intent required_move_policy must agree with required_move_id")

    expected_battle_state = _ACTIVE_BATTLE_STATE.get()
    initial = reader.read()
    _require_present_state(initial, expected_map=expected_map, label=label)
    if initial.battle_state != expected_battle_state:
        kind = "trainer" if expected_battle_state == _TRAINER_BATTLE_STATE else "wild"
        raise BattleRuntimeError(f"{label} must start in an active {kind} battle.")
    battle_start_schedule = (
        bound_battle_start_schedule()
        if expected_battle_state == _TRAINER_BATTLE_STATE and consume_battle_start_schedule
        else None
    )
    if battle_start_schedule is not None:
        battle_start_schedule.start_or_resume(intent)
    _battle_observation_started(intent=intent)

    ready_reads = 0
    unknown_menu_pulses = 0
    battle_exit_notified = False
    for _ in range(timing.max_runtime_pulses):
        trace_phase("battle_boundary")
        raw = reader.read()
        _require_present_state(raw, expected_map=expected_map, label=label)

        if raw.battle_state == 0:
            if battle_exit_guard is not None:
                # Explicit scripted-scene handoff: independently verify the
                # battle exit before any generic overworld-settlement inputs.
                battle_exit_guard(raw)
                if battle_start_schedule is not None:
                    battle_start_schedule.finish(intent)
                _battle_observation_finished()
                return raw
            if not battle_exit_notified:
                if battle_start_schedule is not None:
                    battle_start_schedule.finish(intent)
                _battle_observation_finished()
                battle_exit_notified = True
            if reader.read_input_readiness().ready:
                ready_reads += 1
                if ready_reads >= timing.required_ready_reads:
                    return raw
                _wait(executor, timing.completion_wait_frames)
            else:
                ready_reads = 0
                _pulse(
                    executor,
                    MacroAction(MacroActionKind.CONFIRM),
                    timing.dialogue_wait_frames,
                )
            continue

        if raw.battle_state != expected_battle_state:
            raise BattleRuntimeError(
                f"{label} changed to unsupported battle state {raw.battle_state!r}."
            )

        ready_reads = 0
        if not transient_zero_pp_main_is_dialogue and _preserve_moves_at_learning_prompt(
            reader, executor, raw, timing=timing
        ):
            # The adaptive collection path can reach a level-up prompt outside
            # the selected-turn settlement loop. It owns the same preservation
            # policy there; generic A/B pulses can select an HM or loop on NO.
            continue
        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
        if menu.phase is BattleMenuPhase.UNKNOWN:
            unknown_menu_pulses += 1
            trainer_switch_prompt = _trainer_switch_prompt_visible(reader, raw)
            _pulse(
                executor,
                MacroAction(
                    MacroActionKind.CANCEL
                    if trainer_switch_prompt or unknown_menu_pulses % unknown_cancel_interval == 0
                    else MacroActionKind.CONFIRM
                ),
                timing.dialogue_wait_frames,
            )
            continue
        unknown_menu_pulses = 0
        if (
            transient_zero_pp_main_is_dialogue
            and raw.battler_pp is not None
            and raw.battler_pp
            and all((pp & 0x3F) == 0 for pp in raw.battler_pp)
        ):
            # Gen I's choose-a-move-to-forget screen briefly reuses battle-menu
            # state while exposing no battler PP.  A caller that deliberately
            # accepts a level-up move may opt into treating only this impossible
            # combat snapshot as dialogue and confirm the default first slot.
            _pulse(
                executor,
                MacroAction(MacroActionKind.CONFIRM),
                timing.dialogue_wait_frames,
            )
            continue
        if menu.phase is BattleMenuPhase.MOVE:
            initial_pp = raw.battler_pp
            _pulse(
                executor,
                MacroAction(MacroActionKind.CANCEL),
                timing.menu_wait_frames,
            )
            normalized = reader.read()
            _require_active_trainer_state(
                normalized,
                expected_map=expected_map,
                label=label,
            )
            if normalized.battler_pp != initial_pp:
                raise BattleRuntimeError(
                    f"{label} changed PP while normalizing an unlatched move menu."
                )
            normalized_menu = _validated_menu(
                reader.read_battle_menu_state(normalized),
                label=label,
            )
            if normalized_menu.phase is not BattleMenuPhase.MAIN:
                raise BattleRuntimeError(
                    f"{label} failed to cancel an unlatched move menu to MAIN."
                )
            continue
        if raw.enemy_hp is None:
            raise BattleRuntimeError(f"{label} lacks live enemy HP evidence at the MAIN menu.")
        if raw.enemy_hp <= 0:
            _wait(executor, timing.dialogue_wait_frames)
            continue

        raw, menu = _apply_battle_start_offset(
            battle_start_schedule,
            reader=reader,
            executor=executor,
            intent=intent,
            expected_map=expected_map,
            policy_state=raw,
            policy_menu=menu,
            label=label,
        )
        if move_decision_guard is not None:
            try:
                move_decision_guard(raw)
            except Exception as error:
                raise BattleRuntimeError(
                    f"{label} move-decision guard rejected the current MAIN-menu turn."
                ) from error
        if main_menu_intervention is not None:
            # A declared mechanics intervention owns this MAIN boundary. Keeping
            # it in this loop preserves the pulse budget and diagnostic scope.
            trace_phase("main_menu_intervention")
            intervened = main_menu_intervention(raw)
            if type(intervened) is not bool:
                raise BattleRuntimeError("MAIN intervention must return a boolean")
            if intervened:
                continue
        slot = _choose_usable_slot(
            move_slot_policy,
            raw,
            intent=intent,
            label=label,
        )
        if move_decision_sink is not None:
            move_decision_sink(raw, slot)
        initial_pp = _current_pp(raw, slot=slot, label=label)
        with _battle_decision_scope(
            policy_state=raw,
            policy_menu=menu,
            selected_slot=slot,
            intent=intent,
        ):
            _execute_policy_turn(
                reader,
                executor,
                expected_map=expected_map,
                initial_raw=raw,
                initial_menu=menu,
                slot=slot,
                initial_pp=initial_pp,
                required_move_id=required_move_id,
                timing=timing,
                label=label,
            )

    # A bounded one-pulse caller may end the battle inside its final policy
    # action. Close schedule/observer lifecycle state even though the caller
    # still receives the timeout and remains responsible for post-battle
    # readiness/dialogue handling.
    final_raw = reader.read()
    _require_present_state(final_raw, expected_map=expected_map, label=label)
    if final_raw.battle_state == 0:
        if battle_start_schedule is not None:
            battle_start_schedule.finish(intent)
        _battle_observation_finished()

    raise BattleRuntimeTimeoutError(
        f"{label} exceeded {timing.max_runtime_pulses} bounded runtime pulses."
    )


def _preserve_moves_at_learning_prompt(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    raw: RawGameState,
    *,
    timing: BattleRuntimeTiming,
) -> bool:
    """Settlement may decline learning, never choose a move to overwrite.

    Moveset acquisition is outside this attack/switch actor's authority. The
    adapter must prove a live prompt; unknown dialogue keeps its existing path.
    """
    detector = getattr(reader, "read_move_learning_prompt", None)
    prompt = detector(raw) if callable(detector) else None
    if prompt is None:
        return False
    from .hydro_pump import on_prompt as maybe_accept_earned_move

    if maybe_accept_earned_move(reader, raw, prompt, executor, timing, _pulse):
        return True
    action = move_learning_preservation_action(prompt)
    trace_phase("preserve_moves_at_learning_prompt")
    _pulse(executor, action, timing.dialogue_wait_frames)
    return True


def move_learning_preservation_action(prompt: tuple[str, int]) -> MacroAction:
    """Translate an authenticated prompt without selecting a replacement move."""
    kind, selected = prompt
    if kind in {"replace_move", "forget_move"}:
        action = MacroAction(MacroActionKind.CANCEL)
    elif kind == "abandon_learning" and selected in {0, 1}:
        action = (
            MacroAction(MacroActionKind.CONFIRM)
            if selected == 0
            else MacroAction(MacroActionKind.MOVE, "up")
        )
    else:
        raise BattleRuntimeError("invalid move-learning semantic prompt")
    return action


def _trainer_switch_prompt_visible(
    reader: BattleStateReader,
    raw: RawGameState,
) -> bool:
    detector = getattr(reader, "trainer_switch_prompt_visible", None)
    return bool(detector(raw)) if callable(detector) else False


def _terminal_enemy_roster_hp(reader: BattleStateReader) -> tuple[int, ...] | None:
    reader_method = getattr(reader, "read_enemy_party_roster_hp", None)
    return reader_method() if callable(reader_method) else None


def _unspent_trainer_prompt_boundary(
    reader: BattleStateReader,
    raw: RawGameState,
    *,
    expected_map: int,
    initial_pp_vector: tuple[int, ...] | None,
    label: str,
) -> bool:
    """Yield a send-out choice without answering it or hiding an unproved spend."""
    if (
        _ACTIVE_BATTLE_STATE.get() != _TRAINER_BATTLE_STATE
        or raw.battle_state != _TRAINER_BATTLE_STATE
        or not _trainer_switch_prompt_visible(reader, raw)
    ):
        return False
    _require_active_trainer_state(raw, expected_map=expected_map, label=label)
    if initial_pp_vector is None or raw.battler_pp != initial_pp_vector:
        raise BattleRuntimeError(f"{label} changed PP before an unspent trainer prompt.")
    return True


def run_adaptive_wild_battle(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    move_slot_policy: MoveSlotPolicy,
    *,
    expected_map: int,
    intent: BattleIntent | None = None,
    timing: BattleRuntimeTiming = DEFAULT_BATTLE_RUNTIME_TIMING,
    label: str = "wild battle",
    unknown_cancel_interval: int = 3,
    transient_zero_pp_main_is_dialogue: bool = False,
    move_decision_guard: MoveDecisionGuard | None = None,
    move_decision_sink: MoveDecisionSink | None = None,
    main_menu_intervention: Callable[[RawGameState], bool] | None = None,
) -> RawGameState:
    """Finish one active wild battle using the same semantic turn controller.

    Wild training deliberately does not consume the held-out trainer-battle
    start schedule.  It still exposes the truthful wild battle state to the
    policy and any observational decision recorder.
    """

    token = _ACTIVE_BATTLE_STATE.set(_WILD_BATTLE_STATE)
    try:
        return run_adaptive_trainer_battle(
            reader,
            executor,
            move_slot_policy,
            expected_map=expected_map,
            intent=intent,
            timing=timing,
            label=label,
            unknown_cancel_interval=unknown_cancel_interval,
            transient_zero_pp_main_is_dialogue=transient_zero_pp_main_is_dialogue,
            move_decision_guard=move_decision_guard,
            move_decision_sink=move_decision_sink,
            main_menu_intervention=main_menu_intervention,
        )
    finally:
        _ACTIVE_BATTLE_STATE.reset(token)


def note_observed_battle_exit() -> None:
    """Close recorder lifecycle state after a battle exits outside this runtime.

    Some bounded recovery paths leave the adaptive turn loop and then flee via
    the field controller.  Once that controller has independently proved the
    battle ended, it calls this observational hook so the next physical
    encounter receives a new battle-instance identity.  The hook remains
    fail-open and has no effect when trajectory recording is disabled.
    """

    _battle_observation_finished()


def note_observed_trainer_battle_exit(intent: BattleIntent) -> None:
    """Close schedule and recorder state after a proven external trainer exit."""

    if not isinstance(intent, BattleIntent):
        raise TypeError("intent must be a BattleIntent")
    schedule = bound_battle_start_schedule()
    if schedule is not None:
        schedule.finish_if_active(intent)
    _battle_observation_finished()


def _apply_battle_start_offset(
    schedule: BattleStartScheduleController | None,
    *,
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    intent: BattleIntent | None,
    expected_map: int,
    policy_state: RawGameState,
    policy_menu: BattleMenuState,
    label: str,
) -> tuple[RawGameState, BattleMenuState]:
    """Apply one collection-only WAIT before the first policy decision."""

    if schedule is None:
        return policy_state, policy_menu
    offset = schedule.claim_at_main(intent)
    if offset is None:
        return policy_state, policy_menu
    try:
        if offset.frames:
            executor.execute(MacroAction(MacroActionKind.WAIT, repeat=offset.frames))
        refreshed = reader.read()
        _require_active_trainer_state(
            refreshed,
            expected_map=expected_map,
            label=label,
        )
        refreshed_menu = _validated_menu(
            reader.read_battle_menu_state(refreshed),
            label=label,
        )
        if refreshed_menu.phase is not BattleMenuPhase.MAIN:
            raise BattleRuntimeError(f"{label} left the MAIN menu during its battle-start offset.")
        if refreshed.enemy_hp is None or refreshed.enemy_hp <= 0:
            raise BattleRuntimeError(
                f"{label} lost live enemy evidence during its battle-start offset."
            )
        if refreshed != policy_state or refreshed_menu != policy_menu:
            raise BattleRuntimeError(
                f"{label} changed policy-visible state during its battle-start offset."
            )
        schedule.mark_applied(intent, offset)
        if intent is not None:
            _observe_schedule_offset(
                intent=intent,
                offset=offset,
                before_state=policy_state,
                before_menu=policy_menu,
                after_state=refreshed,
                after_menu=refreshed_menu,
            )
        return refreshed, refreshed_menu
    except Exception:
        schedule.mark_failed()
        raise


def _battle_decision_scope(
    *,
    policy_state: RawGameState,
    policy_menu: BattleMenuState,
    selected_slot: int,
    intent: BattleIntent | None,
) -> AbstractContextManager[None]:
    """Contain observer lifecycle failures without altering actor behavior."""

    observer = _BATTLE_DECISION_OBSERVER.get()
    if observer is None:
        return nullcontext()
    return _fail_open_battle_decision_scope(
        observer,
        policy_state=policy_state,
        policy_menu=policy_menu,
        selected_slot=selected_slot,
        intent=intent,
    )


@contextmanager
def _fail_open_battle_decision_scope(
    observer: BattleDecisionObserver,
    *,
    policy_state: RawGameState,
    policy_menu: BattleMenuState,
    selected_slot: int,
    intent: BattleIntent | None,
) -> Iterator[None]:
    try:
        manager = observer.decision_scope(
            policy_state=policy_state,
            policy_menu=policy_menu,
            selected_slot=selected_slot,
            intent=intent,
        )
        manager.__enter__()
    except Exception:
        _note_observer_failure(observer)
        yield
        return

    try:
        yield
    except BaseException as actor_error:
        try:
            manager.__exit__(
                type(actor_error),
                actor_error,
                actor_error.__traceback__,
            )
        except BaseException as exit_error:
            # A generator-based context manager re-raises the actor's own
            # exception after running its cleanup.  That is normal propagation,
            # not lost instrumentation.  Only a distinct exit failure makes the
            # episode ineligible for promotion.
            if exit_error is not actor_error:
                _note_observer_failure(observer)
        raise
    else:
        try:
            manager.__exit__(None, None, None)
        except Exception:
            _note_observer_failure(observer)


def _battle_observation_started(*, intent: BattleIntent | None) -> None:
    observer = _BATTLE_DECISION_OBSERVER.get()
    if observer is None:
        return
    try:
        observer.battle_started(intent=intent)
    except Exception:
        # Recording is observational and must never replace actor behavior.
        _note_observer_failure(observer)
        return


def _battle_observation_finished() -> None:
    observer = _BATTLE_DECISION_OBSERVER.get()
    if observer is None:
        return
    try:
        observer.battle_finished()
    except Exception:
        # Recording is observational and must never replace actor behavior.
        _note_observer_failure(observer)
        return


def _note_observer_failure(observer: BattleDecisionObserver) -> None:
    try:
        observer.note_instrumentation_failure()
    except Exception:
        return


def _observe_schedule_offset(
    *,
    intent: BattleIntent,
    offset: BattleStartOffset,
    before_state: RawGameState,
    before_menu: BattleMenuState,
    after_state: RawGameState,
    after_menu: BattleMenuState,
) -> None:
    observer = _BATTLE_SCHEDULE_OBSERVER.get()
    if observer is None:
        return
    try:
        observer.offset_applied(
            intent=intent,
            offset=offset,
            before_state=before_state,
            before_menu=before_menu,
            after_state=after_state,
            after_menu=after_menu,
        )
    except Exception:
        try:
            observer.note_instrumentation_failure()
        except Exception:
            return


def _execute_policy_turn(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    initial_raw: RawGameState,
    initial_menu: BattleMenuState,
    slot: int,
    initial_pp: int,
    required_move_id: int | None,
    timing: BattleRuntimeTiming,
    label: str,
    before_attack: Callable[[], None] | None = None,
    allow_player_faint: bool = False,
    return_after_suppressed_turn: bool = False,
) -> bool:
    trace_phase("navigate_fight")
    trace_selection(initial_raw, slot)
    raw = initial_raw
    menu = initial_menu

    for _ in range(timing.max_main_navigation_pulses + 1):
        if menu.phase is not BattleMenuPhase.MAIN:
            raise BattleRuntimeError(f"{label} lost the semantic main battle menu.")
        command = menu.selected_main_command
        if command == _FIGHT_COMMAND:
            break
        direction = {
            1: "up",
            2: "left",
            3: "up",
        }.get(command)
        if direction is None:
            raise BattleRuntimeError(f"{label} exposed an invalid main battle-menu command.")
        _pulse(
            executor,
            MacroAction(MacroActionKind.MOVE, direction),
            timing.menu_wait_frames,
        )
        raw = reader.read()
        _require_active_trainer_state(raw, expected_map=expected_map, label=label)
        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
    else:
        raise BattleRuntimeError(f"{label} could not navigate to FIGHT inside its bound.")

    if menu.selected_main_command != _FIGHT_COMMAND:
        raise BattleRuntimeError(f"{label} could not navigate to FIGHT inside its bound.")

    _pulse(
        executor,
        MacroAction(MacroActionKind.CONFIRM),
        timing.menu_wait_frames,
    )
    trace_phase("await_move_menu")
    move_menu: BattleMenuState | None = None
    for _ in range(timing.max_move_menu_transition_pulses):
        raw = reader.read()
        if allow_player_faint and (raw.battler_hp or 0) == 0:
            _require_present_turn_state(
                raw, expected_map=expected_map, label=label, allow_player_faint=True
            )
            if _original_battler_pp_vector(initial_raw, raw, label=label) != initial_raw.battler_pp:
                raise BattleRuntimeError(
                    f"{label} changed selected-battler PP before the move menu appeared."
                )
            # During an opponent's ongoing trapping sequence, the first FIGHT
            # confirmation can advance a suppressed turn and faint the player
            # before a move cursor appears. Preserve the unspent choice and let
            # the caller handle the forced replacement.
            return False
        _require_active_trainer_state(raw, expected_map=expected_map, label=label)
        if _unspent_trainer_prompt_boundary(
            reader,
            raw,
            expected_map=expected_map,
            initial_pp_vector=initial_raw.battler_pp,
            label=label,
        ):
            # An opponent replacement can overtake an unspent move attempt.
            # UNKNOWN here is a model-owned yes/no gate, not sleep dialogue.
            return False
        if return_after_suppressed_turn and _unspent_sleep_turn_progress(
            initial_raw, raw, label=label
        ):
            return False
        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
        if menu.phase is BattleMenuPhase.MOVE:
            move_menu = menu
            break
        if menu.phase is BattleMenuPhase.MAIN and menu.selected_main_command == _FIGHT_COMMAND:
            if (
                return_after_suppressed_turn
                and initial_raw.enemy_hp is not None
                and raw.enemy_hp is not None
                and 0 < raw.enemy_hp < initial_raw.enemy_hp
            ):
                # Own Wrap can advance without a fresh move choice or PP spend.
                # Stop at its first MAIN; a second A can enter a new MOVE menu.
                if (
                    raw.active_party_index != initial_raw.active_party_index
                    or raw.party_species_ids != initial_raw.party_species_ids
                    or raw.battler_moves != initial_raw.battler_moves
                    or (raw.enemy_species_id, raw.enemy_party_position)
                    != (initial_raw.enemy_species_id, initial_raw.enemy_party_position)
                ):
                    raise BattleRuntimeError(
                        f"{label} changed identity during automatic damage continuation."
                    )
                if (
                    _original_battler_pp_vector(initial_raw, raw, label=label)
                    != initial_raw.battler_pp
                ):
                    raise BattleRuntimeError(
                        f"{label} changed PP during automatic damage continuation."
                    )
                return False
            if (
                (initial_raw.enemy_using_trapping_move or raw.enemy_using_trapping_move
                 or initial_raw.player_using_trapping_move or raw.player_using_trapping_move)
                and initial_raw.battler_hp is not None
                and raw.battler_hp is not None
                and raw.battler_hp < initial_raw.battler_hp
            ):
                if (
                    _original_battler_pp_vector(initial_raw, raw, label=label)
                    != initial_raw.battler_pp
                ):
                    raise BattleRuntimeError(
                        f"{label} changed selected-battler PP during a suppressed trapping turn."
                    )
                # FIGHT advanced a forced trapping turn, not a move choice.
                # Stop at this new decision boundary: confirming again can
                # enter the next MOVE menu as Bind/Wrap ends. Settlement
                # independently checks that MAIN is stable without pressing A.
                return False
            _pulse(
                executor,
                MacroAction(MacroActionKind.CONFIRM),
                timing.menu_wait_frames,
            )
            continue
        if menu.phase is BattleMenuPhase.UNKNOWN:
            _wait(executor, timing.menu_wait_frames)
            continue
        raise BattleRuntimeError(f"{label} exposed an invalid FIGHT-menu transition.")
    if move_menu is None:
        if _recover_sleep_transition(
            reader,
            executor,
            expected_map=expected_map,
            slot=slot,
            initial_pp=initial_pp,
            initial_pp_vector=initial_raw.battler_pp,
            initial_raw=initial_raw,
            timing=timing,
            label=label,
            allow_player_faint=allow_player_faint,
            return_after_suppressed_turn=return_after_suppressed_turn,
        ):
            return False
        if (
            raw.enemy_hp is not None
            and initial_raw.enemy_hp is not None
            and raw.enemy_hp < initial_raw.enemy_hp
            and raw.battler_pp == initial_raw.battler_pp
        ):
            # An automatic continuation (for example the player's Gen I Wrap)
            # can deal damage while suppressing move selection.  The HP change
            # proves that the battle advanced and the unchanged PP vector proves
            # that this controller did not substitute or spend another move.
            return False
        if (raw.battler_status or 0) != 0 and raw.battler_pp == initial_raw.battler_pp:
            # A status-suppressed turn (notably full paralysis) may consume
            # FIGHT before the move menu becomes observable.  An unchanged
            # PP vector proves that no move was substituted or spent.
            return False
        if (
            initial_raw.enemy_using_trapping_move or raw.enemy_using_trapping_move
            or initial_raw.player_using_trapping_move or raw.player_using_trapping_move
        ) and raw.battler_pp == initial_raw.battler_pp:
            # Gen I trapping continuations suppress move selection for both
            # the trapped player and the player already using the move. A
            # confused user's continuation may change neither HP nor PP. The enemy battle-status
            # bit can clear before the menu returns, so evidence at either the
            # policy gate or the final transition gate proves the forced
            # no-action turn; unchanged PP proves no player move was spent.
            return False
        raise BattleRuntimeError(f"{label} never exposed a semantic move menu.")

    trace_phase("navigate_move")
    menu = move_menu
    for _ in range(timing.max_move_navigation_pulses + 1):
        if menu.phase is not BattleMenuPhase.MOVE:
            raise BattleRuntimeError(f"{label} lost the semantic move menu.")
        selected_slot = menu.selected_move_slot
        if selected_slot == slot:
            break
        if selected_slot is None:
            raise BattleRuntimeError(f"{label} exposed an invalid move-menu cursor.")
        direction = "down" if selected_slot < slot else "up"
        _pulse(
            executor,
            MacroAction(MacroActionKind.MOVE, direction),
            timing.menu_wait_frames,
        )
        raw = reader.read()
        _require_active_trainer_state(raw, expected_map=expected_map, label=label)
        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
    else:
        raise BattleRuntimeError(f"{label} could not select move slot {slot} inside its bound.")

    if menu.selected_move_slot != slot:
        raise BattleRuntimeError(f"{label} could not select move slot {slot} inside its bound.")
    if required_move_id is not None:
        moves = raw.battler_moves
        if moves is None or len(moves) < slot or moves[slot - 1] != required_move_id:
            observed = None if moves is None or len(moves) < slot else moves[slot - 1]
            raise BattleRuntimeError(
                f"{label} selected move id {observed!r}, "
                f"expected {required_move_id:#04x} in slot {slot}."
            )
    if before_attack is not None:
        before_attack()
    return _confirm_attack_with_pp_gate(
        reader,
        executor,
        expected_map=expected_map,
        initial_raw=initial_raw,
        slot=slot,
        initial_pp=initial_pp,
        timing=timing,
        label=label,
        allow_player_faint=allow_player_faint,
        return_after_suppressed_turn=return_after_suppressed_turn,
    )


@diagnose_battle_runtime
def execute_observed_trainer_move(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    slot: int,
    *,
    expected_map: int,
    timing: BattleRuntimeTiming = DEFAULT_BATTLE_RUNTIME_TIMING,
    label: str = "observed trainer move",
) -> bool:
    """Execute one already-chosen move from a proven trainer MAIN boundary.

    This is the narrow public turn primitive for controllers whose objective is
    not to win a whole battle.  It owns menu navigation and PP-decrement proof,
    but it deliberately does not choose the slot, settle dialogue, switch party
    members, or infer a battle outcome.
    """

    raw = reader.read()
    _require_active_trainer_state(raw, expected_map=expected_map, label=label)
    menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
    if menu.phase is not BattleMenuPhase.MAIN:
        raise BattleRuntimeError(f"{label} must start from the semantic MAIN menu.")
    initial_pp = _current_pp(raw, slot=slot, label=label)
    return _execute_policy_turn(
        reader,
        executor,
        expected_map=expected_map,
        initial_raw=raw,
        initial_menu=menu,
        slot=slot,
        initial_pp=initial_pp,
        required_move_id=None,
        timing=timing,
        label=label,
        allow_player_faint=True,
    )


@diagnose_battle_runtime
def _confirm_attack_with_pp_gate(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    initial_raw: RawGameState,
    slot: int,
    initial_pp: int,
    timing: BattleRuntimeTiming,
    label: str,
    allow_player_faint: bool = False,
    return_after_suppressed_turn: bool = False,
) -> bool:
    trace_phase("await_pp_proof")
    trace_selection(initial_raw, slot)
    confirmation_count = 1
    _pulse(
        executor,
        MacroAction(MacroActionKind.CONFIRM),
        timing.attack_wait_frames,
    )

    # Poll faster while preserving the previous bounded acknowledgement window.
    pulse_limit = max(timing.max_pp_confirmation_pulses,
                      (timing.max_pp_confirmation_pulses * 180 + timing.attack_wait_frames - 1) // timing.attack_wait_frames)
    for pulse in range(pulse_limit + 1):
        raw = reader.read()
        _require_present_turn_state(
            raw,
            expected_map=expected_map,
            label=label,
            allow_player_faint=allow_player_faint,
        )
        observed_pp = _original_battler_pp_vector(
            initial_raw,
            raw,
            label=label,
        )
        current_pp = _pp_value(
            observed_pp,
            slot=slot,
            label=label,
            require_usable=False,
        )
        if current_pp == initial_pp - 1:
            _verify_selected_turn_pp(initial_raw, raw, slot=slot, label=label)
            _await_selected_turn_effect(
                reader,
                executor,
                expected_map=expected_map,
                raw=raw,
                initial_raw=initial_raw,
                slot=slot,
                timing=timing,
                label=label,
                allow_player_faint=allow_player_faint,
                preserve_next_decision=return_after_suppressed_turn,
            )
            return True
        if _selected_move_identity_replaced(initial_raw, raw, slot=slot):
            # At high emulator speeds, a terminal wild-battle attack, level-up,
            # and accepted move replacement can all complete inside the first
            # attack wait.  The new non-zero move identity in the exact selected
            # slot is then stronger semantic evidence than the overwritten PP
            # counter, whose old one-point decrement is no longer observable.
            _verify_selected_turn_pp(initial_raw, raw, slot=slot, label=label)
            return True
        if current_pp != initial_pp:
            raise BattleRuntimeError(f"{label} move slot {slot} changed PP by an invalid amount.")
        # The last permitted input can be the one that spends PP. Verify its
        # result before timing out, without issuing another confirmation.
        if pulse == pulse_limit:
            # A suppressed move can return to the command menu on the very
            # last allowed pulse. An unchanged full PP vector and a fresh MAIN
            # confirmation are the same proof accepted on earlier pulses.
            if (raw.battle_state == _ACTIVE_BATTLE_STATE.get()
                    and observed_pp == initial_raw.battler_pp
                    and _validated_menu(reader.read_battle_menu_state(raw), label=label).phase is BattleMenuPhase.MAIN):
                return False
            break
        if (
            allow_player_faint
            and (raw.battler_hp or 0) <= 0
            and observed_pp == initial_raw.battler_pp
        ):
            return False
        if raw.enemy_hp == 0 and observed_pp == initial_raw.battler_pp:
            # An opponent can move first and faint from recoil or
            # Selfdestruct before the cursor-proven move executes. The full
            # unchanged PP vector proves that no player move was substituted.
            return False
        if (
            raw.player_disabled_move_slot == slot
            and (raw.player_disable_turns or 0) > 0
            and observed_pp == initial_raw.battler_pp
        ):
            # A faster opponent can use Disable after the player selects a
            # move. The selected turn is suppressed without spending PP; the
            # outer loop must return to MAIN and let the policy choose a
            # different legal slot.
            return False
        if raw.enemy_using_trapping_move and observed_pp == initial_raw.battler_pp:
            # A faster opponent can begin a Gen I trapping sequence after the
            # player selected a move. The selected turn is forcibly suppressed;
            # unchanged full PP proves no player move executed or was replaced.
            return False
        if return_after_suppressed_turn and _unspent_trainer_prompt_boundary(
            reader,
            raw,
            expected_map=expected_map,
            initial_pp_vector=initial_raw.battler_pp,
            label=label,
        ):
            return False
        if return_after_suppressed_turn and _unspent_sleep_turn_progress(
            initial_raw, raw, label=label
        ):
            return False
        if (
            (raw.battler_status or 0) & 0x07
            and observed_pp == initial_raw.battler_pp
            and _recover_sleep_transition(
                reader,
                executor,
                expected_map=expected_map,
                slot=slot,
                initial_pp=initial_pp,
                initial_pp_vector=initial_raw.battler_pp,
                initial_raw=initial_raw,
                timing=timing,
                label=label,
                allow_player_faint=allow_player_faint,
                return_after_suppressed_turn=return_after_suppressed_turn,
            )
        ):
            # A faster opponent can apply sleep after the player has already
            # selected a move. The move menu was real, but the chosen attack
            # is suppressed before spending PP. Recover the bounded sleep
            # counter and return to a fresh policy boundary.
            return False
        expected_battle_state = _ACTIVE_BATTLE_STATE.get()
        if (
            expected_battle_state == _WILD_BATTLE_STATE
            and raw.battle_state == 0
            and observed_pp == initial_raw.battler_pp
        ):
            # Wild opponents can end the battle with Selfdestruct or recoil
            # before the cursor-proven player move executes. Unlike a trainer
            # battle there is no next party member, so battle exit plus the
            # unchanged full PP vector is the truthful terminal proof.
            return False
        if raw.battle_state != expected_battle_state:
            raise BattleRuntimeError(
                f"{label} ended without the required move-slot {slot} PP decrement."
            )

        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
        if menu.phase is BattleMenuPhase.MOVE:
            if menu.selected_move_slot != slot:
                raise BattleRuntimeError(f"{label} changed move cursor before its PP decrement.")
            if confirmation_count >= timing.max_attack_confirmation_pulses:
                break
            confirmation_count += 1
            _pulse(
                executor,
                MacroAction(MacroActionKind.CONFIRM),
                timing.attack_wait_frames,
            )
            continue
        if menu.phase is BattleMenuPhase.UNKNOWN:
            _pulse(
                executor,
                MacroAction(MacroActionKind.CONFIRM),
                timing.attack_wait_frames,
            )
            continue
        if menu.phase is BattleMenuPhase.MAIN and observed_pp == initial_raw.battler_pp:
            # A suppressed turn can return to MAIN without spending PP.
            # Persistent causes such as paralysis appear in the status byte,
            # while volatile causes such as confusion do not.  The unchanged
            # complete PP vector proves that no alternate move was used.
            return False
        raise BattleRuntimeError(f"{label} left move selection without its required PP decrement.")

    # The final bounded pulse may have advanced the cartridge. Diagnostic
    # menu reads must use a fresh observation, not mask the original timeout.
    raw = reader.read()
    raise BattleRuntimeError(
        f"{label} failed its bounded move-slot {slot} PP-decrement gate: "
        f"initial_pp={initial_pp}, current_pp={raw.battler_pp}, "
        f"hp={raw.battler_hp}/{raw.battler_max_hp}, "
        f"status={raw.battler_status}, menu="
        f"{_validated_menu(reader.read_battle_menu_state(raw), label=label).phase.value}, "
        f"enemy_trapping="
        f"{raw.enemy_using_trapping_move}, battle_state={raw.battle_state}."
    )


def _selected_move_identity_replaced(
    initial_raw: RawGameState,
    current_raw: RawGameState,
    *,
    slot: int,
) -> bool:
    """Recognize an accepted level-up move that overwrote the selected slot."""

    before_moves = initial_raw.battler_moves
    after_moves = current_raw.battler_moves
    after_pp = current_raw.battler_pp
    index = slot - 1
    return bool(
        initial_raw.active_party_index == current_raw.active_party_index
        and before_moves is not None
        and after_moves is not None
        and after_pp is not None
        and len(before_moves) > index
        and len(after_moves) > index
        and len(after_pp) > index
        and before_moves[index] != 0
        and after_moves[index] != 0
        and before_moves[index] != after_moves[index]
        and (after_pp[index] & 0x3F) > 0
    )


def _unspent_sleep_turn_progress(
    original: RawGameState, current: RawGameState, *, label: str
) -> bool:
    """Prove a suppressed turn progressed; settlement owns its next stable menu."""
    if original.battler_status is None or current.battler_status is None:
        if (original.battler_status or 0) & 7 or (current.battler_status or 0) & 7:
            raise BattleRuntimeError(f"{label} lost sleep status proof during an unspent turn.")
        return False
    before, after = original.battler_status & 7, current.battler_status & 7
    if not (before or after):
        return False
    if original.active_party_index != current.active_party_index:
        raise BattleRuntimeError(
            f"{label} changed active identity during an unspent sleeping turn."
        )
    if (original.enemy_species_id, original.enemy_party_position) != (
        current.enemy_species_id,
        current.enemy_party_position,
    ):
        # A trainer may switch its living active member while the player's
        # sleeping turn consumes no PP. This is a roster transition, not a faint
        # or a different player action. Settlement still owns the next menu.
        count = original.enemy_party_count
        positions = (original.enemy_party_position, current.enemy_party_position)
        living = (
            original.enemy_species_id,
            current.enemy_species_id,
            original.enemy_hp,
            current.enemy_hp,
        )
        roster_switch = (
            original.battle_state == current.battle_state == _TRAINER_BATTLE_STATE
            and original.map_id is not None
            and original.map_id == current.map_id
            and type(count) is int
            and 2 <= count <= 6
            and type(current.enemy_party_count) is int
            and current.enemy_party_count == count
            and all(type(position) is int and 0 <= position < count for position in positions)
            and positions[0] != positions[1]
            and all(type(value) is int and value > 0 for value in living)
            and original.battler_moves is not None
            and original.battler_moves == current.battler_moves
            and original.battler_pp is not None
            and len(original.battler_pp) == 4
            and before > 0
            and after in (before, before - 1)
        )
        if not roster_switch:
            raise BattleRuntimeError(
                f"{label} changed opponent identity during an unspent sleeping turn."
            )
        if _original_battler_pp_vector(original, current, label=label) != original.battler_pp:
            raise BattleRuntimeError(f"{label} changed PP during an unspent sleeping turn.")
        # An incomplete replacement alone cannot certify the player's turn.
        return after == before - 1
    if after > before and before not in (0, 1):
        raise BattleRuntimeError(f"{label} sleep counter increased before its wake-up boundary.")
    damaged = (
        original.battler_hp is not None
        and current.battler_hp is not None
        and current.battler_hp < original.battler_hp
    )
    if before == after and not damaged:
        return False
    if _original_battler_pp_vector(original, current, label=label) != original.battler_pp:
        raise BattleRuntimeError(f"{label} changed PP during an unspent sleeping turn.")
    return True


def _recover_sleep_transition(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    slot: int,
    initial_pp: int,
    initial_pp_vector: tuple[int, ...] | None,
    timing: BattleRuntimeTiming,
    label: str,
    allow_player_faint: bool,
    initial_raw: RawGameState | None = None,
    return_after_suppressed_turn: bool = False,
) -> bool:
    """Recover only the Gen I sleep countdown that suppresses move selection."""

    raw = reader.read()
    original = initial_raw if initial_raw is not None else raw
    if _unspent_trainer_prompt_boundary(
        reader,
        raw,
        expected_map=expected_map,
        initial_pp_vector=initial_pp_vector,
        label=label,
    ):
        return True
    if return_after_suppressed_turn and _unspent_sleep_turn_progress(original, raw, label=label):
        _require_present_turn_state(
            raw, expected_map=expected_map, label=label, allow_player_faint=allow_player_faint
        )
        return True
    sleep_count = (raw.battler_status or 0) & 0x07
    if sleep_count == 0:
        return False

    initial_count = sleep_count
    previous_count = sleep_count
    sleep_reapplications = 0
    saw_decrease = False
    sleep_turns = 0
    # Gen I stores the remaining sleep duration as a three-bit turn counter.
    # Give each observed sleeping turn the configured transition allowance
    # instead of making every turn share one allowance.  Long move animations
    # and dialogue can otherwise consume the whole budget even while the
    # semantic counter is decreasing normally.
    max_recovery_pulses = timing.max_sleep_recovery_pulses * (
        initial_count + 7 * timing.max_sleep_reapplications
    )

    def original_pp(current: RawGameState) -> tuple[int, ...] | None:
        return _original_battler_pp_vector(original, current, label=label)

    def unspent_terminal(current: RawGameState) -> bool:
        if _ACTIVE_BATTLE_STATE.get() == _WILD_BATTLE_STATE and current.battle_state == 0:
            _require_present_state(current, expected_map=expected_map, label=label)
            index = original.active_party_index
            hp = current.battler_hp
            if index is not None and current.active_party_index != index:
                hp = (
                    current.party_hp[index]
                    if current.party_hp is not None and 0 <= index < len(current.party_hp)
                    else None
                )
            if hp is None or hp <= 0:
                raise BattleRuntimeError(f"{label} fainted as the wild battle ended during sleep.")
            if original_pp(current) != initial_pp_vector:
                raise BattleRuntimeError(
                    f"{label} changed PP as the wild battle ended during sleep recovery."
                )
            return True
        if not allow_player_faint or (current.battler_hp or 0) > 0:
            return False
        _require_present_turn_state(
            current,
            expected_map=expected_map,
            label=label,
            allow_player_faint=True,
        )
        if original_pp(current) != initial_pp_vector:
            raise BattleRuntimeError(f"{label} changed PP before fainting during sleep recovery.")
        return True

    for _ in range(max_recovery_pulses):
        if unspent_terminal(raw):
            return True
        _require_active_trainer_state(raw, expected_map=expected_map, label=label)
        if (raw.battler_hp or 0) <= 0:
            raise BattleRuntimeError(f"{label} fainted during sleep recovery.")
        if _pp_value(original_pp(raw), slot=slot, label=label, require_usable=False) != initial_pp:
            raise BattleRuntimeError(
                f"{label} changed PP during sleep recovery without a selected attack."
            )
        if original_pp(raw) != initial_pp_vector:
            raise BattleRuntimeError(f"{label} changed an off-slot PP value during sleep recovery.")
        if return_after_suppressed_turn and _unspent_sleep_turn_progress(
            original, raw, label=label
        ):
            return True

        if _unspent_trainer_prompt_boundary(
            reader,
            raw,
            expected_map=expected_map,
            initial_pp_vector=initial_pp_vector,
            label=label,
        ):
            return True
        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
        if menu.phase is BattleMenuPhase.MAIN and (
            sleep_turns >= timing.max_sleep_turns_per_decision
            or sleep_reapplications >= timing.max_sleep_reapplications
        ):
            # Return control at a verified action boundary, not halfway through
            # dialogue. Do not request another turn after the sleep-application
            # allowance is spent; let the actor react to the persistent status.
            return True
        if menu.phase is BattleMenuPhase.MAIN:
            for _ in range(timing.max_main_navigation_pulses + 1):
                command = menu.selected_main_command
                if command == _FIGHT_COMMAND:
                    break
                direction = {1: "up", 2: "left", 3: "up"}.get(command)
                if direction is None:
                    raise BattleRuntimeError(
                        f"{label} exposed an invalid command during sleep recovery."
                    )
                _pulse(
                    executor,
                    MacroAction(MacroActionKind.MOVE, direction),
                    timing.menu_wait_frames,
                )
                raw = reader.read()
                if unspent_terminal(raw):
                    return True
                _require_active_trainer_state(raw, expected_map=expected_map, label=label)
                menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
                if menu.phase is not BattleMenuPhase.MAIN:
                    raise BattleRuntimeError(f"{label} left MAIN while navigating sleep recovery.")
            else:
                raise BattleRuntimeError(
                    f"{label} could not navigate to FIGHT during sleep recovery."
                )
            _pulse(
                executor,
                MacroAction(MacroActionKind.CONFIRM),
                timing.menu_wait_frames,
            )
            raw = reader.read()
            if unspent_terminal(raw):
                return True
            _require_active_trainer_state(raw, expected_map=expected_map, label=label)
            if _unspent_trainer_prompt_boundary(
                reader,
                raw,
                expected_map=expected_map,
                initial_pp_vector=initial_pp_vector,
                label=label,
            ):
                return True
            menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)

        if menu.phase is BattleMenuPhase.MOVE:
            for _ in range(timing.max_move_navigation_pulses + 1):
                selected_slot = menu.selected_move_slot
                if selected_slot == slot:
                    break
                if selected_slot is None:
                    raise BattleRuntimeError(
                        f"{label} exposed an invalid move cursor during sleep recovery."
                    )
                _pulse(
                    executor,
                    MacroAction(
                        MacroActionKind.MOVE,
                        "down" if selected_slot < slot else "up",
                    ),
                    timing.menu_wait_frames,
                )
                raw = reader.read()
                if unspent_terminal(raw):
                    return True
                _require_active_trainer_state(raw, expected_map=expected_map, label=label)
                menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
                if menu.phase is not BattleMenuPhase.MOVE:
                    raise BattleRuntimeError(f"{label} left MOVE while navigating sleep recovery.")
            else:
                raise BattleRuntimeError(
                    f"{label} could not restore its move cursor during sleep recovery."
                )

        if menu.phase not in {BattleMenuPhase.MAIN, BattleMenuPhase.MOVE, BattleMenuPhase.UNKNOWN}:
            raise BattleRuntimeError(f"{label} exposed an invalid sleep-recovery phase.")
        # FIGHT can leave us at MAIN: the input may not yet be accepted, or a
        # suppressed turn may already have settled. Do not send a second A here.
        # Observe PP and the sleep counter before the next bounded iteration,
        # including wake-up, so no extra waking attack is silently dispatched.
        if menu.phase is not BattleMenuPhase.MAIN:
            _pulse(
                executor,
                MacroAction(MacroActionKind.CONFIRM),
                timing.dialogue_wait_frames,
            )
        raw = reader.read()
        if unspent_terminal(raw):
            return True
        if original_pp(raw) != initial_pp_vector:
            raise BattleRuntimeError(f"{label} changed an off-slot PP value during sleep recovery.")
        current_count = (raw.battler_status or 0) & 0x07
        if current_count == 0:
            menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
            if menu.phase is BattleMenuPhase.MOVE:
                _pulse(
                    executor,
                    MacroAction(MacroActionKind.CANCEL),
                    timing.menu_wait_frames,
                )
            return True
        if current_count > previous_count:
            # The observer can miss the zero between waking and an opponent
            # immediately applying sleep again in the same turn.  Accept that
            # as a new sleep episode only from the final observed sleeping
            # turn, and keep the number of episodes strictly bounded.
            if previous_count != 1:
                raise BattleRuntimeError(
                    f"{label} sleep counter increased before its wake-up boundary."
                )
            sleep_reapplications += 1
            if sleep_reapplications > timing.max_sleep_reapplications:
                raise BattleRuntimeError(f"{label} exceeded its bounded sleep reapplications.")
        saw_decrease = saw_decrease or current_count < previous_count
        if current_count != previous_count:
            sleep_turns += 1
        previous_count = current_count

    if not saw_decrease:
        raise BattleRuntimeError(f"{label} sleep counter never decreased during bounded recovery.")
    menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
    raise BattleRuntimeError(
        f"{label} exceeded its bounded sleep recovery: "
        f"sleep={previous_count}, hp={raw.battler_hp}, phase={menu.phase.value}."
    )


def _await_selected_turn_effect(
    reader: BattleStateReader,
    executor: BattleActionExecutor,
    *,
    expected_map: int,
    raw: RawGameState,
    initial_raw: RawGameState,
    slot: int,
    timing: BattleRuntimeTiming,
    label: str,
    allow_player_faint: bool = False,
    preserve_next_decision: bool = False,
) -> None:
    """Latch one PP-proven turn until its semantic effect becomes observable."""

    trace_phase("await_effect")
    saw_unknown = False
    for pulse in range(timing.max_post_attack_transition_pulses + 1):
        # Resource proof precedes every success path, including simultaneous
        # effects, exits and the observation after the final bounded pulse.
        _verify_selected_turn_pp(initial_raw, raw, slot=slot, label=label)
        if raw.battle_state == 0:
            return
        if _selected_turn_effect_observed(initial_raw, raw):
            return
        menu = _validated_menu(reader.read_battle_menu_state(raw), label=label)
        if menu.phase is BattleMenuPhase.MAIN and saw_unknown:
            return
        if menu.phase is BattleMenuPhase.MAIN and pulse > 0:
            # A miss plus an ineffective enemy action can leave every tracked
            # HP/stat unchanged and skip UNKNOWN between coarse observations.
            # The native reader proves HandleMenuInput owns the live cursor;
            # fresh charge telemetry excludes a committed two-turn action.
            # Require a neutral/cancel settlement pulse and exact whole-vector
            # PP proof above, never another FIGHT confirmation or policy call.
            charge_reader = getattr(reader, "read_battle_charge_state", None)
            charge = charge_reader(raw) if callable(charge_reader) else None
            if (
                isinstance(charge, dict)
                and charge.get("active") is True
                and charge.get("player_charging") is False
                and charge.get("player_invulnerable") is False
            ):
                return
        if pulse == timing.max_post_attack_transition_pulses:
            break
        if menu.phase is BattleMenuPhase.UNKNOWN:
            saw_unknown = True
            # A bounded single-turn caller owns the next model decision.
            # Text can finish between coarse observations. Another A can then
            # enter an unowned FIGHT menu after this PP-proven turn. B advances
            # live-opponent text without selecting FIGHT; terminal KO retains
            # A so post-battle evolution cannot be cancelled here.
            _pulse(
                executor,
                MacroAction(
                    MacroActionKind.CANCEL if preserve_next_decision and (raw.enemy_hp or 0) > 0
                    else MacroActionKind.CONFIRM
                ),
                timing.attack_wait_frames,
            )
        elif menu.phase is BattleMenuPhase.MAIN:
            # A stale MAIN signature can appear immediately after PP is spent.
            # B cannot select FIGHT and therefore cannot spend a second PP.
            _pulse(
                executor,
                MacroAction(MacroActionKind.CANCEL),
                timing.attack_wait_frames,
            )
        else:
            _wait(executor, timing.attack_wait_frames)
        raw = reader.read()
        _require_present_turn_state(
            raw,
            expected_map=expected_map,
            label=label,
            allow_player_faint=allow_player_faint,
        )
    raise BattleRuntimeError(f"{label} never exposed the selected turn's semantic effect.")


_NATIVE_LEVEL_EVOLUTION_EDGES = ((3, 167, 16), (5, 35, 20), (6, 141, 30), (9, 154, 32), (13, 136, 38), (15, 168, 16), (17, 145, 28), (18, 1, 42), (24, 155, 30), (25, 147, 25), (36, 150, 18), (37, 8, 37), (47, 128, 33), (48, 129, 26), (55, 143, 35), (57, 117, 28), (58, 120, 34), (59, 118, 26), (65, 119, 31), (70, 116, 31), (71, 110, 25), (77, 144, 28), (78, 138, 28), (88, 89, 30), (89, 66, 55), (90, 91, 40), (92, 93, 32), (96, 97, 22), (98, 99, 40), (106, 41, 28), (107, 130, 22), (108, 45, 22), (109, 46, 24), (112, 113, 7), (113, 114, 10), (123, 124, 7), (124, 125, 10), (133, 22, 20), (148, 38, 16), (150, 151, 36), (153, 9, 16), (157, 158, 33), (163, 164, 40), (165, 166, 20), (169, 39, 25), (173, 54, 30), (176, 178, 16), (177, 179, 16), (178, 180, 36), (179, 28, 36), (185, 186, 21), (188, 189, 21))


def _automatic_level_up_move_allocation(
    initial: RawGameState, current: RawGameState, index: int
) -> bool:
    """Recognize newly allocated PP, never spending or replacing an existing move.

    Red fills an empty move slot automatically after experience is awarded. No
    input can decline this. Require the same leveled-up battler, a defeated foe,
    an empty zero-PP slot, a new known move and exactly its unboosted base PP.
    Every existing move's PP remains subject to the ordinary exact-spend proof.
    """
    from pokemon_red_completion.red_battle_catalog import (
        PokemonRedBattleCatalog,
        RedBattleCatalogError,
    )

    before, after = initial.battler_moves, current.battler_moves
    old_pp, new_pp = initial.battler_pp, current.battler_pp
    if (
        initial.active_party_index is None
        or current.active_party_index != initial.active_party_index
        or initial.active_party_species_id is None
        or initial.battler_level is None
        or current.battler_level is None
        or current.battler_level <= initial.battler_level
        or not (
            current.enemy_hp == 0
            or current.battle_state == 0
            or (
                initial.enemy_party_position is not None
                and current.enemy_party_position is not None
                and current.enemy_party_position > initial.enemy_party_position
            )
        )
        or before is None
        or after is None
        or old_pp is None
        or new_pp is None
        or len(before) != 4
        or len(after) != 4
        or len(old_pp) != 4
        or len(new_pp) != 4
        or before[index] != 0
        or old_pp[index] != 0
        or after[index] == 0
        or after[index] in before
        or after.count(after[index]) != 1
        or any(move == 0 for move in after[:index])
    ):
        return False
    old_species = initial.active_party_species_id
    new_species = current.active_party_species_id
    if new_species != old_species:
        party_index = initial.active_party_index
        before_species = initial.party_species_ids
        after_species = current.party_species_ids
        levels = current.party_levels
        moves = current.party_moves
        pp = current.party_pp
        if not (
            current.battle_state == 2 and current.enemy_hp == 0
            and type(party_index) is int and party_index >= 0
            and before_species is not None and after_species is not None
            and levels is not None and moves is not None and pp is not None
            and party_index < min(len(before_species), len(after_species), len(levels), len(moves), len(pp))
            and before_species[party_index] == old_species
            and after_species[party_index] in (old_species, new_species)
            and levels[party_index] == current.battler_level
            and moves[party_index] == after and pp[party_index] == new_pp
            and any(
                origin == old_species and evolved == new_species and current.battler_level >= minimum_level
                for origin, evolved, minimum_level in _NATIVE_LEVEL_EVOLUTION_EDGES
            )
        ):
            return False
    try:
        move = PokemonRedBattleCatalog().resolve_move(
            f"pokemon.red.gb.us.rev0:move:{after[index]:03d}"
        )
    except RedBattleCatalogError:
        return False
    return new_pp[index] == move.max_pp



def _retained_automatic_move_allocation(initial, current, index, witness) -> bool:
    """Keep one exact observed allocation through this turn's later send-out text."""
    return bool(
        type(witness) is RawGameState
        and _automatic_level_up_move_allocation(initial, witness, index)
        and current.active_party_index == witness.active_party_index
        and current.active_party_species_id == witness.active_party_species_id
        and type(current.battler_level) is int and current.battler_level >= witness.battler_level
        and current.battler_moves is not None and current.battler_pp is not None
        and len(current.battler_moves) == len(current.battler_pp) == 4
        and current.battler_moves[index] == witness.battler_moves[index]
        and current.battler_pp[index] == witness.battler_pp[index]
    )


def _unspent_level_up_pp_allocation(initial: RawGameState, current: RawGameState, *, automatic_allocation_witness=None) -> bool:
    """Reuse exact automatic allocation proof; every old move/PP stays unchanged."""
    before, after = initial.battler_pp, current.battler_pp
    old_moves, new_moves = initial.battler_moves, current.battler_moves
    if (
        type(initial.active_party_index) is not int
        or before is None or after is None or old_moves is None or new_moves is None
        or any(len(values) != 4 for values in (before, after, old_moves, new_moves))
    ):
        return False
    allocated = False
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        if old == new and old_moves[index] == new_moves[index]:
            continue
        if not (_automatic_level_up_move_allocation(initial, current, index)
                or _retained_automatic_move_allocation(initial, current, index, automatic_allocation_witness)):
            return False
        allocated = True
    return allocated


def _verify_selected_turn_pp(
    initial: RawGameState,
    current: RawGameState,
    *,
    slot: int,
    label: str,
    automatic_allocation_witness: RawGameState | None = None,
) -> None:
    """Prove one selected spend against the original battler's whole PP vector.

    Effect evidence cannot excuse another spend. A selected move replacement
    retains the existing compatibility rule, but only on the same battler;
    a forced switch must instead provide the original party member's PP.
    """

    before = initial.battler_pp
    after = _original_battler_pp_vector(initial, current, label=label)
    if before is None or after is None or len(before) != len(after):
        raise BattleRuntimeError(f"{label} lacks a complete selected-turn PP vector.")
    replaced = _selected_move_identity_replaced(initial, current, slot=slot)
    from .hydro_pump import learned_allocation

    new_hydro_pump = learned_allocation(after, current, slot)
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        if index == 1 and new_hydro_pump:
            continue
        if index == slot - 1 and replaced:
            continue
        if index != slot - 1 and (
            _automatic_level_up_move_allocation(initial, current, index)
            or _retained_automatic_move_allocation(initial, current, index, automatic_allocation_witness)
        ):
            continue
        expected = (old & _CURRENT_PP_MASK) - (index == slot - 1)
        if new & _CURRENT_PP_MASK != expected:
            raise BattleRuntimeError(
                f"{label} violated selected-turn PP accounting at slot {index + 1}: "
                f"selected={slot}, expected={expected}, observed={new & _CURRENT_PP_MASK}."
            )


def _selected_turn_effect_observed(
    initial: RawGameState,
    current: RawGameState,
) -> bool:
    return (
        current.active_party_index != initial.active_party_index
        or current.enemy_species_id != initial.enemy_species_id
        or current.enemy_hp != initial.enemy_hp
        or current.battler_moves != initial.battler_moves
        or current.enemy_defense_stage != initial.enemy_defense_stage
        or current.battler_hp != initial.battler_hp
        or current.battler_status != initial.battler_status
        or current.player_attack_stage != initial.player_attack_stage
        or current.player_accuracy_stage != initial.player_accuracy_stage
    )


def _choose_usable_slot(
    policy: MoveSlotPolicy | IntentAwareMoveSlotPolicy,
    raw: RawGameState,
    *,
    intent: BattleIntent | None,
    label: str,
) -> int:
    trace_phase("policy_selection")
    try:
        observation = BattlePolicyObservation(raw, intent)

        def routed_teacher() -> int:
            choose_with_intent = getattr(policy, "choose_move", None)
            if callable(choose_with_intent):
                return choose_with_intent(observation)
            return policy(raw)  # type: ignore[operator]

        override = _BATTLE_POLICY_OVERRIDE.get()
        slot = (
            override.choose_move(observation, routed_teacher)
            if override is not None
            else routed_teacher()
        )
    except Exception as error:
        raise BattleRuntimeError(
            f"{label} move-slot policy rejected the current MAIN-menu turn."
        ) from error
    if (
        not isinstance(slot, int)
        or isinstance(slot, bool)
        or not _MIN_MOVE_SLOT <= slot <= _MAX_MOVE_SLOT
    ):
        raise BattleRuntimeError(
            f"{label} move-slot policy returned invalid one-based slot {slot!r}."
        )

    moves = raw.battler_moves
    index = slot - 1
    if moves is None or len(moves) <= index or moves[index] == 0:
        raise BattleRuntimeError(
            f"{label} move-slot policy selected slot {slot} without move evidence."
        )
    if raw.player_disabled_move_slot == slot and (raw.player_disable_turns or 0) > 0:
        raise BattleRuntimeError(f"{label} move-slot policy selected disabled slot {slot}.")
    _current_pp(raw, slot=slot, label=label)
    return slot


def _current_pp(
    raw: RawGameState,
    *,
    slot: int,
    label: str,
    require_usable: bool = True,
) -> int:
    return _pp_value(
        raw.battler_pp,
        slot=slot,
        label=label,
        require_usable=require_usable,
    )


def _pp_value(
    pp: tuple[int, ...] | None,
    *,
    slot: int,
    label: str,
    require_usable: bool = True,
) -> int:
    index = slot - 1
    if pp is None or len(pp) <= index:
        raise BattleRuntimeError(f"{label} lacks PP evidence for move slot {slot}.")
    current_pp = pp[index] & _CURRENT_PP_MASK
    if require_usable and current_pp <= 0:
        raise BattleRuntimeError(f"{label} move slot {slot} has no usable PP.")
    return current_pp


def _original_battler_pp_vector(
    initial: RawGameState,
    current: RawGameState,
    *,
    label: str,
) -> tuple[int, ...] | None:
    """Read PP from the originally selected battler after any forced switch."""

    initial_index = initial.active_party_index
    if initial_index is None or current.active_party_index == initial_index:
        return current.battler_pp
    party_pp = current.party_pp
    if party_pp is None or not 0 <= initial_index < len(party_pp):
        raise BattleRuntimeError(
            f"{label} cannot prove selected-move PP after the active party changed."
        )
    return party_pp[initial_index]


def _validated_menu(menu: BattleMenuState, *, label: str) -> BattleMenuState:
    trace_menu(menu)
    if menu.phase is BattleMenuPhase.UNKNOWN:
        valid = menu.selected_main_command is None and menu.selected_move_slot is None
    elif menu.phase is BattleMenuPhase.MAIN:
        command = menu.selected_main_command
        valid = (
            isinstance(command, int)
            and not isinstance(command, bool)
            and 0 <= command <= 3
            and menu.selected_move_slot is None
        )
    elif menu.phase is BattleMenuPhase.MOVE:
        slot = menu.selected_move_slot
        valid = (
            isinstance(slot, int)
            and not isinstance(slot, bool)
            and _MIN_MOVE_SLOT <= slot <= _MAX_MOVE_SLOT
            and menu.selected_main_command is None
        )
    else:
        valid = False
    if not valid:
        raise BattleRuntimeError(f"{label} exposed an invalid semantic battle menu.")
    return menu


def _require_active_trainer_state(
    raw: RawGameState,
    *,
    expected_map: int,
    label: str,
) -> None:
    _require_present_state(raw, expected_map=expected_map, label=label)
    expected_battle_state = _ACTIVE_BATTLE_STATE.get()
    if raw.battle_state != expected_battle_state:
        kind = "trainer" if expected_battle_state == _TRAINER_BATTLE_STATE else "wild"
        raise BattleRuntimeError(f"{label} left its active {kind} battle unexpectedly.")


def _require_present_state(
    raw: RawGameState,
    *,
    expected_map: int,
    label: str,
) -> None:
    trace_state(raw)
    if raw.map_id != expected_map:
        raise BattleRuntimeError(
            f"{label} left expected map {expected_map:#04x} for {raw.map_id!r}."
        )
    if raw.party_count is None or raw.party_count <= 0 or raw.battler_hp is None:
        raise BattleRuntimeError(f"{label} lacks living active-battler evidence.")
    terminal_enemy_ko = raw.enemy_hp == 0 and raw.battle_state in {0, _ACTIVE_BATTLE_STATE.get()}
    if raw.battler_hp <= 0 and not terminal_enemy_ko:
        raise ActiveBattlerFaintedError(
            f"{label} active battler fainted: hp={raw.battler_hp}/"
            f"{raw.battler_max_hp}, status={raw.battler_status}, "
            f"enemy_species={raw.enemy_species_id}, enemy_hp={raw.enemy_hp}/"
            f"{raw.enemy_max_hp}, enemy_trapping={raw.enemy_using_trapping_move}, "
            f"pp={raw.battler_pp}."
        )
    expected_battle_state = _ACTIVE_BATTLE_STATE.get()
    if expected_battle_state == _TRAINER_BATTLE_STATE and raw.battle_state == _WILD_BATTLE_STATE:
        raise BattleRuntimeError(f"{label} changed to an unexpected wild battle.")
    if raw.battle_state not in {0, expected_battle_state}:
        raise BattleRuntimeError(f"{label} exposed unsupported battle state {raw.battle_state!r}.")


def _require_present_turn_state(
    raw: RawGameState,
    *,
    expected_map: int,
    label: str,
    allow_player_faint: bool,
) -> None:
    """Validate a selected turn while optionally admitting its expected faint."""

    if not allow_player_faint:
        _require_present_state(raw, expected_map=expected_map, label=label)
        return
    trace_state(raw)
    if raw.map_id != expected_map:
        raise BattleRuntimeError(
            f"{label} left expected map {expected_map:#04x} for {raw.map_id!r}."
        )
    if raw.party_count is None or raw.party_count <= 0 or raw.battler_hp is None:
        raise BattleRuntimeError(f"{label} lacks active-battler evidence.")
    expected_battle_state = _ACTIVE_BATTLE_STATE.get()
    if raw.battle_state not in {0, expected_battle_state}:
        raise BattleRuntimeError(f"{label} exposed unsupported battle state {raw.battle_state!r}.")


def _pulse(
    executor: BattleActionExecutor,
    action: MacroAction,
    wait_frames: int,
) -> None:
    trace_action(action, completed=False)
    executor.execute(action)
    trace_action(action, completed=True)
    _wait(executor, wait_frames)


def _wait(executor: BattleActionExecutor, frames: int) -> None:
    action = MacroAction(MacroActionKind.WAIT, repeat=frames)
    trace_action(action, completed=False)
    executor.execute(action)
    trace_action(action, completed=True)
