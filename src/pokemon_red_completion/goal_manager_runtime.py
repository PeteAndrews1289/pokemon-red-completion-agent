"""Causal execution boundary for portable high-level goal choices.

The model chooses only a semantic candidate index.  This module rebinds that
index to one adapter-private bounded skill, records the decision before the
skill can act, and lets a separate verifier determine the outcome.  Callers
that require fail-closed durability must enable the durable-decision guard.
The executor cannot manufacture its own successful label.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

from pokemon_red_completion.executor import GoalExecutionBudgetExhausted
from pokemon_red_completion.goal_manager import (
    BoundGoalSelection,
    GoalAvailability,
    GoalDecisionOutcome,
    GoalFailureReason,
    GoalKind,
    GoalManagerError,
    GoalManagerQuestion,
    GoalOpportunity,
    GoalSelectionMode,
    GoalSituation,
    bind_goal_selection,
)
from pokemon_red_completion.goal_manager_trajectory import (
    GoalManagerTrajectoryObserver,
)
from pokemon_red_completion.goal_resource_quote import GoalResourceQuote
from pokemon_red_completion.goal_search_memory import GoalSearchHistory

from .player_option_story_unit import OptionStoryUnit, StoryRouteQuote


class GoalManagerRuntimeError(RuntimeError):
    """Raised when execution crosses a goal-manager authority boundary."""


class GoalRecoveryRequired(RuntimeError):
    """A verified degraded terminal needs replanning, not continued execution."""


@dataclass(frozen=True, slots=True)
class GoalExecutionReport:
    """Bounded mechanic evidence returned before independent verification."""

    actions_executed: int
    frames_executed: int
    evidence: Mapping[str, object]

    def __post_init__(self) -> None:
        for name in ("actions_executed", "frames_executed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:  # noqa: E721
                raise GoalManagerRuntimeError(f"{name} must be a non-negative integer")
        if not isinstance(self.evidence, Mapping):
            raise GoalManagerRuntimeError("goal execution evidence must be a mapping")
        object.__setattr__(self, "evidence", MappingProxyType(dict(self.evidence)))


@dataclass(frozen=True, slots=True)
class GoalVerification:
    """Independent semantic verdict for one completed mechanic attempt."""

    status: GoalDecisionOutcome
    failure_reason: GoalFailureReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.status, GoalDecisionOutcome):
            raise GoalManagerRuntimeError("goal verification status is invalid")
        if self.status is GoalDecisionOutcome.SUCCEEDED:
            if self.failure_reason is not None:
                raise GoalManagerRuntimeError(
                    "successful goal verification cannot have a failure reason"
                )
        elif not isinstance(self.failure_reason, GoalFailureReason):
            raise GoalManagerRuntimeError(
                "failed or interrupted goal verification needs a failure reason"
            )

    @classmethod
    def succeeded(cls) -> GoalVerification:
        return cls(GoalDecisionOutcome.SUCCEEDED)

    @classmethod
    def failed(cls, reason: GoalFailureReason) -> GoalVerification:
        return cls(GoalDecisionOutcome.FAILED, reason)


class GoalDecisionAuthority(Protocol):
    """Teacher or learned policy that receives only the public question."""

    def select(self, question: GoalManagerQuestion) -> int | BoundGoalSelection: ...


@dataclass(frozen=True, slots=True)
class CompletionFirstGoalTeacher:
    """Deterministic portable teacher for high-level curriculum collection.

    Emergency control, survival, storage and supply constraints are hard gates.
    Ordinary choices then trade off the normalized pressures a goal addresses
    against measured effort and risk.  This is intentionally richer than the
    preregistered highest-pressure and lowest-cost baselines while remaining
    independent of title, binding identity and candidate position.
    """

    recovery_gate: float = 0.50
    safety_gate: float = 0.55
    storage_gate: float = 0.75
    resource_gate: float = 0.75
    effort_penalty: float = 0.20
    risk_penalty: float = 0.35

    def __post_init__(self) -> None:
        for name in (
            "recovery_gate",
            "safety_gate",
            "storage_gate",
            "resource_gate",
            "effort_penalty",
            "risk_penalty",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise GoalManagerRuntimeError(f"{name} must be numeric")
            if not 0.0 <= float(value) <= 1.0:
                raise GoalManagerRuntimeError(f"{name} must be between zero and one")

    def select(self, question: GoalManagerQuestion) -> BoundGoalSelection:
        if not isinstance(question, GoalManagerQuestion):
            raise TypeError("question must be a GoalManagerQuestion")

        def resource_rank(opp: GoalOpportunity) -> tuple[float, float, float, int]:
            # Only compared for the opt-in, validated earn/purchase pair.
            assert opp.estimated_risk is not None
            assert opp.estimated_effort is not None
            assert opp.resource_quote is not None
            return (
                float(opp.estimated_risk),
                float(opp.estimated_effort),
                opp.resource_quote.cost_units,
                int(opp.resource_quote.expected_income > 0),
            )

        available_by_kind: dict[GoalKind, int] = {}
        for index, opportunity in enumerate(question.opportunities):
            if opportunity.availability is not GoalAvailability.AVAILABLE:
                continue
            kind = opportunity.kind
            if kind not in available_by_kind:
                available_by_kind[kind] = index
            elif kind is GoalKind.RESUPPLY:
                current_best_index = available_by_kind[kind]
                current_best = question.opportunities[current_best_index]
                if resource_rank(opportunity) < resource_rank(current_best):
                    available_by_kind[kind] = index
        gates = (
            (GoalKind.RECOVER_CONTROL, question.situation.recovery_pressure, self.recovery_gate),
            (GoalKind.RESTORE_TEAM, question.situation.safety_pressure, self.safety_gate),
            (GoalKind.MANAGE_STORAGE, question.situation.storage_pressure, self.storage_gate),
            (GoalKind.RESUPPLY, question.situation.resource_pressure, self.resource_gate),
        )
        for kind, pressure, threshold in gates:
            gate_index = available_by_kind.get(kind)
            if gate_index is not None and pressure >= threshold:
                return bind_goal_selection(question, gate_index)

        def score(index: int) -> tuple[float, str, tuple[float, ...]]:
            opportunity = question.opportunities[index]
            pressures = tuple(
                question.situation.pressure(need) for need in opportunity.addressed_needs
            )
            assert opportunity.estimated_effort is not None
            assert opportunity.estimated_risk is not None
            utility = (
                max(pressures)
                + 0.25 * (sum(pressures) / len(pressures))
                - self.effort_penalty * opportunity.estimated_effort
                - self.risk_penalty * opportunity.estimated_risk
            )
            # Preserve historical unique-kind ordering. New same-kind ties use
            # observed semantics, never binding names or candidate position.
            resource_tie = (
                tuple(-value for value in resource_rank(opportunity))
                if question.allow_resource_variants
                and opportunity.kind is GoalKind.RESUPPLY
                and opportunity.resource_quote is not None
                else ()
            )
            return utility, opportunity.kind.value, resource_tie

        selected_index = max(question.available_indices, key=score)
        return bind_goal_selection(question, selected_index)

    def public_dict(self) -> dict[str, object]:
        return {
            "schema": "pokemon.core.completion-first-goal-teacher.v1",
            "recovery_gate": self.recovery_gate,
            "safety_gate": self.safety_gate,
            "storage_gate": self.storage_gate,
            "resource_gate": self.resource_gate,
            "effort_penalty": self.effort_penalty,
            "risk_penalty": self.risk_penalty,
            "uses_title_identity": False,
            "uses_binding_identity": False,
            "uses_candidate_position": False,
        }


GoalExecutor = Callable[[], GoalExecutionReport]
GoalVerifier = Callable[[GoalExecutionReport], GoalVerification]
GoalSelectionGuard = Callable[[BoundGoalSelection], None]


@dataclass(frozen=True, slots=True)
class GoalCashOutcome:
    """Private state-bound accounting proof, never a strategic recommendation.

    A single trainer returns after its first settled win/loss with no preceding
    cash change. A preserving mechanic leaves wallet, position and approach
    safety unchanged. Numeric upper bounds alone cannot mint either proof.
    """

    source_sha256: str
    kind: str
    loss_debit: int | None = None

    def __post_init__(self):
        if (
            type(self.source_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", self.source_sha256) is None
            or type(self.kind) is not str
            or self.kind not in {"single_trainer", "preserves_cash_approach"}
            or (
                self.kind == "single_trainer"
                and (type(self.loss_debit) is not int or not 0 <= self.loss_debit <= 500000)
            )
            or (self.kind == "preserves_cash_approach" and self.loss_debit is not None)
        ):
            raise GoalManagerRuntimeError("invalid private cash outcome certificate")


@dataclass(frozen=True, slots=True)
class ExecutableGoalBinding:
    """One adapter-private bounded skill and its independent verifier."""

    binding_ref: str
    kind: GoalKind
    estimated_effort: float
    estimated_risk: float
    execute: GoalExecutor
    verify: GoalVerifier
    resource_quote: GoalResourceQuote | None = None
    search_history: GoalSearchHistory | None = None
    search_source_ref: str | None = None
    search_objective_sha256: str | None = None
    story_objective_ref: str | None = None
    # Adapter-private exposure, authenticated by the state-bound executor.
    # None retains conservative admission. Never a policy feature or fake quote.
    maximum_cash_debit: int | None = None
    # Private execution purpose, never a feature or strategic recommendation.
    # PP-only recovery cannot satisfy an unrelated HP/status safety override.
    health_safety_recovery: bool = True
    # Known execution scope, not an objective identity or observed reward.
    # A selected approach still requires a separately selected native phase.
    story_approach_only: bool = False
    cash_outcome: GoalCashOutcome | None = None
    story_unit: OptionStoryUnit | None = None
    # Private quoted endpoint; policy receives only observed recurrence.
    movement_endpoint_sha256: str | None = None
    # Private executor-planned remaining route to its own story endpoint. Read
    # only by the opt-in story-branch head; never part of legacy V16 vectors.
    story_route_quote: StoryRouteQuote | None = None
    # An adapter-private transition follows its validated executor through travel.
    level_evolution_transition: tuple[str, str] | None = None
    level_evolution_boxed_ref: str | None = None
    level_evolution_initial_xp: int | None = None
    # State-bound evidence that a local story interaction can precede team recovery.
    can_defer_team_recovery: bool = False

    def __post_init__(self) -> None:
        if type(self.can_defer_team_recovery) is not bool or (
            self.can_defer_team_recovery and self.kind is not GoalKind.ADVANCE_STORY
        ):
            raise GoalManagerRuntimeError("team recovery deferral needs a bound story interaction")
        transition = self.level_evolution_transition
        if transition is not None and (
            self.kind is not GoalKind.EVOLVE_SPECIES or type(transition) is not tuple
            or len(transition) != 2 or any(type(x) is not str or not x for x in transition)
            or transition[0] == transition[1]
        ):
            raise GoalManagerRuntimeError("level evolution observation requires distinct bound species")
        if self.level_evolution_boxed_ref is not None and (
            transition is None or type(self.level_evolution_boxed_ref) is not str or not self.level_evolution_boxed_ref
        ):
            raise GoalManagerRuntimeError("boxed evolution observation requires a bound trainee")
        if self.level_evolution_initial_xp is not None and (transition is None
                or type(self.level_evolution_initial_xp) is not int or self.level_evolution_initial_xp < 0):
            raise GoalManagerRuntimeError("evolution observation requires verified initial experience")
        if self.story_route_quote is not None and (
            type(self.story_route_quote) is not StoryRouteQuote
            or self.kind is not GoalKind.ADVANCE_STORY
            or self.story_objective_ref is None
        ):
            raise GoalManagerRuntimeError("story route quote requires a bound story executor")
        if self.movement_endpoint_sha256 is not None and (
            type(self.movement_endpoint_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", self.movement_endpoint_sha256) is None
            or self.story_unit != OptionStoryUnit("movement", True)
            or self.kind is not GoalKind.ADVANCE_STORY
        ):
            raise GoalManagerRuntimeError("movement endpoint requires certified approach")
        if self.story_unit is not None and (
            type(self.story_unit) is not OptionStoryUnit
            or self.kind is not GoalKind.ADVANCE_STORY
            or self.story_objective_ref is None
            or self.story_unit.requires_further_selected_unit != self.story_approach_only
        ):
            raise GoalManagerRuntimeError("story unit differs from certified executable scope")
        if self.cash_outcome is not None and (
            type(self.cash_outcome) is not GoalCashOutcome
            or self.resource_quote is not None
            or (
                self.cash_outcome.kind == "single_trainer"
                and (
                    self.kind is not GoalKind.ADVANCE_STORY
                    or self.story_approach_only
                    or self.story_objective_ref is None
                    or self.maximum_cash_debit != self.cash_outcome.loss_debit
                )
            )
            or (
                self.cash_outcome.kind == "preserves_cash_approach"
                and (self.kind is not GoalKind.DEVELOP_TEAM or self.maximum_cash_debit != 0)
            )
        ):
            raise GoalManagerRuntimeError("cash outcome certificate differs from executable scope")
        if type(self.story_approach_only) is not bool or (
            self.story_approach_only and self.kind is not GoalKind.ADVANCE_STORY
        ):
            raise GoalManagerRuntimeError("invalid private story approach scope")
        if type(self.health_safety_recovery) is not bool or (
            not self.health_safety_recovery and self.kind is not GoalKind.RESTORE_TEAM
        ):
            raise GoalManagerRuntimeError("invalid private health-safety recovery purpose")
        if self.maximum_cash_debit is not None and (
            type(self.maximum_cash_debit) is not int
            or not 0 <= self.maximum_cash_debit <= 999999
            or self.resource_quote is not None
        ):
            raise GoalManagerRuntimeError("invalid or conflicting private cash exposure")
        if self.story_objective_ref is not None and (
            type(self.story_objective_ref) is not str
            or not self.story_objective_ref
            or self.kind is not GoalKind.ADVANCE_STORY
        ):
            raise GoalManagerRuntimeError("story context must bind a story objective")
        if self.search_source_ref is not None and (
            not isinstance(self.search_source_ref, str)
            or not self.search_source_ref
            or self.kind not in {GoalKind.ACQUIRE_SPECIES, GoalKind.EXPLORE}
        ):
            raise GoalManagerRuntimeError("search source must bind acquisition or discovery")
        if self.search_objective_sha256 is not None and (
            not isinstance(self.search_objective_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.search_objective_sha256) is None
            or self.kind not in {GoalKind.ACQUIRE_SPECIES, GoalKind.EXPLORE}
        ):
            raise GoalManagerRuntimeError(
                "search objective must bind acquisition or discovery SHA256"
            )
        if self.kind is GoalKind.EXPLORE and (
            (self.search_source_ref is None) != (self.search_objective_sha256 is None)
        ):
            raise GoalManagerRuntimeError("discovery search requires both source and objective")
        if not isinstance(self.binding_ref, str) or not self.binding_ref:
            raise GoalManagerRuntimeError("goal binding reference must be non-empty")
        if not isinstance(self.kind, GoalKind):
            raise GoalManagerRuntimeError("goal binding kind is invalid")
        if not callable(self.execute) or not callable(self.verify):
            raise GoalManagerRuntimeError("goal binding requires executor and verifier callables")
        # Reuse the policy contract's strict normalized-metric validation.
        _ = self.opportunity

    @property
    def tracks_search_effort(self) -> bool:
        # Acquisition retains its legacy fallback. Only explicitly bound search
        # exploration uses this memory; generic exploration is not a failed search.
        return self.kind is GoalKind.ACQUIRE_SPECIES or (
            self.kind is GoalKind.EXPLORE
            and self.search_source_ref is not None
            and self.search_objective_sha256 is not None
        )

    @property
    def search_memory_source(self) -> str:
        # Routing identities authenticate the current origin; source memory must
        # survive movement and unrelated resource changes. Never project this key.
        return self.binding_ref if self.search_source_ref is None else self.search_source_ref

    @property
    def opportunity(self) -> GoalOpportunity:
        return GoalOpportunity(
            binding_ref=self.binding_ref,
            kind=self.kind,
            availability=GoalAvailability.AVAILABLE,
            estimated_effort=self.estimated_effort,
            estimated_risk=self.estimated_risk,
            resource_quote=self.resource_quote,
            search_history=self.search_history,
        )


@dataclass(frozen=True, slots=True)
class GoalBindingSet:
    """Exact available bindings beside the complete masked candidate menu."""

    opportunities: tuple[GoalOpportunity, ...]
    bindings: tuple[ExecutableGoalBinding, ...]
    allow_resource_variants: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_resource_variants) is not bool:
            raise GoalManagerRuntimeError("allow_resource_variants must be a bool")
        if not isinstance(self.opportunities, tuple) or len(self.opportunities) < 2:
            raise GoalManagerRuntimeError("goal binding set needs at least two opportunities")
        if any(not isinstance(item, GoalOpportunity) for item in self.opportunities):
            raise GoalManagerRuntimeError("goal binding set contains an invalid opportunity")
        if any(not isinstance(item, ExecutableGoalBinding) for item in self.bindings):
            raise GoalManagerRuntimeError("goal binding set contains an invalid binding")
        opportunity_refs = tuple(item.binding_ref for item in self.opportunities)
        if len(opportunity_refs) != len(set(opportunity_refs)):
            raise GoalManagerRuntimeError("goal opportunity binding references must be unique")
        binding_refs = tuple(item.binding_ref for item in self.bindings)
        if len(binding_refs) != len(set(binding_refs)):
            raise GoalManagerRuntimeError("executable goal binding references must be unique")
        available = {
            item.binding_ref: item
            for item in self.opportunities
            if item.availability is GoalAvailability.AVAILABLE
        }
        if set(available) != set(binding_refs):
            raise GoalManagerRuntimeError(
                "available opportunities and executable bindings must match exactly"
            )
        for binding in self.bindings:
            if available[binding.binding_ref] != binding.opportunity:
                raise GoalManagerRuntimeError(
                    "goal binding metrics or kind differ from their policy opportunity"
                )

    def require(self, binding_ref: str) -> ExecutableGoalBinding:
        try:
            return next(item for item in self.bindings if item.binding_ref == binding_ref)
        except StopIteration as error:
            raise GoalManagerRuntimeError("selected goal has no executable binding") from error

    def question(
        self,
        situation: GoalSituation,
        *,
        allow_resource_variants: bool | None = None,
    ) -> GoalManagerQuestion:
        """Construct a validated question from these opportunities and situation."""

        return GoalManagerQuestion(
            situation=situation,
            opportunities=self.opportunities,
            allow_resource_variants=(
                self.allow_resource_variants
                if allow_resource_variants is None
                else allow_resource_variants
            ),
        )


@dataclass(frozen=True, slots=True)
class GoalManagerExecutionResult:
    """Public-safe outcome of one recorded high-level arbitration."""

    selected_kind: GoalKind
    selected_candidate_index: int
    execution: GoalExecutionReport | None
    verification: GoalVerification
    decision_recorded: bool
    outcome_recorded: bool

    @property
    def passed(self) -> bool:
        return self.verification.status is GoalDecisionOutcome.SUCCEEDED

    def public_dict(self) -> dict[str, object]:
        return {
            "schema": "pokemon.core.goal-manager-execution.v1",
            "selected_kind": self.selected_kind.value,
            "selected_candidate_index": self.selected_candidate_index,
            "status": self.verification.status.value,
            "failure_reason": (
                None
                if self.verification.failure_reason is None
                else self.verification.failure_reason.value
            ),
            "actions_executed": (
                None if self.execution is None else self.execution.actions_executed
            ),
            "frames_executed": (None if self.execution is None else self.execution.frames_executed),
            "decision_recorded": self.decision_recorded,
            "outcome_recorded": self.outcome_recorded,
            "private_binding_fields": 0,
        }


def execute_goal_manager_decision(
    *,
    situation: GoalSituation,
    binding_set: GoalBindingSet,
    authority: GoalDecisionAuthority,
    trajectory: GoalManagerTrajectoryObserver,
    require_durable_decision: bool = False,
    selection_guard: GoalSelectionGuard | None = None,
    selection_mode: GoalSelectionMode = GoalSelectionMode.AUTHORITY,
) -> GoalManagerExecutionResult:
    """Choose, record, execute and independently verify exactly one goal."""

    if not isinstance(situation, GoalSituation):
        raise TypeError("situation must be a GoalSituation")
    if not isinstance(binding_set, GoalBindingSet):
        raise TypeError("binding_set must be a GoalBindingSet")
    if not isinstance(trajectory, GoalManagerTrajectoryObserver):
        raise TypeError("trajectory must be a GoalManagerTrajectoryObserver")
    if type(require_durable_decision) is not bool:  # noqa: E721
        raise TypeError("require_durable_decision must be a bool")
    if selection_guard is not None and not callable(selection_guard):
        raise TypeError("selection_guard must be callable")
    if not isinstance(selection_mode, GoalSelectionMode):
        raise TypeError("selection_mode must be GoalSelectionMode")
    question = trajectory.ordered_question(
        situation,
        binding_set.opportunities,
        allow_resource_variants=binding_set.allow_resource_variants,
    )
    selected = authority.select(question)
    if isinstance(selected, BoundGoalSelection):
        rebound = bind_goal_selection(question, selected.selected_index)
        if rebound != selected:
            raise GoalManagerRuntimeError(
                "goal authority returned a selection bound to a different question"
            )
        selected_index = selected.selected_index
    elif type(selected) is int:  # noqa: E721
        selected_index = selected
    else:
        raise GoalManagerRuntimeError("goal authority returned an invalid selection")
    try:
        bound = bind_goal_selection(question, selected_index)
    except GoalManagerError as error:
        raise GoalManagerRuntimeError(str(error)) from error
    if selection_guard is not None:
        selection_guard(bound)
    binding = binding_set.require(bound.binding_ref)
    behavior_policy: Mapping[str, object] | None = None
    metadata_provider = getattr(authority, "selection_metadata", None)
    if metadata_provider is not None:
        if not callable(metadata_provider):
            raise GoalManagerRuntimeError("goal authority selection metadata provider is invalid")
        provided = metadata_provider()
        if not isinstance(provided, Mapping):
            raise GoalManagerRuntimeError("goal authority selection metadata is invalid")
        behavior_policy = provided
    pending = trajectory.record_selection(
        question,
        selected_index,
        behavior_policy=behavior_policy,
        selection_mode=selection_mode,
    )
    decision_recorded = trajectory.pending_was_recorded
    if require_durable_decision and not decision_recorded:
        trajectory.abandon_unrecorded_selection(pending)
        trajectory.require_settled()
        raise GoalManagerRuntimeError("goal decision was not durably recorded before execution")
    execution: GoalExecutionReport | None = None
    try:
        execution = binding.execute()
        if not isinstance(execution, GoalExecutionReport):
            raise GoalManagerRuntimeError("goal executor returned an invalid report")
        verification = binding.verify(execution)
        if not isinstance(verification, GoalVerification):
            raise GoalManagerRuntimeError("goal verifier returned an invalid verdict")
    except (KeyboardInterrupt, SystemExit):
        verification = GoalVerification(
            GoalDecisionOutcome.INTERRUPTED,
            GoalFailureReason.EXTERNAL_INTERRUPTION,
        )
        trajectory.record_outcome(
            pending,
            status=verification.status,
            failure_reason=verification.failure_reason,
        )
        trajectory.require_settled()
        raise
    except GoalExecutionBudgetExhausted:
        verification = GoalVerification.failed(GoalFailureReason.EXECUTION_BUDGET_EXHAUSTED)
        outcome_recorded = trajectory.record_outcome(
            pending,
            status=verification.status,
            failure_reason=verification.failure_reason,
        )
        trajectory.require_settled()
        return GoalManagerExecutionResult(
            selected_kind=bound.kind,
            selected_candidate_index=selected_index,
            execution=None,
            verification=verification,
            decision_recorded=decision_recorded,
            outcome_recorded=outcome_recorded,
        )
    except Exception:
        verification = GoalVerification.failed(GoalFailureReason.BINDING_FAILED)
        trajectory.record_outcome(
            pending,
            status=verification.status,
            failure_reason=verification.failure_reason,
        )
        trajectory.require_settled()
        raise
    outcome_recorded = trajectory.record_outcome(
        pending,
        status=verification.status,
        failure_reason=verification.failure_reason,
    )
    trajectory.require_settled()
    return GoalManagerExecutionResult(
        selected_kind=bound.kind,
        selected_candidate_index=selected_index,
        execution=execution,
        verification=verification,
        decision_recorded=decision_recorded,
        outcome_recorded=outcome_recorded,
    )
