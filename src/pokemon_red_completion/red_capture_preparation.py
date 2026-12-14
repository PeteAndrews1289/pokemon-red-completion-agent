"""Execute an observed escort swap without choosing a goal or fabricating a heal."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pokemon_red_completion.executor import CountingExecutor
from pokemon_red_completion.gen1_party_menu import swap_party_slots
from pokemon_red_completion.goal_manager import GoalKind, GoalUnavailableReason
from pokemon_red_completion.goal_manager_runtime import (
    ExecutableGoalBinding,
    GoalBindingSet,
    GoalExecutionReport,
    GoalVerification,
)
from pokemon_red_completion.red_capture_lead import (
    RedCaptureLeadError,
    RedCaptureLeadPlan,
    plan_capture_lead,
)
from pokemon_red_completion.red_dual_capability_curriculum_runtime import dependency_specimen_ledger
from pokemon_red_completion.red_goal_manager import RedGoalBindingOffer, RedGoalObservation
from pokemon_red_completion.red_goal_skills import RedAreaSurveyGoalProvider
from pokemon_red_completion.red_team_training import close_menu

if TYPE_CHECKING:
    from pokemon_red_completion.red_goal_context import RedGoalContextRuntime
    from pokemon_red_completion.red_resource_goal_router import RedResourceGoalRouter


def prepare_capture_escort(runtime: RedGoalContextRuntime, actions: CountingExecutor) -> bool:
    """Prepare a capable lead for guarded recovery/transit, preserving all specimens.

    A returned False means the existing lead qualified, not refusal. This does
    not authorize capture with fainted teammates or choose the battle policy.
    """
    return prepare_observed_lead(
        runtime, actions, plan_capture_lead(runtime.adapter.observe().party),
        label="capability-derived recovery escort",
    )


def prepare_observed_lead(
    runtime: RedGoalContextRuntime, actions: CountingExecutor, plan: RedCaptureLeadPlan,
    *, label: str,
) -> bool:
    """Execute a full-snapshot lead plan without selecting its party member.

    Shared by the established capture escort and cartridge-roster preparation.
    The selected planner owns its policy; this executor only checks and swaps.
    """
    if not isinstance(plan, RedCaptureLeadPlan):
        raise TypeError("plan must contain an observed lead permutation")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("lead preparation needs a label")
    before = runtime.adapter.observe()
    if before.raw.battle_state or not before.input_ready:
        raise RedCaptureLeadError("escort preparation requires settled field control")
    plan.require_current(before.party)
    if _starter_only.starter_only_enabled():
        slot = _starter_only.verify_starter_field_entry(runtime.reader,before.raw,label=label)
        if slot != plan.target_index:
            raise _starter_only.StarterOnlyBoundaryError("the planned capture escort is outside starter custody")
    if plan.target_member.is_fainted:
        raise RedCaptureLeadError("lead preparation cannot select a fainted member")
    ledger = dependency_specimen_ledger(before.collection_observation)
    if plan.requires_swap:
        close_menu(actions, runtime.reader)
        current = runtime.adapter.observe()
        plan.require_current(current.party)
        if (
            current.raw.battle_state or not current.input_ready
            or (current.raw.map_id, current.raw.player_x, current.raw.player_y)
            != (before.raw.map_id, before.raw.player_x, before.raw.player_y)
            or current.raw.bag_items != before.raw.bag_items
            or current.raw.player_money != before.raw.player_money
            or current.raw.badge_bits != before.raw.badge_bits
            or current.raw.event_flags != before.raw.event_flags
            or dependency_specimen_ledger(current.collection_observation) != ledger
        ):
            raise RedCaptureLeadError("escort state changed before swap")
        swap_party_slots(
            runtime.emulator, actions, runtime.reader,
            source_index=plan.target_index, destination_index=0,
            label=label,
        )
    after = runtime.adapter.observe()
    plan.require_result(after.party)
    if (
        after.raw.battle_state or not after.input_ready
        or (after.raw.map_id, after.raw.player_x, after.raw.player_y)
        != (before.raw.map_id, before.raw.player_x, before.raw.player_y)
        or after.raw.bag_items != before.raw.bag_items
        or after.raw.player_money != before.raw.player_money
        or after.raw.badge_bits != before.raw.badge_bits
        or after.raw.event_flags != before.raw.event_flags
        or dependency_specimen_ledger(after.collection_observation) != ledger
    ):
        raise RedCaptureLeadError("escort swap changed protected state or field control")
    return plan.requires_swap


def require_capture_party(observation: RedGoalObservation) -> None:
    """Ordinary acquisition never inherits a fainted recovery passenger."""
    if (observation.raw.battle_state or not observation.input_ready
            or not observation.party.members or observation.party.fainted_count):
        raise RedCaptureLeadError("capture needs settled, living party before preparation")


def _prepared_binding(
    original: ExecutableGoalBinding, runtime: RedGoalContextRuntime,
    actions: CountingExecutor, observation: RedGoalObservation,
    rebind: Callable[[RedGoalObservation], ExecutableGoalBinding | None],
    *, preparation: Callable[[], bool] | None = None,
    evidence_key: str = "escort_preparation",
) -> ExecutableGoalBinding:
    executed: list[tuple[ExecutableGoalBinding, GoalExecutionReport]] = []
    claimed = False

    def execute() -> GoalExecutionReport:
        nonlocal claimed
        if claimed:
            raise RedCaptureLeadError("prepared capture binding already consumed")
        claimed = True
        before = runtime.adapter.observe()
        if before != observation:
            raise RedCaptureLeadError("capture preparation observation changed before input")
        require_capture_party(before)
        action_start, frame_start = actions.actions_executed, runtime.emulator.frame_count
        swapped = (prepare_capture_escort(runtime, actions) if preparation is None
                   else preparation())
        fresh = runtime.adapter.observe()
        require_capture_party(fresh)
        selected = rebind(fresh)
        if selected is None or selected.kind is not original.kind:
            raise RedCaptureLeadError("prepared capture lost its selected goal")
        report = selected.execute()
        executed.append((selected, report))
        return GoalExecutionReport(
            actions.actions_executed - action_start,
            runtime.emulator.frame_count - frame_start,
            {**report.evidence, evidence_key: {
                "qualified": True, "swapped": swapped, "setup_training_rows": 0,
            }},
        )

    def verify(_report: GoalExecutionReport) -> GoalVerification:
        if len(executed) != 1:
            raise RedCaptureLeadError("prepared capture has no underlying execution")
        selected, report = executed[0]
        return selected.verify(report)

    return replace(original, execute=execute, verify=verify)


def status_prepared_static_offer(provider, runtime, actions, observation):
    """Opt-in local capture support: place the observed status helper first.

    Reuse the battle status selector and protected native party permutation.
    This is mechanical preparation, not a learned lead or move decision.
    Rebind the exact source after swapping; do not activate a stale offer.
    """
    from pokemon_red_completion.capture_support import choose_capture_status
    from pokemon_red_completion.party import StatusCondition
    from pokemon_red_completion.red_capture_support import red_capture_status_options
    from pokemon_red_completion.red_static_capture_goal import RedStaticCaptureGoalProvider

    if (not isinstance(provider, RedStaticCaptureGoalProvider)
            or not provider.require_status_success):
        raise ValueError("status lead support requires a status-enforcing static provider")
    original = provider.offer(observation)
    if original.binding is None:
        return original
    try:
        require_capture_party(observation)
    except RedCaptureLeadError:
        return RedGoalBindingOffer.unavailable(provider.kind, GoalUnavailableReason.TEMPORARILY_BLOCKED)
    option = choose_capture_status(
        observation.party,
        _starter_capture_status_options(red_capture_status_options(
            observation.party, enemy_species_id=provider.target.internal_species,
        )),
        target_status=StatusCondition.HEALTHY, attempts_used=0,
        maximum_attempts=provider.maximum_status_attempts, active_party_slot=1,
    )
    if option is None:
        return RedGoalBindingOffer.unavailable(
            provider.kind, GoalUnavailableReason.MISSING_CAPABILITY,
        )
    plan = RedCaptureLeadPlan(option.party_slot - 1, observation.party)
    return RedGoalBindingOffer.available(_prepared_binding(
        original.binding, runtime, actions, observation,
        lambda fresh: provider.offer(fresh).binding,
        preparation=lambda: prepare_observed_lead(
            runtime, actions, plan, label="observed capture status lead",
        ),
        evidence_key="status_lead_preparation",
    ))


def optional_status_static_offer(provider, runtime, actions, observation):
    """Use an available status lead without making it a capture prerequisite.

    The caller must explicitly declare optional status and live conservative
    weakening. Missing status does not assert safe damage or capture success:
    the original provider still admits the exact source, stock and storage,
    and the live weakening guard may abstain. No goal is selected here.
    """
    from pokemon_red_completion.capture_support import choose_capture_status
    from pokemon_red_completion.party import StatusCondition
    from pokemon_red_completion.red_capture_support import red_capture_status_options
    from pokemon_red_completion.red_static_capture_goal import RedStaticCaptureGoalProvider

    if (not isinstance(provider, RedStaticCaptureGoalProvider)
            or provider.require_status_success or not provider.prepare_status
            or not provider.weaken_capture):
        raise ValueError("optional status requires explicit live-weakening capture support")
    original = provider.offer(observation)
    if original.binding is None:
        return original
    try:
        require_capture_party(observation)
    except RedCaptureLeadError:
        return RedGoalBindingOffer.unavailable(provider.kind, GoalUnavailableReason.TEMPORARILY_BLOCKED)
    option = choose_capture_status(
        observation.party,
        _starter_capture_status_options(red_capture_status_options(
            observation.party, enemy_species_id=provider.target.internal_species,
        )),
        target_status=StatusCondition.HEALTHY, attempts_used=0,
        maximum_attempts=provider.maximum_status_attempts, active_party_slot=1,
    )
    if option is None:
        return original  # No status claim, swap, activation or weakening on offer.
    plan = RedCaptureLeadPlan(option.party_slot - 1, observation.party)
    return RedGoalBindingOffer.available(_prepared_binding(
        original.binding, runtime, actions, observation,
        lambda fresh: provider.offer(fresh).binding,
        preparation=lambda: prepare_observed_lead(
            runtime, actions, plan, label="optional observed capture status lead",
        ),
        evidence_key="optional_status_lead_preparation",
    ))


def bind_capture_escort(
    router: RedResourceGoalRouter, bindings: GoalBindingSet, observation: RedGoalObservation,
) -> GoalBindingSet:
    """Prepare before any capture/helper/storage travel, then rebind the same source."""
    original = next((b for b in bindings.bindings if b.kind is GoalKind.ACQUIRE_SPECIES), None)
    if original is None:
        return bindings
    from pokemon_red_completion.red_routed_capture_support import _without_capture
    try:
        require_capture_party(observation)
        plan_capture_lead(observation.party)
    except RedCaptureLeadError:
        return _without_capture(bindings, original)
    source = next(s for s in router.runtime.profile.providers if s.kind is original.kind)
    source_ref = f"pokemon.red:acquisition:{source.parameters['source_id']}"

    def rebind(fresh: RedGoalObservation) -> ExecutableGoalBinding | None:
        rebound = replace(router, prepare_capture_escort=False).enumerate(fresh)
        selected = next((b for b in rebound.bindings if b.kind is original.kind), None)
        if selected is not None and not (
            selected.search_source_ref == source_ref or selected.binding_ref == source_ref
            or selected.binding_ref.startswith(f"{source_ref}:profile-")
        ):
            raise RedCaptureLeadError("escort preparation changed selected source")
        return selected

    supported = _prepared_binding(original, router.runtime, router.actions, observation, rebind)
    return GoalBindingSet(bindings.opportunities, tuple(
        supported if b.binding_ref == original.binding_ref else b for b in bindings.bindings
    ))


@dataclass(frozen=True, slots=True)
class EscortPreparedCaptureProvider:
    """Requalify on arrival, after transport may have changed health or party state."""

    provider: RedAreaSurveyGoalProvider
    runtime: RedGoalContextRuntime
    actions: CountingExecutor
    kind: GoalKind = GoalKind.ACQUIRE_SPECIES

    def offer(self, observation: RedGoalObservation) -> RedGoalBindingOffer:
        offer = self.provider.offer(observation)
        if offer.binding is None:
            return offer

        def rebind(fresh: RedGoalObservation) -> ExecutableGoalBinding | None:
            return self.provider.offer(fresh).binding

        return RedGoalBindingOffer.available(_prepared_binding(
            offer.binding, self.runtime, self.actions, observation, rebind,
        ))

def _starter_capture_status_options(options):
    if _starter_only.starter_only_enabled():
        return tuple(option for option in options if option.party_slot == 1)
    return options

from . import starter_only_runtime as _starter_only
