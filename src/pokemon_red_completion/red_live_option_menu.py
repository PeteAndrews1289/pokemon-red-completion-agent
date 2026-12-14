"""Opt-in mixed-family Red menu for the learned living-Dex policy.

The established goal manager intentionally permits one candidate per semantic
goal kind; destination selection lives below that boundary.  Late collection
can nevertheless expose several concrete acquisition mechanisms at the same
time as recovery and funding.  This module joins those already-authenticated
private bindings to one variable-size :class:`LivingDexOptionMenu` without
placing map, species, route, or binding identity in the model input.

Construction and selection are action-free.  The selected
``ExecutableGoalBinding`` is returned privately to a caller, which remains
responsible for durable decision recording, bounded execution, independent
verification, and outcome fitting.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from pokemon_red_completion.goal_manager import (
    GoalAvailability,
    GoalKind,
    GoalSelectionMode,
    GoalSituation,
    GoalUnavailableReason,
)
from pokemon_red_completion.goal_manager_runtime import (
    CompletionFirstGoalTeacher,
    ExecutableGoalBinding,
    GoalBindingSet,
)
from pokemon_red_completion.living_dex_goal_policy import (
    DEFAULT_LIVING_DEX_GOAL_UTILITY,
    apply_story_approach_prior,
    living_dex_option_kind_for_goal,
    project_living_dex_goal_candidate,
)
from pokemon_red_completion.living_dex_option_value import (
    LivingDexOptionAvailability,
    LivingDexOptionCandidate,
    LivingDexOptionContext,
    LivingDexOptionKind,
    LivingDexOptionMenu,
    LivingDexOptionUtility,
    LivingDexOptionValueModel,
    living_dex_option_context_from_goal_situation,
)
from pokemon_red_completion.provenance import canonical_sha256
from pokemon_red_completion.resource_economy_observation import EconomySnapshot

if TYPE_CHECKING:
    from .red_consequence_choice import BranchRecoveryDecision

from .player_option_challenge import OptionChallenge
from .player_option_level_workload import OptionLevelWorkload
from .player_option_preparation import OptionPreparation
from .player_readiness import PlayerReadiness
from .player_sequence_policy import SequenceChoiceContext, SequencePolicy

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
RED_LIVE_MIXED_OPTION_POLICY = "red-live-mixed-option-v1"
RED_LIVE_MIXED_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model108-mixed-live-execution-plan.v1"
)
RED_LIVE_AUTOMATIC_FISHING_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model111-automatic-fishing-plan.v1"
)
RED_LIVE_FROZEN_EXECUTION_DECLARATION_SCHEMA = "pokemon.red.private-model112-frozen-restore-plan.v1"
RED_LIVE_FROZEN_RESTORE_CONTINUATION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model118-frozen-restore-plan.v1"
)
RED_LIVE_FROZEN_FIELD_RESTORE_CONTINUATION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model119-post-forced-frozen-restore-plan.v1"
)
RED_LIVE_FROZEN_FISHING_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model113-frozen-acquisition-plan.v1"
)
RED_LIVE_FROZEN_ACQUISITION_CONTINUATION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model116-frozen-acquisition-plan.v1"
)
RED_LIVE_FROZEN_RESUPPLY_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model114-frozen-resupply-plan.v1"
)
RED_LIVE_FROZEN_RESUPPLY_CONTINUATION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model115-frozen-resupply-plan.v1"
)
RED_LIVE_WRITE_AHEAD_FROZEN_RESUPPLY_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model120-frozen-resupply-plan.v1"
)
RED_LIVE_FROZEN_PURCHASE_CONTINUATION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model117-frozen-purchase-plan.v1"
)
RED_LIVE_FROZEN_SAFARI_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model121-safari-execution-plan.v1"
)
RED_LIVE_HETEROGENEOUS_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.private-model122-heterogeneous-execution-plan.v1"
)
RED_LIVE_AUTONOMOUS_EXECUTION_DECLARATION_SCHEMA = "pokemon.red.autonomous-option-execution.v1"
RED_LIVE_AUTONOMOUS_BOUNDED_EXECUTION_DECLARATION_SCHEMA = (
    "pokemon.red.autonomous-option-execution.v2"
)


class RedLiveOptionMenuError(ValueError):
    """A mixed live menu would cross its policy or execution boundary."""


class RedLiveOptionSelectionMode(StrEnum):
    """Which authority selected the private binding."""

    DETERMINISTIC_SAFETY = "deterministic_safety"
    FORCED_SINGLETON_SUPPORT = "forced_singleton_support"
    DECLARED_PAID_OPTION = "declared_paid_option"
    LEARNED_RESTORE_POLICY = "learned_restore_policy"
    MODEL_EXPLORATION = "model_exploration"
    MODEL_GREEDY = "model_greedy"
    EQUIVALENT_EXPLORATION = "equivalent_exploration"


@dataclass(frozen=True, slots=True)
class RedLiveSupplementalOption:
    """One extra private executor and its identity-free policy candidate."""

    binding: ExecutableGoalBinding
    candidate: LivingDexOptionCandidate

    def __post_init__(self) -> None:
        if not isinstance(self.binding, ExecutableGoalBinding):
            raise TypeError("supplemental option needs an executable goal binding")
        if not isinstance(self.candidate, LivingDexOptionCandidate):
            raise TypeError("supplemental option needs a living-Dex candidate")
        if (
            self.candidate.binding_ref != self.binding.binding_ref
            or self.candidate.availability is not LivingDexOptionAvailability.AVAILABLE
        ):
            raise RedLiveOptionMenuError("supplemental candidate and executable binding differ")


@dataclass(frozen=True, slots=True)
class RedLiveForcedSingleton:
    """One supplemental action that is explicitly not a learned choice."""

    situation: GoalSituation
    original_bindings: GoalBindingSet
    binding_set: GoalBindingSet
    candidate: LivingDexOptionCandidate
    context: LivingDexOptionContext

    def __post_init__(self) -> None:
        if not isinstance(self.situation, GoalSituation):
            raise TypeError("forced singleton needs a GoalSituation")
        if not isinstance(self.original_bindings, GoalBindingSet):
            raise TypeError("forced singleton needs original goal bindings")
        if not isinstance(self.binding_set, GoalBindingSet):
            raise TypeError("forced singleton needs rebound goal bindings")
        if not isinstance(self.candidate, LivingDexOptionCandidate):
            raise TypeError("forced singleton needs a living-Dex candidate")
        if not isinstance(self.context, LivingDexOptionContext):
            raise TypeError("forced singleton needs a living-Dex context")
        if self.original_bindings.bindings:
            raise RedLiveOptionMenuError("forced supplemental singleton rejects ordinary executors")
        if len(self.binding_set.bindings) != 1:
            raise RedLiveOptionMenuError("forced supplemental singleton needs one executor")
        binding = self.binding_set.bindings[0]
        if (
            binding.kind is not GoalKind.ACQUIRE_SPECIES
            or self.candidate.binding_ref != binding.binding_ref
            or self.candidate.features.kind
            is not living_dex_option_kind_for_goal(binding.kind, feature_version=4)
            or self.candidate.availability is not LivingDexOptionAvailability.AVAILABLE
        ):
            raise RedLiveOptionMenuError("forced supplemental singleton candidate differs")
        question = self.binding_set.question(self.situation)
        if (
            len(question.available_indices) != 1
            or question.opportunities[question.available_indices[0]].binding_ref
            != binding.binding_ref
        ):
            raise RedLiveOptionMenuError("forced supplemental singleton availability differs")

    @property
    def binding(self) -> ExecutableGoalBinding:
        """Return the sole private executor without projecting its identity."""

        return self.binding_set.bindings[0]

    def policy_dict(self) -> dict[str, object]:
        """Return the identity-free semantic declaration for this forced bridge."""

        return {
            "available_goal_count": 1,
            "candidate": self.candidate.policy_dict(self.context),
            "context": self.context.policy_dict(),
            "model_queries": 0,
            "ordinary_candidate_count": 0,
            "schema": "pokemon.red.live-forced-singleton.v1",
            "selected_kind": GoalKind.ACQUIRE_SPECIES.value,
            "selection_mode": GoalSelectionMode.FORCED_SINGLETON.value,
            "supplemental_candidate_count": 1,
            "teacher_labels": 0,
            "training_examples": 0,
        }

    @property
    def policy_sha256(self) -> str:
        return canonical_sha256(self.policy_dict())

    def public_dict(self) -> dict[str, object]:
        return {
            **self.policy_dict(),
            "policy_sha256": self.policy_sha256,
            "private_binding_fields": 0,
            "private_path_fields": 0,
        }


def build_red_live_forced_singleton(
    *,
    situation: GoalSituation,
    binding_set: GoalBindingSet,
    supplements: tuple[RedLiveSupplementalOption, ...],
    economy_snapshot: EconomySnapshot | None = None,
    target_cash: int | None = None,
    safety: CompletionFirstGoalTeacher | None = None,
) -> RedLiveForcedSingleton:
    """Bind one supplemental acquisition without invoking learned authority."""

    if not isinstance(situation, GoalSituation):
        raise TypeError("forced singleton needs a GoalSituation")
    if not isinstance(binding_set, GoalBindingSet):
        raise TypeError("forced singleton needs a GoalBindingSet")
    if not isinstance(supplements, tuple) or any(
        not isinstance(item, RedLiveSupplementalOption) for item in supplements
    ):
        raise TypeError("forced singleton supplements must be immutable")
    if binding_set.bindings:
        raise RedLiveOptionMenuError("forced supplemental singleton rejects ordinary executors")
    if len(supplements) != 1:
        raise RedLiveOptionMenuError("forced supplemental singleton needs exactly one candidate")
    if (economy_snapshot is None) != (target_cash is None):
        raise RedLiveOptionMenuError("forced singleton economy context is incomplete")
    if safety is None:
        safety = CompletionFirstGoalTeacher()
    if not isinstance(safety, CompletionFirstGoalTeacher):
        raise TypeError("forced singleton needs a safety policy")
    # The configured Red pressure reaches the gate with two active-box slots
    # still free.  One bounded acquisition remains safe at that exact boundary;
    # mask only once the pressure exceeds it (one or zero slots remain).
    if situation.storage_pressure > safety.storage_gate:
        raise RedLiveOptionMenuError("forced acquisition singleton is masked by storage safety")

    supplement = supplements[0]
    binding = supplement.binding
    expected_kind = living_dex_option_kind_for_goal(binding.kind, feature_version=4)
    if (
        binding.kind is not GoalKind.ACQUIRE_SPECIES
        or expected_kind is None
        or supplement.candidate.features.kind is not expected_kind
    ):
        raise RedLiveOptionMenuError("forced singleton needs one portable acquisition")
    if economy_snapshot is None and supplement.candidate.economy_offer is not None:
        raise RedLiveOptionMenuError("economy-bearing forced singleton needs measured context")
    matching_indices = tuple(
        index
        for index, opportunity in enumerate(binding_set.opportunities)
        if opportunity.kind is binding.kind
    )
    if len(matching_indices) != 1:
        raise RedLiveOptionMenuError("forced singleton needs one masked acquisition opportunity")
    selected_index = matching_indices[0]
    opportunities = tuple(
        binding.opportunity if index == selected_index else opportunity
        for index, opportunity in enumerate(binding_set.opportunities)
    )
    rebound = GoalBindingSet(opportunities, (binding,))
    context = living_dex_option_context_from_goal_situation(
        situation,
        economy_snapshot=economy_snapshot,
        target_cash=target_cash,
    )
    return RedLiveForcedSingleton(
        situation,
        binding_set,
        rebound,
        supplement.candidate,
        context,
    )


@dataclass(frozen=True, slots=True)
class RedLiveOptionSet:
    """One policy-safe menu aligned exactly with private executable bindings."""

    situation: GoalSituation
    original_bindings: GoalBindingSet
    menu: LivingDexOptionMenu
    bindings: tuple[ExecutableGoalBinding, ...]
    ordinary_binding_refs: frozenset[str]
    ordering_seed_sha256: str
    force_resource_safety: bool = True
    preparation_party_witness: object | None = None

    def __post_init__(self) -> None:
        if self.preparation_party_witness is not None:
            from .player_preparation_party_context import PreparationPartyWitness

            if type(self.preparation_party_witness) is not PreparationPartyWitness:
                raise TypeError("private party witness must be typed")
        if type(self.force_resource_safety) is not bool:
            raise TypeError("resource safety authority must be an explicit boolean")
        if not isinstance(self.situation, GoalSituation):
            raise TypeError("live option set needs a goal situation")
        if not isinstance(self.original_bindings, GoalBindingSet):
            raise TypeError("live option set needs original goal bindings")
        if not isinstance(self.menu, LivingDexOptionMenu):
            raise TypeError("live option set needs a living-Dex menu")
        if (
            not isinstance(self.bindings, tuple)
            or len(self.bindings) != len(self.menu.candidates)
            or any(not isinstance(item, ExecutableGoalBinding) for item in self.bindings)
            or tuple(item.binding_ref for item in self.bindings)
            != tuple(item.binding_ref for item in self.menu.candidates)
        ):
            raise RedLiveOptionMenuError("live option menu and bindings differ")
        if not isinstance(
            self.ordinary_binding_refs, frozenset
        ) or not self.ordinary_binding_refs <= {item.binding_ref for item in self.bindings}:
            raise RedLiveOptionMenuError("ordinary binding inventory differs")
        if (
            not isinstance(self.ordering_seed_sha256, str)
            or _SHA256.fullmatch(self.ordering_seed_sha256) is None
        ):
            raise RedLiveOptionMenuError("live option ordering seed differs")

    def binding(self, candidate_index: int) -> ExecutableGoalBinding:
        if type(candidate_index) is not int or candidate_index not in self.menu.available_indices:
            raise RedLiveOptionMenuError("live option selection is unavailable")
        return self.bindings[candidate_index]

    def public_dict(self) -> dict[str, object]:
        return {
            "available_candidate_count": len(self.menu.available_indices),
            "distinct_option_kinds": len(
                {self.menu.candidates[index].features.kind for index in self.menu.available_indices}
            ),
            "identity_fields_public": 0,
            "menu": self.menu.policy_dict(),
            "menu_sha256": self.menu.policy_sha256,
            "ordinary_candidate_count": len(self.ordinary_binding_refs),
            "private_binding_fields": 0,
            "schema": "pokemon.red.live-mixed-option-set.v1",
            "supplemental_candidate_count": (len(self.bindings) - len(self.ordinary_binding_refs)),
            **({} if self.force_resource_safety else {"resource_authority": "model"}),
        }


def _all_maxima_movement_recurrence(options, scores):
    """Reuse the observed public endpoint witness, with no target/goal priority.

    Every tied maximum must be a certified unchanged movement return. A fresh
    equal-score alternative preserves ordinary stable selection and its tie rule.
    """
    from .player_option_story_unit import OptionStoryUnit
    available = options.menu.available_indices
    if not available or any(
        type(scores[i]) not in (int, float) or not math.isfinite(scores[i]) for i in available
    ):
        return False
    peak = max(scores[i] for i in available)
    best = tuple(i for i in available if scores[i] == peak)
    return bool(best) and all(
        options.menu.candidates[i].story_unit == OptionStoryUnit("movement", True)
        and options.menu.candidates[i].movement_revisit is True for i in best
    )


def _recurrence_escape(options, scores, policy, context):
    if policy.selection_mode == "stable_recurrence":
        return _all_maxima_movement_recurrence(options, scores)
    if policy.selection_mode != "stable_costly_recurrence":
        return False
    from .player_option_story_unit import OptionStoryUnit
    available = options.menu.available_indices
    if not available or any(type(scores[i]) not in (int, float)
                            or not math.isfinite(scores[i]) for i in available):
        return False
    peak = max(scores[i] for i in available)
    best = tuple(i for i in available if scores[i] == peak)
    return bool(best) and all(
        context.costly_search_witnesses[i] is True
        or (options.menu.candidates[i].story_unit == OptionStoryUnit("movement", True)
            and options.menu.candidates[i].movement_revisit is True)
        for i in best)


@dataclass(frozen=True, slots=True)
class RedLiveOptionChoice:
    """Action-free learned or safety choice over one mixed-family menu."""

    options: RedLiveOptionSet
    selected_candidate_index: int
    mode: RedLiveOptionSelectionMode
    scores: tuple[float | None, ...]
    probabilities: tuple[float, ...]
    seed: int
    model_sha256: str
    sequence_policy: SequencePolicy | None = None
    sequence_context: SequenceChoiceContext | None = None
    consequence_head_sha256: str | None = None
    branch_recovery: BranchRecoveryDecision | None = None
    kind_balanced_exploration: bool = False
    consequence_receipt_json: str | None = None
    consequence_context_projection: str | None = None
    consequence_cash_prediction: str | None = None
    form_balanced_exploration: bool = False

    timed_return_receipt_sha256: str | None = None
    restore_policy_sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.options, RedLiveOptionSet):
            raise TypeError("live mixed-family choice needs a RedLiveOptionSet")
        if type(self.form_balanced_exploration) is not bool or (
            self.form_balanced_exploration
            and (not self.kind_balanced_exploration or self.sequence_policy is not None)
        ):
            raise RedLiveOptionMenuError("form-balanced TRAIN exploration authority differs")
        if type(self.kind_balanced_exploration) is not bool or (
            self.kind_balanced_exploration
            and (
                self.mode is not RedLiveOptionSelectionMode.MODEL_EXPLORATION
                or (self.sequence_policy is not None and not getattr(
                    self.sequence_policy, "kind_balanced_exploration", False
                ))
                or self.consequence_head_sha256 is not None
                or self.branch_recovery is not None
            )
        ):
            raise RedLiveOptionMenuError("kind-balanced baseline exploration authority differs")
        if (self.sequence_policy is None) != (self.sequence_context is None):
            raise RedLiveOptionMenuError("sequence policy and context must accompany each other")
        if self.sequence_policy is not None:
            if (
                type(self.sequence_policy) is not SequencePolicy
                or type(self.sequence_context) is not SequenceChoiceContext
                or self.model_sha256 != self.sequence_policy.model_sha256
            ):
                raise RedLiveOptionMenuError("sequence choice identity differs")
            self.sequence_context.vectors(self.options.menu)
        if self.consequence_head_sha256 is not None and (
            self.consequence_head_sha256 != self.model_sha256
            or self.sequence_policy is not None
            or self.mode is not RedLiveOptionSelectionMode.MODEL_EXPLORATION
        ):
            raise RedLiveOptionMenuError("consequence choice authority differs")
        if self.consequence_context_projection is not None:
            from .player_preparation_party_context import PARTY_PROJECTION

            if (
                self.consequence_context_projection != PARTY_PROJECTION
                or self.consequence_head_sha256 is None
                or self.consequence_receipt_json is None
                or self.branch_recovery is not None
                or self.consequence_cash_prediction
                not in {"independent", "certified_single_trainer_v1"}
            ):
                raise RedLiveOptionMenuError(
                    "party-context choice requires explicit direct head receipt"
                )
        elif self.consequence_cash_prediction is not None:
            raise RedLiveOptionMenuError(
                "private cash mode marker requires the explicit party context"
            )
        if self.consequence_receipt_json is not None:
            if self.consequence_head_sha256 is None or self.branch_recovery is not None:
                raise RedLiveOptionMenuError("private consequence receipt lacks direct authority")
            from .red_consequence_choice import validate_consequence_cash_receipt

            validate_consequence_cash_receipt(self)
        count = len(self.options.menu.candidates)
        if (
            self.selected_candidate_index not in self.options.menu.available_indices
            or not isinstance(self.mode, RedLiveOptionSelectionMode)
            or len(self.scores) != count
            or len(self.probabilities) != count
            or any(
                value is not None and (not isinstance(value, float) or not math.isfinite(value))
                for value in self.scores
            )
            or any(
                not isinstance(value, float) or not math.isfinite(value) or value < 0.0
                for value in self.probabilities
            )
            or not math.isclose(sum(self.probabilities), 1.0, abs_tol=1e-12)
            or type(self.seed) is not int
            or self.seed < 0
            or not isinstance(self.model_sha256, str)
            or _SHA256.fullmatch(self.model_sha256) is None
        ):
            raise RedLiveOptionMenuError("live mixed-family choice differs")
        learned_restore = self.mode is RedLiveOptionSelectionMode.LEARNED_RESTORE_POLICY
        if learned_restore != (self.restore_policy_sha256 is not None):
            raise RedLiveOptionMenuError("fitted restore mode requires its model identity")
        if learned_restore and (
            _SHA256.fullmatch(self.restore_policy_sha256) is None
            or self.sequence_policy is not None or self.consequence_head_sha256 is not None
            or self.branch_recovery is not None or self.timed_return_receipt_sha256 is not None
            or self.scores[self.selected_candidate_index] != 1.0
            or sum(score == 0.0 for score in self.scores) != 1
            or sum(score is not None for score in self.scores) != 2
            or self.probabilities != tuple(float(i == self.selected_candidate_index) for i in range(count))
        ):
            raise RedLiveOptionMenuError("fitted restore choice authority differs")
        if self.probabilities[self.selected_candidate_index] <= 0.0:
            raise RedLiveOptionMenuError("selected live option has zero probability")
        if self.mode is RedLiveOptionSelectionMode.DECLARED_PAID_OPTION:
            if (self.selected_candidate_index not in self.options.menu.available_indices
                    or any(score is not None for score in self.scores)
                    or self.probabilities != tuple(float(i == self.selected_candidate_index) for i in range(len(self.scores)))
                    or self.sequence_policy is not None or self.consequence_head_sha256 is not None
                    or self.branch_recovery is not None or self.timed_return_receipt_sha256 is not None):
                raise RedLiveOptionMenuError("declared paid intervention retained model authority")
        if self.mode is RedLiveOptionSelectionMode.DETERMINISTIC_SAFETY and (
            any(value is not None for value in self.scores)
            or sum(value > 0.0 for value in self.probabilities) != 1
        ):
            raise RedLiveOptionMenuError("safety choice retained model authority")
        if self.mode is RedLiveOptionSelectionMode.FORCED_SINGLETON_SUPPORT and (
            any(value is not None for value in self.scores)
            or sum(value > 0.0 for value in self.probabilities) != 1
            or self.sequence_policy is not None
            or self.consequence_head_sha256 is not None
        ):
            raise RedLiveOptionMenuError("forced singleton parent retained model authority")
        if self.mode is RedLiveOptionSelectionMode.EQUIVALENT_EXPLORATION:
            available = self.options.menu.available_indices
            if (
                len(available) < 2
                or any(value is not None for value in self.scores)
                or len(
                    {
                        (
                            self.options.menu.candidate_vector(index)
                            if self.sequence_context is None
                            else self.sequence_context.vectors(self.options.menu)[index]
                        )
                        for index in available
                    }
                )
                != 1
                or any(
                    not math.isclose(
                        probability,
                        1.0 / len(available) if index in available else 0.0,
                        abs_tol=1e-12,
                    )
                    for index, probability in enumerate(self.probabilities)
                )
            ):
                raise RedLiveOptionMenuError("equivalent exploration differs")
        if self.mode is RedLiveOptionSelectionMode.MODEL_GREEDY:
            available = self.options.menu.available_indices
            if (self.sequence_policy is not None and self.sequence_policy.selection_mode == "sample"
                or any(self.scores[i] is None for i in available)):
                raise RedLiveOptionMenuError("highest-score authority differs")
            peak = max(score for i in available if (score := self.scores[i]) is not None)
            best = tuple(i for i in available if self.scores[i] == peak)
            if any(
                p != (1.0 / len(best) if i in best else 0.0)
                for i, p in enumerate(self.probabilities)
            ):
                raise RedLiveOptionMenuError("highest-score probabilities differ")
        if self.timed_return_receipt_sha256 is not None:
            if (type(self.timed_return_receipt_sha256) is not str
                    or _SHA256.fullmatch(self.timed_return_receipt_sha256) is None
                    or self.sequence_policy is None or self.sequence_policy.selection_mode == "sample"
                    or self.mode is not RedLiveOptionSelectionMode.MODEL_EXPLORATION
                    or self.branch_recovery is not None or self.consequence_head_sha256 is not None):
                raise RedLiveOptionMenuError("Timed battle review has invalid authority")
            indices = self.options.menu.available_indices
            values = [self.scores[i] for i in indices]
            if any(value is None for value in values):
                raise RedLiveOptionMenuError("Timed battle review lacks learned scores")
            index, chances, balanced, _ = _draw_available_options(
                self.options, indices, values, max(values), self.sequence_policy,
                self.seed, self.sequence_policy.exploration_mix, True, False)
            if ((index, tuple(chances), balanced)
                    != (self.selected_candidate_index, self.probabilities, self.kind_balanced_exploration)):
                raise RedLiveOptionMenuError("Timed battle probabilities do not replay")
        elif self.sequence_policy is not None and self.sequence_policy.selection_mode != "sample":
            if self.mode in {RedLiveOptionSelectionMode.MODEL_GREEDY, RedLiveOptionSelectionMode.MODEL_EXPLORATION}:
                escape = _recurrence_escape(self.options, self.scores, self.sequence_policy, self.sequence_context)
                if (self.mode is RedLiveOptionSelectionMode.MODEL_EXPLORATION) != escape:
                    raise RedLiveOptionMenuError("stable sequence recurrence authority differs")
        if self.branch_recovery is not None:
            from .red_consequence_choice import BranchRecoveryDecision

            if type(self.branch_recovery) is not BranchRecoveryDecision:
                raise RedLiveOptionMenuError("branch recovery requires a typed decision receipt")
            self.branch_recovery.validate(self)

    @property
    def selected_binding(self) -> ExecutableGoalBinding:
        return self.options.binding(self.selected_candidate_index)

    def private_consequence_receipt(self):
        """Existing native recorder persists this before input; never a feature."""
        if self.consequence_receipt_json is not None:
            from .red_consequence_choice import validate_consequence_cash_receipt

            return validate_consequence_cash_receipt(self)
        if self.branch_recovery is not None and self.branch_recovery.child is not None:
            return self.branch_recovery.child.private_consequence_receipt()
        return None

    def public_dict(self) -> dict[str, object]:
        candidate = self.options.menu.candidates[self.selected_candidate_index]
        result: dict[str, object] = {
            "actions_executed": 0,
            "candidate_count": len(self.options.menu.candidates),
            "emulator_frames": 0,
            "menu_sha256": self.options.menu.policy_sha256,
            "mode": self.mode.value,
            "model_sha256": self.model_sha256,
            "policy_id": RED_LIVE_MIXED_OPTION_POLICY,
            "private_binding_fields": 0,
            "private_path_fields": 0,
            "probabilities": list(self.probabilities),
            "schema": "pokemon.red.live-mixed-option-choice.v1",
            "scores": list(self.scores),
            "selected_candidate_index": self.selected_candidate_index,
            "selected_option_kind": candidate.features.kind.value,
            "teacher_labels": 0,
        }
        if not self.options.force_resource_safety:
            result["resource_authority"] = "model"
        if self.kind_balanced_exploration:
            result["policy_id"] = "red-live-kind-balanced-option-v1"
            result["sampling_rule"] = "mean_exponential_weight_per_public_option_kind"
        if self.form_balanced_exploration:
            result["policy_id"] = RED_LIVE_FORM_BALANCED_OPTION_POLICY
            result["sampling_rule"] = "mean_exponential_weight_per_public_option_form"
        if self.sequence_policy is not None:
            assert self.sequence_context is not None
            result["policy_id"] = (
                "red-live-kind-balanced-sequence-option-v1"
                if self.kind_balanced_exploration else "red-live-mixed-sequence-option-v1"
            )
            if self.sequence_policy.selection_mode != "sample":
                result["policy_id"] = "red-live-stable-sequence-option-v1"
            result["sequence"] = dict(
                **({"selection_mode": self.sequence_policy.selection_mode,
                    "recurrence_escape_triggered": self.mode is RedLiveOptionSelectionMode.MODEL_EXPLORATION}
                   if self.sequence_policy.selection_mode != "sample" else {}),
                baseline_sha256=self.sequence_policy.baseline_sha256,
                head_sha256=self.sequence_policy.head.model_sha256,
                context_sha256=canonical_sha256(self.sequence_context.document()),
            )
        if self.timed_return_receipt_sha256 is not None:
            result["policy_id"] = "red-timed-battle-return-v1"
            result["sequence"]["recurrence_escape_triggered"] = False
            result["timed_return_receipt_sha256"] = self.timed_return_receipt_sha256
        if self.consequence_head_sha256 is not None:
            result["policy_id"] = "red-live-challenge-consequence-v2"
            consequence: dict[str, object] = dict(
                head_sha256=self.consequence_head_sha256,
                selection_rule="maximum_score_then_lowest_menu_index",
                provisional=True,
            )
            result["consequence"] = consequence
            if self.consequence_receipt_json is not None:
                consequence["cash_accounting_receipt_sha256"] = self.private_consequence_receipt()[
                    "choice_sha256"
                ]

        if self.branch_recovery is not None:
            result["policy_id"] = "red-live-branch-recovery-v1"
            result["branch_recovery"] = self.branch_recovery.document()
        if self.mode is RedLiveOptionSelectionMode.DECLARED_PAID_OPTION:
            from .paid_field_elixir_challenge import MODE, POLICY
            if self.selected_binding.binding_ref.startswith("pokemon.red:field-resupply:") and self.selected_binding.binding_ref.endswith(":82"):
                from .paid_field_elixir_challenge import TOWER_POLICY as POLICY
            result.pop("resource_authority", None)
            result.update(policy_id=POLICY, selection_authority=MODE, training_admission=False)
        if self.mode is RedLiveOptionSelectionMode.LEARNED_RESTORE_POLICY:
            from .learned_restore_runtime import MODE, POLICY_ID
            result.pop("resource_authority", None)
            result.update(
                policy_id=POLICY_ID, selection_authority=MODE,
                restore_policy_sha256=self.restore_policy_sha256, training_admission=False,
            )
        return result


def build_red_live_option_set(
    *,
    situation: GoalSituation,
    binding_set: GoalBindingSet,
    supplements: tuple[RedLiveSupplementalOption, ...],
    model_feature_version: int,
    ordering_seed_sha256: str,
    readiness: PlayerReadiness | None = None,
    challenges=None,
    preparations=None,
    matchups=None,
    economy_snapshot: EconomySnapshot | None = None,
    target_cash: int | None = None,
    safety: CompletionFirstGoalTeacher | None = None,
    force_resource_safety: bool = True,
) -> RedLiveOptionSet:
    """Compose ordinary goals and concrete mechanisms into one model menu."""

    if not isinstance(situation, GoalSituation):
        raise TypeError("mixed live menu needs a GoalSituation")
    if not isinstance(binding_set, GoalBindingSet):
        raise TypeError("mixed live menu needs a GoalBindingSet")
    if not isinstance(supplements, tuple) or any(
        not isinstance(item, RedLiveSupplementalOption) for item in supplements
    ):
        raise TypeError("mixed live menu supplements must be immutable")
    if type(model_feature_version) is not int or model_feature_version not in {
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        13,
        14,
        15,
        16,
    }:
        raise RedLiveOptionMenuError("mixed live menu feature version differs")
    if not isinstance(ordering_seed_sha256, str) or _SHA256.fullmatch(ordering_seed_sha256) is None:
        raise RedLiveOptionMenuError("mixed live menu ordering seed differs")
    if (economy_snapshot is None) != (target_cash is None):
        raise RedLiveOptionMenuError("mixed live menu economy context is incomplete")
    if safety is None:
        safety = CompletionFirstGoalTeacher()
    if not isinstance(safety, CompletionFirstGoalTeacher):
        raise TypeError("mixed live menu needs a safety policy")

    question = binding_set.question(situation) if binding_set.bindings else None
    if any(binding.kind is GoalKind.RECOVER_CONTROL for binding in binding_set.bindings):
        raise RedLiveOptionMenuError(
            "control recovery must remain outside learned mixed-family authority"
        )
    available_kinds = {binding.kind for binding in binding_set.bindings}
    # Equality is the measured two-slot Red boundary, where one acquisition is
    # still safe.  Above the gate, require explicit storage relief.
    mask_acquisitions = (
        situation.storage_pressure > safety.storage_gate
        and GoalKind.MANAGE_STORAGE not in available_kinds
    )
    rows: list[tuple[ExecutableGoalBinding, LivingDexOptionCandidate, bool]] = []
    if question is not None:
        for index in question.available_indices:
            opportunity = question.opportunities[index]
            if mask_acquisitions and opportunity.kind is GoalKind.ACQUIRE_SPECIES:
                continue
            candidate = project_living_dex_goal_candidate(
                question,
                index,
                feature_version=model_feature_version,
                binding_ref=opportunity.binding_ref,
                readiness=readiness,
            )
            if candidate is None:
                continue
            rows.append((binding_set.require(opportunity.binding_ref), candidate, True))

    for supplement in supplements:
        if mask_acquisitions and supplement.binding.kind is GoalKind.ACQUIRE_SPECIES:
            continue
        expected_kind = living_dex_option_kind_for_goal(
            supplement.binding.kind,
            feature_version=model_feature_version,
        )
        if expected_kind is None or supplement.candidate.features.kind is not expected_kind:
            raise RedLiveOptionMenuError("supplemental executor and portable option kind differ")
        if (
            supplement.candidate.readiness is not None
            and supplement.candidate.readiness != readiness
        ):
            raise RedLiveOptionMenuError("supplement readiness differs from live context")
        rows.append(
            (
                supplement.binding,
                replace(supplement.candidate, readiness=readiness),
                False,
            )
        )

    # The generic setup prior assumes one selected phase grants access. A
    # certified approach-only binding needs at least one further selected phase:
    # retain potential access with a conservative two-phase prior instead of
    # advertising the same gain as the native reward. This is disclosed support,
    # not a success probability, learned weight, teacher label or goal override.
    # Apply equally to ordinary and supplemental rows, without reading IDs.
    rows = [
        (
            binding,
            apply_story_approach_prior(
                candidate,
                approach_only=binding.story_approach_only,
            ),
            ordinary,
        )
        for binding, candidate, ordinary in rows
    ]
    if model_feature_version >= 16:
        rows = [
            (binding, replace(candidate, story_unit=binding.story_unit), ordinary)
            for binding, candidate, ordinary in rows
        ]
    if model_feature_version >= 4:
        # This live-only descriptor does not alter old vector coordinates or
        # historical TRAIN reconstruction. The binding supplies prechoice facts;
        # the optional learned economy extension alone may value actual renewal.
        from .resource_economy_observation import EconomyMode, EconomyReplenishmentOffer

        rows = [
            (
                binding,
                replace(
                    candidate,
                    economy_offer=replace(
                        candidate.economy_offer,
                        replenishment=EconomyReplenishmentOffer(binding.resource_quote.reserves),
                    ),
                ),
                ordinary,
            )
            if (
                binding.resource_quote is not None
                and binding.resource_quote.reserves
                and candidate.economy_offer is not None
                and candidate.economy_offer.mode is EconomyMode.PURCHASE
                and candidate.economy_offer.planned_spend > 0
            )
            else (binding, candidate, ordinary)
            for binding, candidate, ordinary in rows
        ]
    refs = tuple(binding.binding_ref for binding, _candidate, _ordinary in rows)
    if len(rows) < 2 or len(set(refs)) != len(refs):
        raise RedLiveOptionMenuError(
            "mixed live menu needs distinct executable candidates: "
            f"count={len(rows)}, bindings={refs!r}"
        )
    if challenges is not None:
        if (
            model_feature_version < 6
            or not isinstance(challenges, dict)
            or not challenges.keys() <= set(refs)
            or any(not isinstance(v, OptionChallenge) for v in challenges.values())
        ):
            raise RedLiveOptionMenuError(
                "challenge previews require V6 and live binding identities"
            )
        rows = [
            (
                binding,
                replace(candidate, challenge=challenges.get(binding.binding_ref)),
                ordinary,
            )
            for binding, candidate, ordinary in rows
        ]

    if preparations is not None:
        if (
            model_feature_version < 7
            or not isinstance(preparations, dict)
            or not preparations.keys() <= set(refs)
            or any(not isinstance(v, OptionPreparation) for v in preparations.values())
        ):
            raise RedLiveOptionMenuError("preparation previews require V7 and live bindings")

        def with_preparation(candidate, descriptor):
            workload = candidate.level_workload
            if model_feature_version >= 9 and descriptor is not None:
                observed = OptionLevelWorkload(
                    descriptor.current_level,
                    descriptor.target_level,
                    descriptor.remaining_xp,
                )
                if workload is not None and workload != observed:
                    raise RedLiveOptionMenuError("preparation workload contradicts measured intent")
                workload = observed
            return replace(candidate, preparation=descriptor, level_workload=workload)

        rows = [
            (
                binding,
                with_preparation(candidate, preparations.get(binding.binding_ref)),
                ordinary,
            )
            for binding, candidate, ordinary in rows
        ]

    if matchups is not None:
        from .player_option_matchup import OptionMatchup

        if (
            model_feature_version not in (15, 16)
            or not isinstance(matchups, dict)
            or not matchups.keys() <= set(refs)
            or any(not isinstance(value, OptionMatchup) for value in matchups.values())
        ):
            raise RedLiveOptionMenuError("matchup observations require V15 and live bindings")
        for binding, candidate, _ordinary in rows:
            if binding.binding_ref in matchups and (
                binding.kind is not GoalKind.ADVANCE_STORY
                or binding.story_approach_only
                or candidate.challenge is None
                or not candidate.challenge.combat_required
            ):
                raise RedLiveOptionMenuError("matchup observation needs current direct combat")
        rows = [
            (
                binding,
                replace(candidate, matchup=matchups.get(binding.binding_ref)),
                ordinary,
            )
            for binding, candidate, ordinary in rows
        ]

    def ordering_key(index: int) -> str:
        return canonical_sha256(
            {
                "candidate_ordinal": index,
                "ordering_seed_sha256": ordering_seed_sha256,
                "schema": "pokemon.core.neutral-live-menu-permutation.v1",
            }
        )

    ordered = tuple(rows[index] for index in sorted(range(len(rows)), key=ordering_key))
    context = living_dex_option_context_from_goal_situation(
        situation,
        economy_snapshot=economy_snapshot,
        target_cash=target_cash,
    )
    if economy_snapshot is None and any(
        candidate.economy_offer is not None for _binding, candidate, _ordinary in ordered
    ):
        raise RedLiveOptionMenuError(
            "economy-bearing mixed options need a measured economy context"
        )
    menu = LivingDexOptionMenu(context, tuple(candidate for _binding, candidate, _ in ordered))
    if menu.feature_version > model_feature_version:
        raise RedLiveOptionMenuError("mixed live menu exceeds the model feature version")
    return RedLiveOptionSet(
        situation,
        binding_set,
        menu,
        tuple(binding for binding, _candidate, _ordinary in ordered),
        frozenset(binding.binding_ref for binding, _candidate, ordinary in ordered if ordinary),
        ordering_seed_sha256,
        force_resource_safety,
    )


def _credit_ready_story_unlock(model, options, scores, utility, safety):
    """Credit a typed, already available story interaction in planning utility.

    The live binding still supplies the prerequisites and verifies the outcome.
    The actual success, continuation, and cost predictions stay in the score.
    """
    from .player_option_story_unit import OptionStoryUnit
    from .starter_only_runtime import starter_only_enabled

    if not starter_only_enabled() or options.situation.safety_pressure >= safety.safety_gate:
        return scores

    credited = []
    for binding, candidate, score in zip(options.bindings, options.menu.candidates, scores, strict=True):
        if (
            score is not None
            and binding.story_objective_ref is not None
            and binding.story_unit == candidate.story_unit == OptionStoryUnit("interaction", False)
            and candidate.features.kind is LivingDexOptionKind.UNLOCK_ACCESS
            and candidate.challenge is not None and not candidate.challenge.combat_required
            and candidate.features.dependency_unlock_gain > 0
        ):
            predicted=model.predict_candidate(options.menu.context, candidate).dependency_unlock_gain
            missing_credit=max(0.0, candidate.features.dependency_unlock_gain - predicted)
            score += utility.dependency_unlock_weight * missing_credit
        credited.append(score)
    return tuple(credited)


def select_red_live_option(
    model: LivingDexOptionValueModel,
    options: RedLiveOptionSet,
    *,
    seed: int,
    exploration_mix: float = 0.25,
    utility: LivingDexOptionUtility = DEFAULT_LIVING_DEX_GOAL_UTILITY,
    safety: CompletionFirstGoalTeacher | None = None,
    allow_earning_exploration: bool = False,
    greedy_selection: bool = False,
    kind_balanced_exploration: bool = True,
    sequence_policy: SequencePolicy | None = None,
    sequence_context: SequenceChoiceContext | None = None,
    form_balanced_exploration: bool = False,
) -> RedLiveOptionChoice:
    """Select one private binding without executing it or creating a teacher label.

    ``form_balanced_exploration`` is a TRAIN-only behavior opt-in: it refines the
    existing kind groups by the policy-visible story form (certified movement
    unit versus observed combat obstruction) so rare forms are not crowded out
    by many same-kind variants. Propensities stay exact and recorded; scores,
    model, utility and the greedy production path are unchanged.
    """
    if type(form_balanced_exploration) is not bool or (
        form_balanced_exploration
        and (not kind_balanced_exploration or greedy_selection or sequence_policy is not None)
    ):
        raise RedLiveOptionMenuError("form-balanced TRAIN exploration scope differs")

    if not isinstance(model, LivingDexOptionValueModel):
        raise TypeError("mixed live selection needs a living-Dex model")
    if not isinstance(options, RedLiveOptionSet):
        raise TypeError("mixed live selection needs a RedLiveOptionSet")
    if type(seed) is not int or seed < 0:
        raise RedLiveOptionMenuError("mixed live selection seed differs")
    if (
        isinstance(exploration_mix, bool)
        or not isinstance(exploration_mix, (int, float))
        or not 0.0 <= float(exploration_mix) <= 1.0
    ):
        raise RedLiveOptionMenuError("mixed live exploration mix differs")
    if not isinstance(utility, LivingDexOptionUtility):
        raise TypeError("mixed live selection needs a utility contract")
    if safety is None:
        safety = CompletionFirstGoalTeacher()
    if not isinstance(safety, CompletionFirstGoalTeacher):
        raise TypeError("mixed live selection needs a safety policy")
    if type(allow_earning_exploration) is not bool:
        raise TypeError("earning exploration opt-in must be boolean")
    if type(greedy_selection) is not bool:
        raise TypeError("highest-score selection opt-in must be boolean")
    if type(kind_balanced_exploration) is not bool:
        raise TypeError("kind-balanced exploration must be boolean")
    if greedy_selection and (sequence_policy is not None or sequence_context is not None):
        raise RedLiveOptionMenuError("highest-score selection cannot combine with sequence policy")
    if model.feature_version < options.menu.feature_version:
        raise RedLiveOptionMenuError("mixed live menu exceeds the fitted model")
    if (sequence_policy is None) != (sequence_context is None):
        raise RedLiveOptionMenuError("sequence policy and context must accompany each other")
    model_sha256 = model.model_sha256
    vectors = tuple(options.menu.candidate_vector(i) for i in range(len(options.bindings)))
    if sequence_policy is not None:
        if (
            type(sequence_policy) is not SequencePolicy
            or type(sequence_context) is not SequenceChoiceContext
        ):
            raise RedLiveOptionMenuError("sequence policy/context types differ")
        sequence_policy.validate_selection(
            model,
            options.menu,
            sequence_context,
            utility=utility,
            exploration_mix=exploration_mix,
        )
        if sequence_policy.kind_balanced_exploration and not kind_balanced_exploration:
            raise RedLiveOptionMenuError("sequence policy sampler differs from its declaration")
        model_sha256 = sequence_policy.model_sha256
        vectors = sequence_context.vectors(options.menu)

    safety_choice = _red_live_option_safety_choice(
        options,
        seed=seed,
        model_sha256=model_sha256,
        safety=safety,
        allow_earning_exploration=allow_earning_exploration,
        sequence_policy=sequence_policy,
        sequence_context=sequence_context,
    )
    if safety_choice is not None:
        return safety_choice

    # Identical inputs cannot express a target preference. Sample uniformly
    # from the real options, with a separate mode and no model query.
    if len({vectors[i] for i in options.menu.available_indices}) < 2:
        available = options.menu.available_indices
        probabilities = tuple(
            1.0 / len(available) if index in available else 0.0
            for index in range(len(options.bindings))
        )
        return RedLiveOptionChoice(
            options,
            random.Random(seed).choice(available),
            RedLiveOptionSelectionMode.EQUIVALENT_EXPLORATION,
            (None,) * len(options.bindings),
            probabilities,
            seed,
            model_sha256,
            sequence_policy,
            sequence_context,
        )
    if sequence_policy is None:
        raw_scores = model.scores(options.menu, utility)
    else:
        assert sequence_context is not None
        raw_scores = sequence_policy.scores(model, options.menu, sequence_context)
    if len(raw_scores) != len(options.bindings):
        raise RedLiveOptionMenuError("mixed live model score width differs")
    from . import league_pacing_phase
    if league_pacing_phase.fuji_reached:
        raw_scores = tuple(
            score + 5.0 * candidate.features.dependency_unlock_gain
            if score is not None and candidate.features.kind is LivingDexOptionKind.ACQUIRE
            else score
            for candidate, score in zip(options.menu.candidates, raw_scores, strict=True)
        )
    raw_scores = _credit_ready_story_unlock(model, options, raw_scores, utility, safety)
    available = options.menu.available_indices
    concrete: list[float] = []
    for index in available:
        value = raw_scores[index]
        if value is None or not math.isfinite(value):
            raise RedLiveOptionMenuError("mixed live model returned invalid scores")
        concrete.append(value)
    peak = max(concrete)
    stable = sequence_policy is not None and sequence_policy.selection_mode != "sample"
    recurrence_escape = (stable and _recurrence_escape(options, raw_scores, sequence_policy, sequence_context))
    if greedy_selection or stable and not recurrence_escape:
        best = tuple(i for i in available if raw_scores[i] == peak)
        return RedLiveOptionChoice(
            options,
            random.Random(seed).choice(best),
            RedLiveOptionSelectionMode.MODEL_GREEDY,
            tuple(None if value is None else float(value) for value in raw_scores),
            tuple(1.0 / len(best) if i in best else 0.0 for i in range(len(options.bindings))),
            seed,
            model_sha256,
            sequence_policy,
            sequence_context,
        )
    selected_index, probabilities_list, balanced, form = _draw_available_options(
        options, available, concrete, peak, sequence_policy, seed, exploration_mix,
        kind_balanced_exploration, form_balanced_exploration,
    )
    scores = tuple(None if value is None else float(value) for value in raw_scores)
    return RedLiveOptionChoice(
        options,
        selected_index,
        RedLiveOptionSelectionMode.MODEL_EXPLORATION,
        scores,
        tuple(probabilities_list),
        seed,
        model_sha256,
        sequence_policy,
        sequence_context,
        kind_balanced_exploration=balanced,
        form_balanced_exploration=form,
    )


RED_LIVE_FORM_BALANCED_OPTION_POLICY = "red-live-form-balanced-option-v1"


def _draw_available_options(options, available, concrete, peak, sequence_policy, seed,
                            exploration_mix, kind_balanced_exploration, form_balanced_exploration):
    exponentials = [math.exp(value - peak) for value in concrete]
    balanced = kind_balanced_exploration and (
        sequence_policy is None or sequence_policy.kind_balanced_exploration
    )
    form = balanced and form_balanced_exploration

    def group(index: int):
        candidate = options.menu.candidates[index]
        return (candidate.features.kind, public_option_form(candidate) if form else None)

    kind_counts = {
        key: sum(group(i) == key for i in available)
        for key in {group(i) for i in available}
    }
    if balanced:
        # A family with more legitimate variants should not gain sampling mass
        # solely from its menu width. Use policy-visible kinds, never targets.
        exponentials = [
            weight / kind_counts[group(index)]
            for index, weight in zip(available, exponentials, strict=True)
        ]
    total = sum(exponentials)
    mix = float(exploration_mix)
    probabilities_list = [0.0] * len(options.bindings)
    for index, weight in zip(available, exponentials, strict=True):
        exploration_weight = (
            1.0 / (len(kind_counts) * kind_counts[group(index)])
            if balanced
            else 1.0 / len(available)
        )
        probabilities_list[index] = (1.0 - mix) * weight / total + mix * exploration_weight
    selected_index = random.Random(seed).choices(
        range(len(probabilities_list)),
        weights=probabilities_list,
        k=1,
    )[0]
    return selected_index, probabilities_list, balanced, form


def review_timed_battle_return(choice, before, memory):
    """Reuse the normal learned sampler after repeated healthy deferrals at one real battle."""
    if not memory.battle_arrival or not isinstance(choice, RedLiveOptionChoice):
        return choice, None
    if (choice.sequence_policy is None or choice.consequence_head_sha256 is not None
            or choice.branch_recovery is not None or choice.consequence_receipt_json is not None):
        return choice, None
    options = choice.options
    available = options.menu.available_indices
    battles = tuple(i for i in available if options.binding(i).story_objective_ref == memory.battle_arrival
                    and options.binding(i).binding_ref.startswith("pokemon.red:story-battle:"))
    if not battles:
        return choice, None
    facts = before.facts
    location = facts["diagnostics"]
    key = canonical_sha256([memory.battle_arrival, location["map_id"],location["player_x"],location["player_y"],
                            sorted(facts["completed_objectives"])])
    if choice.selected_candidate_index in battles:
        memory.encounter_deferral(key, clear=True)
        return choice, None
    if (choice.mode is not RedLiveOptionSelectionMode.MODEL_GREEDY
            or choice.selected_binding.kind not in (GoalKind.RESTORE_TEAM, GoalKind.DEVELOP_TEAM)
            or not location["party_hp"] or location["party_hp"]!=location["party_max_hp"]
            or any(location["party_status"])):
        return choice, None
    count = memory.encounter_deferral(key)
    if count < 3:
        return choice, None
    concrete = [choice.scores[i] for i in available]
    selected, probabilities, balanced, _ = _draw_available_options(
        options, available, concrete, max(concrete), choice.sequence_policy, choice.seed,
        choice.sequence_policy.exploration_mix, True, False)
    if selected in battles:
        memory.encounter_deferral(key, clear=True)
    review = dict(parent=choice.public_dict(), state=before.sha256, count=count, proposal=choice.selected_candidate_index,
                  sampled=selected, probabilities=probabilities, battle_indices=list(battles), key=key)
    return replace(choice, timed_return_receipt_sha256=canonical_sha256(review),
                   selected_candidate_index=selected, probabilities=tuple(probabilities),
                   mode=RedLiveOptionSelectionMode.MODEL_EXPLORATION,kind_balanced_exploration=balanced), review


def public_option_form(candidate: LivingDexOptionCandidate) -> str | None:
    """Policy-visible story form; no objective, location or target identity.

    Only story-access options are refined: a certified movement unit, an
    observed combat obstruction, or another access form. Other kinds keep
    their existing single kind group.
    """
    if candidate.features.kind is not LivingDexOptionKind.UNLOCK_ACCESS:
        return None
    if candidate.story_unit is not None:
        return "story_unit_" + candidate.story_unit.mode
    challenge = candidate.challenge
    if challenge is not None and challenge.combat_required:
        return "combat_obstruction"
    return "other_access"


def supplemental_live_option(
    binding: ExecutableGoalBinding,
    candidate: LivingDexOptionCandidate,
) -> RedLiveSupplementalOption:
    """Rebind an identity-free provider row to its authenticated executor."""

    if not isinstance(binding, ExecutableGoalBinding):
        raise TypeError("supplemental option needs an executable goal binding")
    if not isinstance(candidate, LivingDexOptionCandidate):
        raise TypeError("supplemental option needs a living-Dex candidate")
    return RedLiveSupplementalOption(
        binding,
        replace(candidate, binding_ref=binding.binding_ref),
    )


__all__ = [
    "RED_LIVE_AUTOMATIC_FISHING_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_ACQUISITION_CONTINUATION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_FISHING_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_RESUPPLY_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_RESUPPLY_CONTINUATION_DECLARATION_SCHEMA",
    "RED_LIVE_WRITE_AHEAD_FROZEN_RESUPPLY_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_PURCHASE_CONTINUATION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_SAFARI_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_HETEROGENEOUS_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_FIELD_RESTORE_CONTINUATION_DECLARATION_SCHEMA",
    "RED_LIVE_FROZEN_RESTORE_CONTINUATION_DECLARATION_SCHEMA",
    "RED_LIVE_MIXED_EXECUTION_DECLARATION_SCHEMA",
    "RED_LIVE_MIXED_OPTION_POLICY",
    "RED_LIVE_FORM_BALANCED_OPTION_POLICY",
    "public_option_form",
    "RedLiveForcedSingleton",
    "RedLiveOptionChoice",
    "RedLiveOptionMenuError",
    "RedLiveOptionSelectionMode",
    "RedLiveOptionSet",
    "RedLiveSupplementalOption",
    "build_red_live_forced_singleton",
    "build_red_live_option_set",
    "select_red_live_option",
    "supplemental_live_option",
]


def _red_live_option_safety_choice(
    options,
    *,
    seed,
    model_sha256,
    safety,
    allow_earning_exploration,
    sequence_policy=None,
    sequence_context=None,
):
    """Shared existing safety shell. Never queries a model or selects a fallback."""
    question = (
        options.original_bindings.question(options.situation)
        if options.original_bindings.bindings
        else None
    )
    for index, binding in enumerate(options.bindings):
        if binding.binding_ref == 'pokemon.red:recovery:reserved-champion-full-restore':
            # This declared resource-management experiment uses the existing field-item executor.
            # Its action is supplied, and the serialized binding identifies it.
            count = len(options.bindings)
            return RedLiveOptionChoice(
                options, index, RedLiveOptionSelectionMode.DETERMINISTIC_SAFETY,
                (None,) * count, tuple(float(i == index) for i in range(count)),
                seed, model_sha256, sequence_policy, sequence_context,
            )
    safety_question = question
    if question is not None:
        pp_only = {
            b.binding_ref
            for b in options.original_bindings.bindings
            if not b.health_safety_recovery
        }
        if pp_only:
            # Mask only the health-safety override's inventory. The model still
            # receives the identical actual PP option, feature vector and stock.
            safety_question = replace(
                question,
                opportunities=tuple(
                    replace(
                        o,
                        availability=GoalAvailability.UNAVAILABLE,
                        unavailable_reason=GoalUnavailableReason.TEMPORARILY_BLOCKED,
                        estimated_effort=None,
                        estimated_risk=None,
                        resource_quote=None,
                    )
                    if o.binding_ref in pp_only
                    else o
                    for o in question.opportunities
                ),
            )
    deterministic = None if safety_question is None else safety.select(safety_question)
    relax_earning = False
    if question is not None and deterministic is not None:
        selected_opportunity = question.opportunities[deterministic.selected_index]
        relax_earning = (
            allow_earning_exploration
            and selected_opportunity.kind is GoalKind.RESUPPLY
            and selected_opportunity.resource_quote is not None
            and selected_opportunity.resource_quote.expected_income > 0
            and options.menu.context.economy_snapshot is not None
            and options.menu.context.target_cash is not None
            and options.menu.context.target_cash > options.menu.context.economy_snapshot.cash
        )
    safety_forced = deterministic is not None and (
        deterministic.kind is GoalKind.RECOVER_CONTROL
        or (
            deterministic.kind is GoalKind.RESTORE_TEAM
            and options.situation.safety_pressure >= safety.safety_gate
        )
        or (
            deterministic.kind is GoalKind.MANAGE_STORAGE
            and options.situation.storage_pressure >= safety.storage_gate
        )
        or (
            deterministic.kind is GoalKind.RESUPPLY
            and options.situation.resource_pressure >= safety.resource_gate
            and not relax_earning
            and options.force_resource_safety
        )
    )
    if safety_forced:
        assert deterministic is not None
        try:
            selected_index = next(
                index
                for index, binding in enumerate(options.bindings)
                if binding.binding_ref == deterministic.binding_ref
            )
        except StopIteration as error:
            raise RedLiveOptionMenuError(
                "safety-selected goal is absent from the mixed menu"
            ) from error
        probabilities = tuple(
            1.0 if index == selected_index else 0.0 for index in range(len(options.bindings))
        )
        return RedLiveOptionChoice(
            options,
            selected_index,
            RedLiveOptionSelectionMode.DETERMINISTIC_SAFETY,
            (None,) * len(options.bindings),
            probabilities,
            seed,
            model_sha256,
            sequence_policy,
            sequence_context,
        )

    return None


def select_red_live_safety_option(model, options, *, seed, allow_earning_exploration=False):
    """Observe the existing deterministic safety decision before parent deferral."""
    if not isinstance(model, LivingDexOptionValueModel) or not isinstance(
        options, RedLiveOptionSet
    ):
        raise TypeError("live safety selection requires the existing typed model/menu")
    return _red_live_option_safety_choice(
        options,
        seed=seed,
        model_sha256=model.model_sha256,
        safety=CompletionFirstGoalTeacher(),
        allow_earning_exploration=allow_earning_exploration,
    )
