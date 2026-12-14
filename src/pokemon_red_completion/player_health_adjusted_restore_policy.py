"""Matched native restoration policy using lead health and observed damage PP."""

from __future__ import annotations

from dataclasses import asdict
from typing import cast

from .player_challenge_readiness import ChallengeReadiness
from .player_restore_policy import (
    RESTORE_POLICY_SCHEMA,
    RestoreChoice,
    RestorePair,
    RestorePolicy,
    restore_readiness_fraction,
)
from .provenance import canonical_sha256
from .scenario_lab import ScenarioPartition

HEALTH_ADJUSTED_RESTORE_POLICY_SCHEMA = "pokemon.red.restore-policy.lead-health-pp.v1"


def health_adjusted_restore_fraction(readiness: ChallengeReadiness) -> float | None:
    """Multiply nominal lead health by its observed attack stock, both as fractions."""

    pp = restore_readiness_fraction(readiness)
    lead = readiness.lead
    if pp is None or lead is None:
        return None
    if not 0 <= lead.hp_ratio <= 1:
        raise ValueError("restore policy requires a valid observed health fraction")
    return lead.hp_ratio * pp


class HealthAdjustedRestorePolicy(RestorePolicy):
    """Separate frozen feature binding for an otherwise identical threshold model."""

    __slots__ = ()

    def predict(
        self,
        readiness: ChallengeReadiness,
        *,
        challenge_available: bool,
        routed_restore_available: bool,
    ) -> RestoreChoice | None:
        if not (challenge_available and routed_restore_available):
            return None
        fraction = health_adjusted_restore_fraction(readiness)
        if fraction is None or not self.minimum_observed <= fraction <= self.maximum_observed:
            return None
        return RestoreChoice.RESTORE if fraction < self.threshold else RestoreChoice.CHALLENGE

    def document(self) -> dict[str, object]:
        return {**super().document(), "schema": HEALTH_ADJUSTED_RESTORE_POLICY_SCHEMA}

    @classmethod
    def from_document(cls, document: dict[str, object]) -> HealthAdjustedRestorePolicy:
        if document.get("schema") != HEALTH_ADJUSTED_RESTORE_POLICY_SCHEMA:
            raise ValueError("health-adjusted restoration policy schema differs")
        base_format = {**document, "schema": RESTORE_POLICY_SCHEMA}
        return cast("HealthAdjustedRestorePolicy", super().from_document(base_format))


def fit_health_adjusted_restore_policy(
    pairs: tuple[RestorePair, ...],
) -> HealthAdjustedRestorePolicy | None:
    """Fit the maximum-margin split between opposite measured TRAIN preferences.

    The caller authenticates the same pre-choice state, target, and custody as
    required by RestorePair. This fit leaves its evidence and feature order
    intact and does not modify the prior PP-only model or its artifact format.
    """

    if any(
        not isinstance(pair, RestorePair) or pair.partition != ScenarioPartition.TRAIN
        for pair in pairs
    ):
        raise ValueError("only prospectively registered TRAIN restoration pairs are eligible")
    starts = {pair.challenge.start_sha256 for pair in pairs}
    receipts = {
        arm.outcome_receipt_sha256 for pair in pairs for arm in (pair.challenge, pair.restore)
    }
    if len(starts) != len(pairs) or len(receipts) != 2 * len(pairs):
        raise ValueError("duplicate restoration comparison evidence")
    if len({pair.challenge.target_ref for pair in pairs}) > 1:
        raise ValueError("restoration fit requires one challenge target")

    restore: list[tuple[float, str]] = []
    challenge: list[tuple[float, str]] = []
    for pair in pairs:
        fraction = health_adjusted_restore_fraction(pair.readiness)
        preferred = pair.preferred()
        if fraction is None or preferred is None:
            continue
        observations = restore if preferred is RestoreChoice.RESTORE else challenge
        observations.append((fraction, pair.root_sha256))

    restore_roots = {root for _, root in restore}
    challenge_roots = {root for _, root in challenge}
    if not restore_roots or not challenge_roots or len(restore_roots | challenge_roots) < 2:
        return None
    restore_limit = max(fraction for fraction, _ in restore)
    challenge_limit = min(fraction for fraction, _ in challenge)
    if restore_limit >= challenge_limit:
        return None
    training = [asdict(pair) for pair in sorted(pairs, key=lambda row: row.challenge.start_sha256)]
    return HealthAdjustedRestorePolicy(
        threshold=(restore_limit + challenge_limit) / 2,
        minimum_observed=min(fraction for fraction, _ in restore),
        maximum_observed=max(fraction for fraction, _ in challenge),
        restore_roots=len(restore_roots),
        challenge_roots=len(challenge_roots),
        training_sha256=canonical_sha256(training),
    )
