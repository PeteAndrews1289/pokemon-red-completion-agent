"""Fit a bounded routed-restore decision from measured native TRAIN pairs."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from enum import StrEnum

from .player_challenge_readiness import ChallengeReadiness
from .provenance import canonical_sha256
from .scenario_lab import ScenarioPartition

RESTORE_POLICY_SCHEMA = "pokemon.red.restore-policy.pp-fraction.v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class RestoreChoice(StrEnum):
    CHALLENGE = "challenge"
    RESTORE = "routed_party_restore"


class RestoreOutcome(StrEnum):
    WON = "won"
    LOST = "ordinary_loss"


def _require_digest(value: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("restore training requires SHA-256 receipts")


def restore_readiness_fraction(readiness: ChallengeReadiness) -> float | None:
    """Return the lead's observed damage-PP fraction, or abstain on missing facts."""

    if not isinstance(readiness, ChallengeReadiness):
        raise TypeError("restore policy requires semantic challenge readiness")
    if readiness.lead is None or readiness.lead.damage_pp is None:
        return None
    damage = readiness.lead.damage_pp
    if damage.capacity is None:
        return None
    if not 0 <= damage.total <= damage.capacity:
        raise ValueError("damage PP exceeds observed capacity")
    return damage.total / damage.capacity if damage.capacity else 0.0


@dataclass(frozen=True, slots=True)
class RestoreArm:
    """One verified native arm, with every detour and retry charged from its start."""

    choice: RestoreChoice
    start_sha256: str
    target_ref: str
    outcome_receipt_sha256: str
    outcome: RestoreOutcome
    paid_ticks: int

    def __post_init__(self) -> None:
        _require_digest(self.start_sha256)
        _require_digest(self.outcome_receipt_sha256)
        if (
            not isinstance(self.choice, RestoreChoice)
            or not isinstance(self.target_ref, str)
            or not self.target_ref
            or not isinstance(self.outcome, RestoreOutcome)
            or type(self.paid_ticks) is not int
            or self.paid_ticks <= 0
        ):
            raise ValueError("invalid native restoration arm")


@dataclass(frozen=True, slots=True)
class RestorePair:
    """A matched comparison following independent receipt authentication.

    The caller authenticates TRAIN declaration, native action/settlement,
    original root custody, and ticks. The numerical fit validates eligibility,
    matching and partition, and never opens saves or interprets action identities.
    """

    root_sha256: str
    declaration_sha256: str
    partition: ScenarioPartition
    readiness: ChallengeReadiness
    challenge: RestoreArm
    restore: RestoreArm

    def __post_init__(self) -> None:
        _require_digest(self.root_sha256)
        _require_digest(self.declaration_sha256)
        if (
            not isinstance(self.partition, ScenarioPartition)
            or not isinstance(self.readiness, ChallengeReadiness)
            or not isinstance(self.challenge, RestoreArm)
            or not isinstance(self.restore, RestoreArm)
            or self.challenge.choice != RestoreChoice.CHALLENGE
            or self.restore.choice != RestoreChoice.RESTORE
            or self.challenge.start_sha256 != self.restore.start_sha256
            or self.challenge.target_ref != self.restore.target_ref
            or self.challenge.outcome_receipt_sha256 == self.restore.outcome_receipt_sha256
        ):
            raise ValueError("restoration pair requires settled arms at the same start and target")

    def preferred(self) -> RestoreChoice | None:
        """Compare first by accomplishing the challenge, then by total time."""

        if self.restore.outcome == self.challenge.outcome == RestoreOutcome.LOST:
            return None
        restore_wins = self.restore.outcome == RestoreOutcome.WON and (
            self.challenge.outcome == RestoreOutcome.LOST
            or self.restore.paid_ticks < self.challenge.paid_ticks
        )
        return RestoreChoice.RESTORE if restore_wins else RestoreChoice.CHALLENGE


@dataclass(frozen=True, slots=True)
class RestorePolicy:
    """One learned threshold with abstention outside its measured feature support."""

    threshold: float
    minimum_observed: float
    maximum_observed: float
    restore_roots: int
    challenge_roots: int
    training_sha256: str

    def __post_init__(self) -> None:
        _require_digest(self.training_sha256)
        if (
            any(
                type(v) not in (float, int)
                for v in (self.minimum_observed, self.threshold, self.maximum_observed)
            )
            or not 0 <= self.minimum_observed < self.threshold < self.maximum_observed <= 1
            or any(type(n) is not int or n < 1 for n in (self.restore_roots, self.challenge_roots))
        ):
            raise ValueError("invalid fitted restoration policy")

    def predict(
        self,
        readiness: ChallengeReadiness,
        *,
        challenge_available: bool,
        routed_restore_available: bool,
    ) -> RestoreChoice | None:
        if not (challenge_available and routed_restore_available):
            return None
        fraction = restore_readiness_fraction(readiness)
        if fraction is None or not self.minimum_observed <= fraction <= self.maximum_observed:
            return None
        return RestoreChoice.RESTORE if fraction < self.threshold else RestoreChoice.CHALLENGE

    def document(self) -> dict[str, object]:
        return {"schema": RESTORE_POLICY_SCHEMA, **asdict(self)}

    @classmethod
    def from_document(cls, document: dict[str, object]) -> RestorePolicy:
        if document.get("schema") != RESTORE_POLICY_SCHEMA or set(document) != {
            "schema",
            "threshold",
            "minimum_observed",
            "maximum_observed",
            "restore_roots",
            "challenge_roots",
            "training_sha256",
        }:
            raise ValueError("restoration policy schema differs")
        threshold = document["threshold"]
        minimum = document["minimum_observed"]
        maximum = document["maximum_observed"]
        restore_roots = document["restore_roots"]
        challenge_roots = document["challenge_roots"]
        digest = document["training_sha256"]
        if (
            not isinstance(threshold, (float, int))
            or not isinstance(minimum, (float, int))
            or not isinstance(maximum, (float, int))
            or not isinstance(restore_roots, int)
            or not isinstance(challenge_roots, int)
            or not isinstance(digest, str)
        ):
            raise ValueError("restoration policy document has invalid measurement types")
        return cls(threshold, minimum, maximum, restore_roots, challenge_roots, digest)


def fit_restore_policy(pairs: tuple[RestorePair, ...]) -> RestorePolicy | None:
    """Find the largest-margin monotone separation supported by measured roots.

    An overlapping or single-sided panel is evidence to abstain. Repeated rows
    from a root do not produce additional root support. Tied wins keep direct
    challenge. Paired losses and unknown observations inform no preference.
    """

    if any(
        not isinstance(pair, RestorePair) or pair.partition != ScenarioPartition.TRAIN
        for pair in pairs
    ):
        raise ValueError("only prospectively registered TRAIN restoration pairs are eligible")
    starts = {pair.challenge.start_sha256 for pair in pairs}
    arms = {arm.outcome_receipt_sha256 for pair in pairs for arm in (pair.challenge, pair.restore)}
    if len(starts) != len(pairs) or len(arms) != 2 * len(pairs):
        raise ValueError("duplicate restoration comparison evidence")
    if len({pair.challenge.target_ref for pair in pairs}) > 1:
        raise ValueError("restoration fit requires one challenge target")
    restore: list[tuple[float, str]] = []
    challenge: list[tuple[float, str]] = []
    for pair in pairs:
        fraction = restore_readiness_fraction(pair.readiness)
        preferred = pair.preferred()
        if fraction is None or preferred is None:
            continue
        selected = restore if preferred == RestoreChoice.RESTORE else challenge
        selected.append((fraction, pair.root_sha256))
    restore_roots = {root for _, root in restore}
    challenge_roots = {root for _, root in challenge}
    if not restore_roots or not challenge_roots or len(restore_roots | challenge_roots) < 2:
        return None
    lower = max(fraction for fraction, _ in restore)
    upper = min(fraction for fraction, _ in challenge)
    if lower >= upper:
        return None
    training = [asdict(pair) for pair in sorted(pairs, key=lambda p: p.challenge.start_sha256)]
    return RestorePolicy(
        threshold=(lower + upper) / 2,
        minimum_observed=min(fraction for fraction, _ in restore),
        maximum_observed=max(fraction for fraction, _ in challenge),
        restore_roots=len(restore_roots),
        challenge_roots=len(challenge_roots),
        training_sha256=canonical_sha256(training),
    )
