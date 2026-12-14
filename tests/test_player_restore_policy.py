from dataclasses import replace
from hashlib import sha256

import pytest

from pokemon_red_completion.party import StatusCondition
from pokemon_red_completion.player_challenge_readiness import (
    ChallengeReadiness,
    DamagePp,
    FighterReadiness,
)
from pokemon_red_completion.player_restore_policy import (
    RestoreArm,
    RestoreChoice,
    RestoreOutcome,
    RestorePair,
    RestorePolicy,
    fit_restore_policy,
    restore_readiness_fraction,
)
from pokemon_red_completion.scenario_lab import ScenarioPartition


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _readiness(pp: int, capacity: int | None = 90) -> ChallengeReadiness:
    return ChallengeReadiness(
        FighterReadiness(20, 0.9, StatusCondition.HEALTHY, DamagePp(pp, 20, None, None, capacity)),
        (),
    )


def _pair(name: str, *, pp: int, restore_ticks: int, direct_ticks: int = 10000) -> RestorePair:
    start = _digest(name + "-start")
    target = "trainer:challenge"
    return RestorePair(
        root_sha256=_digest(name + "-root"),
        declaration_sha256=_digest(name + "-declaration"),
        partition=ScenarioPartition.TRAIN,
        readiness=_readiness(pp),
        challenge=RestoreArm(
            RestoreChoice.CHALLENGE, start, target, _digest(name + "-direct"),
            RestoreOutcome.WON, direct_ticks,
        ),
        restore=RestoreArm(
            RestoreChoice.RESTORE, start, target, _digest(name + "-restore"),
            RestoreOutcome.WON, restore_ticks,
        ),
    )


def _predict(model: RestorePolicy, readiness: ChallengeReadiness) -> RestoreChoice | None:
    return model.predict(readiness, challenge_available=True, routed_restore_available=True)


def test_fit_observed_costs_and_generalizes_between_supported_fractions():
    lower = _pair("ready-low", pp=26, restore_ticks=6790)
    higher = _pair("ready-high", pp=73, restore_ticks=13423)

    model = fit_restore_policy((lower, higher))

    assert model is not None
    assert model.threshold == pytest.approx(0.55)
    assert (model.restore_roots, model.challenge_roots) == (1, 1)
    assert _predict(model, _readiness(30)) == RestoreChoice.RESTORE
    assert _predict(model, _readiness(70)) == RestoreChoice.CHALLENGE
    assert _predict(model, _readiness(30, 50)) == RestoreChoice.CHALLENGE
    assert _predict(model, _readiness(15)) is None
    assert _predict(model, _readiness(85)) is None
    assert _predict(model, _readiness(30, None)) is None
    assert model.predict(
        lower.readiness, challenge_available=True, routed_restore_available=False
    ) is None
    assert model.predict(
        lower.readiness, challenge_available=False, routed_restore_available=True
    ) is None
    assert RestorePolicy.from_document(model.document()) == model
    assert fit_restore_policy((higher, lower)) == model


def test_fit_abstains_without_opposite_independent_nonoverlapping_evidence():
    lower = _pair("low", pp=20, restore_ticks=6790)
    higher = _pair("high", pp=70, restore_ticks=13423)
    tied_higher = replace(higher, readiness=lower.readiness)

    assert fit_restore_policy((lower,)) is None
    assert fit_restore_policy((lower, tied_higher)) is None
    assert fit_restore_policy((lower, replace(higher, root_sha256=lower.root_sha256))) is None
    with pytest.raises(ValueError, match="duplicate"):
        fit_restore_policy((lower, lower))
    with pytest.raises(ValueError, match="TRAIN"):
        fit_restore_policy((lower, replace(higher, partition=ScenarioPartition.DEVELOPMENT)))
    other_target = replace(
        higher,
        challenge=replace(higher.challenge, target_ref="another-trainer"),
        restore=replace(higher.restore, target_ref="another-trainer"),
    )
    with pytest.raises(ValueError, match="one challenge target"):
        fit_restore_policy((lower, other_target))


def test_pair_rejects_unmatched_arms_and_compares_success_before_cost():
    row = _pair("pair", pp=20, restore_ticks=13423)
    faster_failure = replace(row.challenge, outcome=RestoreOutcome.LOST, paid_ticks=2000)

    assert replace(row, challenge=faster_failure).preferred() is RestoreChoice.RESTORE
    both_lost = replace(
        row,
        challenge=faster_failure,
        restore=replace(row.restore, outcome=RestoreOutcome.LOST),
    )
    assert both_lost.preferred() is None
    tie = replace(row, restore=replace(row.restore, paid_ticks=row.challenge.paid_ticks))
    assert tie.preferred() is RestoreChoice.CHALLENGE
    with pytest.raises(ValueError, match="same start and target"):
        replace(row, restore=replace(row.restore, start_sha256=_digest("different")))
    with pytest.raises(ValueError, match="same start and target"):
        duplicate = replace(row.restore, outcome_receipt_sha256=row.challenge.outcome_receipt_sha256)
        replace(row, restore=duplicate)


def test_readiness_rejects_incoherent_capacity_but_distinguishes_unknown():
    assert restore_readiness_fraction(_readiness(0, 0)) == 0.0
    assert restore_readiness_fraction(_readiness(0, None)) is None
    with pytest.raises(ValueError, match="exceeds"):
        restore_readiness_fraction(_readiness(11, 10))
