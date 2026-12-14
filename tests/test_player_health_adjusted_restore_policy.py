from dataclasses import replace
from hashlib import sha256

import pytest

from pokemon_red_completion.party import StatusCondition
from pokemon_red_completion.player_challenge_readiness import (
    ChallengeReadiness,
    DamagePp,
    FighterReadiness,
)
from pokemon_red_completion.player_health_adjusted_restore_policy import (
    HEALTH_ADJUSTED_RESTORE_POLICY_SCHEMA,
    HealthAdjustedRestorePolicy,
    fit_health_adjusted_restore_policy,
    health_adjusted_restore_fraction,
)
from pokemon_red_completion.player_restore_policy import (
    RestoreArm,
    RestoreChoice,
    RestoreOutcome,
    RestorePair,
    RestorePolicy,
    fit_restore_policy,
)
from pokemon_red_completion.scenario_lab import ScenarioPartition


def _digest(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def _readiness(hp: float, pp: int, capacity: int | None) -> ChallengeReadiness:
    lead = FighterReadiness(45, hp, StatusCondition.HEALTHY, DamagePp(pp, pp, None, None, capacity))
    backup = FighterReadiness(35, 1.0, StatusCondition.HEALTHY, DamagePp(35, 35, None, None, 35))
    return ChallengeReadiness(lead, (backup,))


def _pair(name: str, readiness: ChallengeReadiness, restore_ticks: int) -> RestorePair:
    start = _digest(name + "-start")
    target = "trainer:challenge"
    return RestorePair(
        root_sha256=_digest(name + "-root"),
        declaration_sha256=_digest(name + "-declaration"),
        partition=ScenarioPartition.TRAIN,
        readiness=readiness,
        challenge=RestoreArm(
            RestoreChoice.CHALLENGE, start, target, _digest(name + "-direct"),
            RestoreOutcome.WON, 300000,
        ),
        restore=RestoreArm(
            RestoreChoice.RESTORE, start, target, _digest(name + "-restore"),
            RestoreOutcome.WON, restore_ticks,
        ),
    )


def _predict(model: HealthAdjustedRestorePolicy, readiness: ChallengeReadiness):
    return model.predict(readiness, challenge_available=True, routed_restore_available=True)


def test_learned_split_uses_current_hp_and_damage_pp_from_nominal_lead():
    # This synthetic pair intentionally has higher PP for the fainted nominal
    # lead, so PP alone cannot learn the restore decision.
    low = _pair("fainted", _readiness(0.0, 18, 20), 46644)
    high = _pair("ready", _readiness(1.0, 57, 70), 472734)

    assert fit_restore_policy((low, high)) is None
    model = fit_health_adjusted_restore_policy((low, high))

    assert model is not None
    assert health_adjusted_restore_fraction(low.readiness) == 0.0
    assert model.threshold == pytest.approx(57 / 140)
    assert model.minimum_observed == 0
    assert model.maximum_observed == pytest.approx(57 / 70)
    assert _predict(model, low.readiness) is RestoreChoice.RESTORE
    assert _predict(model, _readiness(0.5, 25, 40)) is RestoreChoice.RESTORE
    assert _predict(model, _readiness(1.0, 25, 40)) is RestoreChoice.CHALLENGE
    assert _predict(model, high.readiness) is RestoreChoice.CHALLENGE
    assert _predict(model, _readiness(1.0, 90, 100)) is None
    assert _predict(model, _readiness(0.5, 25, None)) is None
    assert model.predict(
        low.readiness, challenge_available=True, routed_restore_available=False
    ) is None


def test_serialization_keeps_feature_versions_and_observations_separate():
    low = _pair("depleted", _readiness(0.2, 4, 20), 100000)
    high = _pair("ready", _readiness(1.0, 57, 70), 400000)

    policy = fit_health_adjusted_restore_policy((low, high))
    old = fit_restore_policy((low, high))

    assert policy is not None
    assert old is not None
    assert policy.document()["schema"] == HEALTH_ADJUSTED_RESTORE_POLICY_SCHEMA
    assert HealthAdjustedRestorePolicy.from_document(policy.document()) == policy
    assert policy != old
    assert policy == fit_health_adjusted_restore_policy((high, low))
    with pytest.raises(ValueError, match="schema"):
        HealthAdjustedRestorePolicy.from_document(old.document())
    with pytest.raises(ValueError, match="schema"):
        RestorePolicy.from_document(policy.document())


def test_fit_declines_overlap_shared_roots_and_evaluation_pairs():
    low = _pair("depleted", _readiness(0.2, 4, 20), 100000)
    high = _pair("ready", _readiness(1.0, 57, 70), 400000)

    assert fit_health_adjusted_restore_policy((low, replace(high, readiness=low.readiness))) is None
    shared_root = replace(high, root_sha256=low.root_sha256)
    assert fit_health_adjusted_restore_policy((low, shared_root)) is None
    with pytest.raises(ValueError, match="TRAIN"):
        fit_health_adjusted_restore_policy(
            (low, replace(high, partition=ScenarioPartition.DEVELOPMENT))
        )
    with pytest.raises(ValueError, match="duplicate"):
        fit_health_adjusted_restore_policy((low, low))
