"""Regression coverage for a trainee evolving twice over several paid doses."""
from types import SimpleNamespace as N

import pytest

from pokemon_red_completion import red_player_preparation_binding as preparation
from pokemon_red_completion.goal_manager import GoalDecisionOutcome
from pokemon_red_completion.goal_manager_runtime import GoalExecutionReport
from test_red_player_preparation_binding import setup


def earned_training(monkeypatch, *, heal_at_target=False, fault=None):
    runtime, actions, options, mon = setup(monkeypatch)
    mon.species_id, mon.level, mon.experience = 112, 8, 674
    holder = {"healthy": True, "calls": 0, "ref": "starter"}
    options.update(plan=N(targets=(("starter", 11),)), maximum_battles=3, maximum_recoveries=2,
                   restore_completed_target=heal_at_target)
    monkeypatch.setattr(preparation, "level_evolution_edges", lambda _: frozenset({(112, 113, 7), (113, 114, 10)}))
    monkeypatch.setattr(preparation, "_raw_party_fully_restored", lambda _: holder["healthy"])
    monkeypatch.setattr(preparation, "observe_preparation_members", lambda *args: (
        N(specimen_ref=holder["ref"], observation=N(**vars(mon))),
    ))
    runtime.emulator.save_state_bytes = lambda: repr((vars(mon), holder["ref"], holder["healthy"])).encode()
    stages = [(113, 9, 759), (114, 10, 1010), (114, 11, 1369)]

    def run(**kwargs):
        before = mon.experience
        stage = stages[holder["calls"]]
        if fault == "skip" and holder["calls"] == 0:
            stage = stages[2]
        if fault == "exchange" and holder["calls"] == 0:
            holder["ref"] = "different party member"
        if fault == "lost_xp" and holder["calls"] == 1:
            stage = (114, 10, 700)
        mon.species_id, mon.level, mon.experience = stage
        holder["calls"] += 1
        holder["healthy"] = False
        actions.actions_executed += 1
        runtime.emulator.frame_count += 30
        reached = mon.level == 11
        return dict(battles=1, encounters=1, xp_gained=mon.experience-before,
                    health_limited_return=not reached,
                    stop_reason="trainee_target_reached" if reached else "party_hp_below_half")

    def heal(binding):
        holder["healthy"] = True
        actions.actions_executed += 1
        runtime.emulator.frame_count += 10
        return GoalExecutionReport(1, 10, {"restored": True})

    monkeypatch.setattr(preparation, "execute_wild_preparation", run)
    monkeypatch.setattr(preparation, "RedCenterRestoreGoalProvider",
                        lambda *args, **kwargs: N(offer=lambda observation: N(binding=object())))
    actions.execute_restoration = heal
    return preparation.preparation_binding(runtime, actions, **options), runtime, actions, mon


@pytest.mark.parametrize("final_heal", (False, True))
def test_paid_double_evolution_verifies_real_training(monkeypatch, final_heal):
    binding, runtime, actions, mon = earned_training(monkeypatch, heal_at_target=final_heal)
    report = binding.execute()
    assert report.actions_executed == (6 if final_heal else 5)
    assert report.frames_executed == (120 if final_heal else 110)
    assert report.evidence["trainee_xp_gained_across_doses"] == 695
    assert binding.verify(report).status is GoalDecisionOutcome.SUCCEEDED
    assert mon.species_id == 114 and mon.level == 11


@pytest.mark.parametrize("fault", ("skip", "exchange", "lost_xp"))
def test_paid_double_evolution_rejects_a_broken_chain(monkeypatch, fault):
    binding, _, _, _ = earned_training(monkeypatch, fault=fault)
    with pytest.raises(ValueError, match="dose boundary"):
        binding.execute()


@pytest.mark.parametrize("tamper", ("state", "proof", "actions", "frames", "species"))
def test_paid_double_evolution_verifies_the_exact_paid_endpoint(monkeypatch, tamper):
    binding, runtime, actions, mon = earned_training(monkeypatch)
    report = binding.execute()
    if tamper == "state":
        mon.experience += 1
    elif tamper == "species":
        mon.species_id = 1
    elif tamper == "proof":
        report = GoalExecutionReport(report.actions_executed, report.frames_executed, {})
    elif tamper == "actions":
        actions.actions_executed += 1
    else:
        runtime.emulator.frame_count += 1
    assert binding.verify(report).status is GoalDecisionOutcome.FAILED
