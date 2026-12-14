from types import SimpleNamespace

import pytest

from pokemon_red_completion.red_native_player import finish_native_registration_task


def training_setback():
    state = "a" * 64
    return {
        "selected_kind": "develop_team",
        "ordinary_setback": True,
        "verification": "failed",
        "error_type": None,
        "safe_terminal": True,
        "terminal_state_sha256": state,
        "before": {"owned_species": ["pokemon:national:043"]},
        "after": {
            "owned_species": ["pokemon:national:043", "pokemon:national:044"],
            "input_ready": True,
            "buttons_released": True,
            "battle_state": 0,
        },
        "evidence": {
            "mechanic": "routed_preparation",
            "preparation": {
                "health_limited_return": True,
                "status": "no_progress",
                "retained_doses": [
                    {"verification": "failed", "target_reached": False, "terminal_sha256": state}
                ],
            },
        },
    }


def check_registration(outcomes, owned):
    marks = []
    session = SimpleNamespace(
        finish_decision=lambda: False,
        runtime=SimpleNamespace(
            reader=SimpleNamespace(read_pokedex_state=lambda: SimpleNamespace(owned_species=owned))
        ),
        snapshot=lambda: SimpleNamespace(safe=True, sha256="a" * 64),
    )
    collector = SimpleNamespace(
        outcomes=outcomes, mark_task_terminal=lambda **kwargs: marks.append(kwargs)
    )
    marked = finish_native_registration_task(
        session, collector, initial_owned=frozenset({43}), task_sha256="b" * 64
    )
    assert marked == bool(marks)
    return marked


def test_incidental_training_evolution_does_not_label_a_failed_action_or_the_next_move():
    setback = training_setback()
    assert not check_registration([setback], {43, 44})
    subsequent = {"ordinary_setback": False, "verification": "succeeded"}
    assert not check_registration([setback, subsequent], {43, 44})
    assert check_registration([setback, subsequent], {43, 44, 63})


@pytest.mark.parametrize("case", ["wrong_hash", "no_dose", "not_health_limited", "target_reached"])
def test_training_exception_requires_the_final_paid_setback(case):
    row = training_setback()
    prep = row["evidence"]["preparation"]
    if case == "wrong_hash":
        prep["retained_doses"][-1]["terminal_sha256"] = "f" * 64
    elif case == "no_dose":
        prep["retained_doses"] = []
    elif case == "not_health_limited":
        prep["health_limited_return"] = False
    elif case == "target_reached":
        prep["retained_doses"][-1]["target_reached"] = True
    assert check_registration([row], {43, 44})

def bounded_training_setback():
    row = training_setback()
    row["evidence"]["preparation"] = {
        "stop_reason": "encounter_limit",
        "encounters_across_doses": 64,
        "bounded_partial_preparation": {
            "schema": "pokemon.red.preparation-partial.v1",
            "stop_reason": "encounter_limit",
            "target_reached": False,
            "fully_restored": True,
            "encounter_allowance": 64,
            "encounters": 64,
            "terminal_sha256": row["terminal_state_sha256"],
        },
    }
    return row


def test_registration_during_a_settled_encounter_limit_keeps_its_failed_action():
    row = bounded_training_setback()
    assert not check_registration([row], {43, 44})
    assert not check_registration([row, {"ordinary_setback": False}], {43, 44})
    assert check_registration([row, {"ordinary_setback": False}], {43, 44, 45})


@pytest.mark.parametrize("field,value", [
    ("terminal_sha256", "c" * 64),
    ("fully_restored", False),
    ("encounters", 62),
    ("target_reached", True),
    ("stop_reason", "unknown"),
])
def test_partial_training_requires_the_authenticated_capped_dose(field, value):
    row = bounded_training_setback()
    row["evidence"]["preparation"]["bounded_partial_preparation"][field] = value
    assert check_registration([row], {43, 44})
