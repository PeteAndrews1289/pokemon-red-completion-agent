"""One prospectively declared healing comparison on the exact early Misty menu."""
from hashlib import sha256
import json
from pathlib import Path

from .misty_readiness_prefix import authenticate
from .red_live_option_menu import RedLiveOptionChoice, RedLiveOptionSelectionMode

CASE = "fresh-dec11-primary-starter-misty-readiness-b-r2"
REGISTRATION = Path("private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/host-recovery-20261203-native/case-workspaces/dec07-record-slowbro-d12-tactical/dec11-fresh-starter-misty-readiness-b-v2/DECLARATION.json")
REGISTRATION_SHA256 = "b341955aeaa30a09bfcab373d6abd3ecf5bd3834eace6c768b15a529594e3ec5"
USED = "MISTY-READINESS-DECLARED.json"
RETIRED = "MISTY-READINESS-RETIRED.json"
CLOSED = "MISTY-READINESS-CLOSED.json"
POLICY_ID = "fresh-controlled-misty-readiness-recheck-v2"


class MistyReadinessChoice(RedLiveOptionChoice):
    __slots__ = ()

    def public_dict(self):
        return super().public_dict() | dict(policy_id=POLICY_ID)


def _load(path):
    return json.loads(path.read_bytes())


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _registration():
    raw = REGISTRATION.read_bytes()
    if sha256(raw).hexdigest() != REGISTRATION_SHA256:
        raise ValueError("Misty readiness registration changed")
    declaration = json.loads(raw)
    if (
        declaration.get("schema") != "pokemon.red.controlled-direct-forest-fresh.v1"
        or declaration["case"] != CASE
        or declaration["seed"] != 202611161702301
    ):
        raise ValueError("Misty readiness registration scope differs")
    return declaration["misty_recheck"]


def _status(step, before, record, reason, **details):
    root = step.parents[4]
    record(root / CLOSED, dict(schema="pokemon.red.live-misty-readiness-abort.v1",
        reason=reason, state_sha256=before.sha256, step=step.relative_to(root).as_posix(),
        input_ready=before.facts.get("input_ready"), safe=before.safe, further_inputs_authorized=False,
        training_admission=False, **details))
    return reason


def _boundary_matches(before, expected):
    facts = before.facts
    diagnostics = facts.get("diagnostics") or {}
    return (
        before.safe and facts.get("input_ready") is True and facts.get("buttons_released") is True
        and facts.get("battle_state") == 0
        and list(facts.get("combat_specimen_refs") or ()) == [expected["specimen"]]
        and diagnostics.get("map_id") == expected["map"]
        and list(diagnostics.get("party_hp") or ()) == [expected["hp"]]
        and list(diagnostics.get("party_max_hp") or ()) == [expected["max_hp"]]
        and list(diagnostics.get("party_status") or ()) == [expected["status"]]
        and list(diagnostics.get("party_levels") or ()) == [expected["level"]]
        and [list(x) for x in diagnostics.get("party_moves") or ()] == [expected["moves"]]
        and [list(x) for x in diagnostics.get("party_pp_current") or ()] == [expected["current_pp"]]
        and [list(x) for x in diagnostics.get("party_pp_maximum") or ()] == [expected["max_pp"]]
    )


def _verify_refresh(step, before, record, spec):
    root = step.parents[4]
    opened = root / spec["relative_step"]
    treatment = _load(root / USED)
    report_file = opened / "outcome.json"
    if not report_file.is_file():
        return _status(step, before, record, "declared_misty_readiness_incomplete_restore")
    outcome = _load(report_file)
    execution = _load(opened / "execution-started.json")
    choice = _load(opened / "decision.json")
    evidence = outcome.get("evidence") or {}
    hp = before.facts.get("diagnostics") or {}
    restored = evidence.get("restoration") or {}
    if not (
        treatment["source_before_sha256"] == outcome["before_state_sha256"] == spec["state"]["sha256"]
        and treatment["registration_sha256"] == REGISTRATION_SHA256
        and execution["selected_binding_ref"] == treatment["binding_ref"] == spec["restore_binding"]
        and execution["selected_kind"] == outcome["selected_kind"] == "restore_team"
        and outcome["verification"] == "succeeded"
        and outcome["safe_terminal"] is True and not outcome.get("error")
        and outcome["terminal_state_sha256"] == before.sha256 != spec["state"]["sha256"]
        and choice["mode"] == "declared_paid_option" and choice["policy_id"] == POLICY_ID
        and choice["selected_candidate_index"] == spec["restore_index"]
        and restored.get("whole_party_restore") is True and evidence.get("mechanic") == "routed_restoration"
        and before.safe and before.facts.get("input_ready") is True and before.facts.get("buttons_released") is True
        and before.facts.get("battle_state") == 0
        and list(before.facts.get("combat_specimen_refs") or ()) == [spec["condition"]["specimen"]]
        and list(hp.get("party_hp") or ()) == list(hp.get("party_max_hp") or ())
        and list(hp.get("party_hp") or ()) and hp["party_hp"][0] > spec["condition"]["hp"]
        and list(hp.get("party_status") or ()) == [0]
        and list(hp.get("party_levels") or ()) == [spec["condition"]["level"]]
        and [list(row) for row in hp.get("party_moves") or ()] == [spec["condition"]["moves"]]
        and [list(row) for row in hp.get("party_pp_current") or ()] == [spec["condition"]["max_pp"]]
    ):
        return _status(step, before, record, "declared_misty_readiness_restore_unverified",
                       attempted_outcome_sha256=_digest(report_file))
    record(root / RETIRED, dict(
        schema="pokemon.red.live-misty-readiness-retirement.v1",
        registration_sha256=REGISTRATION_SHA256, intervention_sha256=_digest(root / USED),
        physical_refreshed_state_sha256=before.sha256, prior_paid_outcome_sha256=_digest(report_file),
        refreshed_step=step.relative_to(root).as_posix(), observed_field_map=hp.get("map_id"),
        next_selection_authority="ordinary", further_rechecks_authorized=False, training_admission=False,
    ))
    return None


def before_boundary(step, before, record):
    root = step.parents[4]
    if root.name != CASE or (root / RETIRED).is_file():
        return None
    if (root / CLOSED).is_file():
        return _load(root / CLOSED)["reason"]
    position = step.relative_to(root).as_posix()
    # The scoped declaration is consulted only at the exact observed encounter
    # and afterwards while its one-shot closure is being authenticated.
    target = "runs/segment-011/native/episode/step-003"
    if position < target:
        return None
    spec = _registration()
    if spec["relative_step"] != target:
        raise ValueError("Prospective native Misty position changed")
    if (root / USED).is_file():
        return _verify_refresh(step, before, record, spec)
    if position != target or before.sha256 != spec["state"]["sha256"] or not _boundary_matches(before, spec["condition"]):
        return _status(step, before, record, "declared_misty_readiness_boundary_differed",
                       expected_position=target, expected_state_sha256=spec["state"]["sha256"])
    return None


def check_choice(step, choice, before, record, sequence_collector):
    root = step.parents[4]
    target = "runs/segment-011/native/episode/step-003"
    if root.name != CASE or step.relative_to(root).as_posix() != target or (root / RETIRED).is_file():
        return choice, None
    spec = _registration()
    if (root / USED).is_file() or (root / CLOSED).is_file():
        return choice, "declared_misty_readiness_closed"
    intent, story = step / "intent.json", step / "story-branch-private.json"
    archived_choice = spec["exact_choice"]
    document = _load(intent)
    public = choice.public_dict()
    try:
        if sequence_collector is None:
            raise ValueError("The live sequence collector was not supplied")
        prefix, _, _ = authenticate(step, own_collector=sequence_collector)
    except (ValueError, OSError, KeyError, TypeError) as error:
        return choice, _status(step, before, record, "declared_misty_readiness_prefix_unverified",
                               prefix_issue=str(error), observed_intent_sha256=_digest(intent),
                               observed_story_sha256=_digest(story) if story.is_file() else None)
    expected_prefix = spec["semantic_prefix"]
    semantic_keys = ("normalized_intent_sha256", "normalized_branch_sha256", "normalized_prefix_sha256")

    width = len(archived_choice["scores"])
    index = spec["restore_index"]
    if not (
        before.sha256 == spec["state"]["sha256"] and _boundary_matches(before, spec["condition"])
        and all(prefix[key] == expected_prefix[key] for key in semantic_keys)
        and prefix["own_live_collector_authenticated"]
        and story.is_file()
        and isinstance(choice, RedLiveOptionChoice) and public == archived_choice
        and width == len(choice.options.bindings)
        and tuple(choice.options.menu.available_indices) == tuple(spec["available_indices"])
        and choice.options.binding(index).binding_ref == spec["restore_binding"]
        and choice.options.binding(index).kind.value == "restore_team"
        and document["menu"]["menu_sha256"] == public["menu_sha256"] == spec["menu_sha256"]
    ):
        return choice, _status(step, before, record, "declared_misty_readiness_authority_differed",
                              observed_menu_sha256=public.get("menu_sha256"), observed_intent_sha256=_digest(intent),
                              observed_story_sha256=_digest(story) if story.is_file() else None)
    record(root / USED, dict(
        schema="pokemon.red.live-misty-readiness-declared.v1", registration_sha256=REGISTRATION_SHA256,
        source_before_sha256=before.sha256, menu_sha256=spec["menu_sha256"],
        archived_committed_index=public["selected_candidate_index"],
        archived_parent_greedy=spec["parent_greedy"], full_candidate_indices=spec["available_indices"],
        restore_index=index, binding_ref=spec["restore_binding"], training_admission=False,
        independently_authenticated_live_prefix=prefix, raw_intent_sha256=_digest(intent), raw_story_sha256=_digest(story),
    ))
    prospective = MistyReadinessChoice(choice.options, index, RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
        (None,) * width, tuple(float(i == index) for i in range(width)), choice.seed, spec["parent_greedy"]["model_sha256"])
    return prospective, None




def verify_executed(step, intent, decision, execution):
    """Authenticate this one declared support action to the stock sequence reader."""
    root = step.parents[4]
    spec = _registration()
    receipt = _load(root / USED)
    witness = receipt["independently_authenticated_live_prefix"]
    archived = spec["semantic_prefix"]
    restored, _, _ = authenticate(step)
    comparable = {key: value for key, value in witness.items() if key != "own_live_collector_authenticated"}
    comparable = comparable | dict(own_live_collector_authenticated=False)
    index = spec["restore_index"]
    expected = spec["exact_choice"] | dict(
        mode="declared_paid_option", selected_candidate_index=index, selected_option_kind="restore",
        scores=[None] * len(spec["available_indices"]), policy_id=POLICY_ID,
        probabilities=[float(i == index) for i in spec["available_indices"]],
        model_sha256=spec["parent_greedy"]["model_sha256"], selection_authority="declared_paid_option",
        training_admission=False,
    )
    if not (
        root.name == CASE and step.relative_to(root).as_posix() == spec["relative_step"]
        and receipt["registration_sha256"] == REGISTRATION_SHA256 and witness["own_live_collector_authenticated"] is True
        and comparable == restored
        and all(witness[key] == archived[key] for key in ("normalized_intent_sha256", "normalized_branch_sha256", "normalized_prefix_sha256"))
        and receipt["raw_intent_sha256"] == _digest(step/"intent.json")
        and receipt["raw_story_sha256"] == _digest(step/"story-branch-private.json")
        and _load(step/"intent.json") == intent
        and decision == expected
        and execution == dict(state_sha256=spec["state"]["sha256"], menu_sha256=spec["menu_sha256"],
                              selected_binding_ref=spec["restore_binding"], selected_kind="restore_team")
    ):
        raise ValueError("Declared Misty readiness did not execute its uniquely verified native binding")
    return spec["exact_choice"]
