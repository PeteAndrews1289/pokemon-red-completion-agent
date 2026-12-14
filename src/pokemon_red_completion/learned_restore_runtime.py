"""A fitted, finite-scope recovery choice above the existing Red executor."""
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

from .party import StatusCondition
from .player_challenge_readiness import ChallengeReadiness, DamagePp, FighterReadiness

MODE = "learned_restore_policy"
POLICY_ID = "red-live-fitted-health-adjusted-routed-restore-v1"
RECEIPT = "learned-restore-policy.json"
BASE_PROPOSAL = "learned-restore-incumbent.json"


def read_json(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def signed_file(record):
    path = Path(record["path"])
    if not path.is_absolute() or digest(path) != record["sha256"]:
        raise ValueError("fitted recovery policy receipt identity differs")
    return path


def qualify_menu(intent, proposal, *, maximum_restore_effort):
    """Find one unambiguous routed restore and one known combat prompt."""
    if proposal.get("mode") != "model_greedy":
        return None
    if any(name in proposal for name in (
        "branch_recovery", "consequence", "timed_return_receipt_sha256",
    )):
        return None
    menu = intent.get("menu", {})
    if (
        menu.get("schema") != "pokemon.red.live-mixed-option-set.v1"
        or proposal.get("menu_sha256") != menu.get("menu_sha256")
    ):
        return None
    candidates = menu["menu"]["candidates"]
    declared = intent["private_selection_authority"]["live_bindings"]
    stories = intent.get("private_story_contexts")
    if stories is None:
        return None
    if not (len(candidates) == len(declared) == len(stories)):
        raise ValueError("fitted recovery policy menu inventories differ")
    combat = []
    restores = []
    for i, (candidate, binding, story) in enumerate(zip(candidates, declared, stories, strict=True)):
        ref = binding["binding_ref"]
        if ref != story["binding_ref"]:
            raise ValueError("fitted recovery policy private bindings differ")
        if not (candidate["availability"] == binding["policy"]["availability"] == "available"):
            continue
        policy = binding["policy"]
        challenge = candidate.get("challenge") or {}
        if (
            policy["kind"] == "advance_story"
            and isinstance(story["objective_ref"], str)
            and challenge.get("combat_required") is True
            and challenge.get("opposition_known") is True
        ):
            combat.append(i)
        elif policy["kind"] == "restore_team":
            effort = policy["estimated_effort"]
            if type(effort) not in (int, float):
                continue
            routed = ref.startswith("pokemon.red:routed-restoration:") and effort == maximum_restore_effort
            owned = ref == _OWNED_RESTORE and 0 < effort
            if routed or owned:
                restores.append(i)
    if len(combat) != 1 or len(restores) != 1:
        return None
    challenge, restore = combat[0], restores[0]
    prospective = declared[restore]
    if prospective["binding_ref"] == _OWNED_RESTORE:
        item_effort = prospective["policy"]["estimated_effort"]
        battle_effort = declared[challenge]["policy"]["estimated_effort"]
        if type(battle_effort) not in (int, float) or item_effort > battle_effort:
            return None
    if proposal["selected_candidate_index"] not in (challenge, restore):
        return None
    return challenge, restore


def field_boundary(before):
    facts = before["facts"]
    return (
        before["safe"] is True
        and facts["battle_state"] == 0
        and facts["buttons_released"] is True
        and facts["input_ready"] is True
    )


def readiness_from_document(row):
    """Reconstruct the recorded pre-choice observation, rejecting extra features."""
    if type(row) is not dict or row.keys() != {"lead", "reserves"}:
        raise ValueError("fitted recovery policy readiness fields differ")

    def fighter(value):
        if type(value) is not dict or value.keys() != {"level", "hp_ratio", "status", "damage_pp"}:
            raise ValueError("fitted recovery policy fighter readiness fields differ")
        level, hp_ratio = value["level"], value["hp_ratio"]
        if type(level) is not int or not 1 <= level <= 100 or type(hp_ratio) not in (int, float) or not 0 <= hp_ratio <= 1:
            raise ValueError("fitted recovery policy fighter readiness values differ")
        pp = value["damage_pp"]
        if pp is not None:
            if type(pp) is not dict or pp.keys() != {
                "total", "largest_move", "nonimmune_power", "super_effective_power", "capacity",
            }:
                raise ValueError("fitted recovery policy PP fields differ")
            total, largest, capacity = pp["total"], pp["largest_move"], pp["capacity"]
            if (
                type(total) is not int or type(largest) is not int or not 0 <= largest <= min(total, 63)
                or not 0 <= total <= 4 * 63
                or (capacity is not None and (type(capacity) is not int or not total <= capacity <= 4 * 63))
                or pp["nonimmune_power"] is not None or pp["super_effective_power"] is not None
            ):
                raise ValueError("fitted recovery policy PP values differ")
            pp = DamagePp(**pp)
        return FighterReadiness(level, float(hp_ratio), StatusCondition(value["status"]), pp)

    lead = row["lead"]
    reserves = row["reserves"]
    if not isinstance(reserves, (list, tuple)) or len(reserves) > 5 or (lead is None and reserves):
        raise ValueError("fitted recovery policy reserve readiness shape differs")
    members = tuple(fighter(v) for v in reserves)
    if members != tuple(sorted(members, key=FighterReadiness.sort_key)):
        raise ValueError("fitted recovery policy reserve order differs")
    return ChallengeReadiness(None if lead is None else fighter(lead), members)


@lru_cache(maxsize=4)
def load_admission(path, expected_digest):
    from .player_health_adjusted_restore_policy import HealthAdjustedRestorePolicy

    doc = read_json(signed_file(dict(path=path, sha256=expected_digest)))
    if doc.keys() != {"schema", "model", "maximum_restore_effort"} or doc["schema"] != "pokemon.red.fitted-health-adjusted-restore-admission.v1":
        raise ValueError("fitted recovery policy admission schema differs")
    effort = doc["maximum_restore_effort"]
    if type(effort) not in (int, float) or not 0 < effort <= 1:
        raise ValueError("fitted recovery policy routed effort bound differs")
    record = doc["model"]
    return doc, HealthAdjustedRestorePolicy.from_document(read_json(signed_file(record)))


@lru_cache(maxsize=12)
def admission_ref_for_case(case):
    """The experiment supplies one absolute, pinned admission on its case plan."""
    plan = read_json(case / "PLAN.json")
    ref = plan.get("learned_restore_admission")
    # Fresh/fork launchers may reconstruct their native plan, but its case
    # record remains the owner of this immutable, declared comparison.
    return None if ref is None else (ref["path"], ref["sha256"])


def _receipt(intent, proposal, observed, admission_ref, model, selected, challenge, restore):
    from .player_restore_policy import restore_readiness_fraction
    from .player_health_adjusted_restore_policy import health_adjusted_restore_fraction

    bindings = intent["private_selection_authority"]["live_bindings"]
    return dict(
        schema="pokemon.red.fitted-health-adjusted-routed-restore-choice.v1",
        state_sha256=intent["state_sha256"],
        menu_sha256=intent["menu"]["menu_sha256"],
        admission=dict(path=admission_ref[0], sha256=admission_ref[1]),
        restore_policy_sha256=model["sha256"],
        baseline_selected_index=proposal["selected_candidate_index"],
        selected_index=selected,
        challenge_index=challenge,
        restore_index=restore,
        selected_binding=bindings[selected]["binding_ref"],
        lead_damage_pp_fraction=restore_readiness_fraction(observed),
        lead_hp_fraction=observed.lead.hp_ratio,
        health_adjusted_restore_fraction=health_adjusted_restore_fraction(observed),
        readiness=asdict(observed),
    )


def choose(step, original, before, observe, record, *, enabled):
    """Use the fitted decision; leave unrelated options and unknown evidence alone."""
    from .player_restore_policy import RestoreChoice
    from .red_live_option_menu import RedLiveOptionChoice, RedLiveOptionSelectionMode

    if not enabled or not isinstance(original, RedLiveOptionChoice) or observe is None:
        return original
    # A scoped legal mixed menu is required before any extra party read.
    proof = {"safe": before.safe, "facts": before.facts}
    if not field_boundary(proof):
        return original
    proposal = original.public_dict()
    if proposal["mode"] != "model_greedy":
        return original
    scope = admission_ref_for_case(step.parents[4])
    if scope is None:
        return original
    doc, policy = load_admission(*scope)
    intent = read_json(step / "intent.json")
    qualified = qualify_menu(intent, proposal, maximum_restore_effort=doc["maximum_restore_effort"])
    if qualified is None:
        return original
    challenge, restore = qualified
    from . import league_pacing_phase
    objective_ref = intent["private_story_contexts"][challenge]["objective_ref"]
    if objective_ref != "cross_victory_road" and not league_pacing_phase.pp_conservation_reentry_earned:
        return original
    observed = observe(before)
    if not _recovery_targets_lead(intent, restore, observed, before.facts):
        return original
    predicted = policy.predict(observed, challenge_available=True, routed_restore_available=True)
    if predicted is None:
        return original
    if predicted not in (RestoreChoice.CHALLENGE, RestoreChoice.RESTORE):
        raise ValueError("fitted recovery policy returned an unknown choice")
    selected = restore if predicted is RestoreChoice.RESTORE else challenge
    record(step / BASE_PROPOSAL, proposal)
    record(step / RECEIPT, _receipt(intent, proposal, observed, scope, doc["model"], selected, challenge, restore))
    scores = [None] * len(original.scores)
    # The projected binary decision has one chosen action and one rejection.
    scores[challenge], scores[restore] = (0.0, 1.0) if selected == restore else (1.0, 0.0)
    return RedLiveOptionChoice(
        original.options, selected, RedLiveOptionSelectionMode.LEARNED_RESTORE_POLICY,
        tuple(scores), tuple(float(i == selected) for i in range(len(scores))),
        original.seed, original.model_sha256, restore_policy_sha256=doc["model"]["sha256"],
    )


def verify_executed(step, intent, decision, execution):
    """Independently replay the fitted choice and check the exact native binding."""
    from .player_restore_policy import RestoreChoice

    scope = admission_ref_for_case(step.parents[4])
    if scope is None:
        raise ValueError("fitted recovery choice lacks its admission")
    receipt = read_json(step / RECEIPT)
    before = read_json(step / "before.json")
    if not field_boundary(before) or not (
        digest(step / "before.state") == before["state_sha256"] == intent["state_sha256"]
    ):
        raise ValueError("fitted recovery choice was not made at its signed field boundary")
    proposal = read_json(step / BASE_PROPOSAL)
    doc, policy = load_admission(*scope)
    qualified = qualify_menu(intent, proposal, maximum_restore_effort=doc["maximum_restore_effort"])
    if qualified is None:
        raise ValueError("fitted recovery choice has no unambiguous legal pair")
    challenge, restore = qualified
    observed = readiness_from_document(receipt["readiness"])
    if not _recovery_targets_lead(intent, restore, observed, before["facts"]):
        raise ValueError("fitted owned recovery lacks a weak active recipient")
    indicated = policy.predict(observed, challenge_available=True, routed_restore_available=True)
    if indicated not in (RestoreChoice.CHALLENGE, RestoreChoice.RESTORE):
        raise ValueError("fitted recovery choice should have abstained")
    index = restore if indicated is RestoreChoice.RESTORE else challenge
    expected = _receipt(intent, proposal, observed, scope, doc["model"], index, challenge, restore)
    # JSON converts canonical reserve tuples into lists and StrEnums into strings.
    if receipt != json.loads(json.dumps(expected)):
        raise ValueError("fitted recovery numerical replay differs")
    options = intent["menu"]["menu"]["candidates"]
    binding = intent["private_selection_authority"]["live_bindings"][index]
    count = len(options)
    scores = [None] * count
    scores[challenge], scores[restore] = (0.0, 1.0) if index == restore else (1.0, 0.0)
    expected_decision = {k: v for k, v in proposal.items() if k not in {"sequence", "resource_authority"}}
    expected_decision.update(
        mode=MODE, policy_id=POLICY_ID, selected_candidate_index=index,
        selected_option_kind=options[index]["features"]["kind"],
        scores=scores, probabilities=[float(i == index) for i in range(count)],
        selection_authority=MODE, restore_policy_sha256=doc["model"]["sha256"], training_admission=False,
    )
    if decision != expected_decision or execution != dict(
        state_sha256=intent["state_sha256"], menu_sha256=expected["menu_sha256"],
        selected_binding_ref=binding["binding_ref"], selected_kind=binding["policy"]["kind"],
    ):
        raise ValueError("fitted recovery published decision or native execution differs")
    return proposal


_OWNED_RESTORE = "pokemon.red:recovery:one-owned-faint-aware-item"


def _recovery_targets_lead(intent, restore, observed, facts):
    ref = intent["private_selection_authority"]["live_bindings"][restore]["binding_ref"]
    if ref != _OWNED_RESTORE:
        return True
    from .observation import MapId
    if facts.get("diagnostics", {}).get("map_id") != MapId.BRUNOS_ROOM:
        return False
    if observed.lead is None or not 0 < observed.lead.hp_ratio < 1 or not observed.reserves:
        return False
    return all(member.hp_ratio > observed.lead.hp_ratio
               and member.status.value == "healthy" for member in observed.reserves)
