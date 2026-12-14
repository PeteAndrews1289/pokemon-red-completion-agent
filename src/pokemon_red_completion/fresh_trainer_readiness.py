"""One native, costed Center decision on a stale trainer commitment."""
from contextvars import ContextVar
from hashlib import sha256
import json
from types import SimpleNamespace

from .gen1_trainer_parties import TrainerPartyMember, TrainerPartyQuote
from .generic_trainer_readiness import readiness
from .goal_manager import GoalKind
from .provenance import canonical_sha256
from .red_battle_catalog import RED_BATTLE_CATALOG
from .red_battle_scenario import red_battle_move_is_refreshable_model_supported
from .red_live_option_menu import RedLiveOptionChoice, RedLiveOptionSelectionMode
from .trainer_coverage_readiness import LeadMove, RecoveryQuote, project_type_coverage


CASE = "fresh-dec12-primary-starter-under12-restore-lance-oddish-r4"
POLICY_ID = "fresh-native-trainer-readiness-v1"
RECEIPT = "trainer-readiness-private.json"
RESULT = "trainer-readiness-restoration.json"
OBSERVED = ContextVar("native_trainer_readiness", default=None)


class ReadinessChoice(RedLiveOptionChoice):
    def public_dict(self):
        return super().public_dict() | {"policy_id": POLICY_ID}


def clear_native_measurements():
    OBSERVED.set(None)


def offer_native_measurements(state_sha256, receipts):
    OBSERVED.set((state_sha256, receipts))


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _marker(root, objective):
    return root / "trainer-readiness-uses" / (canonical_sha256(objective) + ".json")



def _erika_leader_shortfall(case, intent, battle, native, lead, measured):
    """Authenticate a one-time, nearby Center price for the intact Erika commitment."""
    if case is None or measured["eligible"] or not measured["legal_competitive_restore"]:
        return False
    diag = lead["diagnostics"]
    hp, maximum, level = (diag[key][0] for key in ("party_hp", "party_max_hp", "party_levels"))
    if (diag["map_id"] != 134 or not 34 <= level <= 37 or diag["party_status"][0] != 0
            or not 0 < hp * 5 <= maximum * 4 or not measured["shared_pool_shortfall"]):
        return False
    if (native["opponent_id"], native["trainer_set"]) != (237, 1) or [
            (m["internal_species"], m["level"]) for m in native["party"]] != [(190, 29), (30, 24), (187, 29)]:
        return False
    quotes = {group["roster_members"]: group for group in measured["groups"]
              if set(group["defense_types"]) == {"grass", "poison"}}
    pressured = quotes.get(2)
    if pressured is None or pressured["incoming_type_margin"] < 2 or not pressured["preferred_slots"]:
        return False
    slots = pressured["preferred_slots"]
    if ([diag["party_moves"][0][slot-1] for slot in slots] != [91]
            or not 1 <= pressured["pp"] <= 4 or pressured["max_pp"] < 10):
        return False
    if battle.estimated_effort > 0.05 or battle.estimated_risk > 0.25:
        return False
    plan = _read(case / "PLAN.json")
    ref = plan.get("fresh_erika_readiness")
    if not isinstance(ref, dict):
        return False
    payload = Path(ref["path"]).read_bytes()
    if sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("The paid Erika restoration scope digest differs")
    scope = json.loads(payload)
    claim = scope.pop("record_sha256")
    if (scope["schema"] != "pokemon.red.fresh-preloss-erika-leader-readiness-scope.v1"
            or scope["fresh_case"] != case.name or scope["training_admission"] is not False
            or scope["paid_closure"]["sha256"] != "b57423b443e27e89d42447a668cc64672b745fcbbadbdfe85d7fac010f8eba21"
            or canonical_sha256(scope) != claim):
        raise ValueError("The authenticated preloss Erika restoration scope differs")
    return True


def _native_eligibility(intent, before, proof, battle_index, *, case=None):
    facts = before.facts
    if not (before.safe and facts["input_ready"] and facts["buttons_released"] and facts["battle_state"] == 0):
        return None
    menu = intent["menu"]["menu"]
    candidates = menu["candidates"]
    bindings = intent["private_selection_authority"]["live_bindings"]
    battle, candidate = bindings[battle_index], candidates[battle_index]
    challenge = candidate.get("challenge") or {}
    if not (
        battle["binding_ref"].startswith("pokemon.red:story-battle:")
        and battle["policy"]["kind"] == GoalKind.ADVANCE_STORY.value
        and battle["policy"]["availability"] == candidate["availability"] == "available"
        and challenge.get("combat_required") is True and challenge.get("opposition_known") is True
        and proof["source_sha256"] == before.sha256 == intent["state_sha256"]
        and proof["binding_ref"] == battle["binding_ref"] and proof["policy"] == candidate["matchup"]
        and proof["schema"] == "pokemon.red.private-option-matchup.v1"
        and proof["combat_slots"] == proof["living_combat_slots"] == [1]
    ):
        return None
    roots = facts["combat_specimen_refs"]
    combat = [role for role in proof["roles"] if role["purpose"] == "combat"]
    if len(roots) != 1 or combat != [dict(specimen_ref=roots[0], slot=1, purpose="combat")]:
        return None
    diag = facts["diagnostics"]
    objective = proof["contract"]["objective_id"]
    lead = proof["observed_party"][0]
    quoted = proof["quote"]
    species, hp, max_hp, status, moves, pp, max_pp, packed = [
        diag[field][0] for field in ("party_species_ids", "party_hp", "party_max_hp", "party_status",
                                     "party_moves", "party_pp_current", "party_pp_maximum", "party_pp_encoded")
    ]
    if not (
        diag["input_ready"] and diag["battle_state"] == 0
        and proof["contract"]["map_id"] == diag["map_id"]
        and intent["private_story_contexts"][battle_index]["objective_ref"] == objective
        and (lead["species_id"], lead["hp"], lead["max_hp"]) == (species, hp, max_hp)
        and lead["slot"] == 1 and (lead["status"] == "healthy") == (status == 0)
        and list(proof["raw_party_moves"][0]) == list(moves)
        and list(proof["packed_party_pp"][0]) == list(packed)
        and canonical_sha256(quoted) == proof["quote_sha256"]
        and list(proof["contract"]["trainer_identity"]) == [
            quoted["opponent_id"], quoted["opponent_id"] - 200, quoted["trainer_set"]]
        and proof["contract"]["victory_money"] == quoted["expected_victory_money"]
        and len(moves) == len(pp) == len(max_pp) == len(packed) == 4
        and all((x & 63) == y for x, y in zip(packed, pp, strict=True))
    ):
        return None
    restoration = [
        (i, b) for i, b in enumerate(bindings)
        if b["policy"]["kind"] == GoalKind.RESTORE_TEAM.value
        and b["binding_ref"].startswith("pokemon.red:routed-restoration:")
        and b["policy"]["availability"] == candidates[i]["availability"] == "available"
    ]
    if len(restoration) != 1:
        return None
    index, restore_binding = restoration[0]
    restore = RecoveryQuote(
        restore_binding["binding_ref"], restore_binding["policy"]["estimated_effort"],
        restore_binding["policy"]["estimated_risk"])
    roster = TrainerPartyQuote(**(quoted | {"party": tuple(TrainerPartyMember(**x) for x in quoted["party"])}))
    slots = tuple(
        LeadMove(slot, move, remaining, maximum, remaining > 0,
                 remaining > 0 and red_battle_move_is_refreshable_model_supported(move, catalog=RED_BATTLE_CATALOG))
        for slot, (move, remaining, maximum) in enumerate(zip(moves, pp, max_pp, strict=True), 1)
    )
    coverage = project_type_coverage(slots, roster, RED_BATTLE_CATALOG)
    result = readiness(RED_BATTLE_CATALOG, coverage, species, hp, max_hp, status, restore, battle["policy"],
                       field_ready=True, lead_verified=True, roster_known=True)
    if objective == "defeat_erika" and _erika_leader_shortfall(case, intent, restore, quoted, facts, result):
        result = result | dict(eligible=True, signal="settled_erika_leader_type_and_refillable_dig_shortfall",
                               reason="qualified_preleader_existing_native_center")
    return dict(objective=objective, restore_index=index, restore_binding=restore.binding_ref,
                readiness=result, lead=dict(hp=hp, max_hp=max_hp, status=status, moves=moves, pp=pp, max_pp=max_pp))


def _branch_verified(step, intent, committed):
    from .red_sequence_receipts import recorded_story_branch_continuation

    return recorded_story_branch_continuation(step, _read(step.parent/"plan.json"), intent, committed)


def choose(step, choice, before, record, *, deterministic):
    observed = OBSERVED.get()
    clear_native_measurements()
    if not (
        len(step.parents) > 4 and step.parents[4].name == CASE
        and deterministic and observed and observed[0] == before.sha256
        and isinstance(choice, RedLiveOptionChoice)
        and choice.mode is RedLiveOptionSelectionMode.MODEL_EXPLORATION
        and choice.selected_binding.kind is GoalKind.ADVANCE_STORY
    ):
        return choice
    proof = observed[1].get(choice.selected_binding.binding_ref)
    if not proof:
        return choice
    intent_path, branch_path = step/"intent.json", step/"story-branch-private.json"
    intent, committed = _read(intent_path), choice.public_dict()
    if choice.options.public_dict() != intent["menu"]:
        return choice
    try:
        result = _native_eligibility(intent, before, proof, choice.selected_candidate_index, case=step.parents[4])
        if not result or not result["readiness"]["eligible"] or not _branch_verified(step, intent, committed):
            return choice
    except (TypeError, ValueError, KeyError, IndexError, OSError):
        return choice
    available = list(choice.options.menu.available_indices)
    index = result["restore_index"]
    if index not in available or choice.options.binding(index).binding_ref != result["restore_binding"]:
        return choice
    marker = _marker(step.parents[4], result["objective"])
    if marker.exists():
        return choice
    width = len(choice.options.menu.candidates)
    replacement = ReadinessChoice(choice.options, index, RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
        (None,) * width, tuple(float(i == index) for i in range(width)), choice.seed, intent["model_sha256"])
    doc = dict(schema="pokemon.red.native-trainer-readiness-use.v1", state_sha256=before.sha256,
               intent_sha256=_digest(intent_path), branch_sha256=_digest(branch_path),
               available=available, committed=committed, parent=_read(branch_path)["parent_choice"],
               matchup=proof, assessment=result, declared_choice=replacement.public_dict())
    marker.parent.mkdir(exist_ok=True)
    record(step/RECEIPT, doc)
    record(marker, dict(step=step.relative_to(step.parents[4]).as_posix(),
                        receipt_sha256=_digest(step/RECEIPT)))
    return replacement


def verify_executed(step, intent, decision, execution):
    """Recompute eligibility and authenticate the existing native restore binding."""
    doc = _read(step/RECEIPT)
    before_doc = _read(step/"before.json")
    state = _digest(step/"before.state")
    before = SimpleNamespace(sha256=state, safe=before_doc["safe"], facts=before_doc["facts"])
    committed = doc["committed"]
    result = _native_eligibility(intent, before, doc["matchup"], committed["selected_candidate_index"], case=step.parents[4])
    branch = _read(step/"story-branch-private.json")
    available = [i for i, c in enumerate(intent["menu"]["menu"]["candidates"]) if c["availability"] == "available"]
    width = len(intent["menu"]["menu"]["candidates"])
    if result is None or not result["readiness"]["eligible"]:
        raise ValueError("The native readiness condition no longer verifies")
    index = result["restore_index"]
    expected = committed | dict(
        mode="declared_paid_option", selected_candidate_index=index, selected_option_kind="restore",
        scores=[None] * width, probabilities=[float(i == index) for i in range(width)], policy_id=POLICY_ID,
        model_sha256=intent["model_sha256"], selection_authority="declared_paid_option", training_admission=False,
    )
    root = step.parents[4]
    if not (
        root.name == CASE and state == before_doc["state_sha256"] == doc["state_sha256"]
        and doc["intent_sha256"] == _digest(step/"intent.json") and _read(step/"intent.json") == intent
        and doc["branch_sha256"] == _digest(step/"story-branch-private.json")
        and branch["parent_choice"] == doc["parent"] and _branch_verified(step, intent, committed)
        and doc["assessment"] == result and doc["available"] == available and index in available
        and decision == doc["declared_choice"] == expected
        and _read(_marker(root, result["objective"])) == {
            "step": step.relative_to(root).as_posix(), "receipt_sha256": _digest(step/RECEIPT)}
        and execution == dict(state_sha256=state, menu_sha256=intent["menu"]["menu_sha256"],
                              selected_binding_ref=result["restore_binding"], selected_kind="restore_team")
    ):
        raise ValueError("The declared native Center execution differs")
    return committed


def observe_outcome(step, outcome, record):
    if not (step/RECEIPT).is_file():
        return
    detail = outcome.get("evidence") or {}
    old = outcome["before"]["diagnostics"]
    new = outcome["after"]["diagnostics"]
    charged = outcome.get("observed_cost") or {}
    valid = (outcome.get("verification") == "succeeded" and detail.get("mechanic") == "routed_restoration"
             and (detail.get("restoration") or {}).get("whole_party_restore") is True
             and old["party_moves"] == new["party_moves"] and old["party_species_ids"] == new["party_species_ids"]
             and new["party_hp"] == new["party_max_hp"] and new["party_pp_current"] == new["party_pp_maximum"]
             and all(status == 0 for status in new["party_status"])
             and (new["party_hp"], new["party_pp_current"], new["party_status"])
                 != (old["party_hp"], old["party_pp_current"], old["party_status"]))
    record(step/RESULT, dict(
        schema="pokemon.red.native-trainer-readiness-restoration.v1", full_refill_verified=valid,
        receipt_sha256=_digest(step/RECEIPT), outcome_sha256=_digest(step/"outcome.json"),
        charged=charged, ordinary_future_choices=True, further_override_for_objective=False))


# Additional same-boundary risk pricing over the ordinary frozen choice.
from pathlib import Path

_PRIOR_CHOOSE = choose
_PRIOR_VERIFY = verify_executed
_STATUS_SCHEMA = "pokemon.red.native-status-rank-use.v1"
_STATUS_SCOPE = "fresh_verified_celadon_koga_status"
_STATUS_OBJECTIVES = {"defeat_erika", "defeat_koga"}
_KOGA_LEADER_PP_SCOPE = "fresh_verified_koga_leader_pp"
_KOGA_HEALTHY_LOW_HP_PP_SCOPE = "fresh_koga_healthy_low_hp_pp"


def _status_scope(case):
    plan = _read(case / "PLAN.json")
    ref = plan.get(_STATUS_SCOPE)
    if ref is None:
        return None
    native = Path(ref["path"]).read_bytes()
    if sha256(native).hexdigest() != ref["sha256"]:
        raise ValueError("Native readiness scope binding differs")
    scope = json.loads(native)
    checksum = scope.pop("record_sha256")
    if (canonical_sha256(scope) != checksum or scope["case"] != case.name
            or scope["risk_debit"] != 4.0 or set(scope["physically_measured_arms"]) != _STATUS_OBJECTIVES):
        raise ValueError("Native readiness scope changed")
    return scope


def _status_marker(case, objective, late_koga_pp=False):
    key = "defeat_koga_healthy_depleted_dig" if late_koga_pp else objective
    return case / "native-status-rank-uses" / (canonical_sha256(key) + ".json")


def _koga_leader_pp_scope(case, status_scope):
    ref = _read(case / "PLAN.json").get(_KOGA_LEADER_PP_SCOPE)
    if ref is None:
        return False
    payload = Path(ref["path"]).read_bytes()
    if sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("The physically measured Koga lead scope differs")
    document = json.loads(payload)
    checksum = document.pop("record_sha256")
    if (canonical_sha256(document) != checksum or document["case"] != case.name
            or document["schema"] != "pokemon.red.fresh-koga-leader-healthy-pp-scope.v1"
            or document["rank_debit"] != status_scope["risk_debit"] or document["training_admission"] is not False):
        raise ValueError("Genuine Koga lead comparison scope changed")
    return True


def _koga_healthy_low_hp_pp_scope(case, status_scope):
    """Require an explicit experimental scope for the unmeasured Koga HP range."""
    ref = _read(case / "PLAN.json").get(_KOGA_HEALTHY_LOW_HP_PP_SCOPE)
    if ref is None:
        return False
    payload = Path(ref["path"]).read_bytes()
    if sha256(payload).hexdigest() != ref["sha256"]:
        raise ValueError("The prospective Koga readiness scope digest differs")
    scope = json.loads(payload)
    checksum = scope.pop("record_sha256")
    if (canonical_sha256(scope) != checksum or scope["case"] != case.name
            or scope["schema"] != "pokemon.red.fresh-koga-healthy-low-hp-dig-scope.v1"
            or scope["rank_debit"] != status_scope["risk_debit"]
            or scope["native_loss_readback"]["sha256"] != "9a2e8f6fdfe2383b6d95ef30dee740e0ccf74452c5a31cec8798b6a975cecdef"
            or scope["training_admission"] is not False):
        raise ValueError("The prospective Koga readiness scope changed")
    return True


def _koga_pp_restore(result):
    return result.get("physically_qualified_koga_leader_pp", False) or result.get(
        "prospective_koga_healthy_low_hp_pp", False
    )


def _status_assessment(step, intent, before, proof, parent):
    """Consider a lawful existing Center only against the currently selected native fight."""
    battle_index = parent["selected_candidate_index"]
    if parent["mode"] != "model_greedy" or parent["menu_sha256"] != intent["menu"]["menu_sha256"]:
        return None
    contexts = intent.get("private_story_contexts")
    if contexts is None:
        return None
    objective = contexts[battle_index]["objective_ref"]
    if objective not in _STATUS_OBJECTIVES:
        return None
    branch_path = step / "story-branch-private.json"
    branch = _read(branch_path) if branch_path.exists() else None
    if branch is not None and (
        branch["parent_choice"] != parent or branch["selected_candidate_index"] != battle_index
        or (branch.get("segment") or {}).get("objective_ref") != objective
    ):
        return None
    result = _native_eligibility(intent, before, proof, battle_index)
    if result is None or not result["readiness"]["legal_competitive_restore"]:
        return None
    lead = result["lead"]
    roster = proof["quote"]
    before_values = intent["menu"]["menu"]["candidates"][battle_index]["readiness"]
    recent = dict(zip(before_values["names"], before_values["values"], strict=True))
    late_koga_pp = False
    healthy_low_hp_pp = False
    if objective == "defeat_erika":
        qualifies = (
            (roster["opponent_id"], roster["trainer_set"]) == (218, 2)
            and [(m["internal_species"], m["level"]) for m in roster["party"]] == [(188, 24), (188, 24)]
            and lead["status"] & 0x40 != 0 and 0 < lead["hp"] * 2 <= lead["max_hp"]
            and recent["recent.suppressed_attack_fraction"] >= .5
        )
    else:
        pp = dict(zip(lead["moves"], lead["pp"], strict=True))
        exact_koga = (
            (roster["opponent_id"], roster["trainer_set"]) == (238, 1)
            and [(m["internal_species"], m["level"]) for m in roster["party"]]
            == [(55, 37), (136, 39), (55, 37), (143, 43)]
        )
        qualifies = (
            exact_koga and lead["status"] & 8 != 0 and 0 < lead["hp"] * 3 <= lead["max_hp"] * 2
            and pp.get(91) == 0 and pp.get(34) in (0, 1, 2, 3)
        )
        late_koga_pp = (
            exact_koga and proof["contract"]["map_id"] == 157 and lead["status"] == 0
            and lead["max_hp"] * 3 <= lead["hp"] * 4
            and pp.get(91) == 0 and pp.get(34) in (1, 2, 3, 4)
            and dict(zip(lead["moves"], lead["max_pp"], strict=True)).get(91, 0) >= 10
        )
        healthy_low_hp_pp = (
            exact_koga and proof["contract"]["map_id"] == 157 and lead["status"] == 0
            and 0 < lead["hp"] * 4 < lead["max_hp"] * 3
            and pp.get(91) == 0 and pp.get(34) in (0, 1, 2, 3)
            and dict(zip(lead["moves"], lead["max_pp"], strict=True)).get(91, 0) >= 10
        )
    if not (qualifies or late_koga_pp or healthy_low_hp_pp):
        return None
    case = step.parents[4]
    scope = _status_scope(case)
    if scope is None:
        return None
    if (late_koga_pp or healthy_low_hp_pp) and not _koga_leader_pp_scope(case, scope):
        return None
    if healthy_low_hp_pp and not _koga_healthy_low_hp_pp_scope(case, scope):
        return None
    debit = scope["risk_debit"]
    normal = list(parent["scores"])
    restore_index = result["restore_index"]
    if normal[restore_index] is None or normal[battle_index] is None:
        return None
    trial = normal.copy()
    trial[battle_index] -= debit
    if trial[battle_index] >= trial[restore_index]:
        return None
    if late_koga_pp:
        result = result | dict(physically_qualified_koga_leader_pp=True)
    if healthy_low_hp_pp:
        result = result | dict(prospective_koga_healthy_low_hp_pp=True)
    return result | dict(ordinary_parent_scores=normal, status_risk_adjusted_scores=trial,
                         sole_combat_debit=debit, ranking_candidates=[restore_index, battle_index],
                         existing_story_commitment=None if branch is None else branch["segment"],
                         exact_roster=roster, original_parent_selected_candidate=battle_index)


def choose(step, choice, before, record, *, deterministic):
    observed = OBSERVED.get()
    if (len(step.parents) <= 4 or step.parents[4].name != CASE or deterministic
            or observed is None or observed[0] != before.sha256
            or not isinstance(choice, RedLiveOptionChoice)
            or choice.mode is not RedLiveOptionSelectionMode.MODEL_GREEDY
            or choice.selected_binding.kind is not GoalKind.ADVANCE_STORY):
        return _PRIOR_CHOOSE(step, choice, before, record, deterministic=deterministic)
    case = step.parents[4]
    proof = observed[1].get(choice.selected_binding.binding_ref)
    objective = choice.selected_binding.story_objective_ref
    if objective not in _STATUS_OBJECTIVES or proof is None:
        return _PRIOR_CHOOSE(step, choice, before, record, deterministic=deterministic)
    path = step / "intent.json"
    intent = _read(path)
    parent = choice.public_dict()
    if choice.options.public_dict() != intent["menu"]:
        return _PRIOR_CHOOSE(step, choice, before, record, deterministic=deterministic)
    result = _status_assessment(step, intent, before, proof, parent)
    if result is None:
        return _PRIOR_CHOOSE(step, choice, before, record, deterministic=deterministic)
    marker = _status_marker(case, objective, _koga_pp_restore(result))
    if marker.exists():
        return _PRIOR_CHOOSE(step, choice, before, record, deterministic=deterministic)
    clear_native_measurements()
    index = result["restore_index"]
    width = len(choice.options.menu.candidates)
    if index not in choice.options.menu.available_indices or choice.options.binding(index).binding_ref != result["restore_binding"]:
        raise ValueError("Status rank did not select the existing native Center")
    replacement = ReadinessChoice(choice.options, index, RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
        (None,) * width, tuple(float(i == index) for i in range(width)), choice.seed, intent["model_sha256"])
    branch = step / "story-branch-private.json"
    receipt = dict(schema=_STATUS_SCHEMA, parent=parent, exact_native_matchup=proof,
                   original_state=before.sha256, intent_sha256=_digest(path),
                   original_branch_sha256=_digest(branch) if branch.exists() else None,
                   assessment=result, declared_choice=replacement.public_dict())
    record(step / RECEIPT, receipt)
    marker.parent.mkdir(exist_ok=True)
    record(marker, dict(step=step.relative_to(case).as_posix(), receipt_sha256=_digest(step / RECEIPT)))
    return replacement


def verify_executed(step, intent, decision, execution):
    doc = _read(step / RECEIPT)
    if doc.get("schema") != _STATUS_SCHEMA:
        return _PRIOR_VERIFY(step, intent, decision, execution)
    before_doc = _read(step / "before.json")
    native = _digest(step / "before.state")
    before = SimpleNamespace(sha256=native, safe=before_doc["safe"], facts=before_doc["facts"])
    parent = doc["parent"]
    branch = step / "story-branch-private.json"
    branch_sha = _digest(branch) if branch.exists() else None
    result = _status_assessment(step, intent, before, doc["exact_native_matchup"], parent)
    if result is None or result != doc["assessment"]:
        raise ValueError("Recorded native status risk does not replay")
    root = step.parents[4]
    index = result["restore_index"]
    width = len(parent["scores"])
    expected = {k: v for k, v in parent.items() if k != "sequence"} | dict(
        mode="declared_paid_option", selected_candidate_index=index, selected_option_kind="restore",
        scores=[None] * width, probabilities=[float(i == index) for i in range(width)],
        policy_id=POLICY_ID, selection_authority="declared_paid_option", training_admission=False)
    if (root.name != CASE or before_doc["state_sha256"] != native or doc["original_state"] != native
            or intent["state_sha256"] != native or _read(step / "intent.json") != intent
            or doc["intent_sha256"] != _digest(step / "intent.json") or doc["original_branch_sha256"] != branch_sha
            or _read(_status_marker(root, result["objective"], _koga_pp_restore(result))) != dict(
                step=step.relative_to(root).as_posix(), receipt_sha256=_digest(step / RECEIPT))
            or doc["declared_choice"] != decision or decision != expected
            or execution != dict(
                state_sha256=native, menu_sha256=intent["menu"]["menu_sha256"],
                selected_binding_ref=result["restore_binding"], selected_kind="restore_team")):
        raise ValueError("The genuine Center execution differs from the existing scored native offer")
    return parent
