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


CASE = "fresh-dec11-primary-starter-moon-readiness-cinnabar-strength-slowbro"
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


def _native_eligibility(intent, before, proof, battle_index):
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
        result = _native_eligibility(intent, before, proof, choice.selected_candidate_index)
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
    result = _native_eligibility(intent, before, doc["matchup"], committed["selected_candidate_index"])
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

