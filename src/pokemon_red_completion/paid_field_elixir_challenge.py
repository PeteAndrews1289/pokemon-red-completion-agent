"""Exercise the Silph approach once at the same legal Fuchsia/Silph menu."""
from hashlib import sha256
import json
from pathlib import Path

MODE = "declared_paid_option"
POLICY = "fresh-controlled-direct-forest-v1"
REGISTRATION = Path('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/primary-under40-20261201/dec03-sub24/primary-silph-before-fuchsia/PREREGISTRATION.json')
REGISTRATION_SHA = 'c37f387e557f884bb89e1673ac0595539448c64bd0a3f18b429e64f3dce823a6'
RECEIPT = "paid-primary-silph-before-fuchsia.json"


def read(path):
    return json.loads(path.read_bytes())


def receipt(step, intent, proposal):
    if proposal.get("mode") != "model_greedy" or "private_story_contexts" not in intent:
        return None
    record = REGISTRATION.read_bytes()
    if sha256(record).hexdigest() != REGISTRATION_SHA:
        raise ValueError("The registered Silph route comparison changed")
    spec = json.loads(record)
    if (
        step.parents[2].name != spec["segment"]
        or step.name != "step-000"
        or intent["state_sha256"] != spec["trigger"]["sha256"]
    ):
        return None
    if (
        proposal["menu_sha256"] != spec["menu_sha256"]
        or proposal["model_sha256"] != spec["model_sha256"]
        or intent["selection_seed"] != spec["selection_seed"]
        or proposal["selected_candidate_index"] != spec["ordinary_index"]
    ):
        return None

    native_bindings = intent["private_selection_authority"]["live_bindings"]
    candidates = intent["menu"]["menu"]["candidates"]
    stories = intent["private_story_contexts"]
    ordinary = spec["ordinary_index"]
    target = spec["replacement_index"]
    if (
        native_bindings[ordinary]["policy"]["kind"] != "advance_story"
        or native_bindings[ordinary]["binding_ref"] != spec["ordinary_binding"]
        or stories[ordinary]["objective_ref"] != "reach_fuchsia"
        or candidates[ordinary]["availability"] != "available"
        or native_bindings[target]["policy"]["kind"] != "advance_story"
        or native_bindings[target]["binding_ref"] != spec["replacement_binding"]
        or stories[target]["objective_ref"] != "liberate_silph"
        or candidates[target]["availability"] != "available"
    ):
        raise ValueError("The retained Silph route does not match the signed field menu")
    before = sha256((step / "before.state").read_bytes()).hexdigest()
    if before != read(step / "before.json")["state_sha256"] or before != intent["state_sha256"]:
        raise ValueError("The Silph route menu does not match its cartridge save")
    return dict(
        registration_sha256=REGISTRATION_SHA, reason=POLICY, state_sha256=before,
        binding_ref=native_bindings[target]["binding_ref"], kind="advance_story",
        public_kind=candidates[target]["features"]["kind"], selected_index=target,
        ordinary_index=ordinary, menu_sha256=proposal["menu_sha256"], training_admission=False,
    )


def choose(step, choice, record):
    from .red_live_option_menu import RedLiveOptionChoice, RedLiveOptionSelectionMode

    if not isinstance(choice, RedLiveOptionChoice) or choice.selected_binding.kind.value != "advance_story":
        return choice
    proposal = choice.public_dict()
    selected = receipt(step, read(step / "intent.json"), proposal)
    if selected is None:
        return choice
    index = selected["selected_index"]
    if choice.options.binding(index).binding_ref != selected["binding_ref"]:
        raise ValueError("The selected Silph approach binding differs")
    record(step / "unexecuted-model-proposal.json", proposal)
    record(step / RECEIPT, selected)
    return RedLiveOptionChoice(
        choice.options, index, RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
        (None,) * len(choice.scores), tuple(float(i == index) for i in range(len(choice.scores))),
        choice.seed, choice.model_sha256,
    )


def verify_executed(step, intent, decision, execution):
    original = read(step / "unexecuted-model-proposal.json")
    selected = receipt(step, intent, original)
    if selected is None or selected != read(step / RECEIPT):
        raise ValueError("The declared Silph choice failed receipt replay")
    count = len(intent["menu"]["menu"]["candidates"])
    index = selected["selected_index"]
    public = dict(original)
    public.pop("sequence", None)
    public.pop("resource_authority", None)
    public.update(
        mode=MODE, policy_id=POLICY, selected_candidate_index=index,
        selected_option_kind=selected["public_kind"], probabilities=[float(i == index) for i in range(count)],
        scores=[None] * count, selection_authority=MODE, training_admission=False,
    )
    if decision != public or execution != {
        "state_sha256": intent["state_sha256"], "menu_sha256": decision["menu_sha256"],
        "selected_binding_ref": selected["binding_ref"], "selected_kind": selected["kind"],
    }:
        raise ValueError("A different native route executed")
    return original


# This private fresh arm uses the existing declared-mode verifier and policy ABI.
from hashlib import sha256
from pathlib import Path
from .starter_only_runtime import starter_ref
from .provenance import canonical_sha256

FOREST_SCOPE = Path('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/host-recovery-20261203-native/case-workspaces/dec07-record-slowbro-d12-tactical/dec11-early-elective-course-controlled-comparison/CONTROLLED-FRESH-DECLARATION.json')
FOREST_SCOPE_SHA = '299125add043d14b5b9874fb97dc416b83fb93bf4ef1b79f30b36d99a480766c'
FOREST_RECEIPT = "declared-fresh-forest-direct.json"
FOREST_COUNTERFACTUAL = "unexecuted-ordinary-forest-course-choice.json"
FOREST_MARKER = "DECLARED-FRESH-FOREST-DIRECT-USED.json"
FOREST_ENDPOINT = "DIRECT-FOREST-BOULDER-READY.json"
_FOREST_OLD_CHOOSE = choose
_FOREST_OLD_VERIFY = verify_executed


def forest_registration():
    data = FOREST_SCOPE.read_bytes()
    spec = json.loads(data)
    record = spec.pop("record_sha256")
    if (sha256(data).hexdigest() != FOREST_SCOPE_SHA or canonical_sha256(spec) != record
            or spec["schema"] != "pokemon.red.controlled-direct-forest-fresh.v1"
            or spec["training_admission"] or spec["emulator_state_loads"] != 0
            or not spec["sole_declared_action"] or spec["hard_segment_cap"] != 6):
        raise ValueError("The frozen Direct versus Course declaration changed")
    return spec


def _forest_pinned(ref):
    data = Path(ref["path"]).read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("Archived Forest evidence changed")
    return json.loads(data)


def forest_proposal(step, intent, proposal, *, specimen):
    spec = forest_registration()
    root = step.parents[4]
    if root.name != spec["case"] or str(step.relative_to(root)) != spec["target_step"]:
        return None
    plan = read(root / "PLAN.json")
    if (plan["seed"] != spec["seed"] or plan["new_campaign"] is not True
            or not plan.get("controlled_direct_forest") or plan["training_admission"]
            or plan.get("native_battery_recovery") or plan["maximum_state_loads"] != 0
            or plan["forest_direct_treatment"] != dict(path=str(FOREST_SCOPE), sha256=FOREST_SCOPE_SHA)
            or plan["forest_max_segments"] != spec["hard_segment_cap"]):
        raise ValueError("Forest comparison not authorized for this fresh campaign")
    physical = sha256((step / "before.state").read_bytes()).hexdigest()
    before = read(step / "before.json")
    native = intent["private_selection_authority"]["live_bindings"]
    contexts = intent["private_story_contexts"]
    public = intent["menu"]["menu"]["candidates"]
    expected_intent = _forest_pinned(spec["exact_menu"])
    expected_before = _forest_pinned(spec["before"])
    stock_choice = _forest_pinned(spec["stock_choice"])
    # The receipt prefix is rooted in each genuine run's own prior plans.
    # Re-authorize only that administrative digest, checking every model input.
    expected_sequence = expected_intent["sequence_context"]
    sequence = intent["sequence_context"]
    prefix = sequence.get("prefix_sha256")
    if (not isinstance(prefix,str) or len(prefix)!=64 or any(c not in "0123456789abcdef" for c in prefix)
            or canonical_sha256(expected_sequence)!=stock_choice["sequence"]["context_sha256"]
            or canonical_sha256(sequence)!=proposal.get("sequence",{}).get("context_sha256")
            or {k:v for k,v in sequence.items() if k!="prefix_sha256"}
               != {k:v for k,v in expected_sequence.items() if k!="prefix_sha256"}):
        return None
    current_stock_choice=dict(stock_choice,sequence=dict(stock_choice["sequence"],context_sha256=canonical_sha256(sequence)))
    if (physical != spec["state"]["sha256"] or before != expected_before
            or not before["safe"] or not before["facts"]["input_ready"] or not before["facts"]["buttons_released"]
            or before["facts"]["battle_state"] != 0
            or before["facts"]["combat_specimen_refs"] != [specimen] or specimen != spec["combat_specimen"]
            or intent["state_sha256"] != physical or intent["menu"] != expected_intent["menu"]
            or contexts != expected_intent["private_story_contexts"]
            or native != expected_intent["private_selection_authority"]["live_bindings"]
            or intent["selection_seed"] != expected_intent["selection_seed"]
            or proposal != current_stock_choice or proposal["model_sha256"] != spec["frozen_sequence_policy_sha256"]):
        return None
    target, ordinary = spec["direct_index"], spec["ordinary_index"]
    binding = native[target]
    if (contexts[target] != spec["direct"] or contexts[ordinary] != spec["stock_course"]
            or binding["binding_ref"] != spec["direct"]["binding_ref"]
            or binding["policy"]["kind"] != "advance_story"
            or public[target]["availability"] != "available"
            or public[target]["challenge"]["combat_required"] is not False
            or public[target]["story_unit"]["mode"] != "movement"):
        return None
    return dict(registration=FOREST_SCOPE_SHA,source_state_sha256=physical,menu_sha256=proposal["menu_sha256"],
                binding_ref=binding["binding_ref"],ordinary_binding_ref=contexts[ordinary]["binding_ref"],
                direct_index=target,ordinary_index=ordinary,ordinary_scores=proposal["scores"],
                public_kind=public[target]["features"]["kind"],kind="advance_story",
                specimen_ref=specimen,training_admission=False)


def choose(step, choice, record):
    from .red_live_option_menu import RedLiveOptionChoice, RedLiveOptionSelectionMode
    root=step.parents[4]
    spec=forest_registration()
    if root.name != spec["case"] or str(step.relative_to(root)) != spec["target_step"]:
        return _FOREST_OLD_CHOOSE(step, choice, record)
    if not isinstance(choice, RedLiveOptionChoice):
        raise ValueError("The signed Forest comparison did not receive the ordinary choice")
    ordinary = choice.public_dict()
    expected = forest_proposal(step, read(step/"intent.json"), ordinary, specimen=starter_ref())
    if expected is None or choice.options.binding(expected["direct_index"]).binding_ref != expected["binding_ref"]:
        raise ValueError("The signed Forest opening, menu or learned choice diverged before input")
    with (root/FOREST_MARKER).open("x",encoding="utf-8") as stream:
        json.dump(dict(step=spec["target_step"],receipt_sha256=canonical_sha256(expected)),stream,sort_keys=True)
    record(step/FOREST_COUNTERFACTUAL,ordinary)
    record(step/FOREST_RECEIPT,expected)
    index=expected["direct_index"]
    return RedLiveOptionChoice(choice.options,index,RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
        (None,)*len(choice.scores),tuple(float(i==index) for i in range(len(choice.scores))),choice.seed,choice.model_sha256)


def verify_executed(step, intent, decision, execution):
    if not (step/FOREST_RECEIPT).is_file():
        return _FOREST_OLD_VERIFY(step, intent, decision, execution)
    declaration=read(step/FOREST_RECEIPT)
    ordinary=read(step/FOREST_COUNTERFACTUAL)
    expected=forest_proposal(step,intent,ordinary,specimen=declaration["specimen_ref"])
    marker=read(step.parents[4]/FOREST_MARKER)
    if (expected is None or declaration != expected
            or marker != dict(step=forest_registration()["target_step"],receipt_sha256=canonical_sha256(expected))):
        raise ValueError("The supplied Forest decision failed its exact native receipt")
    index=expected["direct_index"]
    count=len(intent["menu"]["menu"]["candidates"])
    public=dict(ordinary)
    public.pop("sequence",None)
    public.pop("resource_authority",None)
    public.update(mode=MODE,policy_id=POLICY,selected_candidate_index=index,
                  selected_option_kind=expected["public_kind"],scores=[None]*count,
                  probabilities=[float(i==index) for i in range(count)],selection_authority=MODE,training_admission=False)
    if (decision!=public or execution!=dict(state_sha256=intent["state_sha256"],menu_sha256=decision["menu_sha256"],
            selected_binding_ref=expected["binding_ref"],selected_kind="advance_story")):
        raise ValueError("A different action executed under the declared Forest route authority")
    return ordinary


def native_ready_boulder(outcome):
    """Authenticate the common physical milestone, without requiring equal training."""
    prior, after = outcome["before"], outcome["after"]
    evidence=outcome.get("evidence") or {}
    reward=evidence.get("reward") or {}
    battle=evidence.get("battle") or {}
    before_events=bytes.fromhex(prior["movement_event_flags"])
    after_events=bytes.fromhex(after["movement_event_flags"])
    def earned(event, bank):
        return event//8 < len(bank) and bool(bank[event//8] & (1 << event%8))
    return (
        outcome.get("safe_terminal") is True and outcome.get("verification")=="succeeded"
        and not outcome.get("error") and evidence.get("objective")=="defeat_brock"
        and evidence.get("objective_completed") is True and battle.get("outcome")=="won"
        and battle.get("field_ready") is True and after.get("input_ready") is True
        and after.get("buttons_released") is True and after["battle_state"]==0
        and after["diagnostics"]["map_id"]==54 and any(after["diagnostics"]["party_hp"])
        and "defeat_brock" in after["completed_objectives"] and reward.get("badge")==1
        and reward.get("item")==234 and reward.get("native_reward_event")==118 and reward.get("native_defeat_event")==119
        and all(not earned(event,before_events) and earned(event,after_events) for event in (118,119))
        and dict(after["diagnostics"]["bag_items"]).get(234,0)==1
        and reward.get("money_delta",0)>0 and after["cash"]-prior["cash"]==reward["money_delta"]
    )


def forest_stop(step, outcome, terminal, record):
    if step.parents[4].name != forest_registration()["case"]:
        return False
    evidence=outcome.get("evidence") or {}
    if evidence.get("objective")!="defeat_brock" or not evidence.get("objective_completed"):
        return False
    if not native_ready_boulder(outcome):
        raise ValueError("Observed Brock consequence lacks verified native reward and ready controls")
    if not terminal.safe or terminal.sha256!=outcome["terminal_state_sha256"]:
        raise ValueError("The terminal after Boulder does not match paid native outcome")
    record(step/FOREST_ENDPOINT,dict(terminal_state_sha256=terminal.sha256,
        outcome_sha256=canonical_sha256(outcome),ready=True,registered=FOREST_SCOPE_SHA,
        board_classification="controlled_fresh_only"))
    return True
