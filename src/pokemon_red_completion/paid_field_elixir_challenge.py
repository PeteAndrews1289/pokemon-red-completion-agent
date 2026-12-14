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

FOREST_SCOPE = Path('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/host-recovery-20261203-native/case-workspaces/dec07-record-slowbro-d12-tactical/dec11-fresh-starter-misty-readiness-b-v2/DECLARATION.json')
FOREST_SCOPE_SHA = 'b341955aeaa30a09bfcab373d6abd3ecf5bd3834eace6c768b15a529594e3ec5'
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



# Additional declared travel is armed only after the byte-matched opening receipt.
_DIRECT_LEVEL12_OPENING_CHOOSE = choose
_DIRECT_LEVEL12_OPENING_VERIFY = verify_executed
_ROUTE_SHADOW = "unexecuted-frozen-level12-route-choice.json"
_ROUTE_DECISION = "declared-level12-route-choice.json"
_BOUNDED_FIELDS = {
    (50, 7, 4): "reach_pewter",
    (51, 47, 17): "reach_pewter",
    (51, 19, 2): "reach_pewter",
    (47, 7, 4): "reach_pewter",
    (13, 11, 3): "reach_pewter",
    (58, 3, 3): "reach_pewter",
    (2, 35, 18): "defeat_brock",
    (2, 26, 13): "defeat_brock",
    (54, 13, 4): "defeat_brock",
}


def _level12_route(step, intent, ordinary, specimen):
    root = step.parents[4]
    spec = forest_registration()
    physical = sha256((step/"before.state").read_bytes()).hexdigest()
    before = read(step/"before.json")
    facts = before["facts"]
    d = facts["diagnostics"]
    key = (d["map_id"], d["player_y"], d["player_x"])
    hp, max_hp = d["party_hp"], d["party_max_hp"]
    assert root.name == spec["case"] and (root/FOREST_MARKER).is_file()
    if not (
        key in _BOUNDED_FIELDS and before["safe"] and facts["battle_state"]==0
        and facts["buttons_released"] and facts["input_ready"]
        and facts["combat_specimen_refs"]==[specimen]==[spec["combat_specimen"]]
        and d["party_levels"]==[12] and len(hp)==len(max_hp)==1 and 0<hp[0]<=max_hp[0]
        and "defeat_brock" not in facts["completed_objectives"]
        and before["state_sha256"]==intent["state_sha256"]==physical
        and ordinary["model_sha256"]==intent["model_sha256"]==spec["frozen_sequence_policy_sha256"]
        and ordinary["menu_sha256"]==intent["menu"]["menu_sha256"]
    ):
        raise ValueError("Level 12 comparison left its attested ready route scope")
    if key == (50, 7, 4):
        expected = _forest_pinned(spec["exact_south_gate_live_choice"])
        if physical!=spec["exact_south_gate_state"]["sha256"] or intent["menu"]!=expected["menu"]:
            raise ValueError("Previously observed Level 12 Forest entrance did not reproduce")
    contexts = intent["private_story_contexts"]
    bindings = intent["private_selection_authority"]["live_bindings"]
    menu = intent["menu"]["menu"]["candidates"]
    count = len(menu)
    index = ordinary["selected_candidate_index"]
    if not (count==len(contexts)==len(bindings)==len(ordinary["scores"]) and 0<=index<count):
        raise ValueError("Native frozen shadow menu or rank is incomplete")
    if any(b["binding_ref"]!=c["binding_ref"] for b,c in zip(bindings,contexts,strict=True)):
        raise ValueError("A native menu binding changed")
    poison = key==(51,19,2) and d["party_status"]==[8]
    if poison:
        eligible = tuple(i for i,b in enumerate(bindings)
                      if b["policy"]["kind"]=="restore_team" and b["binding_ref"].startswith("pokemon.red:routed-restoration:")
                      and b["policy"]["availability"]==menu[i]["availability"]=="available")
    else:
        eligible = tuple(i for i,b in enumerate(bindings)
                      if contexts[i]["objective_ref"]==_BOUNDED_FIELDS[key] and b["policy"]["kind"]=="advance_story"
                      and b["policy"]["availability"]==menu[i]["availability"]=="available")
    if len(eligible)!=1:
        raise ValueError("Exactly one stock direct story or observed-Poison Nurse binding is required")
    chosen=eligible[0]
    return dict(registration=FOREST_SCOPE_SHA,source_state_sha256=physical,menu_sha256=ordinary["menu_sha256"],
        physical_field=list(key),option_count=count,selected_index=chosen,ordinary_index=index,
        binding_ref=bindings[chosen]["binding_ref"],kind=bindings[chosen]["policy"]["kind"],
        public_kind=menu[chosen]["features"]["kind"],ordinary_scores=ordinary["scores"],specimen_ref=specimen,
        real_poison_Nurse=poison,unchanged_full_ordinary_menu=True,no_battle_override=True)


def choose(step, choice, record):
    from .red_live_option_menu import RedLiveOptionChoice, RedLiveOptionSelectionMode
    root=step.parents[4]
    spec=forest_registration()
    if root.name!=spec["case"] or not (root/FOREST_MARKER).is_file():
        return _DIRECT_LEVEL12_OPENING_CHOOSE(step,choice,record)
    if not isinstance(choice,RedLiveOptionChoice):
        public=choice.public_dict()
        if public.get("selected_kind") not in ("advance_story","recover_control"):
            raise ValueError("A different compulsory support action appeared during the Level 12 comparison")
        record(step/"ordinary-compulsory-level12-binding.json",public)
        return choice
    ordinary=choice.public_dict()
    receipt=_level12_route(step,read(step/"intent.json"),ordinary,starter_ref())
    position=tuple(receipt["physical_field"])
    for f in (root/"runs").glob("segment-*/native/episode/step-*/"+_ROUTE_DECISION):
        if f!=step/_ROUTE_DECISION and tuple(read(f)["physical_field"])==position:
            raise ValueError("The exact native direct route field has already been charged")
    index=receipt["selected_index"]
    if choice.options.binding(index).binding_ref != receipt["binding_ref"]:
        raise ValueError("The frozen shadow and executable binder differ")
    record(step/_ROUTE_SHADOW,ordinary)
    record(step/_ROUTE_DECISION,receipt)
    return RedLiveOptionChoice(choice.options,index,RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
        (None,)*len(choice.scores),tuple(float(i==index) for i in range(len(choice.scores))),choice.seed,choice.model_sha256)


def verify_executed(step,intent,decision,execution):
    if not (step/_ROUTE_DECISION).exists():
        return _DIRECT_LEVEL12_OPENING_VERIFY(step,intent,decision,execution)
    receipt=read(step/_ROUTE_DECISION)
    shadow=read(step/_ROUTE_SHADOW)
    expected=_level12_route(step,intent,shadow,receipt["specimen_ref"])
    if expected!=receipt:
        raise ValueError("The native direct Level 12 receipt differs on replay")
    index,count=receipt["selected_index"],receipt["option_count"]
    result=dict(shadow)
    result.pop("sequence",None)
    result.pop("resource_authority",None)
    result.update(mode=MODE,policy_id=POLICY,selected_candidate_index=index,selected_option_kind=receipt["public_kind"],
        scores=[None]*count,probabilities=[float(i==index) for i in range(count)],selection_authority=MODE,training_admission=False)
    if decision!=result or execution!=dict(state_sha256=intent["state_sha256"],menu_sha256=result["menu_sha256"],
                selected_binding_ref=receipt["binding_ref"],selected_kind=receipt["kind"]):
        raise ValueError("Declared direct route did not execute its unchanged native binding")
    return shadow


def stop_after_direct_level12_faint(step,outcome,terminal,record):
    root=step.parents[4]
    if root.name!=forest_registration()["case"] or not (root/FOREST_MARKER).is_file():
        return False
    evidence=outcome.get("evidence") or {}
    battle=evidence.get("battle") or (evidence.get("phase") or {}).get("battle") or {}
    if battle.get("outcome")!="lost" and not evidence.get("native_starter_faint_recovered"):
        return False
    events=(battle.get("episode") or {}).get("decisions") or []
    last=next((d for d in reversed(events) if (d.get("outcome") or {}).get("player_fainted")),None)
    safe=outcome["after"]
    if not (last and last["state_after"]["active_hp"]==0
            and outcome["verification"]=="failed" and terminal.safe and terminal.sha256==outcome["terminal_state_sha256"]
            and safe["battle_state"]==0 and safe["input_ready"] and safe["buttons_released"]
            and outcome["before"]["combat_specimen_refs"]==[forest_registration()["combat_specimen"]]):
        raise ValueError("The possible first faint lacks native starter and field custody")
    level=last["state_after"]["active_level"]
    record(step/"DIRECT-LEVEL12-FAINT.json",dict(
        terminal_state_sha256=terminal.sha256,outcome_sha256=canonical_sha256(outcome),faint_level=level,
        required_starter_workshop_level=min(100,level+3),starter_specimen=forest_registration()["combat_specimen"],
        within_direct_brock_comparison=True,native_paid_retry_authorized=False))
    return True


# Retire early declared authority at one native, paired Boulder checkpoint.
_LEVEL12_ROUTE_RETIRED = "LEVEL12-ROUTE-RETIRED.json"
_L12_BOUNDED_CHOOSE = choose
_L12_BOUNDED_FAINT = stop_after_direct_level12_faint
_L12_RETIREMENT = None


def _level12_boulder_earned(facts, specimen):
    diagnostics = facts["diagnostics"]
    events = bytes.fromhex(facts["movement_event_flags"])
    return (
        "defeat_brock" in facts["completed_objectives"]
        and bool(diagnostics["badge_bits"] & 1)
        and specimen in facts["combat_specimen_refs"]
        and len(events) > 119 // 8
        and all(events[event // 8] & (1 << event % 8) for event in (118, 119))
    )


def _level12_origin_amended_file(ref):
    return dict(path=str(ref), sha256=sha256(ref.read_bytes()).hexdigest())


def retire_level12_route(root, output, row, context, marker, record):
    """The fresh driver has just released a real paired checkpoint on this native timeline."""
    global _L12_RETIREMENT
    spec = forest_registration()
    if root.name != spec["case"] or _L12_RETIREMENT is not None:
        raise ValueError("Unexpected or duplicate Level 12 route retirement")
    retirement = root / _LEVEL12_ROUTE_RETIRED
    if retirement.exists() or not (root / FOREST_MARKER).is_file():
        raise ValueError("Level 12 route was not uniquely armed on this native opening")
    first = root / spec["target_step"]
    second = first.with_name("step-004")
    if (sha256((first/"before.state").read_bytes()).hexdigest() != spec["state"]["sha256"]
            or sha256((second/"before.state").read_bytes()).hexdigest() != spec["exact_south_gate_state"]["sha256"]
            or read(first/FOREST_RECEIPT)["registration"] != FOREST_SCOPE_SHA
            or read(second/_ROUTE_DECISION)["registration"] != FOREST_SCOPE_SHA):
        raise ValueError("Cannot retire an unverified early native trajectory")

    marker.relative_to(output / "native" / "episode")
    outcome_file = marker.with_name("outcome.json")
    before = marker.with_name("before.state")
    settled = marker.with_name("terminal.state")
    released_state = output / "terminal.state"
    context_file = output / "CONTEXT.json"
    result_file = output / "RESULT.json"
    observed = read(outcome_file)
    boulder = read(marker)
    ready_sha = sha256(released_state.read_bytes()).hexdigest()
    # The producer returns live tuples (including physical coordinates),
    # while its verified checkpoint journals encode sequences as JSON arrays.
    if (canonical_sha256(read(result_file)) != canonical_sha256(row)
            or canonical_sha256(read(context_file)) != canonical_sha256(context)
            or row.get("context_sha256") != sha256(context_file.read_bytes()).hexdigest()
            or row.get("continuation_reason") != "declared_consequence_complete"
            or row.get("paired_context_authenticated") is not True or row.get("field_ready") is not True
            or row.get("released") is not True or row.get("error") or "defeat_brock" not in row["completed"]
            or sha256(before.read_bytes()).hexdigest() != observed["before_state_sha256"]
            or context["state_sha256"] != ready_sha or row["state_sha256"] != ready_sha
            or sha256(settled.read_bytes()).hexdigest() != ready_sha
            or not native_ready_boulder(observed)
            or not _level12_boulder_earned(observed["after"], spec["combat_specimen"])
            or boulder != dict(terminal_state_sha256=ready_sha, outcome_sha256=canonical_sha256(observed),
                                ready=True, registered=FOREST_SCOPE_SHA, board_classification="controlled_fresh_only")):
        raise ValueError("Level 12 route could not retire at the verified native Boulder release")

    payload = dict(schema="pokemon.red.declared-level12-route-retirement.v1", registration=FOREST_SCOPE_SHA,
        combat_specimen=spec["combat_specimen"], case=root.name, retirement_at=str(marker.relative_to(root)),
        first_before=_level12_origin_amended_file(first/"before.state"),
        second_before=_level12_origin_amended_file(second/"before.state"),
        outcome=_level12_origin_amended_file(outcome_file), certificate=_level12_origin_amended_file(marker),
        ready_native=_level12_origin_amended_file(released_state), paired_context=_level12_origin_amended_file(context_file),
        paired_result=_level12_origin_amended_file(result_file), no_subsequent_route_authority=True)
    record(retirement, payload)
    if read(retirement) != payload:
        raise ValueError("Could not seal permanent Level 12 route retirement")
    _L12_RETIREMENT = (root, sha256(retirement.read_bytes()).hexdigest())
    return payload


def level12_route_retired():
    """Only a live authenticated release opens the approved later wild PP rules."""
    if _L12_RETIREMENT is None:
        return False
    root, digest = _L12_RETIREMENT
    if sha256((root/_LEVEL12_ROUTE_RETIRED).read_bytes()).hexdigest() != digest:
        raise ValueError("Level 12 retirement record changed")
    return True


def choose(step, choice, record):
    root = step.parents[4]
    spec = forest_registration()
    if root.name == spec["case"]:
        if level12_route_retired():
            if root != _L12_RETIREMENT[0] or not _level12_boulder_earned(
                    read(step/"before.json")["facts"], spec["combat_specimen"]):
                raise ValueError("The ordinary post-Boulder field lacks the earned campaign milestone")
            return choice
        relative = str(step.relative_to(root))
        if relative < spec["target_step"]:
            return choice
        if relative > spec["target_step"] and not (root/FOREST_MARKER).exists():
            raise ValueError("The exact first Level 12 opening was missed before further input")
    return _L12_BOUNDED_CHOOSE(step, choice, record)


def stop_after_direct_level12_faint(step, outcome, terminal, record):
    if not level12_route_retired():
        return _L12_BOUNDED_FAINT(step, outcome, terminal, record)
    return False


_MISTY_RECHECK_OR_INHERITED_VERIFY = verify_executed

def verify_executed(step, intent, decision, execution):
    from .misty_readiness_recheck import POLICY_ID, verify_executed as verify_misty_readiness
    if decision.get("policy_id") == POLICY_ID:
        return verify_misty_readiness(step, intent, decision, execution)
    return _MISTY_RECHECK_OR_INHERITED_VERIFY(step, intent, decision, execution)
