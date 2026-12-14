"""Declared fresh route study. The stock model still ranks the complete menu."""
from hashlib import sha256
import json
from pathlib import Path

from .provenance import canonical_sha256
from .starter_only_runtime import starter_ref

MODE = "declared_paid_option"
POLICY = "fresh-controlled-ready-local-strength-v1"
REGISTRATION = Path('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/host-recovery-20261203-native/case-workspaces/dec07-record-slowbro-d12-tactical/dec11-fresh-primary-early-strength-controlled/CONTROLLED-FRESH-DECLARATION.json')
REGISTRATION_SHA = '665bfef98e27d653fe457d90444131489063a024f9c531f6a081727774fc2003'
RECEIPT = "declared-fresh-strength.json"
COUNTERFACTUAL = "unexecuted-ordinary-strength-route-choice.json"
CASE_MARKER = "DECLARED-FRESH-STRENGTH-USED.json"


def read(path):
    return json.loads(path.read_bytes())


def registration():
    data = REGISTRATION.read_bytes()
    if sha256(data).hexdigest() != REGISTRATION_SHA:
        raise ValueError("The controlled fresh Strength declaration changed")
    spec = json.loads(data)
    signature = spec.pop("record_sha256")
    if (canonical_sha256(spec) != signature or spec["schema"] != "pokemon.red.controlled-fresh-local-story-reward.v1"
            or not spec["sole_declared_action"] or spec["native_state_loads"] != 0 or spec["training_admission"]):
        raise ValueError("The controlled fresh Strength declaration is ineligible")
    return spec


def eligible_receipt(step, intent, proposal, *, enrolled_specimen):
    spec = registration()
    root = step.parents[4]
    if root.name != spec["case"]:
        return None
    plan = read(root/"PLAN.json")
    if (plan["seed"] != spec["seed"] or plan["maximum_state_loads"] != 0
            or plan["new_campaign"] is not True or plan.get("ready_strength_scope")
            or plan.get("native_battery_recovery") or not plan["controlled_fresh_strength"]
            or plan["strength_reward_treatment"] != dict(path=str(REGISTRATION),sha256=REGISTRATION_SHA)):
        raise ValueError("The declared route treatment is outside its actual fresh campaign")
    if (proposal.get("mode") != "model_greedy" or proposal.get("model_sha256") != spec["frozen_sequence_policy_sha256"]
            or proposal.get("menu_sha256") != intent.get("menu",{}).get("menu_sha256")):
        return None
    contexts = intent.get("private_story_contexts") or ()
    native = intent["private_selection_authority"]["live_bindings"]
    public = intent["menu"]["menu"]["candidates"]
    proposed = proposal["selected_candidate_index"]
    if len(contexts) != len(native) or len(native) != len(public) or not 0 <= proposed < len(contexts):
        return None
    reward, travel = spec["proven_reward"], spec["competing_destination"]
    if contexts[proposed]["objective_ref"] != travel["objective"]:
        return None
    reward_slots = [i for i,row in enumerate(contexts) if row["objective_ref"] == reward["objective"]]
    if len(reward_slots) != 1:
        return None
    target, = reward_slots

    before = read(step/"before.json")
    physical = sha256((step/"before.state").read_bytes()).hexdigest()
    if before["state_sha256"] != physical or intent["state_sha256"] != physical:
        raise ValueError("The proposed fresh local reward menu has changed physical custody")
    facts = before["facts"]
    diag = facts["diagnostics"]
    field = [diag.get(k) for k in ("map_id","player_x","player_y")]
    if (field != reward["location"] or facts["battle_state"] != 0
            or not facts["buttons_released"] or not facts["input_ready"]):
        return None
    bag = dict(diag["bag_items"])
    party = facts["player_lesson"]["party"]
    starter = party[0] if party else {}
    event = reward["already_earned_event"]
    bits = bytes.fromhex(facts["movement_event_flags"])
    if (starter.get("specimen_ref") != enrolled_specimen or not enrolled_specimen
            or starter.get("status") != "healthy" or starter.get("hp",0) <= 0
            or not any(move == 57 and pp>0 for move,pp in starter["moves"])
            or bag.get(198) != 1 or bag.get(reward["token_item"]) != 1 or bag.get(reward["output_item"])
            or not len(bits)>event//8 or bits[event//8]&(1<<(event%8))
            or reward["objective"] in facts["completed_objectives"]):
        return None
    expected = {
        target:reward["provider_prefix"]+physical,
        proposed:travel["provider_prefix"]+canonical_sha256(dict(travel["route_constructor_args"],source=physical)),
    }
    for index,gate in ((target,reward),(proposed,travel)):
        story=candidates_story_unit(public[index])
        challenge=public[index].get("challenge",{})
        if (native[index]["binding_ref"] != expected[index]
                or contexts[index]["binding_ref"] != expected[index]
                or native[index]["policy"]["kind"] != "advance_story"
                or public[index]["availability"] != "available"
                or challenge.get("combat_required") is not False
                or story != (gate["unit_mode"],gate["requires_further_unit"])):
            return None
    branch_file = step/"story-branch-private.json"
    if branch_file.is_file():
        branch = read(branch_file)
        if (branch["selected_candidate_index"] != proposed
                or branch["parent_choice"] != proposal or branch["head_sha256"] is not None):
            return None
    return dict(registered=REGISTRATION_SHA,reason=POLICY,state_sha256=physical,binding_ref=expected[target],
        kind="advance_story",public_kind=public[target]["features"]["kind"],selected_index=target,
        ordinary_index=proposed,ordinary_binding_ref=expected[proposed],menu_sha256=proposal["menu_sha256"],
        reward_objective=reward["objective"],ordinary_destination=travel["objective"],ready_field=field,
        held_reward_token=reward["token_item"],deferred_reward_item=reward["output_item"],
        original_specimen=enrolled_specimen,ordinary_counterfactual=proposal["scores"],
        paid_reference=spec["paid_reference"],route_quote_is_observational_context_only=True,training_admission=False)


def candidates_story_unit(candidate):
    doc = candidate.get("story_unit") or {}
    return doc.get("mode"),doc.get("requires_further_selected_unit")


def choose(step, choice, record):
    from .red_live_option_menu import RedLiveOptionChoice, RedLiveOptionSelectionMode

    if not isinstance(choice,RedLiveOptionChoice):
        return choice
    root=step.parents[4]
    marker=root/CASE_MARKER
    if marker.is_file():
        return choice
    proposal=choice.public_dict()
    selected=eligible_receipt(step,read(step/"intent.json"),proposal,enrolled_specimen=starter_ref())
    if selected is None:
        return choice
    index=selected["selected_index"]
    if choice.options.binding(index).binding_ref != selected["binding_ref"]:
        raise ValueError("The ready reward executor changed before fresh input")
    with marker.open("x",encoding="utf-8") as stream:
        json.dump(dict(step=str(step.relative_to(root)), receipt_sha256=canonical_sha256(selected)),
                  stream,sort_keys=True)
        stream.write("\n")
    record(step/COUNTERFACTUAL,proposal)
    record(step/RECEIPT,selected)
    return RedLiveOptionChoice(choice.options,index,RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
        (None,)*len(choice.scores),tuple(float(i==index) for i in range(len(choice.scores))),choice.seed,choice.model_sha256)


def verify_executed(step,intent,decision,execution):
    saved=read(step/RECEIPT)
    original=read(step/COUNTERFACTUAL)
    marker=read(step.parents[4]/CASE_MARKER)
    fresh=eligible_receipt(step,intent,original,enrolled_specimen=saved["original_specimen"])
    if (saved != fresh
            or marker != dict(step=str(step.relative_to(step.parents[4])),receipt_sha256=canonical_sha256(saved))):
        raise ValueError("The declared fresh reward failed exact custody and one-choice replay")
    index=saved["selected_index"]
    count=len(intent["menu"]["menu"]["candidates"])
    public=dict(original)
    public.pop("sequence",None)
    public.pop("resource_authority",None)
    public.update(mode=MODE,policy_id=POLICY,selected_candidate_index=index,
                  selected_option_kind=saved["public_kind"],scores=[None]*count,
                  probabilities=[float(i==index) for i in range(count)],
                  selection_authority=MODE,training_admission=False)
    if decision != public or execution != dict(state_sha256=intent["state_sha256"],menu_sha256=decision["menu_sha256"],
                                               selected_binding_ref=saved["binding_ref"],selected_kind=saved["kind"]):
        raise ValueError("A different route executed under the declared fresh reward authority")
    return original



def verified_reward_outcome(outcome):
    """Reproduce the observed physical redemption independently of selector authority."""
    before,after = outcome["before"],outcome["after"]
    reward = (outcome.get("evidence") or {}).get("reward") or {}
    def bits(facts):
        return bytes.fromhex(facts["movement_event_flags"])
    def opened(facts, index):
        data = bits(facts)
        return len(data)>index//8 and bool(data[index//8]&(1<<(index%8)))
    def resources(facts):
        diag=facts["diagnostics"]
        return dict(diag["bag_items"]), [diag[k] for k in ("map_id","player_x","player_y")]
    original_bag,original_field=resources(before)
    new_bag,new_field=resources(after)
    expected_bag=dict(original_bag)
    if expected_bag.pop(64,None)!=1 or expected_bag.get(199):
        return False
    expected_bag[199]=1
    return (outcome.get("verification")=="succeeded" and not outcome.get("error")
            and (outcome.get("evidence") or {}).get("support")=="gold_teeth_exchange"
            and (outcome.get("evidence") or {}).get("objective_completed") is True
            and reward.get("consumed")==64 and reward.get("item")==199
            and {"obtain_strength"}<=set(after["completed_objectives"])
            and not opened(before,569) and all(opened(after,e) for e in (568,569))
            and expected_bag==new_bag and original_field==new_field==[154,3,3]
            and before["cash"]==after["cash"] and before["player_lesson"]["party"]==after["player_lesson"]["party"]
            and after["battle_state"]==0 and after["input_ready"] and after["buttons_released"])
