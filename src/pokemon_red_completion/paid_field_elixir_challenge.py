"""Exercise the Silph approach once at the same legal Fuchsia/Silph menu."""
from hashlib import sha256
import json
from pathlib import Path

MODE = "declared_paid_option"
POLICY = "paid-primary-silph-before-fuchsia-v1"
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



_PREVIOUS_DECLARED_VERIFY = verify_executed


def verify_executed(step, intent, decision, execution):
    from .fresh_trainer_readiness import POLICY_ID, verify_executed as verify_trainer_readiness

    if decision.get("policy_id") == POLICY_ID:
        return verify_trainer_readiness(step, intent, decision, execution)
    return _PREVIOUS_DECLARED_VERIFY(step, intent, decision, execution)


# Isolated, charged development comparison. Preserve the proposal for replay.
TOWER_POLICY = "starter-native-local-tower-elixir-v1"
TOWER_CASE = "fresh-dec12-primary-starter-under12-tower-pc-r8"
TOWER_RECORD = "early-tower-elixir.json"
_stock_choose, _stock_verify = choose, verify_executed

def _tower_quote(step, intent, proposal):
    if step.parents[4].name != TOWER_CASE or proposal.get("mode") != "model_greedy":
        return None
    state = intent["state_sha256"]
    ref = f"pokemon.red:field-resupply:{state}:82"
    peers = intent.get("private_selection_authority",{}).get("live_bindings",[])
    quoted = [(i, b["policy"]) for i,b in enumerate(peers) if b.get("binding_ref")==ref]
    if len(quoted)!=1:
        return None
    idx,row=quoted[0]
    if row["kind"]!="resupply" or row["availability"]!="available" or row["estimated_effort"]>0.005:
        return None
    if idx==proposal["selected_candidate_index"] or intent["menu"]["menu"]["candidates"][idx]["availability"]!="available":
        return None
    before=read(step/"before.json")
    d=before["facts"]["diagnostics"]
    if (not before["safe"] or state!=before["state_sha256"] or d["map_id"]!=145
            or d["badge_bits"]==255 or len(d["bag_items"])>=19 or {82,73}.intersection(dict(d["bag_items"]))
            or "rescue_fuji" in before["facts"]["completed_objectives"]):
        return None
    return dict(policy=TOWER_POLICY, binding=ref, index=idx, native_before=state, effort=row["estimated_effort"],
                proposal=proposal["selected_candidate_index"], menu=proposal["menu_sha256"], learned=False)

def choose(step, choice, record):
    from .red_live_option_menu import RedLiveOptionChoice,RedLiveOptionSelectionMode
    if (isinstance(choice, RedLiveOptionChoice) and choice.mode is RedLiveOptionSelectionMode.MODEL_GREEDY
            and choice.selected_binding.kind.value=="advance_story" and step.parents[4].name==TOWER_CASE):
        proposal=choice.public_dict()
        q=_tower_quote(step,read(step/"intent.json"),proposal)
        if q:
            i=q["index"]
            if i not in choice.options.menu.available_indices or choice.options.binding(i).binding_ref!=q["binding"]:
                raise ValueError("The current field binding changed")
            pick=RedLiveOptionChoice(choice.options,i,RedLiveOptionSelectionMode.DECLARED_PAID_OPTION,
                 (None,)*len(choice.scores),tuple(float(j==i) for j in range(len(choice.scores))),choice.seed,choice.model_sha256)
            record(step/"unexecuted-model-proposal.json",proposal)
            record(step/TOWER_RECORD,q)
            return pick
    return _stock_choose(step,choice,record)

def verify_executed(step,intent,decision,execution):
    if decision.get("policy_id")!=TOWER_POLICY:
        return _stock_verify(step,intent,decision,execution)
    original=read(step/"unexecuted-model-proposal.json")
    q=_tower_quote(step,intent,original)
    if not q or q!=read(step/TOWER_RECORD):
        raise ValueError("Local supply quote changed")
    expect=dict(original)
    expect.pop("sequence",None)
    expect.pop("resource_authority",None)
    width=len(intent["menu"]["menu"]["candidates"])
    i=q["index"]
    expect.update(mode=MODE,policy_id=TOWER_POLICY,selected_candidate_index=i,selected_option_kind="resupply",
                  probabilities=[float(j==i) for j in range(width)],scores=[None]*width,selection_authority=MODE,training_admission=False)
    if decision!=expect or execution!=dict(state_sha256=q["native_before"],menu_sha256=q["menu"],
                                          selected_binding_ref=q["binding"],selected_kind="resupply"):
        raise ValueError("Unverified early pickup")
    return original
