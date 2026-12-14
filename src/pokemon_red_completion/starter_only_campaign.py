"""Run scoped starter-only combat and post-defeat venue selection."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import json

from .starter_only_runtime import bind_observed_starter, starter_only_scope
from .starter_only_workshop import StarterWorkshop, _trainer_completion
from .red_post_battle_strategy import red_battle_aftermath
from .red_player_curriculum import PlayerCurriculumCompletion

_ACTIVE=ContextVar("fresh_starter_experiment",default=None)


@dataclass
class Campaign:
    workshop: StarterWorkshop
    log: object
    runtime: object
    controller: object
    actions: object = None
    recovery: object = None

    def battle_event(self, row):
        self.log.write(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n")
        self.log.flush()

    def record(self,event,data):
        self.battle_event(dict(event=event,schema="pokemon.red.starter-only-campaign.v1",details=data))


@contextmanager
def enter_campaign(reader,ref,root,controller):
    if _ACTIVE.get() is not None:
        raise ValueError("The starter-only campaign is already enrolled")
    with (root/"STARTER-ONLY-EVENTS.jsonl").open("x",encoding="utf-8") as log:
        session=Campaign(StarterWorkshop(ref),log,None,controller)
        token=_ACTIVE.set(session)
        try:
            with starter_only_scope(audit=session.battle_event):
                assert bind_observed_starter(reader)==ref
                session.record("campaign_enrolled",dict(initial_specimen=ref,starter_only=True,
                    official_acceptance=False,simulated_recovery=False,earned_levels_after_verified_faint=3))
                yield session
        finally:
            _ACTIVE.reset(token)


def connect_runtime(runtime,controller):
    active=_ACTIVE.get()
    if active:
        active.runtime=runtime
        active.controller=controller


def preparation_options(provider,runtime,actions,*,record,**kwargs):
    active=_ACTIVE.get()
    if active is None:
        return provider(runtime,actions,record=record,**kwargs)
    kwargs=dict(kwargs,prepare_transport_escort=False)
    starter_bindings=set()
    def reflect(event,detail):
        record(event,detail)
        if event=="ordinary-preparation-venue-choice":
            targets=detail["member_target"]
            if len(targets)==1 and targets[0][0]==active.workshop.starter_ref:
                starter_bindings.add(detail["binding_refs"][detail["selected_index"]])
        if event.startswith("starter-workshop-"):
            active.record(event,detail)
    def venue(runtime,actions,*,record,**selection):
        if active.workshop.target is not None and active.workshop.target.aftermath is None:
            selection=dict(selection,allow_above_reference=False,observed_defeat=None)
        return provider(runtime,actions,record=record,**selection)
    offers=active.workshop.preparation_options(venue,runtime,actions,record=reflect,**kwargs)
    return tuple((binding,facts) for binding,facts in offers if binding.binding_ref in starter_bindings)


def constrain_menu(options,before,step):
    active=_ACTIVE.get()
    if active is None:
        return options
    from .red_player_support import PlayerBudgetStop, RedPlayerSupport
    if isinstance(options,(PlayerBudgetStop,PlayerCurriculumCompletion)):
        return options
    if active.workshop.target is None:
        checkpoint=_native_save_binding(active,before)
        return _support_options(options,checkpoint) if checkpoint is not None else options
    if isinstance(options,PlayerBudgetStop):
        return options
    readiness = options.readiness if isinstance(options,RedPlayerSupport) else next(
        (row.readiness for row in options.menu.candidates if row.readiness is not None),None)
    return active.workshop.protect_menu(options,before.facts,readiness=readiness,record=active.record)


def allowed_field_capture_holdings(observation, capture_species):
    active = _ACTIVE.get()
    if active is None:
        return None
    from .observation import ItemId
    oddish = "pokemon:national:043"
    if oddish in observation.owned_species or (capture_species is not None and oddish not in capture_species):
        return {}
    if active.runtime is None or int(ItemId.HM01_CUT) not in dict(active.runtime.reader.read().bag_items or ()):
        return {}
    return {oddish: 1}


def native_registration_tasks_stop_campaign():
    return _ACTIVE.get() is None


def observe_wild_blackout(active, outcome):
    evidence = (outcome.get("evidence") or {}).get("blackout") or {}
    before, after = outcome.get("before") or {}, outcome.get("after") or {}
    old, new = before.get("diagnostics") or {}, after.get("diagnostics") or {}
    if not (
        outcome.get("selected_kind") == "recover_control"
        and outcome.get("verification") == "succeeded" and outcome.get("safe_terminal") is True
        and evidence.get("blackout_verified") is True and before.get("battle_state") == 1
        and old.get("party_hp") and not any(old["party_hp"])
        and after.get("battle_state") == 0 and after.get("buttons_released") is True
        and after.get("input_ready") is True and new.get("party_hp") == new.get("party_max_hp")
        and new["party_hp"] and all(hp > 0 for hp in new["party_hp"]) and not any(new.get("party_status") or ())
        and type(old.get("player_money")) is int and new.get("player_money") == old["player_money"] // 2
        and evidence.get("cash_before") == old["player_money"] and evidence.get("cash_after") == new["player_money"]
        and evidence.get("destination_map") == new.get("map_id")
        and before.get("completed_objectives") == after.get("completed_objectives")
    ):
        return False
    first, restored = active.workshop._starter(before), active.workshop._starter(after)
    if (first["experience"], first["level"], first["species_id"], tuple(move[0] for move in first["moves"])) != (
        restored["experience"], restored["level"], restored["species_id"], tuple(move[0] for move in restored["moves"])
    ):
        raise ValueError("Wild blackout changed the original starter")
    anchor = outcome["terminal_state_sha256"]
    active.record("starter-wild-blackout-verified", dict(source=anchor, level=restored["level"], evidence=evidence))
    if restored["level"] < 100:
        from .starter_only_workshop import WorkshopTarget
        active.workshop.target = WorkshopTarget(active.workshop.starter_ref, min(100, restored["level"] + 3), anchor,
                                                "native_wild_blackout", restored["experience"], None)
        active.record("starter-workshop-assigned", active.workshop.public_dict())
    return True


def retained_control_trainer_setback(selected, before, terminal, report, verification, execution_error):
    from .goal_manager import GoalKind, GoalDecisionOutcome, GoalFailureReason
    if (_ACTIVE.get() is None or execution_error is not None or report is None or verification is None
            or selected.kind is not GoalKind.RECOVER_CONTROL or not terminal.safe
            or verification.status is not GoalDecisionOutcome.FAILED
            or verification.failure_reason is not GoalFailureReason.RESOURCE_LOST):
        return False
    evidence = report.evidence
    completion = evidence.get("battle") or {}
    return (
        evidence.get("support") == "already_engaged_native_trainer"
        and bool(evidence.get("progress_objective")) and not evidence.get("objective_completed")
        and evidence.get("source_sha256") == before.sha256 and evidence.get("terminal_sha256") == terminal.sha256
        and completion.get("schema") == "pokemon.red.learned-trainer-completion.v1"
        and completion.get("outcome") == "lost" and completion.get("field_ready") is True
        and (completion.get("episode") or {}).get("stop_reason") == "party_defeated"
    )


def observe_outcome(step,outcome):
    active=_ACTIVE.get()
    if active is None:
        return
    if observe_wild_blackout(active, outcome):
        return
    if not outcome.get("ordinary_setback") or not outcome.get("safe_terminal"):
        return
    objective, completion = _trainer_completion(outcome.get("evidence") or {})
    if not objective or not isinstance(completion,dict):
        return
    episode=completion.get("episode") or {}
    if episode.get("stop_reason")!="party_defeated":
        return
    body=json.dumps(episode,sort_keys=True,separators=(",",":")).encode()
    aftermath=red_battle_aftermath(body,expected_sha256=sha256(body).hexdigest())
    active.workshop.observe_trainer_blackout(outcome,aftermath,active.record)


def connect_actions(runtime,actions):
    active=_ACTIVE.get()
    if active:
        active.runtime=runtime
        active.actions=actions
        if active.recovery is not None:
            active.recovery.runtime=runtime
            active.recovery.reader=runtime.reader
            active.recovery.emulator=runtime.emulator
            active.recovery.actions=actions
            active.recovery.controller=active.controller


def read_clock(controller):
    data=controller.save_state_bytes()
    if len(data)!=167677 or data[0]!=15:
        raise ValueError("The authenticated native cartridge clock format differs")
    hours,limited,minutes,seconds,frames=data[133021:133026]
    if limited or minutes>=60 or seconds>=60 or frames>=60:
        raise ValueError("The native cartridge clock has exhausted its supported range")
    return ((hours*60+minutes)*60+seconds)*60+frames


def _support_options(options,binding):
    from .goal_manager import GoalAvailability, GoalOpportunity, GoalKind, GoalUnavailableReason
    from .goal_manager_runtime import GoalBindingSet
    from .red_player_support import RedPlayerSupport
    if isinstance(options,RedPlayerSupport):
        readiness=options.readiness
    else:
        readiness=next((item.readiness for item in options.menu.candidates if item.readiness is not None),None)
    blocked=GoalOpportunity("starter-only-other-control",GoalKind.ADVANCE_STORY,GoalAvailability.UNAVAILABLE,
                            unavailable_reason=GoalUnavailableReason.TEMPORARILY_BLOCKED)
    return RedPlayerSupport(GoalBindingSet((binding.opportunity,blocked),(binding,)),readiness)


def _native_save_binding(active,before):
    from .goal_manager import GoalKind
    from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
    from .starter_only_native_save import NativeSaveRecovery
    health=before.facts.get("diagnostics",{}).get("party_hp") or []
    if len(health)<2 or not any(health[1:]) or not health[0] or active.actions is None or active.runtime is None:
        return None
    if (before.facts.get("battle_state")!=0 or not before.facts.get("buttons_released")
            or not before.facts.get("input_ready") or active.workshop.target is not None):
        return None
    if active.recovery is None:
        active.recovery=NativeSaveRecovery(active.runtime,active.actions,active.controller,
                                          lambda:read_clock(active.controller),active.record)
    state=active.recovery._snapshot()
    current=active.recovery.last_save
    if current is not None and state==current.snapshot:
        return None
    frame=active.controller.frame_count
    used=False

    def execute():
        nonlocal used
        if used or frame!=active.controller.frame_count:
            raise ValueError("Starter-only native SAVE opportunity is stale")
        used=True
        start=active.actions.actions_executed
        anchor=active.recovery.save(starter_ref=active.workshop.starter_ref)
        return GoalExecutionReport(active.actions.actions_executed-start,active.controller.frame_count-frame,
            dict(checkpoint=anchor.digest,native_save=True,starter_only=True))

    def verify(report):
        anchor=active.recovery.last_save
        if (not used or anchor is None or report.evidence["checkpoint"]!=anchor.digest or anchor.snapshot!=state
                or active.recovery._snapshot()!=state):
            raise ValueError("Starter-only native SAVE did not preserve field custody")
        return GoalVerification.succeeded()

    return ExecutableGoalBinding("starter-only-native-save:"+before.sha256,
        GoalKind.RECOVER_CONTROL,1.0,0.0,execute,verify,maximum_cash_debit=0)


def recover_forced_helper(error):
    from .starter_only_runtime import StarterOnlyForcedReplacement
    from .starter_only_workshop import WorkshopTarget
    from .goal_manager_runtime import GoalExecutionReport, GoalVerification
    from .goal_manager import GoalFailureReason

    active=_ACTIVE.get()
    if active is None or active.recovery is None or active.recovery.last_save is None:
        return None
    nested=error
    while nested is not None and not isinstance(nested,StarterOnlyForcedReplacement):
        nested=nested.__cause__ or nested.__context__
    if not isinstance(nested,StarterOnlyForcedReplacement):
        return None
    origin=active.controller.frame_count
    actions=active.actions.actions_executed
    result=active.recovery.reset_forced_helper()
    assert result["verified"] is True
    raw=active.runtime.reader.read()
    if raw.party_levels[0]<100:
        from .red_party import PokemonRedPartyReader
        saved_experience=PokemonRedPartyReader(active.runtime.emulator).read().members[0].experience
        active.workshop.target=WorkshopTarget(specimen_ref=active.workshop.starter_ref,
            level=min(100, raw.party_levels[0] + 3),source_sha256=result["anchor_sha256"],
            trainer_objective="starter_fainted_with_field_helper",
            starting_experience=saved_experience,aftermath=None)
        active.record("starter-workshop-assigned",active.workshop.public_dict())
    evidence=dict(native_starter_faint_recovered=True,strict_native_reset=result,
                  original_guard=type(nested).__name__,trainer_win=False)
    return (GoalExecutionReport(active.actions.actions_executed-actions,
            active.controller.frame_count-origin,evidence),
            GoalVerification.failed(GoalFailureReason.RECOVERY_REQUIRED))

