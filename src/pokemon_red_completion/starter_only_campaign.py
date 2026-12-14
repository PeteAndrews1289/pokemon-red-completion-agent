"""Run scoped starter-only combat and post-defeat venue selection."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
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
    loss_enemy_level: int | None = None
    deferred_native_save_map: int | None = None
    recovered_battle_boundaries: dict = field(default_factory=dict)
    last_workshop_save_xp: int | None = None
    pending_lobby_reset: object = None
    viridian_workout: object = None
    indigo_singleton_enabled: bool = False
    indigo_singleton_rom: bytes | None = None
    indigo_boxed_helper: tuple | None = None
    route22_mansion_workshop: object = None
    bill_progress_quotes: set = field(default_factory=set)

    assigned_league_recovery: dict | None = None
    earned_league_recovery: dict | None = None

    def battle_event(self, row):
        self.log.write(json.dumps(row,sort_keys=True,separators=(",",":"))+"\n")
        self.log.flush()

    def record(self,event,data):
        if event=="starter-workshop-assigned":
            self.earned_league_recovery=None
            self.assigned_league_recovery=None
            if (self.indigo_boxed_helper and data.get("specimen_ref")==self.workshop.starter_ref
                    and data.get("trainer_objective") in ("defeat_lorelei","defeat_bruno","defeat_agatha","defeat_lance","defeat_champion")):
                self.assigned_league_recovery=dict(data)
        if event=="starter-workshop-target-reached":
            assigned=self.assigned_league_recovery
            self.earned_league_recovery=None
            if (assigned and all(data.get(k)==assigned[k] for k in
                    ("specimen_ref","source_sha256","trainer_objective","target_level","starting_experience"))
                    and data["level"]>=assigned["target_level"] and data["hp"]>0
                    and data["experience"]>assigned["starting_experience"]):
                self.earned_league_recovery=dict(data)
            self.assigned_league_recovery=None
        self.battle_event(dict(event=event,schema="pokemon.red.starter-only-campaign.v1",details=data))


@contextmanager
def enter_campaign(reader,ref,root,controller,*,indigo_singleton_rom=None):
    if _ACTIVE.get() is not None:
        raise ValueError("The starter-only campaign is already enrolled")
    with (root/"STARTER-ONLY-EVENTS.jsonl").open("x",encoding="utf-8") as log:
        session=Campaign(StarterWorkshop(ref),log,None,controller,
                         indigo_singleton_enabled=indigo_singleton_rom is not None,
                         indigo_singleton_rom=indigo_singleton_rom)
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
    kwargs=dict(kwargs,prepare_transport_escort=False,prefer_highest_encounter_level=True)
    starter_bindings=set()
    viridian_refs=set()
    active.viridian_workout=None
    def reflect(event,detail):
        record(event,detail)
        if event=="ordinary-preparation-venue-choice":
            targets=detail["member_target"]
            if len(targets)==1 and targets[0][0]==active.workshop.starter_ref:
                binding=detail["binding_refs"][detail["selected_index"]]
                starter_bindings.add(binding)
                chosen=detail["venues"][detail["selected_index"]]
                from .observation import MapId

                short_choice = (
                    chosen["source"] in detail.get("viridian_poison_preflight", {}).get("eligible_shorter_sources", ())
                    and bool(detail["viridian_poison_preflight"]["withheld_unfunded_sources"])
                )
                if ((chosen["map_id"], chosen["home"]) == (MapId.VIRIDIAN_FOREST, MapId.VIRIDIAN_POKECENTER)
                        or short_choice):
                    viridian_refs.add(binding)
        if event.startswith("starter-workshop-"):
            active.record(event,detail)
    def venue(runtime,actions,*,record,**selection):
        if (active.workshop.target is not None and active.workshop.target.aftermath is None
                and not scoped_native_faint_workshop()):
            selection=dict(selection,allow_above_reference=False,observed_defeat=None)
        return provider(runtime,actions,record=record,**selection)
    offers=active.workshop.preparation_options(venue,runtime,actions,record=reflect,**kwargs)
    accepted=tuple((binding,facts) for binding,facts in offers if binding.binding_ref in starter_bindings)
    eligible=viridian_refs & {binding.binding_ref for binding,_ in accepted}
    if eligible and kwargs.get("route") is not None:
        active.viridian_workout=(
            runtime,actions,kwargs["route"],frozenset(eligible),
            sha256(runtime.emulator.save_state_bytes()).hexdigest(),
        )
    return accepted


def constrain_menu(options,before,step):
    active=_ACTIVE.get()
    if active is None:
        return options
    from .red_player_support import PlayerBudgetStop, RedPlayerSupport
    if isinstance(options,(PlayerBudgetStop,PlayerCurriculumCompletion)):
        return options
    if active.workshop.target is None:
        lobby_options = _first_lobby_save_options(active, options, before)
        if lobby_options is not None:
            return lobby_options
        checkpoint=_native_save_binding(active,before)
        if checkpoint is not None:
            return _support_options(options,checkpoint)
        from .starter_viridian_precourse_stock import stock_peer

        peer=stock_peer(options,active)
        if peer is not None:
            return peer
        from .starter_bill_restore import prefer_progress
        return prefer_progress(active,options,before)
    if isinstance(options,PlayerBudgetStop):
        return options
    readiness = options.readiness if isinstance(options,RedPlayerSupport) else next(
        (row.readiness for row in options.menu.candidates if row.readiness is not None),None)
    from .observation import MapId
    raw=active.runtime.reader.read()
    if (scoped_native_faint_workshop()
            and raw.map_id in {int(value) for name,value in MapId.__members__.items() if name.endswith("POKECENTER")}):
        from .red_party import PokemonRedPartyReader
        current_xp=PokemonRedPartyReader(active.runtime.emulator).read().members[0].experience
        if (active.last_workshop_save_xp==current_xp and active.recovery is not None
                and active.recovery.last_save is not None):
            current_xp=None
        if current_xp is not None:
            checkpoint=_native_save_binding(active,before,pending_workshop=True)
            if checkpoint is not None:
                return _support_options(options,checkpoint)
    from .red_party_pp import decode_red_party_pp
    starter_pp=decode_red_party_pp(raw.party_moves[0],raw.party_pp[0]).moves
    needs_pp=any(slot.current_pp<slot.maximum_pp for slot in starter_pp)
    protected = active.workshop.protect_menu(options,before.facts,readiness=readiness,
                                             record=active.record,needs_pp=needs_pp)
    from .goal_manager import GoalKind
    if (isinstance(protected,RedPlayerSupport)
            and protected.binding.kind is GoalKind.DEVELOP_TEAM):
        from .starter_viridian_precourse_stock import stock_peer

        peer=stock_peer(options,active,protected=protected)
        if peer is not None:
            return peer
    if active.workshop.target is None:
        lobby_options = _first_lobby_save_options(active, protected, before)
        if lobby_options is not None:
            return lobby_options
    return protected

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


def nested_field_blackout(outcome, starter_ref):
    evidence = outcome.get("evidence") or {}
    course = evidence.get("preparation") or {}
    blackout = course.get("blackout") or {}
    terminal = outcome.get("after") or {}
    raw = terminal.get("diagnostics") or {}
    before = course.get("before") or {}
    after = course.get("after") or {}
    field = terminal.get("player_lesson") or {}
    boundary = outcome.get("terminal_state_sha256")
    cash = blackout.get("cash_before")
    if not (
        outcome.get("selected_kind") == "develop_team"
        and outcome.get("verification") == "failed"
        and outcome.get("failure_reason") == "resource_lost"
        and outcome.get("error") is None
        and outcome.get("ordinary_setback") is True
        and outcome.get("safe_terminal") is True
        and isinstance(boundary, str) and len(boundary) == 64
        and evidence.get("mechanic") == "routed_preparation"
        and evidence.get("support") == "cartridge_route_then_fresh_binding"
        and course.get("status") == "settled_loss"
        and course.get("stop_reason") == "party_defeated"
        and course.get("successful_preparation") is False
        and course.get("learned_recovery") is False
        and course.get("terminal_sha256") == boundary
        and blackout.get("blackout_verified") is True
        and blackout.get("loss_origin") in ("field", "battle")
        and blackout.get("scripted_support") == "native blackout dialogue"
        and type(cash) is int and cash >= 0
        and blackout.get("cash_after") == raw.get("player_money") == cash // 2
        and blackout.get("cash_lost") == cash - cash // 2
        and blackout.get("destination_map") == raw.get("map_id")
        and terminal.get("input_ready") is True
        and terminal.get("buttons_released") is True
        and terminal.get("battle_state") == 0
        and raw.get("party_hp") and raw["party_hp"] == raw.get("party_max_hp")
        and all(hp > 0 for hp in raw["party_hp"])
        and len(raw.get("party_status") or ()) == len(raw["party_hp"])
        and not any(raw["party_status"])
        and raw.get("party_pp_current") == raw.get("party_pp_maximum")
    ):
        return None
    if any(
        entry.get("schema") != "pokemon.red.player-lesson-snapshot.v1"
        or entry.get("in_battle") is not (entry is before and blackout["loss_origin"] == "battle")
        or entry.get("objective_catalog") != field.get("objective_catalog")
        or entry.get("completed_objectives") != terminal.get("completed_objectives")
        for entry in (before, after, field)
    ):
        return None
    old, recovered = before.get("party") or [], after.get("party") or []
    if not old or len(old) != len(recovered) or len(old) != len(raw["party_hp"]):
        return None
    if recovered != field.get("party") or any(mon.get("hp") != 0 for mon in old):
        return None

    def progress(member):
        return (member["specimen_ref"], member["species_id"], member["level"], member["experience"],
                tuple(move[0] for move in member["moves"]))

    if any(progress(a) != progress(b) for a, b in zip(old, recovered, strict=True)):
        return None
    match = [member for member in recovered if member.get("specimen_ref") == starter_ref]
    if len(match) != 1 or (course.get("original_target") or {}).get("specimen_ref") != starter_ref:
        return None
    return match[0], blackout


def _settled_lance_battle(step,episode):
    """Bind a fitted item to one exact battle under the current segment only."""
    if not any(decision.get("kind")=="owned_battle_medicine" and
               (decision.get("medicine") or {}).get("native_use_supplied") is False
               for decision in episode["decisions"]):
        return None
    from pathlib import Path
    from .provenance import canonical_sha256
    step=Path(step).resolve(strict=True)
    segment=step.parents[2]
    if step.parent.name!="episode" or step.parents[1].name!="native" or not step.name.startswith("step-") or not segment.name.startswith("segment-"):
        raise ValueError("No current step for the fitted Lance item")
    candidates=[]
    for directory in (segment/"league-defeat_lance").glob("battle-*"):
        if directory.resolve(strict=True)!=directory:
            raise ValueError("Unexpected Lance battle alias")
        digest=canonical_sha256(episode)
        endpoint=json.loads((directory/"endpoint.json").read_bytes())
        if endpoint["outcome_sha256"]!=digest:
            continue
        if (canonical_sha256(json.loads((directory/"outcome.json").read_bytes()))!=digest
                or sha256((directory/"final.state").read_bytes()).hexdigest()!=endpoint["final_state_sha256"]
                or endpoint["actor_returned_win"] is not False or episode.get("battle_won") is not False):
            raise ValueError("Lance loss evidence changed")
        candidates.append(directory)
    if len(candidates)!=1:
        raise ValueError("Need exactly one same-segment fitted Lance loss")
    return candidates[0]


def observe_field_blackout(active, outcome):
    """A recovery entirely outside battle must still open a starter workshop."""
    evidence = (outcome.get("evidence") or {}).get("blackout") or {}
    before, after = outcome.get("before") or {}, outcome.get("after") or {}
    if (outcome.get("selected_kind") != "recover_control" or before.get("battle_state") != 0
            or evidence.get("loss_origin") != "field"):
        return False
    if outcome.get("verification") != "succeeded" or outcome.get("safe_terminal") is not True:
        raise ValueError("Unsettled field blackout")
    old, new = before.get("diagnostics") or {}, after.get("diagnostics") or {}
    first, restored = active.workshop._starter(before), active.workshop._starter(after)
    anchor = outcome.get("terminal_state_sha256")
    cash = old.get("player_money")
    if not (
        outcome.get("error") is None and evidence.get("blackout_verified") is True
        and evidence.get("scripted_support") == "native blackout dialogue"
        and isinstance(anchor, str) and len(anchor) == 64 and all(x in "0123456789abcdef" for x in anchor)
        and before.get("buttons_released") is True and before.get("input_ready") is False
        and old.get("party_hp") and not any(old["party_hp"]) and first.get("hp") == 0
        and after.get("battle_state") == 0 and after.get("buttons_released") is True
        and after.get("input_ready") is True and new.get("party_hp") == new.get("party_max_hp")
        and new["party_hp"] and all(hp > 0 for hp in new["party_hp"]) and not any(new.get("party_status") or ())
        and restored["hp"] == restored["max_hp"] > 0
        and old.get("party_species_ids") == new.get("party_species_ids")
        and old.get("party_levels") == new.get("party_levels")
        and type(cash) is int and cash >= 0 and new.get("player_money") == cash // 2
        and evidence.get("cash_before") == cash and evidence.get("cash_after") == cash // 2
        and evidence.get("cash_lost") == cash - cash // 2
        and evidence.get("destination_map") == new["map_id"]
        and before.get("completed_objectives") == after.get("completed_objectives")
        and all(first[k] == restored[k] for k in ("experience","level","species_id","max_hp","specimen_ref"))
        and [m[0] for m in first["moves"]] == [m[0] for m in restored["moves"]]
    ):
        raise ValueError("Inconsistent field blackout")
    current = active.workshop.target
    if current and current.source_sha256 == anchor:
        return True
    if restored["level"] > 97:
        raise ValueError("Cannot earn three more levels after field faint")
    from .starter_only_workshop import WorkshopTarget
    target = max(current.level if current else 0, restored["level"] + 3)
    active.record("starter_blackout_pending", dict(starter_hp=0,map_id=old["map_id"],anchor_sha256=anchor,
                  field=True,starter_level=first["level"],source=outcome["before_state_sha256"]))
    active.record("starter-field-blackout-verified", dict(source=anchor,level=restored["level"],evidence=evidence))
    active.loss_enemy_level = None
    active.workshop.target = WorkshopTarget(active.workshop.starter_ref, target, anchor,
                                           "native_wild_blackout", restored["experience"], None)
    active.record("starter-workshop-assigned", active.workshop.public_dict())
    return True


def observe_outcome(step,outcome):
    active=_ACTIVE.get()
    if active is None:
        return
    if (outcome.get("evidence") or {}).get("native_prerequisite")=="defeat_lorelei":
        active.earned_league_recovery=None
    settled=nested_field_blackout(outcome,active.workshop.starter_ref)
    if settled is not None:
        restored,evidence=settled
        anchor=outcome["terminal_state_sha256"]
        current=active.workshop.target
        if current is not None and current.source_sha256==anchor:
            return
        active.record("starter-wild-blackout-verified",dict(source=anchor,level=restored["level"],evidence=evidence))
        active.loss_enemy_level=None
        if restored["level"]<100:
            from .starter_only_workshop import WorkshopTarget
            target=max(current.level if current else 0,min(100,restored["level"]+3))
            active.workshop.target=WorkshopTarget(active.workshop.starter_ref,target,anchor,
                "native_wild_blackout",restored["experience"],None)
            active.record("starter-workshop-assigned",active.workshop.public_dict())
        return
    if observe_field_blackout(active, outcome):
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
    aftermath=red_battle_aftermath(body,expected_sha256=sha256(body).hexdigest(),fitted_receipt_directory=_settled_lance_battle(step,episode))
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


def _paid_menu_support(active, before, refs, available):
    """Only optional training after a verified earned League recovery."""
    from .fresh_indigo_singleton import singleton_lobby_save_eligible
    from .red_party import PokemonRedPartyReader
    from .red_party_pp import decode_red_party_pp
    proof=active.earned_league_recovery
    if (not proof or active.workshop.target is not None or not active.indigo_singleton_enabled
            or not active.indigo_boxed_helper or proof["specimen_ref"] != active.workshop.starter_ref
            or not any(refs[i].startswith("league-model-choice:") for i in available)
            or not singleton_lobby_save_eligible(active,before)):
        return ()
    raw=active.runtime.reader.read()
    if (raw.party_hp!=raw.party_max_hp or raw.party_status!=(0,) or raw.party_levels[0]<proof["target_level"]
            or PokemonRedPartyReader(active.runtime.emulator).read().members[0].experience<proof["experience"]
            or any(m.current_pp!=m.maximum_pp for m in decode_red_party_pp(raw.party_moves[0],raw.party_pp[0]).moves)):
        return ()
    removed=tuple(i for i in available if refs[i].startswith("pokemon.red:member-preparation:"))
    if len(available)-len(removed)<2:
        return ()
    return removed


def _after_recovery_options(active,options,before):
    from .red_live_option_menu import RedLiveOptionSet
    from dataclasses import replace
    if not isinstance(options,RedLiveOptionSet):
        return options
    refs=tuple(b.binding_ref for b in options.bindings)
    removed=_paid_menu_support(active,before,refs,options.menu.available_indices)
    if not removed:
        return options
    if any(options.menu.candidates[i].features.kind.value!="develop"
            or options.menu.candidates[i].level_workload is None for i in removed):
        return options
    kept=tuple(i for i in range(len(refs)) if i not in removed)
    menu=replace(options.menu,candidates=tuple(options.menu.candidates[i] for i in kept))
    bindings=tuple(options.bindings[i] for i in kept)
    narrowed=replace(options,menu=menu,bindings=bindings,
        ordinary_binding_refs=options.ordinary_binding_refs.intersection(refs[i] for i in kept))
    active.record("paid-indigo-optional-develop-withheld",dict(
        state=before.sha256,earned=active.earned_league_recovery,
        removed=[refs[i] for i in removed],remaining=[refs[i] for i in kept]))
    return narrowed

def _first_lobby_save_options(active, options, before):
    from .starter_only_indigo_lobby_save import (
        is_first_lobby_league_menu, lobby_anchor_matches_current_field,
    )
    from .starter_only_native_save import SaveRecoveryError

    if not is_first_lobby_league_menu(options, before, active):
        return None
    if active.indigo_singleton_enabled:
        from .fresh_indigo_singleton import candidate

        handoff = candidate(active, before)
        if handoff is not None:
            return _support_options(options, handoff)
    if lobby_anchor_matches_current_field(active):
        return _after_recovery_options(active, options, before)
    checkpoint = _native_save_binding(active, before, require_lobby_anchor=True)
    if checkpoint is None:
        raise SaveRecoveryError("League entry requires a verified native Indigo Lobby SAVE")
    return _support_options(options, checkpoint)


def _native_save_binding(active,before,*,pending_workshop=False,require_lobby_anchor=False):
    from .goal_manager import GoalKind
    from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
    from .starter_only_native_save import NativeSaveRecovery, SaveRecoveryError
    diagnostics=before.facts.get("diagnostics",{})
    current_map=diagnostics.get("map_id")
    from .observation import MapId
    if current_map in (MapId.LORELEIS_ROOM,MapId.BRUNOS_ROOM,MapId.AGATHAS_ROOM,
                       MapId.LANCES_ROOM,MapId.CHAMPIONS_ROOM):
        return None
    if active.deferred_native_save_map is not None:
        if current_map==active.deferred_native_save_map and not require_lobby_anchor:
            return None
        if current_map!=active.deferred_native_save_map:
            active.deferred_native_save_map=None
    health=diagnostics.get("party_hp") or []
    singleton = False
    if active.indigo_singleton_enabled and require_lobby_anchor:
        from .fresh_indigo_singleton import singleton_lobby_save_eligible

        singleton = singleton_lobby_save_eligible(active, before)
    if ((not singleton and (len(health)<2 or not any(health[1:]))) or not health
            or not health[0] or active.actions is None or active.runtime is None):
        return None
    if (before.facts.get("battle_state")!=0 or not before.facts.get("buttons_released")
            or not before.facts.get("input_ready") or (active.workshop.target is not None and not pending_workshop)):
        return None
    if active.recovery is None:
        active.recovery=NativeSaveRecovery(active.runtime,active.actions,active.controller,
                                          lambda:read_clock(active.controller),active.record)
    if require_lobby_anchor and (current_map != MapId.INDIGO_PLATEAU_LOBBY
            or not active.recovery._field_ready()
            or sha256(active.runtime.emulator.save_state_bytes()).hexdigest() != before.sha256):
        raise SaveRecoveryError("League entry requires an unchanged ready lobby SAVE opening")
    state=active.recovery._snapshot()
    current=active.recovery.last_save
    if current is not None and state==current.snapshot:
        return None
    if current is not None and not pending_workshop:
        center_maps={value for name,value in MapId.__members__.items()
                     if name.endswith("POKECENTER")} | {MapId.INDIGO_PLATEAU_LOBBY}
        unchanged=all(value==current.snapshot[key] for key,value in state.items() if key!="field")
        since_save=read_clock(active.controller)-current.clock_after_save
        if unchanged and current_map not in center_maps and 0<=since_save<2700:
            active.record("native-save-deferred-unchanged-travel",dict(
                map_id=current_map,anchor_sha256=current.digest,paid_ticks_since_save=since_save))
            return None
    frame=active.controller.frame_count
    used=False

    def execute():
        nonlocal used
        if used or frame!=active.controller.frame_count:
            raise ValueError("Starter-only native SAVE opportunity is stale")
        if require_lobby_anchor and (not active.recovery._field_ready()
                or sha256(active.runtime.emulator.save_state_bytes()).hexdigest() != before.sha256):
            raise SaveRecoveryError("League lobby SAVE opening changed before input")
        used=True
        start=active.actions.actions_executed
        bank=active.recovery._save_bank()
        try:
            anchor=active.recovery.save(starter_ref=active.workshop.starter_ref)
        except SaveRecoveryError:
            if require_lobby_anchor:
                raise
            if (not active.recovery._field_ready() or active.runtime.reader.read_overworld_start_menu_visible()
                    or active.recovery._snapshot()!=state or active.recovery._save_bank()!=bank):
                raise
            active.recovery.last_save=current
            active.recovery._last_save_digest=current.digest if current is not None else None
            active.deferred_native_save_map=current_map
            active.record("native-save-deferred",dict(map_id=current_map,retained_bank=bank))
            evidence=dict(native_save_deferred=True,starter_only=True)
        else:
            if pending_workshop:
                from .red_party import PokemonRedPartyReader
                active.last_workshop_save_xp=PokemonRedPartyReader(active.runtime.emulator).read().members[0].experience
            evidence=dict(checkpoint=anchor.digest,native_save=True,starter_only=True)
            if require_lobby_anchor:
                from .starter_only_indigo_lobby_save import lobby_anchor_matches_current_field
                if not lobby_anchor_matches_current_field(active):
                    raise SaveRecoveryError("League lobby SAVE did not verify its own cartridge bank")
                active.deferred_native_save_map = None
                evidence["required_league_lobby_save"] = True
        return GoalExecutionReport(active.actions.actions_executed-start,
                                   active.controller.frame_count-frame,evidence)

    def verify(report):
        anchor=active.recovery.last_save
        if report.evidence.get("native_save_deferred") is True:
            if not used or anchor is not current or active.recovery._snapshot()!=state:
                raise ValueError("Deferred native SAVE did not preserve custody")
            return GoalVerification.succeeded()
        if (not used or anchor is None or report.evidence["checkpoint"]!=anchor.digest or anchor.snapshot!=state
                or active.recovery._snapshot()!=state):
            raise ValueError("Starter-only native SAVE did not preserve field custody")
        if require_lobby_anchor:
            from .starter_only_indigo_lobby_save import lobby_anchor_matches_current_field
            if (report.evidence.get("required_league_lobby_save") is not True
                    or not lobby_anchor_matches_current_field(active)):
                raise SaveRecoveryError("League lobby SAVE could not release the original menu")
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
    faint=active.runtime.reader.read()
    active.route22_mansion_workshop = None
    active.loss_enemy_level=faint.enemy_level
    loss_level=faint.party_levels[0]
    before_reset=sha256(active.runtime.emulator.save_state_bytes()).hexdigest()
    result=active.recovery.reset_forced_helper()
    assert result["verified"] is True
    after_reset=sha256(active.runtime.emulator.save_state_bytes()).hexdigest()
    active.recovered_battle_boundaries[before_reset]=dict(
        after=after_reset,anchor=result["anchor_sha256"],reset=result,logged=False)
    raw=active.runtime.reader.read()
    if loss_level<100:
        from .red_party import PokemonRedPartyReader
        saved_experience=PokemonRedPartyReader(active.runtime.emulator).read().members[0].experience
        active.workshop.target=WorkshopTarget(specimen_ref=active.workshop.starter_ref,
            level=min(100, loss_level + 3),source_sha256=result["anchor_sha256"],
            trainer_objective="starter_fainted_with_field_helper",
            starting_experience=saved_experience,aftermath=None)
        active.record("starter-workshop-assigned",active.workshop.public_dict())
    from .starter_route22_mansion_workshop import observe_verified_route22_recovery

    active.route22_mansion_workshop = observe_verified_route22_recovery(active, faint, result)
    from .starter_only_pending_lobby_reset import stage_lobby_reset
    pending_reset = stage_lobby_reset(active, faint, result, after_reset)
    if pending_reset is not None:
        active.pending_lobby_reset = pending_reset
    evidence=dict(native_starter_faint_recovered=True,strict_native_reset=result,
                  original_guard=type(nested).__name__,trainer_win=False)
    return (GoalExecutionReport(active.actions.actions_executed-actions,
            active.controller.frame_count-origin,evidence),
            GoalVerification.failed(GoalFailureReason.RECOVERY_REQUIRED))

def claim_scoped_lobby_reset(runtime, state, decision_guard):
    from .starter_only_pending_lobby_reset import claim_lobby_reset
    return claim_lobby_reset(_ACTIVE.get(), runtime, state, decision_guard)


def scoped_native_faint_workshop():
    active = _ACTIVE.get()
    if active is None or active.workshop.target is None:
        return False
    target = active.workshop.target
    return (target.aftermath is None and target.specimen_ref == active.workshop.starter_ref
            and target.trainer_objective in {"starter_fainted_with_field_helper", "native_wild_blackout"})


@contextmanager
def enter_battery_campaign(reader, ref, root, controller, restored, failed_boundary):
    from .red_party import PokemonRedPartyReader
    from .starter_only_workshop import WorkshopTarget
    if _ACTIVE.get() is not None:
        raise ValueError("A second starter campaign cannot attach")
    refs=list(PokemonRedPartyReader(reader._memory).preparation_specimen_refs())
    if not restored["verified"] or refs != restored["refs"] or refs[0] != ref:
        raise ValueError("The original starter and field helper do not match the native Continue receipt")
    with (root/"STARTER-ONLY-EVENTS.jsonl").open("x",encoding="utf-8") as log:
        session=Campaign(StarterWorkshop(ref),log,None,controller)
        session.loss_enemy_level=restored["observed_faint_enemy_level"]
        session.deferred_native_save_map=restored.get("recovery_save_deferred_map")
        if type(restored["required_level"]) is int:
            session.workshop.target=WorkshopTarget(ref,restored["required_level"],failed_boundary,
                "starter_fainted_with_field_helper",restored["starting_experience"],None)
        token=_ACTIVE.set(session)
        try:
            with starter_only_scope(ref,audit=session.battle_event):
                session.record("campaign_enrolled",dict(initial_specimen=ref,starter_only=True,
                    official_acceptance=False,native_battery_continuation=True,earned_levels_after_verified_faint=3))
                if session.workshop.target is not None:
                    session.record("starter-workshop-assigned",session.workshop.public_dict())
                yield session
        finally:
            _ACTIVE.reset(token)

def scoped_starter_opposition_levels():
    if not scoped_native_faint_workshop():
        return None
    level=_ACTIVE.get().loss_enemy_level
    if type(level) is int and 1<=level<=100:
        return (level,)
    return None

def scoped_workshop_dig_binding(runtime, actions, world):
    from .gen1_route_runtime import Gen1TraversalObserver
    from .goal_manager import GoalKind
    from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
    from .observation import MapId
    from .red_dig_recovery import plan_dig_escape, execute_dig_escape
    from .red_player_field_goals import _field_ready

    if not scoped_native_faint_workshop():
        return None
    raw=runtime.reader.read()
    if raw.map_id not in (int(MapId.ROCK_TUNNEL_1F), int(MapId.ROCK_TUNNEL_B1F)) or not _field_ready(runtime):
        return None
    start=Gen1TraversalObserver(runtime.reader).observe()
    plan=plan_dig_escape(world,runtime.reader,raw,start)
    if plan is None or plan.holder != 0:
        return None
    origin=runtime.emulator.save_state_bytes()
    terminal=None

    def execute():
        nonlocal terminal
        if terminal is not None or runtime.emulator.save_state_bytes()!=origin:
            raise ValueError("Starter workshop Dig is no longer at its declared origin")
        action_start=actions.actions_executed
        frame_start=runtime.emulator.frame_count
        receipt=execute_dig_escape(world,runtime.reader,runtime.emulator,actions,plan)
        terminal=runtime.emulator.save_state_bytes()
        return GoalExecutionReport(actions.actions_executed-action_start,runtime.emulator.frame_count-frame_start,
            dict(starter_workshop_relocation=True,native_dig=receipt))

    def verify(report):
        if (terminal is None or not _field_ready(runtime) or runtime.emulator.save_state_bytes()!=terminal
                or report.evidence["native_dig"]["verified_escape"] is not True):
            raise ValueError("Starter workshop Dig did not preserve the verified landing")
        return GoalVerification.succeeded()

    return ExecutableGoalBinding("starter-only-workshop-dig:"+sha256(origin).hexdigest(),
        GoalKind.RECOVER_CONTROL,0.1,0.0,execute,verify,maximum_cash_debit=0)

def scoped_workshop_walk_out_binding(runtime, actions, route):
    from dataclasses import replace
    from .actions import MacroAction, MacroActionKind
    from .gen1_field_moves import Gen1FieldMovePort
    from .gen1_route_runtime import Gen1TraversalObserver
    from .gen1_trainer_sight import Gen1TrainerSightProjector
    from .gen1_traversal import cut_capabilities
    from .goal_manager import GoalKind
    from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
    from .observation import MapId
    from .red_indoor_departure_plan import bounded_indoor_departure
    from .red_party import PokemonRedPartyReader
    from .red_player_cash_exposure import certified_cash_safe_transition, encounter_free_maps
    from .route_plan import RoutePlanningError
    from .red_player_field_goals import _field_ready

    if not scoped_native_faint_workshop():
        return None
    raw=runtime.reader.read()
    if raw.map_id!=int(MapId.CELADON_GYM) or not _field_ready(runtime):
        return None
    observer=Gen1TraversalObserver(runtime.reader,capability_projector=cut_capabilities,
        hazard_projector=Gen1TrainerSightProjector(route.rom,runtime.reader,full_event_offsets=True))
    world=route.route_world.with_current_observation(runtime.reader)
    start=observer.observe()
    graph=world.local_graphs[start.map_id]
    target=(8,5)
    # The cartridge regrows the shrub under the original saved position.
    # This one outgoing move has a signed native replay. All later movement
    # needs a new legal quote from its actually observed destination.
    step_off_shrub=(start.at==(7,5) and start.at not in graph.edges and target in graph.edges
                    and target not in start.occupied and not any(h.at==target for h in start.hazards))
    exit_plan=bounded_indoor_departure(start,world)
    needs_cut=start.at==(6,5) and exit_plan is None
    if not step_off_shrub and not needs_cut and exit_plan is None:
        return None
    cut_step=None
    if needs_cut:
        try:
            candidate=world.plan_feasible_to_map(start,int(MapId.CELADON_CITY))
        except RoutePlanningError:
            return None
        if (not candidate.steps or len(candidate.steps)>30
                or not set(candidate.macro_path.maps)<=encounter_free_maps(route.rom)
                or not raw.party_status or any(status & 8 for status in raw.party_status)):
            return None
        first,*walk=candidate.steps
        if (first.source_map!=start.map_id or first.source_at!=start.at
                or first.kind!="cut_mutation" or first.action_kind is not MacroActionKind.FIELD_MOVE
                or first.action!="cut:down" or not walk
                or any(step.kind not in {"walk","warp","return"} for step in walk)):
            return None
        cut_step=first
    origin=runtime.emulator.save_state_bytes()
    reader=PokemonRedPartyReader(runtime.emulator)
    party=reader.read()
    refs=reader.preparation_specimen_refs()
    terminal=None

    def execute():
        nonlocal terminal
        if terminal is not None or runtime.emulator.save_state_bytes()!=origin:
            raise ValueError("Starter workshop exit is no longer at its authenticated Gym position")
        action_start=actions.actions_executed
        frame_start=runtime.emulator.frame_count
        cut=None
        if cut_step is not None:
            from dataclasses import asdict
            port=Gen1FieldMovePort(actions,runtime.reader,runtime.emulator,
                cut_block_swaps={swap.before:swap.after for swap in world.rules.cut_block_swaps})
            cut=port.execute(MacroAction(cut_step.action_kind,cut_step.action))
            if (cut.source_map!=start.map_id or cut.source_at!=start.at
                    or cut.target_at!=(7,5) or cut.party_index!=1
                    or cut.block_before!=0x3f or cut.block_after!=0x35):
                raise ValueError("Gym Cut did not match the authorized shrub and field helper")
            _ACTIVE.get().record("starter-workshop-native-cut",asdict(cut))
        if step_off_shrub:
            for _ in range(4):
                now=observer.observe()
                if now.map_id==start.map_id and now.at==target and now.ready:
                    break
                if now.map_id!=start.map_id or now.at!=start.at or not now.ready:
                    raise ValueError("The one-tile native shrub exit diverged")
                actions.execute(MacroAction(MacroActionKind.MOVE,"down"))
                actions.execute(MacroAction(MacroActionKind.WAIT,repeat=32))
            else:
                raise ValueError("The native shrub exit did not settle")
        live_world=route.route_world.with_current_observation(runtime.reader)
        fresh=runtime.reader.read()
        plan=bounded_indoor_departure(observer.observe(),live_world)
        safe=certified_cash_safe_transition(route,fresh,plan) if plan is not None else None
        if safe is None or plan.terminal_map!=int(MapId.CELADON_CITY):
            raise ValueError("No trainer-safe walking exit from the observed gym field")
        replace(safe,route_world=live_world,destination_map=plan.terminal_map,
                destination_at=plan.terminal_at)(actions,runtime.reader,runtime.emulator)
        after=runtime.reader.read()
        if (not _field_ready(runtime) or after.map_id!=int(MapId.CELADON_CITY)
                or reader.read()!=party or reader.preparation_specimen_refs()!=refs
                or after.player_money!=raw.player_money or after.bag_items!=raw.bag_items
                or after.badge_bits!=raw.badge_bits):
            raise ValueError("Starter workshop exit did not settle with unchanged party and earned badges")
        terminal=runtime.emulator.save_state_bytes()
        return GoalExecutionReport(actions.actions_executed-action_start,runtime.emulator.frame_count-frame_start,
            dict(starter_workshop_relocation=True,verified_gym_walk_out=True,
                 departed_restored_shrub=step_off_shrub,used_native_oddish_cut=cut is not None,
                 destination=int(MapId.CELADON_CITY)))

    def verify(report):
        if terminal is None or runtime.emulator.save_state_bytes()!=terminal:
            raise ValueError("Starter workshop exit lost the new native boundary")
        return GoalVerification.succeeded()

    return ExecutableGoalBinding("starter-only-workshop-walk-out:"+sha256(origin).hexdigest(),
        GoalKind.RECOVER_CONTROL,0.1,0.0,execute,verify,maximum_cash_debit=0)

def scoped_censored_battle_history(history, error):
    from pathlib import Path
    active=_ACTIVE.get()
    if active is None or not active.recovered_battle_boundaries or not error.filename:
        raise error
    battler=history.battler
    directory=battler.output/f"battle-{battler.calls:04d}"
    if Path(error.filename).resolve()!=(directory/"outcome.json").resolve():
        raise error
    endpoint=json.loads((directory/"endpoint.json").read_text())
    boundary=endpoint.get("final_state_sha256")
    evidence=active.recovered_battle_boundaries.get(boundary)
    if evidence is None or evidence["reset"].get("verified") is not True:
        raise error
    latest,censored=history._checkpoint_after_closed_failure(
        terminal_state_sha256=boundary,error_type="StarterOnlyForcedReplacement")
    if not evidence["logged"]:
        active.record("starter-reset-interrupted-battle",dict(receipt=censored,post_reset_state=evidence["after"],
            anchor=evidence["anchor"]))
        evidence["logged"]=True
    return latest


def scoped_post_rival_departure_binding(runtime, actions, route):
    from .observation import EventFlag, MapId
    from .red_indoor_departure_plan import indoor_departure_binding
    active=_ACTIVE.get()
    if active is None or active.deferred_native_save_map != int(MapId.SILPH_CO_7F):
        return None
    raw=runtime.reader.read()
    bit=int(EventFlag.BEAT_SILPH_CO_RIVAL)
    if (raw.map_id!=int(MapId.SILPH_CO_7F) or not raw.event_flags
            or not raw.event_flags[bit//8] & (1 << (bit%8))):
        return None
    return indoor_departure_binding(runtime,actions,route=route)

