"""One optional fitted item at the final Dragonite native MAIN menu."""
from hashlib import sha256
from pathlib import Path
import json
import os

from .battle_recovery import ProtectedRecoveryError
from .executor import BorrowedLiveController
from .lance_last_dragonite_threat import dragonite_heal_window, aerodactyl_heal_window
from .observation import BattleMenuPhase, ItemId, MapId
from .player_challenge_readiness import project_challenge_readiness
from .player_health_adjusted_restore_policy import HealthAdjustedRestorePolicy, health_adjusted_restore_fraction
from .player_restore_policy import RestoreChoice
from .provenance import canonical_sha256
from .lance_fitted_history_receipt import verified_bytes
from .red_party import PokemonRedPartyReader
from .lance_native_single_commit import bag_after_full_restores, use_active_full_restore
from .scenario_lab import ScenarioPartition
from .starter_only_runtime import require_native_actor, starter_ref

CASE='fresh-dec12-primary-starter-under12-restore-lance-oddish-r4'
USED="LANCE-D9-HEAL-OFFER-EVALUATED.json"
ATTEMPT="LANCE-D9-NATIVE-FULL-RESTORE-ATTEMPT.json"
NATIVE="LANCE-D9-NATIVE-FULL-RESTORE-RESULT.json"
_scope=None


def _signed(raw):
    doc=json.loads(raw)
    digest=doc.pop("record_sha256")
    if canonical_sha256(doc)!=digest:
        raise ValueError("The Lance D9 native qualification differs")
    return doc


def _record(path,doc):
    with path.open("x") as stream:
        json.dump(doc,stream,sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def begin(objective,runtime,before):
    global _scope
    if objective!="defeat_lance":
        return False
    root=Path(os.environ.get("POKEMON_STUDY_CASE",""))
    if root.name!=CASE or (root/USED).exists():
        return False
    plan=json.loads((root/"PLAN.json").read_bytes())
    ref=plan["fresh_final_dragonite_item"]
    choice_scope=_signed(verified_bytes(ref))
    if (
        choice_scope["schema"]!="pokemon.red.genuine-final-dragonite-one-fit-item.v1"
        or choice_scope["case"]!=CASE or choice_scope["maximum_new_medicine_offers"]!=1
        or not plan["new_campaign"] or plan.get("native_battery_recovery")
        or plan["maximum_state_loads"]!=0 or plan["seed"]!=202611161702301
        or choice_scope["only_aperture"]!="critical_aerodactyl_or_final_dragonite" or _scope is not None
    ):
        raise ValueError("The genuine final Dragonite scope differs")
    original_starter=starter_ref()
    if original_starter is None:
        return False
    state=runtime.emulator.save_state_bytes()
    live_segments=sorted((root/"runs").glob("segment-*/native/source.state"))
    current_origin=sha256(live_segments[-1].read_bytes()).hexdigest() if live_segments else None
    _scope=dict(root=root,scope=ref,qualification=choice_scope,
                original_bag=before.bag_items,source_sha256=sha256(state).hexdigest(),chunk_origin_sha256=current_origin,
                expected_starter=original_starter,used=None,live_quote_considered=False)
    return True


def end():
    global _scope
    current=_scope
    _scope=None
    if current is None:
        return None
    if not (current["root"]/USED).exists():
        _record(current["root"]/USED,dict(reason="native_Lance_ended_without_qualified_heal",ordinary_continues=True,
                                         offered=False,initial_scope=current["scope"]))
    return current["used"]


def qualified_bag(before,after):
    return (_scope is not None and _scope["used"] is not None and before==_scope["original_bag"]
            and after==bag_after_full_restores(before,1))


def offer(capture, decision_index, decisions, observation_sha, action, prepared, raw, reader,
          owner, fields, observation, event_sink):
    s=_scope
    if s is None or s["live_quote_considered"]:
        return None
    owner = owner.session if isinstance(owner, BorrowedLiveController) else owner
    spec=s["qualification"]
    attack=action.public_dict()
    legal=[i+1 for i,ok in zip(prepared.features.slot_indices,prepared.supported_candidate_mask,strict=True) if ok]
    early=aerodactyl_heal_window(observation)
    quote=early or dragonite_heal_window(observation)
    match=(quote is not None and capture.manifest.partition is ScenarioPartition.DEVELOPMENT
           and capture.manifest.expected_map==int(MapId.LANCES_ROOM)
           and capture.manifest.source_state_sha256==s["chunk_origin_sha256"]
           and not owner.pressed_buttons and raw.map_id==int(MapId.LANCES_ROOM) and raw.battle_state==2
           and raw==reader.read() and reader.read_battle_menu_state(raw).phase is BattleMenuPhase.MAIN
           and reader.read_active_trainer_identity()==tuple(spec["trainer_identity"])
           and raw.active_party_index==0 and starter_ref()==s["expected_starter"]
           and raw.bag_items==s["original_bag"]
           and dict(raw.bag_items or ()).get(int(ItemId.FULL_RESTORE),0)>0
           and attack.get("move_slot") in legal
           and not raw.player_confused and not raw.enemy_using_trapping_move)
    evidence=dict(schema="pokemon.red.genuine-final-dragonite-fitted-item-offer.v1",scope=s["scope"],
                  own_battle_entry=capture.manifest.state_sha256,own_lance_field=s["source_sha256"],
                  own_chunk_origin=s["chunk_origin_sha256"],
                  observed_prompt=observation_sha,public_reply=quote,ordinary_attack=attack,
                  admission="critical_aerodactyl" if early else "critical_last_dragonite",
                  offered=match,ordinary_continues_if_declined=True)
    if not match:
        return None
    s["live_quote_considered"]=True
    typed=project_challenge_readiness(PokemonRedPartyReader(owner).read())
    model=HealthAdjustedRestorePolicy.from_document(json.loads(verified_bytes(spec["frozen_model"])))
    fraction=health_adjusted_restore_fraction(typed)
    choice=model.predict(typed,challenge_available=True,routed_restore_available=True)
    evidence.update(full_restore=dict(item_id=int(ItemId.FULL_RESTORE),owned_count=dict(raw.bag_items)[int(ItemId.FULL_RESTORE)],party_slot=1,
                           current_hp=raw.battler_hp,maximum_hp=raw.battler_max_hp,ready=True),
                    threshold=model.threshold,observed_fit_support=[model.minimum_observed,model.maximum_observed],
                    fitted_fraction=fraction,prediction=choice.value if choice is not None else None,
                    scope_authority="declared_one_late_lance_opportunity",selection_authority="frozen_train_healing_model")
    _record(s["root"]/USED,evidence)
    if event_sink is not None:
        event_sink(dict(event="owned_recovery_candidates",decision_index=decision_index,
             ordinary_attack=attack,funded_full_restore=evidence["full_restore"],fit=evidence["prediction"],
             choice_authority=evidence["selection_authority"]))
    return evidence if choice is RestoreChoice.RESTORE else None


def apply(actions,reader,owner,raw,evidence):
    s=_scope
    if s is None or s["used"] is not None or not s["live_quote_considered"] or raw!=reader.read():
        raise ValueError("The one recorded Lance healing opportunity is stale")
    root=s["root"]
    passive = owner.session if isinstance(owner, BorrowedLiveController) else owner
    before=passive.save_state_bytes()
    with (root/"LANCE-D9-LIVE-MAIN.state").open("xb") as stream:
        stream.write(before)
    _record(root/ATTEMPT,dict(evidence,live_prompt_sha256=sha256(before).hexdigest(),
                              one_owned_item=True,no_further_medicine=True))
    original=raw.bag_items
    expected_bag=bag_after_full_restores(original,1)
    try:
        after=use_active_full_restore(actions,reader,owner,expected=raw,incoming_bound=evidence["public_reply"]["reply_bound"])
    except ProtectedRecoveryError:
        observed=reader.read()
        if observed.battle_state==2 and observed.battler_hp==0 and observed.active_party_index==0:
            loss=dict(verified=False,actual_starter_fainted=True,item_spent=observed.bag_items==expected_bag)
            _record(root/NATIVE,loss)
            if loss["item_spent"]:
                # Carry proved one-item custody into the ordinary native loss recorder.
                s["used"]=loss
            require_native_actor(reader,observed,purpose="Lance owned medicine reply")
        raise
    preserve_enemy_hp = (after.enemy_hp == raw.enemy_hp or
                         evidence["admission"] in {"critical_aerodactyl","critical_last_dragonite"}
                         and raw.enemy_hp < after.enemy_hp <= raw.enemy_max_hp)
    if (after.bag_items!=expected_bag or after.party_pp!=raw.party_pp or after.party_moves!=raw.party_moves
            or after.party_species_ids!=raw.party_species_ids or after.event_flags!=raw.event_flags
            or after.badge_bits!=raw.badge_bits or after.player_money!=raw.player_money
            or not preserve_enemy_hp or after.enemy_party_position!=raw.enemy_party_position
            or after.battler_hp<1 or reader.read_battle_menu_state(after).phase is not BattleMenuPhase.MAIN):
        raise ValueError("The charged Lance Full Restore did not preserve its native custody")
    terminal=passive.save_state_bytes()
    with (root/"LANCE-D9-LIVE-AFTER-ITEM.state").open("xb") as stream:
        stream.write(terminal)
    result=dict(item_id=int(ItemId.FULL_RESTORE),count=1,party_slot=1,
                count_before=dict(original)[int(ItemId.FULL_RESTORE)],count_after=dict(expected_bag).get(int(ItemId.FULL_RESTORE),0),hp_before=raw.battler_hp,hp_after_enemy_turn=after.battler_hp,
                hp_max=after.battler_max_hp,unchanged_pp=after.party_pp[0],
                native_use_supplied=False,offer_admission_declared=True,
                choice_authority="frozen_train_healing_model",fitted_fraction=evidence["fitted_fraction"],
                aperture=evidence["admission"],single_reply_qualification=evidence["public_reply"],
                native_before_sha256=sha256(before).hexdigest(),native_after_sha256=sha256(terminal).hexdigest())
    _record(root/NATIVE,result)
    s["used"]=result
    return after,result

