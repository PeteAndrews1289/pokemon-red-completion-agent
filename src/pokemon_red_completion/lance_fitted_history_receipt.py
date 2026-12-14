"""Authenticate the single fitted Lance item before projecting battle history."""
from hashlib import sha256
from pathlib import Path
import json

from .observation import BattleMenuPhase, ItemId, MapId, PokemonRedStateReader
from .provenance import canonical_sha256
from .lance_native_single_commit import bag_after_full_restores

CASE = 'fresh-dec12-primary-starter-under12-restore-lance-oddish-r4'
SCOPE = "fresh_final_dragonite_item"
_AUTHORITY = "frozen_train_healing_model"
_LANCE = "pokemon.red.gb.us.rev0:area:lances_room"
_EVIDENCE_ERROR = "fitted Lance medicine lacks exact native custody"
WRAM=126300


def verified_bytes(ref):
    payload=Path(ref["path"]).read_bytes()
    if sha256(payload).hexdigest()!=ref["sha256"]:
        raise ValueError(_EVIDENCE_ERROR)
    return payload


class ArchivedNativeReader:
    """Read serialized WRAM without an emulator or an input port."""

    def __init__(self, payload, expected_sha256):
        if len(payload) != 167677 or sha256(payload).hexdigest() != expected_sha256:
            raise ValueError(_EVIDENCE_ERROR)
        self.payload = payload

    def read_u8(self, address):
        if not 0xC000 <= address < 0xE000:
            raise ValueError(_EVIDENCE_ERROR)
        return self.payload[WRAM+address-0xC000]


def _exact_scope(directory):
    if directory is None:
        raise ValueError(_EVIDENCE_ERROR)
    directory=Path(directory).resolve(strict=True)
    root=directory.parents[3]
    if (root.name!=CASE or directory.parent.name!="league-defeat_lance"
            or directory.parent.parent.parent!=root/"runs" or not directory.name.startswith("battle-")):
        raise ValueError(_EVIDENCE_ERROR)
    plan=json.loads((root/"PLAN.json").read_bytes())
    scope_ref=plan[SCOPE]
    scope=json.loads(verified_bytes(scope_ref))
    digest=scope.pop("record_sha256")
    if (digest!=canonical_sha256(scope) or scope["case"]!=CASE or plan["build_label"]!=CASE
            or scope["maximum_new_medicine_offers"]!=1 or plan["maximum_state_loads"]!=0
            or scope["only_aperture"]!="critical_aerodactyl_or_final_dragonite" or scope["initial_battery"] is not False
            or plan["new_campaign"] is not True or plan.get("native_battery_recovery")
            or plan["seed"]!=202611161702301 or plan["fit_allowed"] is not False
            or plan["training_admission"] is not False):
        raise ValueError(_EVIDENCE_ERROR)
    return directory,root,scope_ref


def validate_fitted_lance_medicine(episode, row, *, directory, slot, roster_faints, uses):
    """Accept a physically settled fitted item from the authenticated Lance writer."""
    medicine=row["medicine"]
    before,after=row["state_before"],row["state_after"]
    expected=("native_before_sha256","native_after_sha256")
    features=row["observation"]["features"]
    if (
        uses!=1 or type(medicine.get("party_slot")) is not int or slot!=0 or medicine["party_slot"]!=1
        or type(medicine.get("item_id")) is not int or medicine["item_id"]!=int(ItemId.FULL_RESTORE)
        or type(medicine.get("count")) is not int or medicine["count"]!=1
        or medicine["choice_authority"]!=_AUTHORITY or medicine.get("native_use_supplied") is not False
        or medicine.get("offer_admission_declared") is not True
        or not isinstance(row.get("model_diagnostics"),dict) or not row["model_diagnostics"]
        or type(row.get("policy_elapsed_ns")) is not int or row["policy_elapsed_ns"]<0
        or type(row.get("frames_executed")) is not int or row["frames_executed"]<=0
        or row.get("outcome") is not None or roster_faints!=0
        or features["world"]["area_ref"]!=_LANCE or features["battle"]["kind"]!="trainer"
        or (features["menu"] or {}).get("kind")!="battle_main" or before["battle_state"]!=2 or after["battle_state"]!=2
        or before["active_party_slot"]!=1 or after["active_party_slot"]!=1
        or before["opponent_party_position"]!=after["opponent_party_position"]
        or before["party_pp"]!=after["party_pp"] or row["observation_sha256"]!=canonical_sha256(row["observation"])
        or any(not isinstance(medicine.get(k),str) for k in expected)
    ):
        raise ValueError(_EVIDENCE_ERROR)
    directory,root,scope_ref=_exact_scope(directory)
    from .lance_last_dragonite_threat import dragonite_heal_window, aerodactyl_heal_window
    key=medicine["aperture"]
    check={"critical_aerodactyl":aerodactyl_heal_window,"critical_last_dragonite":dragonite_heal_window}.get(key)
    if check is None or not medicine.get("single_reply_qualification") or check(row["observation"])!=medicine["single_reply_qualification"]:
        raise ValueError(_EVIDENCE_ERROR)
    offer=json.loads((root/"LANCE-D9-HEAL-OFFER-EVALUATED.json").read_bytes())
    attempt=json.loads((root/"LANCE-D9-NATIVE-FULL-RESTORE-ATTEMPT.json").read_bytes())
    result=json.loads((root/"LANCE-D9-NATIVE-FULL-RESTORE-RESULT.json").read_bytes())
    manifest_bytes=(directory/"initial.state.json").read_bytes()
    manifest=json.loads(manifest_bytes)
    endpoint=json.loads((directory/"endpoint.json").read_bytes())
    manifest_payload=(directory/"initial.state").read_bytes()
    if (
        medicine!=result or offer["scope"]!=scope_ref or not offer["offered"]
        or offer["selection_authority"]!=_AUTHORITY or offer["prediction"]!="routed_party_restore"
        or attempt!=offer | dict(live_prompt_sha256=medicine[expected[0]],one_owned_item=True,no_further_medicine=True)
        or medicine["fitted_fraction"]!=offer["fitted_fraction"] or medicine["aperture"]!=offer["admission"]
        or medicine["single_reply_qualification"]!=offer["public_reply"]
        or offer["observed_prompt"]!=row["observation_sha256"]
        or offer["own_battle_entry"]!=manifest["state_sha256"] or sha256(manifest_payload).hexdigest()!=manifest["state_sha256"]
        or offer["own_chunk_origin"]!=manifest["source_state_sha256"]
        or manifest["expected_map"]!=int(MapId.LANCES_ROOM) or manifest["partition"]!="development"
        or manifest["capture_id"]!=episode["capture_id"] or sha256(manifest_bytes).hexdigest()!=episode["manifest_sha256"]
        or endpoint["actor_returned_win"] is not episode["battle_won"]
    ):
        raise ValueError(_EVIDENCE_ERROR)
    raw=[]
    for f,key in zip(("LANCE-D9-LIVE-MAIN.state","LANCE-D9-LIVE-AFTER-ITEM.state"),expected,strict=True):
        readback=PokemonRedStateReader(ArchivedNativeReader((root/f).read_bytes(),medicine[key]))
        measured=readback.read()
        if (measured.map_id!=int(MapId.LANCES_ROOM) or measured.battle_state!=2 or measured.active_party_index!=0
                or readback.read_active_trainer_identity()!=(247,47,1)
                or readback.read_battle_menu_state(measured).phase is not BattleMenuPhase.MAIN):
            raise ValueError(_EVIDENCE_ERROR)
        raw.append(measured)
    old,new=raw
    count=int(ItemId.FULL_RESTORE)
    old_count,new_count=[dict(r.bag_items).get(count,0) for r in raw]
    if (
        type(medicine["count_before"]) is not int or type(medicine["count_after"]) is not int
        or not 1<=old_count<=99 or old_count-new_count!=1
        or medicine["count_before"]!=old_count or medicine["count_after"]!=new_count
        or offer["full_restore"]!=dict(item_id=count,owned_count=old_count,party_slot=1,
                                      current_hp=old.battler_hp,maximum_hp=old.battler_max_hp,ready=True)
        or new.bag_items!=bag_after_full_restores(old.bag_items,1)
        or old.party_species_ids!=new.party_species_ids or old.party_moves!=new.party_moves
        or old.player_money!=new.player_money or old.event_flags!=new.event_flags or old.badge_bits!=new.badge_bits
        or old.enemy_party_position!=new.enemy_party_position
        or not (old.enemy_hp==new.enemy_hp or medicine["aperture"] in {"critical_aerodactyl","critical_last_dragonite"}
                and old.enemy_hp<new.enemy_hp<=new.enemy_max_hp)
        or not 0<old.battler_hp<=old.battler_max_hp or not 0<new.battler_hp<=new.battler_max_hp
        or medicine["hp_before"]!=old.battler_hp or medicine["hp_after_enemy_turn"]!=new.battler_hp
        or medicine["hp_max"]!=old.battler_max_hp or new.battler_max_hp!=old.battler_max_hp
        or tuple(medicine["unchanged_pp"])!=old.party_pp[0] or old.party_pp!=new.party_pp
    ):
        raise ValueError(_EVIDENCE_ERROR)
    for state,native in zip((before,after),raw,strict=True):
        if (state["active_hp"]!=native.battler_hp or state["active_max_hp"]!=native.battler_max_hp
                or state["active_status"]!=native.battler_status
                or state["opponent_hp"]!=native.enemy_hp or state["opponent_species_id"]!=native.enemy_species_id
                or state["opponent_party_position"]!=native.enemy_party_position
                or tuple(state["party_hp"])!=native.party_hp
                or tuple(tuple(x) for x in state["party_pp"])!=native.party_pp):
            raise ValueError(_EVIDENCE_ERROR)
