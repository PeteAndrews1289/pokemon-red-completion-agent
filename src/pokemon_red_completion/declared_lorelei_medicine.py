"""One game-owned, declared Full Restore at the first Lorelei matchup."""
from .observation import BattleMenuPhase, ItemId, MapId
from .red_trainer_healing import bag_after_full_restores

_scope = None
_campaign_spent = False


def begin(bag):
    global _scope
    if _scope is not None:
        raise ValueError("Lorelei item allocation already has a live encounter")
    _scope = {"original_bag": bag, "verified_use": None}


def end():
    global _scope
    receipt = None if _scope is None else _scope["verified_use"]
    _scope = None
    return receipt


def _original_qualified_bag(before, after):
    if _scope is None or _scope["verified_use"] is None or before != _scope["original_bag"]:
        return False
    return after == bag_after_full_restores(before, 1)


def _original_available(raw):
    return (
        _scope is not None and not _campaign_spent
        and raw.map_id == MapId.LORELEIS_ROOM and raw.battle_state == 2
        and raw.active_party_index == 0 and raw.party_species_ids and raw.party_species_ids[0] == 28
        and raw.enemy_species_id == 19 and raw.enemy_hp and raw.battler_status == 64
        and 0 < 3 * raw.battler_hp <= raw.battler_max_hp
        and raw.bag_items == _scope["original_bag"]
        and dict(raw.bag_items).get(int(ItemId.FULL_RESTORE), 0) > 0
    )


def _original_apply(actions, reader, emulator, before):
    global _campaign_spent
    if not available(before) or reader.read() != before:
        raise ValueError("Lorelei medicine prompt changed")
    from .fuchsia import FuchsiaTiming, _restore_capture_catcher

    _restore_capture_catcher(actions, reader, emulator, before, FuchsiaTiming(),
                            item_id=ItemId.FULL_RESTORE, expected_battle_state=2)
    after = reader.read()
    if (
        after.map_id != before.map_id or after.battle_state != 2
        or after.active_party_index != before.active_party_index
        or after.party_species_ids != before.party_species_ids
        or after.party_moves != before.party_moves or after.party_pp != before.party_pp
        or after.badge_bits != before.badge_bits or after.event_flags != before.event_flags
        or after.player_money != before.player_money
        or after.bag_items != bag_after_full_restores(before.bag_items, 1)
        or reader.read_battle_menu_state(after).phase is not BattleMenuPhase.MAIN
    ):
        raise ValueError("Lorelei medicine changed protected resources")
    receipt = {
        "item_id": int(ItemId.FULL_RESTORE), "count": 1, "party_slot": 1,
        "hp_before": before.battler_hp, "hp_after_enemy_turn": after.battler_hp,
        "status_before": before.battler_status, "status_after": after.battler_status,
        "opponent_hp_before": before.enemy_hp, "opponent_hp_after": after.enemy_hp,
        "supplied_native_action": True, "fit_allowed": False,
    }
    _scope["verified_use"] = receipt
    _campaign_spent = True
    return after, receipt

# Additional declared one-owned status cure. A change to the ordinary bag is
# accepted only against this encounter's audited receipt and exact original bag.
_freeze_spent = False
_LEAGUE = {
    "defeat_lorelei": int(MapId.LORELEIS_ROOM), "defeat_bruno": int(MapId.BRUNOS_ROOM),
    "defeat_agatha": int(MapId.AGATHAS_ROOM), "defeat_lance": int(MapId.LANCES_ROOM),
    "defeat_champion": int(MapId.CHAMPIONS_ROOM),
}


def begin_league(bag, objective, lorelei_armed):
    if objective not in _LEAGUE:
        raise ValueError("Undeclared League medicine boundary")
    if lorelei_armed and objective != "defeat_lorelei":
        raise ValueError("Full Restore cannot transfer from the original Lorelei scope")
    begin(bag)
    _scope.update(map_id=_LEAGUE[objective],lorelei_armed=lorelei_armed)


def debit_owned_heal(original):
    item=int(ItemId.FULL_HEAL)
    if not original or len(dict(original))!=len(original) or dict(original).get(item,0)<1:
        raise ValueError("No authenticated Full Heal")
    return tuple((i,count-int(i==item)) for i,count in original if i!=item or count>1)


def valid_cure(receipt):
    if not isinstance(receipt,dict):
        return False
    count=receipt.get("count_before")
    return (receipt.get("item_id")==int(ItemId.FULL_HEAL) and receipt.get("party_slot")==1
            and receipt.get("count")==1 and type(count) is int and count>=1
            and receipt.get("count_after")==count-1 and receipt.get("map_id") in _LEAGUE.values()
            and receipt.get("status_before")==32 and receipt.get("status_after")==0
            and receipt.get("turn_budget")==1 and receipt.get("exact_bag_verified") is True
            and receipt.get("main_verified") is True and receipt.get("fit_allowed") is False
            and receipt.get("pp_preserved") is True and receipt.get("supplied_native_action") is True)


def qualified_freeze_bag(before,after):
    return (_scope is not None and _scope["original_bag"]==before
            and valid_cure(_scope["verified_use"])
            and _scope["verified_use"]["map_id"]==_scope.get("map_id")
            and _scope["verified_use"]["count_before"]==dict(before).get(int(ItemId.FULL_HEAL))
            and debit_owned_heal(before)==after)


def qualified_bag(before,after):
    if _scope is None or _scope["verified_use"] is None:
        return False
    if _scope["verified_use"].get("item_id")==int(ItemId.FULL_HEAL):
        return qualified_freeze_bag(before,after)
    return _original_qualified_bag(before,after)


def freeze_available(raw):
    from .starter_only_runtime import starter_only_enabled
    return bool(
        _scope is not None and _scope["verified_use"] is None and not _freeze_spent
        and starter_only_enabled() and raw.map_id==_scope.get("map_id") and raw.map_id in _LEAGUE.values()
        and raw.battle_state==2 and raw.battle_result==0 and raw.active_party_index==0
        and raw.party_species_ids and raw.party_species_ids[0]==28
        and raw.battler_status==32 and raw.party_status and raw.party_status[0]==32
        and raw.party_hp and all(hp>0 for hp in raw.party_hp)
        and raw.battler_hp==raw.party_hp[0] and raw.battler_hp*2>=raw.battler_max_hp
        and raw.enemy_hp and raw.bag_items and raw.bag_items==_scope["original_bag"]
        and dict(raw.bag_items).get(int(ItemId.FULL_HEAL),0)>0
    )


def available(raw):
    if _scope is None or _scope["verified_use"] is not None:
        return False
    return (_scope.get("lorelei_armed",True) and _original_available(raw)) or freeze_available(raw)


def verify_freeze_payment(before,after,main):
    original=before.bag_items
    if (not main or after.map_id!=before.map_id or after.battle_state!=2
            or after.active_party_index!=0 or after.party_species_ids!=before.party_species_ids
            or after.battle_result!=0 or not after.battler_hp or not after.party_hp
            or after.battler_hp!=after.party_hp[0] or after.battler_hp>before.battler_hp
            or after.party_hp[1:]!=before.party_hp[1:] or after.party_status[1:]!=before.party_status[1:]
            or after.party_levels!=before.party_levels or after.party_max_hp!=before.party_max_hp
            or after.battler_status!=0 or after.party_status[0]!=0
            or after.party_moves!=before.party_moves or after.party_pp!=before.party_pp
            or after.badge_bits!=before.badge_bits or after.event_flags!=before.event_flags
            or after.player_money!=before.player_money or after.bag_items!=debit_owned_heal(original)):
        raise ValueError("Full Heal failed the exact one-item, live status or roster check")
    item=int(ItemId.FULL_HEAL)
    receipt=dict(item_id=item,count=1,party_slot=1,map_id=int(before.map_id),
        count_before=dict(original)[item],count_after=dict(after.bag_items).get(item,0),
        hp_before=before.battler_hp,hp_after_enemy_turn=after.battler_hp,
        status_before=before.battler_status,status_after=after.battler_status,
        opponent_hp_before=before.enemy_hp,opponent_hp_after=after.enemy_hp,
        supplied_native_action=True,fit_allowed=False,turn_budget=1,
        main_verified=True,pp_preserved=True,exact_bag_verified=True)
    if not valid_cure(receipt):
        raise ValueError("Full Heal receipt is inconsistent")
    return receipt


def apply(actions,reader,emulator,before):
    global _freeze_spent
    if not freeze_available(before):
        if not available(before):
            raise ValueError("No owned medicine available at this decision")
        return _original_apply(actions,reader,emulator,before)
    if reader.read()!=before or reader.read_battle_menu_state(before).phase is not BattleMenuPhase.MAIN:
        raise ValueError("Frozen active starter not at a verified battle command")
    from .fuchsia import FuchsiaTiming,_restore_capture_catcher
    _freeze_spent=True
    _restore_capture_catcher(actions,reader,emulator,before,FuchsiaTiming(),
                            item_id=ItemId.FULL_HEAL,expected_battle_state=2)
    after=reader.read()
    paid=verify_freeze_payment(before,after,reader.read_battle_menu_state(after).phase is BattleMenuPhase.MAIN)
    _scope["verified_use"]=paid
    return after,paid


_ORIGINAL_QUALIFIED_BAG = qualified_bag


def qualified_bag(before, after):
    from .fresh_final_dragonite_port import qualified_bag as lance_qualified_bag

    return lance_qualified_bag(before, after) or _ORIGINAL_QUALIFIED_BAG(before, after)
