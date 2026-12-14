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


def qualified_bag(before, after):
    if _scope is None or _scope["verified_use"] is None or before != _scope["original_bag"]:
        return False
    return after == bag_after_full_restores(before, 1)


def available(raw):
    return (
        _scope is not None and not _campaign_spent
        and raw.map_id == MapId.LORELEIS_ROOM and raw.battle_state == 2
        and raw.active_party_index == 0 and raw.party_species_ids and raw.party_species_ids[0] == 28
        and raw.enemy_species_id == 19 and raw.enemy_hp and raw.battler_status == 64
        and 0 < 3 * raw.battler_hp <= raw.battler_max_hp
        and raw.bag_items == _scope["original_bag"]
        and dict(raw.bag_items).get(int(ItemId.FULL_RESTORE), 0) > 0
    )


def apply(actions, reader, emulator, before):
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


_ORIGINAL_QUALIFIED_BAG = qualified_bag


def qualified_bag(before, after):
    from .fresh_final_dragonite_port import qualified_bag as lance_qualified_bag

    return lance_qualified_bag(before, after) or _ORIGINAL_QUALIFIED_BAG(before, after)
