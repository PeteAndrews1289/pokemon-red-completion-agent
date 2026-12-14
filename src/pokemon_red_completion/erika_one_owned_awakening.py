"""Bound one paid native Awakening for a clearly observed Erika sleep turn."""

from .battle_recovery import ProtectedRecoveryError
from .executor import BorrowedLiveController
from .lavender import DEFAULT_LAVENDER_TIMING, LavenderChapterError, _use_battle_status_item
from .observation import BattleMenuPhase, ItemId, MapId
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_trainer_damage import ordinary_damage_upper
from .starter_finishing_admission import _minimum_on_hit
from .starter_only_runtime import require_native_actor, require_public_starter, starter_only_enabled

_ACTIVE_SLEEP_TURNS = range(2, 8)
_BODY_SLAM = pokemon_red_move_ref(34)


def _stock_stat_upper(base, level):
    return 2 * (base + 15) * level // 100 + 5


def quote_awakening(observation, native_sleep_counter):
    """Observe whether one Awakening and a direct follow-up are viable."""
    if not starter_only_enabled() or native_sleep_counter not in _ACTIVE_SLEEP_TURNS:
        return None
    f = observation["features"]
    if (observation.get("mode") != "battle"
            or f["world"]["area_ref"] != "pokemon.red.gb.us.rev0:area:celadon_gym"
            or (f["menu"] or {}).get("kind") != "battle_main"):
        return None
    party, battle = f["party"], f["battle"]
    status = battle.get("status_context")
    lead = party["lead"]
    if (
        not isinstance(status, dict)
        or battle["kind"] != "trainer"
        or battle["opponent_species_ref"] != "pokemon.red.gb.us.rev0:species:190"
        or battle["opponent_level"] != 29
        or battle["opponent_party_count"] != 3
        or battle["opponent_remaining_count"] != 3
        or party["active_index"] != 0
        or lead["species_ref"] != "pokemon.red.gb.us.rev0:species:028"
        or lead["status"] != "sleep"
        or battle["opponent_status"] is not None
        or battle["opponent_using_trapping_move"] is not False
        or status["player_confused"] is not False
        or status["opponent_confused"] is not False
        or tuple(status["player_stages"]) != (0,) * 6
        or tuple(status["opponent_stages"]) != (0,) * 6
        or battle["player_accuracy_stage"] != 0
        or battle["player_disable_turns"] != 0
        or battle["player_disabled_move_slot"] is not None
        or not battle["opponent_max_hp"] < 10 * battle["opponent_hp"] < 10 * battle["opponent_max_hp"]
    ):
        return None
    require_public_starter(observation)
    body = next((row for row in lead["moves"] if row["move_ref"] == _BODY_SLAM and row["pp"] > 0), None)
    if body is None:
        return None

    own, foe = lead["stats"], battle["opponent_public_base_stats"]
    speed_upper = _stock_stat_upper(foe["speed"], 29)
    if own["speed"] <= speed_upper:
        return None
    catalog = RED_BATTLE_CATALOG
    own_types = catalog.resolve_species(lead["species_ref"]).types
    enemy_types = catalog.resolve_species(battle["opponent_species_ref"]).types
    attack_floor = _minimum_on_hit(
        catalog, catalog.resolve_move(_BODY_SLAM), lead["level"], own["attack"],
        _stock_stat_upper(foe["defense"], 29), own_types, enemy_types,
    )
    if attack_floor < battle["opponent_hp"]:
        return None
    razor_leaf_upper = ordinary_damage_upper(
        level=29, power=55, attack=_stock_stat_upper(foe["special"],29), defense=own["special"],
        critical=True, stab=True, effectiveness=2.0,
    )
    acid_upper = ordinary_damage_upper(
        level=29, power=40, attack=_stock_stat_upper(foe["attack"],29), defense=own["defense"],
        critical=True, stab=True, effectiveness=1.0,
    )
    response = max(razor_leaf_upper, acid_upper)
    if lead["hp"] <= response:
        return None
    return dict(
        body_slam_legal_slot=body["slot_index"]+1, body_slam_minimum_landed_hp=attack_floor,
        enemy_hp=battle["opponent_hp"], initial_active_hp=lead["hp"],
        incoming_hp_bound=response, post_item_minimum_hp=lead["hp"]-response,
        remaining_sleep_counter=native_sleep_counter, possible_new_status=True,
    )


def apply_awakening(actions, reader, controller, raw, quote):
    """Commit one owned item and verify the provenance, allowing an enemy reply."""
    owner = controller.session if isinstance(controller, BorrowedLiveController) else controller
    if (
        not starter_only_enabled() or raw != reader.read() or owner.pressed_buttons
        or raw.map_id != int(MapId.CELADON_GYM) or raw.battle_state != 2
        or raw.active_party_index != 0 or raw.enemy_species_id != 190
        or raw.battler_status != quote["remaining_sleep_counter"]
        or raw.battler_hp != quote["initial_active_hp"]
        or raw.enemy_hp != quote["enemy_hp"] or raw.enemy_max_hp is None
        or raw.enemy_max_hp >= 10 * raw.enemy_hp or raw.bag_items is None
        or dict(raw.bag_items).get(ItemId.AWAKENING, 0) != 1
        or reader.read_battle_menu_state(raw).phase is not BattleMenuPhase.MAIN
    ):
        raise ProtectedRecoveryError("Awakening requires its exact owned stable sleep prompt")
    before_frames = owner.frame_count
    item = ItemId.AWAKENING
    try:
        _use_battle_status_item(reader, actions, controller, DEFAULT_LAVENDER_TIMING, "Erika Awakening",
                                item=item, expected_status=raw.battler_status, reserve=0)
    except LavenderChapterError:
        after = reader.read()
        if after.battle_state == 2 and after.active_party_index == 0 and after.battler_hp == 0:
            require_native_actor(reader, after, purpose="Erika Awakening reply")
        raise
    after = reader.read()
    expected_bag = tuple((item_id, qty) for item_id, qty in raw.bag_items if item_id != item)
    if (
        after.battle_state != 2 or after.map_id != raw.map_id or after.active_party_index != 0
        or after.enemy_species_id != raw.enemy_species_id or after.enemy_party_position != raw.enemy_party_position
        or after.enemy_hp != raw.enemy_hp or after.bag_items != expected_bag
        or not quote["post_item_minimum_hp"] <= after.battler_hp <= raw.battler_hp
        or after.party_moves != raw.party_moves or after.party_pp != raw.party_pp
        or after.party_species_ids != raw.party_species_ids or after.party_levels != raw.party_levels
        or after.party_hp[1:] != raw.party_hp[1:] or after.party_status[1:] != raw.party_status[1:]
        or after.player_money != raw.player_money or after.badge_bits != raw.badge_bits
        or after.event_flags != raw.event_flags or owner.pressed_buttons
        or reader.read_battle_menu_state(after).phase is not BattleMenuPhase.MAIN
    ):
        raise ProtectedRecoveryError("Awakening changed a protected native resource or failed to settle")
    return after, dict(
        item_id=int(item), owned_item_cost=1, party_slot=1, native_frames=owner.frame_count-before_frames,
        start_status=raw.battler_status, end_status=after.battler_status,
        start_hp=raw.battler_hp, end_hp=after.battler_hp,
        pp_before=list(raw.party_pp[0]), pp_after=list(after.party_pp[0]), supplied_native_action=True,
    )

