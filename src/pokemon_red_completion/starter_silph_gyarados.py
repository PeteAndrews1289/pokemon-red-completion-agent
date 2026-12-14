"""Check the original starter's legal full-accuracy Silph attack."""

from math import ceil

from .red_battle_catalog import pokemon_red_move_ref
from .red_trainer_damage import ordinary_damage_upper
from .starter_finishing_admission import _minimum_on_hit
from .starter_only_runtime import require_public_starter, starter_only_enabled

_BODY_SLAM = pokemon_red_move_ref(34)
_MEGA_PUNCH = pokemon_red_move_ref(5)
_SURF = pokemon_red_move_ref(57)


def favor_silph_gyarados_attack(observation, prepared, catalog, eligible, ordinary):
    """Offer the better funded move only at the known native Silph matchup."""
    if not starter_only_enabled() or observation.get("mode") != "battle" or len(ordinary) != 1:
        return ordinary, None
    f = observation["features"]
    battle, party = f["battle"], f["party"]
    if (f["world"].get("area_ref") != "pokemon.red.gb.us.rev0:area:silph_co_7f"
            or battle.get("kind") != "trainer"):
        return ordinary, None
    lead = party.get("lead")
    if not isinstance(lead, dict):
        return ordinary, None
    if (
        (f["menu"] or {}).get("kind") != "battle_main"
        or party["active_index"] != 0
        or lead["species_ref"] != "pokemon.red.gb.us.rev0:species:028"
        or battle["opponent_species_ref"] != "pokemon.red.gb.us.rev0:species:022"
        or battle["opponent_level"] != 38 or battle["opponent_party_count"] != 5
        or battle["opponent_remaining_count"] != 4
        or lead["status"] is not None or battle["opponent_status"] is not None
        or battle["player_accuracy_stage"] != 0 or battle["player_disable_turns"] != 0
        or battle["player_disabled_move_slot"] is not None
        or battle["opponent_using_trapping_move"] is not False
        or not 0 < battle["opponent_hp"] <= battle["opponent_max_hp"]
    ):
        return ordinary, None
    status = battle.get("status_context")
    if (not isinstance(status, dict) or status.get("player_confused") is not False
            or status.get("opponent_confused") is not False
            or tuple(status.get("player_stages") or ()) != (0,) * 6
            or tuple(status.get("opponent_stages") or ()) != (0,) * 6):
        return ordinary, None
    require_public_starter(observation)
    moves = {row["slot_index"]+1: row for row in lead["moves"]}
    baseline_slot = ordinary[0]
    baseline = moves[baseline_slot]["move_ref"]
    if baseline not in (_MEGA_PUNCH, _SURF):
        return ordinary, None
    body_slot = next((slot for slot, move in moves.items() if move["move_ref"] == _BODY_SLAM), None)
    if body_slot not in eligible or baseline_slot not in eligible:
        return ordinary, None
    supported = {
        index+1 for index, legal, native in zip(
            prepared.features.slot_indices, prepared.features.legal_mask,
            prepared.supported_candidate_mask, strict=True,
        ) if legal and native
    }
    if not {body_slot, baseline_slot} <= supported:
        return ordinary, None
    body, old = catalog.resolve_move(_BODY_SLAM), catalog.resolve_move(baseline)
    if body.accuracy != 1.0 or body.priority != 0 or old.priority != 0:
        return ordinary, None
    self_types = catalog.resolve_species(lead["species_ref"]).types
    foe_types = catalog.resolve_species(battle["opponent_species_ref"]).types
    bases = battle["opponent_public_base_stats"]
    own_stats, own_level, hp = lead["stats"], lead["level"], battle["opponent_hp"]
    body_floor = _minimum_on_hit(
        catalog, body, own_level, own_stats["attack"], 2*(bases["defense"]+15)*38//100+5,
        self_types, foe_types,
    )
    if body_floor < 1 or moves[body_slot]["pp"] < ceil(hp/body_floor)+4:
        return ordinary, None
    if baseline == _MEGA_PUNCH:
        if body.category != old.category or body.type_name != old.type_name or body.power <= old.power or body.accuracy <= old.accuracy:
            return ordinary, None
        reason = "stronger_and_more_accurate_same_type"
    else:
        old_floor = _minimum_on_hit(
            catalog, old, own_level, own_stats["special"], 2*(bases["special"]+15)*38//100+5,
            self_types, foe_types,
        )
        surf_upper = ordinary_damage_upper(
            level=own_level,power=old.power,attack=own_stats["special"],
            defense=2*bases["special"]*38//100+5,critical=False,stab=True,effectiveness=.5,
        )
        if body_floor <= surf_upper or old_floor < 1 or ceil(hp/body_floor) >= ceil(hp/old_floor):
            return ordinary, None
        reason = "fewer_landed_hits_against_water_resistance"
    return (body_slot,), dict(reason=reason, old_slot=baseline_slot, body_slam_slot=body_slot,
                             body_slam_minimum_on_hit=body_floor, native_opponent_hp=hp,
                             supplied_mechanics_preference=True)

