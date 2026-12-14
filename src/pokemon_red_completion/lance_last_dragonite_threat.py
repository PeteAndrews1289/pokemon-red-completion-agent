"""One native reply from the final Red Lance Dragonite."""

from .red_trainer_damage import ordinary_damage_upper

_DRAGONITE = "pokemon.red.gb.us.rev0:species:066"
_BLASTOISE = "pokemon.red.gb.us.rev0:species:028"
_PHYSICAL_POWER = 150
_MAX_TRAINER_DV = 15
_DRAGON_RAGE = 40


def dragonite_heal_window(observation):
    features = observation.get("features") or {}
    battle, party = features.get("battle") or {}, features.get("party") or {}
    if (
        observation.get("mode") != "battle"
        or (features.get("menu") or {}).get("kind") != "battle_main"
        or (features.get("world") or {}).get("area_ref") != "pokemon.red.gb.us.rev0:area:lances_room"
        or party.get("active_index") != 0
        or battle.get("kind") != "trainer"
        or battle.get("opponent_species_ref") != _DRAGONITE
        or battle.get("opponent_level") != 62
        or battle.get("opponent_remaining_count") != 1
    ):
        return None
    status, lead = battle.get("status_context"), party.get("lead")
    if not isinstance(status, dict) or not isinstance(lead, dict):
        return None
    own_stages = tuple(status.get("player_stages") or ())
    enemy_stages = tuple(status.get("opponent_stages") or ())
    if len(own_stages) != 6 or len(enemy_stages) != 6:
        return None
    if (
        lead["species_ref"] != _BLASTOISE
        or lead["status"] is not None
        or status["player_confused"] is not False
        or status["opponent_confused"] is not False
        or battle["opponent_using_trapping_move"] is not False
        or battle["player_disable_turns"] != 0
        or battle["player_disabled_move_slot"] is not None
        or own_stages[1] not in (-2, -1, 0)
        or enemy_stages[0] != 0
        or not 0 < lead["hp"] * 2 <= lead["max_hp"]
        or not 160 <= lead["stats"]["defense"] <= 255
        or battle["opponent_hp"] <= 0
    ):
        return None
    stage_pct = {-2: 50, -1: 66, 0: 100}[own_stages[1]]
    base_defense = lead["stats"]["defense"]
    modified_defense = base_defense * stage_pct // 100
    npc_attack = 2 * (battle["opponent_public_base_stats"]["attack"] + _MAX_TRAINER_DV) * 62 // 100 + 5
    # Hyper Beam is neutral against Blastoise. Other stock native attacks
    # fit within this direct-damage bound or the fixed 40-HP Dragon Rage.
    bound_kwargs = dict(level=62,power=_PHYSICAL_POWER,attack=npc_attack,stab=False,effectiveness=1.0)
    noncrit = ordinary_damage_upper(**bound_kwargs, defense=modified_defense, critical=False)
    critical = ordinary_damage_upper(**bound_kwargs, defense=base_defense, critical=True)
    reply = max(noncrit, critical, _DRAGON_RAGE) + 1
    if not lead["hp"] <= reply < lead["max_hp"]:
        return None
    return dict(
        reply_bound=reply, hit_point_floor_after_one_reply=lead["max_hp"]-reply,
        lead_hp=lead["hp"], maximum_hp=lead["max_hp"], opponent_remaining_hp=battle["opponent_hp"],
        ordinary_hit_upper=noncrit, critical_hit_upper=critical, active_defense_stage=own_stages[1],
        rival_may_use_benign_healing=True, source="stock_final_dragonite_one_reply",
    )


def aerodactyl_heal_window(observation):
    features = observation.get("features") or {}
    battle, party = features.get("battle") or {}, features.get("party") or {}
    if (
        observation.get("mode") != "battle"
        or (features.get("menu") or {}).get("kind") != "battle_main"
        or (features.get("world") or {}).get("area_ref") != "pokemon.red.gb.us.rev0:area:lances_room"
        or party.get("active_index") != 0
        or battle.get("kind") != "trainer"
        or battle.get("opponent_species_ref") != "pokemon.red.gb.us.rev0:species:171"
        or battle.get("opponent_level") != 60
        or battle.get("opponent_remaining_count") != 2
    ):
        return None
    status, lead = battle.get("status_context"), party.get("lead")
    if battle.get("opponent_public_base_stats",{}).get("attack") != 105 or not isinstance(status, dict) or not isinstance(lead, dict):
        return None
    own_stages = tuple(status.get("player_stages") or ())
    enemy_stages = tuple(status.get("opponent_stages") or ())
    if len(own_stages) != 6 or len(enemy_stages) != 6:
        return None
    if (
        lead["species_ref"] != _BLASTOISE
        or lead["status"] is not None
        or status["player_confused"] is not False
        or status["opponent_confused"] is not False
        or battle["opponent_using_trapping_move"] is not False
        or battle["player_disable_turns"] != 0
        or battle["player_disabled_move_slot"] is not None
        or own_stages[1] not in (-2, -1, 0)
        or enemy_stages[0] != 0
        or not 0 < lead["hp"] * 2 <= lead["max_hp"]
        or not 160 <= lead["stats"]["defense"] <= 255
        or battle["opponent_hp"] <= 0
    ):
        return None
    stage_pct = {-2: 50, -1: 66, 0: 100}[own_stages[1]]
    base_defense = lead["stats"]["defense"]
    modified_defense = base_defense * stage_pct // 100
    npc_attack = 2 * (battle["opponent_public_base_stats"]["attack"] + _MAX_TRAINER_DV) * 60 // 100 + 5

    # Conservatively grant STAB to a power-150 physical hit, including a critical.
    # No discount for speed, accuracy, recharge, ordinary AI or non-damage.
    kwargs=dict(level=60,power=150,attack=npc_attack,stab=True,effectiveness=1.0)
    normal=ordinary_damage_upper(**kwargs,defense=modified_defense,critical=False)
    critical=ordinary_damage_upper(**kwargs,defense=base_defense,critical=True)
    upper=max(normal,critical)+1
    if not lead["hp"] <= upper < lead["max_hp"]:
        return None
    return dict(reply_bound=upper,hit_point_floor_after_one_reply=lead["max_hp"]-upper,
                lead_hp=lead["hp"],maximum_hp=lead["max_hp"],opponent_remaining_hp=battle["opponent_hp"],
                ordinary_hit_upper=normal,critical_hit_upper=critical,active_defense_stage=own_stages[1],
                rival_may_use_benign_healing=True,source="aerodactyl_neutral_physical_one_reply")
