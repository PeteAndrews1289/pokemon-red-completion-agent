"""Give the frozen solo starter a physical option when boosted Special defeats Surf."""
from .red_trainer_damage import ordinary_damage_upper
from .starter_finishing_admission import _minimum_on_hit, _stat_upper
from .starter_only_runtime import require_public_starter, starter_only_enabled

SURF = "pokemon.red.gb.us.rev0:move:057"


def _stage(stat, level):
    if level >= 0:
        return min(999, stat * (2 + level) // 2)
    percent = (100, 66, 50, 40, 33, 28, 25)[-level]
    return max(1, stat * percent // 100)


def admit_boosted_special_physical(observation, catalog, slots):
    """Use ordinary no-crit damage ranges and actual PP before offering a peer."""
    if not starter_only_enabled():
        return slots, None
    features = observation["features"]
    world = features["world"]
    party = features["party"]
    lead = party["lead"]
    foe = features["battle"]
    ctx = foe.get("status_context", {})
    own = ctx.get("player_stages")
    opponent = ctx.get("opponent_stages")
    stats = lead.get("stats")
    base = foe.get("opponent_public_base_stats")
    if (
        observation.get("mode") != "battle" or features["menu"].get("kind") != "battle_main"
        or world.get("area_kind") != "league" or world.get("area_ref", "").rsplit(":", 1)[-1] != "loreleis_room"
        or party.get("active_index") != 0 or lead.get("status") is not None or lead.get("hp", 0) <= 0
        or foe.get("kind") != "trainer" or foe.get("opponent_hp", 0) <= 0
        or foe.get("player_accuracy_stage") != 0 or ctx.get("player_confused") is not False
        or foe.get("opponent_using_trapping_move") is not False
        or foe.get("player_disable_turns") != 0 or foe.get("player_disabled_move_slot") is not None
        or not isinstance(own, (list, tuple)) or len(own) != 6 or own[3] != 0
        or not isinstance(opponent, (list, tuple)) or len(opponent) != 6 or not 2 <= opponent[3] <= 6 or opponent[5] != 0
        or not isinstance(stats, dict) or not isinstance(base, dict)
        or not -6 <= own[0] <= 6 or not -6 <= opponent[1] <= 6
    ):
        return slots, None
    require_public_starter(observation)
    moves = {m["slot_index"] + 1: m for m in lead["moves"] if m["pp"] > 0 and m["slot_index"] + 1 in slots}
    surf_slot = next((slot for slot, move in moves.items() if move["move_ref"] == SURF), None)
    if surf_slot is None:
        return slots, None
    surf = catalog.resolve_move(SURF)
    self_types = catalog.resolve_species(lead["species_ref"]).types
    foe_types = catalog.resolve_species(foe["opponent_species_ref"]).types
    surf_effectiveness = catalog.type_effectiveness(surf.type_name, foe_types)
    if not 0 < surf_effectiveness < 1:
        return slots, None
    foe_level = foe["opponent_level"]
    special_min = _stage(2 * base["special"] * foe_level // 100 + 5, opponent[3])
    special_upper = ordinary_damage_upper(level=lead["level"], power=surf.power, attack=stats["special"],
        defense=special_min, critical=False, stab=surf.type_name in self_types, effectiveness=surf_effectiveness)
    defense_max = _stage(_stat_upper(base["defense"], foe_level), opponent[1])
    attack = _stage(stats["attack"], own[0])
    equal_accuracy = {}
    riskier = {}
    for slot, data in moves.items():
        move = catalog.resolve_move(data["move_ref"])
        if (move.category != "physical" or move.power <= 1 or move.priority != surf.priority
                or move.effect_flags - {"status", "debuff"}):
            continue
        minimum = _minimum_on_hit(catalog, move, lead["level"], attack, defense_max, self_types, foe_types)
        expected = minimum * move.accuracy
        if expected <= special_upper * surf.accuracy:
            continue
        row = dict(lower_ordinary_on_hit=minimum, attack_accuracy=move.accuracy, native_pp=data["pp"],
                   lower_expected_damage=round(expected, 3))
        if move.accuracy >= surf.accuracy:
            equal_accuracy[slot] = row
        elif move.accuracy >= 0.8:
            riskier[slot] = row
    covered_hp = sum(m["native_pp"] * m["lower_ordinary_on_hit"] for m in equal_accuracy.values())
    admitted = equal_accuracy | (riskier if covered_hp < foe["opponent_hp"] else {})
    if not admitted:
        return slots, None
    return tuple(slot for slot in slots if slot in admitted), dict(
        scarce_special_slot=surf_slot, scarce_special_pp=moves[surf_slot]["pp"],
        opposing_boosted_special_stage=opponent[3], estimated_maximum_ordinary_special=special_upper,
        player_attack_stage=own[0], usable_equal_accuracy_damage_capacity=covered_hp,
        physical_alternatives=admitted, no_critical_prediction=True, no_switch=True,
    )
