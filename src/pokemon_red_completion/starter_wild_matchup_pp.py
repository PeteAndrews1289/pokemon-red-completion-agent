"""Private coverage check for the next already quoteable native wild encounter."""
from .gen1_cartridge import wild_encounter_tables
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref, pokemon_red_species_ref


def grass_encounter_types(rom, map_id):
    grass = [table for table in wild_encounter_tables(rom).get(map_id, ()) if table.medium == "grass"]
    if len(grass) != 1 or not grass[0].rate_byte or len(grass[0].slots) != 10:
        return ()
    return tuple(sorted({
        RED_BATTLE_CATALOG.resolve_species(pokemon_red_species_ref(species)).types
        for _, species in grass[0].slots
    }))


def lowest_usable_attack_pp(attacks, opponent_types):
    """Measure current and fully restored PP covering the least-covered foe."""
    if not attacks or not opponent_types:
        return None
    donors = [
        (move, RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(move.move_id)))
        for move in attacks
    ]
    if any(move.max_pp is None for move, _ in donors):
        return None
    current, restored = [], []
    for types in opponent_types:
        effective = [
            (move, mechanics) for move, mechanics in donors
            if mechanics.power > 0 and RED_BATTLE_CATALOG.type_effectiveness(mechanics.type_name, types) > 0
        ]
        current.append(sum(move.current_pp for move,_ in effective))
        restored.append(sum(move.max_pp for move,_ in effective))
    return min(current), min(restored)


def eligible_for_coverage_refill(attacks, opponent_types):
    result = lowest_usable_attack_pp(attacks, opponent_types)
    return result is not None and result[0] < 5 <= result[1]

