"""Read-only admission of a supported last-foe finishing move in an exact study."""

from contextlib import contextmanager
from contextvars import ContextVar
from re import fullmatch

from .provenance import canonical_sha256
from .red_battle_catalog import PokemonRedBattleCatalog, pokemon_red_move_ref
from .red_trainer_damage import ordinary_damage_upper
from .starter_only_runtime import starter_only_enabled


_EXPECTED = ContextVar("starter_finish_observation", default=None)


@contextmanager
def finishing_admission_scope(*, observation_sha256):
    """Arm one authenticated public observation inside a strict starter study."""
    if not starter_only_enabled() or _EXPECTED.get() is not None:
        raise ValueError("A finishing comparison requires one active starter-only scope")
    if not isinstance(observation_sha256, str) or not fullmatch("[0-9a-f]{64}", observation_sha256):
        raise ValueError("The finishing observation fingerprint is invalid")
    token = _EXPECTED.set(observation_sha256)
    try:
        yield
    finally:
        _EXPECTED.reset(token)


def _stage_zero(values):
    return isinstance(values, (list, tuple)) and len(values) == 6 and all(
        type(value) is int and value == 0 for value in values
    )


def _stage_nonpositive(values):
    return isinstance(values, (list, tuple)) and len(values) == 6 and all(
        type(value) is int and -6 <= value <= 0 for value in values
    )


def _stat_upper(base, level):
    # Includes maximum DV and conservatively rounds maximum stat experience up.
    return (2 * (base + 15) + 64) * level // 100 + 5


def _ordinary_move(catalog, reference):
    move = catalog.resolve_move(reference)
    return move if (
        move.category in ("physical", "special")
        and move.power > 1
        and not move.effect_flags
        and catalog.move_effect(reference) == "NO_ADDITIONAL_EFFECT"
    ) else None


def _minimum_on_hit(catalog, move, level, attack, defense, self_types, target_types):
    if attack > 255 or defense > 255:
        attack, defense = attack // 4, defense // 4
    if attack < 1 or defense < 1:
        return 0
    factor = 2 * level // 5 + 2
    damage = min(997, factor * move.power * attack // defense // 50) + 2
    if move.type_name in self_types:
        damage += damage // 2
    for target_type in target_types:
        multiplier = catalog.type_effectiveness(move.type_name, (target_type,))
        damage = damage * int(4 * multiplier) // 4
    return damage * 217 // 255


def _possible_priority_damage(catalog, foe_stats, foe_level, foe_types, self_stats, self_types):
    """Cover every possible positive-priority move, without reading the foe's moves."""
    worst = 0
    for identifier in catalog.move_ids:
        reference = pokemon_red_move_ref(identifier)
        move = catalog.resolve_move(reference)
        if move.priority <= 0:
            continue
        if _ordinary_move(catalog, reference) is None:
            return None
        offensive, defensive = (
            ("attack", "defense") if move.category == "physical" else ("special", "special")
        )
        damage = ordinary_damage_upper(
            level=foe_level, power=move.power,
            attack=_stat_upper(foe_stats[offensive], foe_level), defense=self_stats[defensive],
            critical=True, stab=move.type_name in foe_types,
            effectiveness=catalog.type_effectiveness(move.type_name, self_types),
        )
        worst = max(worst, damage)
    return worst


def finishing_move_admission(observation, prepared, catalog, eligible, ordinary):
    """Return the original choices plus independently proven finishing candidates."""
    expected = _EXPECTED.get()
    if (
        expected is None
        or not starter_only_enabled()
        or type(catalog) is not PokemonRedBattleCatalog
        or prepared.initial_observation_sha256 != expected
        or canonical_sha256(observation) != expected
    ):
        return ordinary, ()
    features = observation["features"]
    battle, party = features["battle"], features["party"]
    lead = party["lead"]
    status = battle["status_context"]
    if (
        observation["mode"] != "battle"
        or (features["menu"] or {}).get("kind") != "battle_main"
        or battle["kind"] != "trainer"
        or battle["opponent_remaining_count"] != 1
        or party["active_index"] != 0
        or lead["status"] is not None
        or battle["opponent_status"] is not None
        or status["player_confused"] is not False
        or status["opponent_confused"] is not False
        or battle["player_disable_turns"] != 0
        or battle["player_disabled_move_slot"] is not None
        or battle["opponent_using_trapping_move"] is not False
        or not _stage_zero(status["player_stages"])
        or not _stage_nonpositive(status["opponent_stages"])
    ):
        return ordinary, ()

    self_stats, foe_stats = lead.get("stats"), battle.get("opponent_public_base_stats")
    stat_names = ("attack", "defense", "special", "speed")
    if (
        not isinstance(self_stats, dict) or not isinstance(foe_stats, dict)
        or any(type(self_stats.get(key)) is not int or not 1 <= self_stats[key] <= 999
               for key in stat_names)
        or any(type(foe_stats.get(key)) is not int or not 1 <= foe_stats[key] <= 255
               for key in stat_names)
    ):
        return ordinary, ()
    level, foe_level = lead["level"], battle["opponent_level"]
    self_hp, foe_hp = lead["hp"], battle["opponent_hp"]
    if (
        any(type(v) is not int or not 1 <= v <= 100 for v in (level, foe_level))
        or any(type(v) is not int or v <= 0 for v in (self_hp, foe_hp))
    ):
        return ordinary, ()
    speed_upper = _stat_upper(foe_stats["speed"], foe_level)
    if self_stats["speed"] <= speed_upper:
        return ordinary, ()

    self_types = catalog.resolve_species(lead["species_ref"]).types
    foe_types = catalog.resolve_species(battle["opponent_species_ref"]).types
    priority_damage = _possible_priority_damage(
        catalog, foe_stats, foe_level, foe_types, self_stats, self_types
    )
    if priority_damage is None or self_hp <= priority_damage:
        return ordinary, ()

    # The earlier legality, immunity, current-PP and preservation filters still
    # own eligibility. Only the later damage-reference choice can be reopened.
    quotes = []
    for row in lead["moves"]:
        slot = row["slot_index"] + 1
        if slot not in eligible or slot in ordinary or row["pp"] <= 0:
            continue
        move = _ordinary_move(catalog, row["move_ref"])
        if move is None or move.priority != 0 or move.accuracy != 1.0:
            continue
        offensive, defensive = (
            ("attack", "defense") if move.category == "physical" else ("special", "special")
        )
        defense_upper = _stat_upper(foe_stats[defensive], foe_level)
        minimum = _minimum_on_hit(
            catalog, move, level, self_stats[offensive], defense_upper, self_types, foe_types
        )
        if minimum >= foe_hp:
            quotes.append(dict(
                move_slot=slot, pp=row["pp"], target_hp=foe_hp, minimum_on_hit=minimum,
                defense_upper=defense_upper, starter_speed=self_stats["speed"],
                opponent_speed_upper=speed_upper, possible_priority_damage_upper=priority_damage,
                assumes_unchanged_target_hp_before_hit=True,
            ))

    if not quotes:
        return ordinary, ()
    admitted = {quote["move_slot"] for quote in quotes}
    return tuple(slot for slot in eligible if slot in ordinary or slot in admitted), tuple(quotes)
