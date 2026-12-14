"""Native Strength lesson for an exhausted lead at an empty Champion field."""

from hashlib import sha256
from pathlib import Path

from .observation import EventFlag, MapId, event_flag_is_set
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_machine_teaching import plan_machine_lesson
from .red_player_field_goals import _field_ready
from .red_player_owned_machines import _machine_binding, direct_attack_capacity


from . import league_pacing_phase as _earned_phase
from ._ordinary_cold_pp_machine import offer_champion_strength as _ordinary_offer

def _pp_conservation_strength(runtime, actions, observation, origin):
    raw = observation.raw
    if (
        not _earned_phase.pp_conservation_reentry_earned
        or raw.map_id != MapId.LANCES_ROOM
        or (raw.player_y, raw.player_x) != (2, 6)
        or raw.battle_state
        or not observation.input_ready
        or runtime.emulator.pressed_buttons
        or not raw.event_flags
        or not event_flag_is_set(raw.event_flags, EventFlag.BEAT_LANCES_ROOM_TRAINER)
        or event_flag_is_set(raw.event_flags, EventFlag.BEAT_CHAMPION_RIVAL)
    ):
        return None

    inventory = dict(raw.bag_items or ())
    if (
        inventory.get(199) != 1
        or inventory.keys() & {80, 81, 82, 83}
        or not raw.party_species_ids
        or raw.party_species_ids[0] != 28
        or not raw.party_hp
        or not raw.party_max_hp
        or not raw.party_status
        or raw.party_hp[0] <= 0
        or raw.party_hp[0] != raw.party_max_hp[0]
        or raw.party_status[0]
        or not raw.party_moves
        or raw.party_moves[0] != (34, 56, 91, 57)
        or not raw.party_pp
    ):
        return None

    old = raw.party_moves[0]
    old_pp = raw.party_pp[0]
    if tuple(value & 63 for value in old_pp) != (0, 0, 3, 0):
        return None
    if not _field_ready(runtime):
        return None

    rom = Path('private-workspace/windows-seven-goal-implementation-20261017/battle-pp-readiness-20261116-2147/observed-components-package-v145/data/red-isolated-player-package-20261009-v1/frozen-v8/data/storage-migration/roms/PokemonRoms/Pokemon Red.gb').read_bytes()
    if sha256(rom).hexdigest() != '5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b':
        raise ValueError("Champion machine fallback ROM identity changed")
    lesson = plan_machine_lesson(rom, runtime.reader, item_id=199, party_slot=1, replace_slot=2)
    if lesson.move_id != 70:
        raise ValueError("Champion machine fallback could not resolve Strength")
    strength = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(lesson.move_id))
    moves = (old[0], lesson.move_id, *old[2:])
    pp = (old_pp[0], strength.max_pp, *old_pp[2:])
    return _machine_binding(
        runtime, actions, rom, lesson, origin, raw, moves, pp,
        direct_attack_capacity(28, old, old_pp),
        direct_attack_capacity(28, moves, pp),
    )


def offer_champion_strength(runtime, actions, observation, origin):
    replacement = _pp_conservation_strength(runtime, actions, observation, origin)
    return replacement if replacement is not None else _ordinary_offer(runtime, actions, observation, origin)
