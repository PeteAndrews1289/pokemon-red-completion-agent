"""Resolve a native Champion PP shortage with an owned repeatable lesson."""
from functools import lru_cache
from hashlib import sha256

from . import league_pacing_phase
from .observation import EventFlag, ItemId, MapId, event_flag_is_set
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_machine_teaching import plan_machine_lesson
from .red_party_pp import decode_red_party_pp
from .red_player_field_goals import _field_ready
from .red_player_owned_machines import _machine_binding, direct_attack_capacity


_HYDRO_PUMP = 56
_STRENGTH = 70
# Six Champion opponents with a planning allowance of two direct attacks each.
_CHAMPION_ATTACK_RESERVE = 12


@lru_cache(maxsize=1)
def _read_rom(path, digest):
    rom = path.read_bytes()
    if sha256(rom).hexdigest() != digest:
        raise ValueError("Champion lesson ROM identity changed")
    return rom


def _damaging(move_id):
    move = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(move_id))
    return move.power > 0 and not move.effect_flags & {"ohko", "self_destruct", "fixed_damage"}


def offer_capacity_strength(runtime, actions, observation, origin, *, rom_path, rom_sha256):
    raw = observation.raw
    if (
        not league_pacing_phase.pp_conservation_reentry_earned
        or raw.map_id != MapId.LANCES_ROOM or (raw.player_x, raw.player_y) != (6, 2)
        or raw.battle_state or not observation.input_ready or runtime.emulator.pressed_buttons
        or not raw.event_flags
        or not event_flag_is_set(raw.event_flags, EventFlag.BEAT_LANCES_ROOM_TRAINER)
        or event_flag_is_set(raw.event_flags, EventFlag.BEAT_CHAMPION_RIVAL)
        or not raw.party_species_ids or not raw.party_hp or not raw.party_max_hp
        or not raw.party_status or not raw.party_moves or not raw.party_pp
        or raw.party_hp[0] <= 0 or raw.party_hp[0] < raw.party_max_hp[0] // 2 or raw.party_status[0]
        or not dict(raw.bag_items or ()).get(ItemId.HM04_STRENGTH)
        or not _field_ready(runtime)
    ):
        return None
    moves, pp = raw.party_moves[0], raw.party_pp[0]
    observed = decode_red_party_pp(moves, pp).moves
    depleted = next((i for i, slot in enumerate(observed)
                     if slot.move_id == _HYDRO_PUMP and slot.current_pp == 0), None)
    if depleted is None or _STRENGTH in moves:
        return None
    if sum(slot.current_pp for slot in observed if slot.move_id and _damaging(slot.move_id)) > _CHAMPION_ATTACK_RESERVE:
        return None
    machine = int(ItemId.HM04_STRENGTH)
    rom = _read_rom(rom_path, rom_sha256)
    try:
        lesson = plan_machine_lesson(rom, runtime.reader, item_id=machine, party_slot=1, replace_slot=depleted + 1)
    except ValueError:
        return None
    if lesson.move_id != _STRENGTH or lesson.before_moves != moves:
        raise ValueError("Champion lesson differs from the observed native slot")
    strength = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(lesson.move_id))
    next_moves = (*moves[:depleted], lesson.move_id, *moves[depleted + 1:])
    next_pp = (*pp[:depleted], strength.max_pp, *pp[depleted + 1:])
    species = raw.party_species_ids[0]
    return _machine_binding(runtime, actions, rom, lesson, origin, raw, next_moves, next_pp,
                            direct_attack_capacity(species, moves, pp),
                            direct_attack_capacity(species, next_moves, next_pp))
