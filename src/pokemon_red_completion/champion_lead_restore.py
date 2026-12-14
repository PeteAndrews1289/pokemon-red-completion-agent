"""Test an owned heal when the dominant attacker can unlock its Champion PP reserve."""
from . import league_pacing_phase
from .champion_capacity_strength import _damaging
from .observation import EventFlag, ItemId, MapId, event_flag_is_set
from .red_faint_recovery import RedFaintAwareFieldRestoreGoalProvider
from .red_party_pp import decode_red_party_pp


def offer_champion_lead_restore(runtime, actions, observation):
    raw = observation.raw
    if (
        not league_pacing_phase.pp_conservation_reentry_earned
        or raw.map_id != MapId.LANCES_ROOM or (raw.player_x, raw.player_y) != (6, 2)
        or raw.battle_state or not observation.input_ready or runtime.emulator.pressed_buttons
        or not event_flag_is_set(raw.event_flags, EventFlag.BEAT_LANCES_ROOM_TRAINER)
        or event_flag_is_set(raw.event_flags, EventFlag.BEAT_CHAMPION_RIVAL)
        or not raw.party_levels or not raw.party_hp or not raw.party_max_hp
        or not raw.party_status or not raw.party_moves or not raw.party_pp
        or raw.party_levels[0] < max(raw.party_levels[1:], default=0) + 10
        or raw.party_status[0]
        or not 0 < raw.party_hp[0] <= raw.party_max_hp[0] // 2
        or not dict(raw.bag_items or ()).get(ItemId.FULL_RESTORE)
    ):
        return None
    moves = decode_red_party_pp(raw.party_moves[0], raw.party_pp[0]).moves
    supply = dict(raw.bag_items or ())
    available = sum(slot.current_pp for slot in moves if slot.move_id and _damaging(slot.move_id))
    learning_reserve = (
        supply.get(ItemId.HM04_STRENGTH, 0) > 0
        and not any(slot.move_id == 70 for slot in moves)
        and any(slot.move_id == 56 and slot.current_pp == 0 for slot in moves)
        and available <= 6
    )
    if not learning_reserve:
        return None
    return RedFaintAwareFieldRestoreGoalProvider(
        actions, runtime.reader, runtime.emulator, runtime.adapter,
        allowed_items=frozenset({ItemId.FULL_RESTORE}), eligible_party_indices=frozenset({0}),
    ).offer(observation).binding
