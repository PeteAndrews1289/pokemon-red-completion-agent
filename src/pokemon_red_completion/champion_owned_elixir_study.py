"""One certified owned Elixir at the live Champion approach."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from .observation import EventFlag, event_flag_is_set
from .red_field_pp_restore import RedFieldPpRestoreGoalProvider

REGISTRATION = Path('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/primary-under40-20261201/dec03-sub24/league/champion-elixir-fresh-confirmation/PREREGISTRATION.json')
REGISTRATION_SHA = '85cd671f580633b0f8690aa5ebca125b8ad3e1683654b1d380265e15bad66997'
_consumed = set()


def offer_champion_elixir(runtime, actions, observation, origin):
    raw = observation.raw
    if (
        raw.map_id != 113 or raw.battle_state or not observation.input_ready
        or runtime.emulator.pressed_buttons or not raw.event_flags
        or not event_flag_is_set(raw.event_flags, EventFlag.BEAT_LANCES_ROOM_TRAINER)
        or event_flag_is_set(raw.event_flags, EventFlag.BEAT_CHAMPION_RIVAL)
        or dict(raw.bag_items or ()).get(82) != 1
        or not raw.party_species_ids or raw.party_species_ids[0] != 28
        or raw.party_hp[0] <= 0 or raw.party_hp[0] != raw.party_max_hp[0] or raw.party_status[0]
    ):
        return None
    pp = sum(pp & 63 for move, pp in zip(raw.party_moves[0], raw.party_pp[0], strict=True)
             if move in {34, 57, 91})
    if pp > 3:
        return None

    content = REGISTRATION.read_bytes()
    if sha256(content).hexdigest() != REGISTRATION_SHA:
        raise ValueError("Owned Champion Elixir confirmation record changed")
    registration = json.loads(content)
    key = registration["seed"]
    if key in _consumed:
        return None

    restore = RedFieldPpRestoreGoalProvider(
        actions, runtime.reader, runtime.emulator, runtime.adapter, allow_fainted_reserves=True,
    ).offer(observation).binding
    if restore is None:
        return None

    def execute():
        if key in _consumed:
            raise ValueError("Owned Champion Elixir is a one-use support")
        result = restore.execute()
        _consumed.add(key)
        return result

    return replace(restore, execute=execute)
