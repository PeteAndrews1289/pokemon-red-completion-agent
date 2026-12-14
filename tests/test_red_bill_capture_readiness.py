from types import SimpleNamespace

from pokemon_red_completion.observation import EventFlag, MapId
from pokemon_red_completion.red_bill_capture_readiness import defer_elective_bill_captures


def _events(*flags):
    result = bytearray(512)
    for flag in flags:
        byte, bit = divmod(int(flag), 8)
        result[byte] |= 1 << bit
    return bytes(result)


def _ready(**changes):
    values = dict(
        map_id=MapId.ROUTE_25,
        battle_state=0,
        event_flags=_events(EventFlag.BEAT_MISTY),
        party_hp=(65, 24, 30),
        party_max_hp=(72, 24, 30),
        party_status=(0, 0, 0),
        party_moves=((33, 39, 145, 61), (71, 0, 0, 0), (64, 45, 43, 0)),
        party_pp=((35, 30, 30, 20), (20, 0, 0, 0), (35, 40, 30, 0)),
    )
    return SimpleNamespace(**(values | changes))


def test_defers_extra_catches_when_a_usable_party_covers_the_field():
    roles = ((57, 70), (15,), (19,))
    assert defer_elective_bill_captures(_ready(), roles, bill_offer=True, input_ready=True)


def test_requires_a_living_cut_carrier_and_a_ready_story_choice():
    roles = ((57, 70), (15,), (19,))
    assert not defer_elective_bill_captures(
        _ready(party_hp=(65, 0, 30)), roles, bill_offer=True, input_ready=True
    )
    assert not defer_elective_bill_captures(_ready(), roles, bill_offer=False, input_ready=True)


def test_keeps_existing_options_without_attacks_or_after_bill():
    roles = ((57, 70), (15,), (19,))
    no_attacks = _ready(party_pp=((0, 30, 0, 0), (20, 0, 0, 0), (35, 40, 30, 0)))
    after_bill = _ready(event_flags=_events(EventFlag.BEAT_MISTY, EventFlag.LEFT_BILLS_HOUSE_AFTER_HELPING))
    assert not defer_elective_bill_captures(no_attacks, roles, bill_offer=True, input_ready=True)
    assert not defer_elective_bill_captures(after_bill, roles, bill_offer=True, input_ready=True)
