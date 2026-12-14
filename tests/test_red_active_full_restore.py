from types import SimpleNamespace

import pytest

from pokemon_red_completion import red_trainer_healing as healing
from pokemon_red_completion.battle_recovery import ProtectedRecoveryError
from pokemon_red_completion.observation import BattleMenuPhase, ItemId


class BattleReader:
    def __init__(self, before, after):
        self.observations = iter((before, after))

    def read(self):
        return next(self.observations)

    def read_battle_menu_state(self, raw):
        return SimpleNamespace(phase=BattleMenuPhase.MAIN)


@pytest.fixture
def native_prompt(monkeypatch):
    before = SimpleNamespace(
        battle_state=2,
        map_id=245,
        active_party_index=1,
        party_hp=(0, 27, 19),
        party_max_hp=(30, 185, 19),
        party_status=(0, 64, 0),
        party_species_ids=(112, 28, 36),
        party_pp=((0, 0, 0, 0), (15, 10, 7, 3), (9, 5, 4, 1)),
        bag_items=((int(ItemId.FULL_RESTORE), 2), (4, 5)),
    )
    calls = []
    for name in ("_select_battle_main_command", "_pulse", "_select_bag_item", "_select_cursor"):
        monkeypatch.setattr(healing, name, lambda *args, call_name=name, **kwargs: calls.append(call_name))
    return before, calls


def test_restore_can_target_the_living_member_with_a_fainted_reserve(native_prompt):
    before, calls = native_prompt
    after = SimpleNamespace(**vars(before))
    after.party_hp = (0, 127, 19)
    after.party_status = (0, 0, 0)
    after.bag_items = ((int(ItemId.FULL_RESTORE), 1), (4, 5))

    result = healing.use_active_full_restore(
        object(), BattleReader(before, after), object(), expected=before,
        incoming_bound=60, allow_fainted_reserves=True,
    )

    assert result is after
    assert calls == [
        "_select_battle_main_command", "_pulse", "_select_bag_item",
        "_pulse", "_select_cursor", "_pulse",
    ]


def test_default_medicine_still_requires_a_living_bench(native_prompt):
    before, calls = native_prompt
    with pytest.raises(ProtectedRecoveryError, match="qualified needy active member"):
        healing.use_active_full_restore(
            object(), BattleReader(before, before), object(), expected=before, incoming_bound=60,
        )
    assert calls == []


def test_medicine_opt_in_still_refuses_a_fainted_active_target(native_prompt):
    before, calls = native_prompt
    before.party_hp = (0, 0, 19)
    with pytest.raises(ProtectedRecoveryError, match="qualified needy active member"):
        healing.use_active_full_restore(
            object(), BattleReader(before, before), object(), expected=before, incoming_bound=60,
            allow_fainted_reserves=True,
        )
    assert calls == []


@pytest.mark.parametrize("party_hp", [(1, 127, 19), (0, 0, 19)])
def test_medicine_must_preserve_other_slots_and_survive_the_reply(native_prompt, party_hp):
    before, _ = native_prompt
    after = SimpleNamespace(**vars(before))
    after.party_hp = party_hp
    after.bag_items = ((int(ItemId.FULL_RESTORE), 1), (4, 5))
    with pytest.raises(ProtectedRecoveryError, match="Full Restore"):
        healing.use_active_full_restore(
            object(), BattleReader(before, after), object(), expected=before,
            incoming_bound=60, allow_fainted_reserves=True,
        )
