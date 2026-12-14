from types import SimpleNamespace

from pokemon_red_completion.observation import BattleMenuPhase, ItemId, MapId
from pokemon_red_completion.red_silph_accuracy_probe import available_at_rival_prompt


def test_earned_accuracy_requires_the_observed_rival_prompt():
    reader = SimpleNamespace(
        read_active_trainer_identity=lambda: (242, 42, 8),
        read_battle_menu_state=lambda raw: SimpleNamespace(phase=BattleMenuPhase.MAIN),
    )
    facts = dict(
        map_id=MapId.SILPH_CO_7F, battle_state=2, active_party_index=0,
        battler_status=0, player_confused=False, battler_hp=88, battler_max_hp=120,
        player_accuracy_stage=6, bag_items=((int(ItemId.X_ACCURACY), 1),),
    )
    assert available_at_rival_prompt(reader, SimpleNamespace(**facts))
    for change in (
        dict(map_id=MapId.SILPH_CO_3F), dict(bag_items=()), dict(active_party_index=1),
        dict(player_accuracy_stage=7), dict(battler_hp=48), dict(player_confused=True),
    ):
        assert not available_at_rival_prompt(reader, SimpleNamespace(**(facts | change)))
    reader.read_active_trainer_identity = lambda: (229, 29, 2)
    assert not available_at_rival_prompt(reader, SimpleNamespace(**facts))


def test_verified_accuracy_bag_does_not_extend_to_other_trainers(monkeypatch):
    from pokemon_red_completion import red_silph_accuracy_probe as probe

    start = ((42, 1), (46, 1))
    after = ((42, 1),)
    scope = dict(trainer_identity=(242, 42, 8), opening_map=MapId.SILPH_CO_7F)
    assert probe.verified_rival_accuracy_bag(start, **scope) is None
    monkeypatch.setattr(probe, "_verified_accuracy_bags", (start, after))
    assert probe.verified_rival_accuracy_bag(start, **scope) == after
    assert probe.verified_rival_accuracy_bag(after, **scope) is None
    assert probe.verified_rival_accuracy_bag(start, **(scope | dict(trainer_identity=(229, 29, 2)))) is None
    assert probe.verified_rival_accuracy_bag(start, **(scope | dict(opening_map=MapId.SILPH_CO_3F))) is None
