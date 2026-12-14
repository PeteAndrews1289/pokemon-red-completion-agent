"""Check dialogue waits against new pages, old pages and ambiguous prompts."""
from dataclasses import replace
from types import SimpleNamespace

from pokemon_red_completion.observation import BattleMenuPhase, BattleMenuState, RawGameState
from pokemon_red_completion.red_battle_dialogue_settlement import settle_trainer_dialogue


RAW = RawGameState(
    game_started=True, map_id=245, player_x=3, player_y=3, party_count=2,
    battle_state=2, enemy_hp=20, active_party_hp=38,
)


def test_new_page_is_observed_twice_before_ending_the_wait():
    reader = SimpleNamespace(
        read=lambda: RAW,
        read_battle_menu_state=lambda raw: BattleMenuState(BattleMenuPhase.UNKNOWN),
        read_dialogue_continue_page=lambda: b"new page",
    )
    waits = []
    settle_trainer_dialogue(reader, waits.append, 90, before=RAW, previous_page=b"old page")
    assert waits == [12, 4]


def test_stale_page_leaves_the_full_existing_wait():
    reader = SimpleNamespace(
        read=lambda: RAW,
        read_battle_menu_state=lambda raw: BattleMenuState(BattleMenuPhase.UNKNOWN),
        read_dialogue_continue_page=lambda: b"old page",
    )
    waits = []
    settle_trainer_dialogue(reader, waits.append, 90, before=RAW, previous_page=b"old page")
    assert waits == [12, 24, 32, 22]


def test_live_main_menu_can_end_the_wait_but_another_map_cannot():
    reader = SimpleNamespace(
        read=lambda: RAW,
        read_battle_menu_state=lambda raw: BattleMenuState(BattleMenuPhase.MAIN, selected_main_command=0),
        read_dialogue_continue_page=lambda: None,
    )
    waits = []
    settle_trainer_dialogue(reader, waits.append, 180, before=RAW, previous_page=None)
    assert waits == [12, 4]
    waits.clear()
    settle_trainer_dialogue(reader, waits.append, 180, before=replace(RAW, map_id=246), previous_page=None)
    assert sum(waits) == 180


def test_ambiguous_move_cursor_cannot_end_dialogue_settlement():
    reader = SimpleNamespace(
        read=lambda: RAW,
        read_battle_menu_state=lambda raw: BattleMenuState(BattleMenuPhase.MOVE, selected_move_slot=1),
        read_dialogue_continue_page=lambda: b"new page",
    )
    waits = []
    settle_trainer_dialogue(reader, waits.append, 90, before=RAW, previous_page=b"old page")
    assert sum(waits) == 90
