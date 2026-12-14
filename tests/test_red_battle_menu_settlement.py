"""Exercise the native trainer-menu probe without starting an emulator."""
from dataclasses import replace
from types import SimpleNamespace

from pokemon_red_completion.observation import BattleMenuPhase, BattleMenuState, RawGameState
from pokemon_red_completion.red_battle_menu_settlement import settle_observed_menu


def setup():
    raw = RawGameState(
        game_started=True, map_id=245, player_x=0, player_y=0, party_count=1, battle_state=2,
        active_party_index=0, active_party_hp=50, enemy_species_id=108, enemy_party_position=1,
        enemy_hp=35, active_party_pp=(4, 13, 0, 2),
    )
    opening = BattleMenuState(BattleMenuPhase.MAIN, selected_main_command=0)
    moves = BattleMenuState(BattleMenuPhase.MOVE, selected_move_slot=1)
    return raw, opening, moves


def test_stable_native_move_menu_ends_the_wait():
    raw, opening, moves = setup()
    waits = []
    reader = SimpleNamespace(read=lambda: raw, read_battle_menu_state=lambda raw: moves)
    settle_observed_menu(reader, waits.append, 120, before=raw, phase=moves.phase, previous=opening)
    assert waits == [4, 4]


def test_stale_cursor_uses_the_original_wait():
    raw, opening, _ = setup()
    waits = []
    reader = SimpleNamespace(read=lambda: raw, read_battle_menu_state=lambda raw: opening)
    settle_observed_menu(reader, waits.append, 30, before=raw, phase=opening.phase, previous=opening)
    assert waits == [4, 26]


def test_transient_cursor_uses_the_original_wait():
    raw, opening, moves = setup()
    menus = iter((moves, opening))
    reader = SimpleNamespace(read=lambda: raw, read_battle_menu_state=lambda raw: next(menus))
    waits = []
    settle_observed_menu(reader, waits.append, 120, before=raw, phase=moves.phase, previous=opening)
    assert waits == [4, 4, 112]


def test_changed_pp_uses_the_original_wait():
    raw, opening, moves = setup()
    reader = SimpleNamespace(
        read=lambda: replace(raw, active_party_pp=(3, 13, 0, 2)),
        read_battle_menu_state=lambda raw: moves,
    )
    waits = []
    settle_observed_menu(reader, waits.append, 30, before=raw, phase=moves.phase, previous=opening)
    assert waits == [4, 26]


def test_keep_the_original_wait_outside_native_trainer_battles():
    raw, _, moves = setup()
    waits = []
    settle_observed_menu(None, waits.append, 30, before=replace(raw, battle_state=1), phase=moves.phase)
    assert waits == [30]
