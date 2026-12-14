"""Keep controller waits bounded by the observed native battle-menu transition."""
from __future__ import annotations

from collections.abc import Callable

from .observation import BattleMenuPhase, BattleMenuState, RawGameState


def settle_observed_menu(
    reader,
    wait: Callable[[int], None],
    frames: int,
    *,
    before: RawGameState,
    phase: BattleMenuPhase,
    previous: BattleMenuState | None = None,
) -> None:
    """End the wait early when the same trainer fight exposes a stable fresh cursor."""
    probe_frames = 4
    if before.battle_state != 2 or frames <= 2 * probe_frames:
        wait(frames)
        return

    def expected_menu() -> BattleMenuState | None:
        now = reader.read()
        if (
            now.battle_state != before.battle_state
            or now.map_id != before.map_id
            or now.active_party_index != before.active_party_index
            or now.battler_hp != before.battler_hp
            or now.enemy_species_id != before.enemy_species_id
            or now.enemy_party_position != before.enemy_party_position
            or now.enemy_hp != before.enemy_hp
            or now.battler_pp != before.battler_pp
        ):
            return None
        menu = reader.read_battle_menu_state(now)
        return menu if menu.phase is phase and menu != previous else None

    wait(probe_frames)
    candidate = expected_menu()
    spent = probe_frames
    if candidate is not None:
        wait(probe_frames)
        spent += probe_frames
        if expected_menu() == candidate:
            return
    wait(frames - spent)
