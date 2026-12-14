"""Stop waiting for a trainer turn once the next native dialogue or menu is stable."""
from __future__ import annotations

from collections.abc import Callable

from .observation import BattleMenuPhase, RawGameState


def settle_trainer_dialogue(
    reader,
    wait: Callable[[int], None],
    frames: int,
    *,
    before: RawGameState,
    previous_page: bytes | None,
) -> None:
    """Probe after an existing advance input while keeping its original wait bound."""
    hold = 4
    spent = 0

    def boundary():
        raw = reader.read()
        if raw.battle_state != 2 or raw.map_id != before.map_id:
            return None
        menu = reader.read_battle_menu_state(raw)
        if menu.phase is BattleMenuPhase.MAIN and (raw.battler_hp or 0) > 0 and (raw.enemy_hp or 0) > 0:
            return ("main", raw.active_party_index, raw.enemy_party_position, menu)
        if menu.phase is BattleMenuPhase.UNKNOWN:
            page = reader.read_dialogue_continue_page()
            if page is not None and page != previous_page:
                return ("dialogue", page)
        return None

    for target in (12, 36, 68):
        if target + hold >= frames:
            break
        wait(target - spent)
        spent = target
        observed = boundary()
        if observed is not None:
            wait(hold)
            spent += hold
            if boundary() == observed:
                return
    wait(frames - spent)
