"""Separate visible START labels from a live native selection cursor."""

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.battle_recovery import _menu_cursor_active


def start_menu_contents(rows):
    """Read the complete START column, even if its cursor RAM is stale."""
    if len(rows) != 18 or any(len(row) != 20 for row in rows):
        return None
    for size in (7, 6):
        labels = tuple(
            "".join(ch for ch in rows[2 + 2 * i][12:].casefold() if ch.isalnum())
            for i in range(size)
        )
        offset = size - 6
        if (
            labels[:offset] == (("pokdex",) if offset else ())
            and labels[offset:offset + 2] == ("pokmon", "item")
            and labels[offset + 2]
            and labels[offset + 3:] == ("save", "option", "exit")
        ):
            return size, offset, offset + 3
    return None


def live_start_rows(rows, cursor):
    """Read actionable rows only from matching geometry and a rendered cursor."""
    contents = start_menu_contents(rows)
    if contents is None or cursor is None:
        return None
    size, pokemon, save = contents
    current = cursor.selected_visible_index
    if (
        (cursor.top_x, cursor.top_y, cursor.maximum_visible_index) != (11, 2, size)
        or not 0 <= current < size
        or rows[2 + 2 * current][11] != ">"
    ):
        return None
    return current, pokemon, save


def read_live_start(reader, rows):
    try:
        cursor = reader.read_menu_cursor_state()
    except ValueError:
        return None
    return live_start_rows(rows, cursor)


def select_strength_pokemon(executor, source_map, source_at, error_type):
    """Enter or use verified START, refusing any uncertain directional input."""
    reader, timing = executor.reader, executor.timing

    def observe():
        executor._yield_live_battle()
        raw = reader.read()
        if (
            raw.map_id != source_map or (raw.player_y, raw.player_x) != source_at
            or not reader.read_input_readiness().ready
            or reader.read_bottom_dialogue_box_visible()
            or reader.read_pending_trainer_battle_identity() is not None
        ):
            raise error_type("Strength START boundary changed before menu input")
        rows = reader.read_screen_text_rows()
        live = (read_live_start(reader, rows)
                if _menu_cursor_active(executor.memory) else None)
        return rows, live

    rows, choice = observe()
    if choice is None:
        if start_menu_contents(rows) is not None or _menu_cursor_active(executor.memory):
            raise error_type("Strength found an unresolved screen before opening START")
        executor._pulse(MacroAction(MacroActionKind.OPEN_MENU), timing.menu_frames)
    for _ in range(timing.max_menu_moves):
        _, choice = observe()
        if choice is None:
            raise error_type("Strength did not observe a live rendered START menu")
        current, pokemon, _ = choice
        if current == pokemon:
            return
        direction = "down" if current < pokemon else "up"
        executor._pulse(MacroAction(MacroActionKind.MOVE, direction), timing.menu_frames)
    raise error_type("Strength did not reach the verified START Pokémon entry")
