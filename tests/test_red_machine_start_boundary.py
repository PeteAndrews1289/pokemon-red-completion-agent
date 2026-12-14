from types import SimpleNamespace

import pytest

from pokemon_red_completion import lavender
from pokemon_red_completion.actions import MacroActionKind
from pokemon_red_completion.red_machine_teaching import RedMachineStartUnavailable, _open_lesson_bag


@pytest.mark.parametrize("ready_after", [1, 2, None])
def test_lesson_checks_rendered_start_menu_before_cursor_input(monkeypatch, ready_after):
    inputs = []
    menu_opened = False

    def execute(action):
        nonlocal menu_opened
        inputs.append(action.kind)
        if action.kind is MacroActionKind.OPEN_MENU:
            menu_opened = inputs.count(MacroActionKind.OPEN_MENU) == ready_after

    def select_cursor(actions, emulator, target, timing):
        assert menu_opened
        assert target == 2
        inputs.append(MacroActionKind.MOVE)

    reader = SimpleNamespace(
        read=lambda: SimpleNamespace(battle_state=0),
        read_input_readiness=lambda: SimpleNamespace(ready=True),
        read_bottom_dialogue_box_visible=lambda: False,
        read_overworld_start_menu_visible=lambda: menu_opened,
    )
    monkeypatch.setattr(lavender, "_select_cursor", select_cursor)
    actions = SimpleNamespace(execute=execute)

    if ready_after is None:
        with pytest.raises(RedMachineStartUnavailable):
            _open_lesson_bag(actions, object(), reader, lavender.LavenderTiming())
        assert inputs == [MacroActionKind.OPEN_MENU, MacroActionKind.WAIT] * 2
    else:
        _open_lesson_bag(actions, object(), reader, lavender.LavenderTiming())
        assert inputs == (
            [MacroActionKind.OPEN_MENU, MacroActionKind.WAIT] * ready_after
            + [MacroActionKind.MOVE, MacroActionKind.CONFIRM, MacroActionKind.WAIT]
        )
