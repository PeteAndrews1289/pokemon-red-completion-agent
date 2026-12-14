from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import pytest

from pokemon_red_completion import red_strength_dialogue_recovery as recovery
from pokemon_red_completion.actions import MacroActionKind
from pokemon_red_completion.goal_manager import GoalDecisionOutcome
from pokemon_red_completion.observation import CurrentStrengthBoulder, MapId


@pytest.mark.parametrize("fault", [None, "inactive", "text", "stale", "action", "cash", "stuck", "lost_strength", "moved", "hidden", "moving"])
def test_only_the_retained_boulder_dialogue_can_be_settled(tmp_path, monkeypatch, fault):
    state = b"paid-boulder-stop"
    digest = hashlib.sha256(state).hexdigest()
    step = tmp_path / "native/episode/step-003"
    step.mkdir(parents=True)
    (step / "outcome.json").write_text(json.dumps(dict(error_type="StrengthPlanningError", terminal_state_sha256=digest)))
    action = "pokemon.red:victory-road:final-switch:abc" if fault != "action" else "pokemon.red:another-option"
    (step / "execution-started.json").write_text(json.dumps(dict(selected_binding_ref=action)))
    (tmp_path / "RESULT.json").write_text(json.dumps(dict(state_sha256=digest)))
    (tmp_path / "terminal.state").write_bytes(b"other" if fault == "stale" else state)
    raw = SimpleNamespace(**dict.fromkeys(recovery._PROTECTED, 0))
    raw.map_id = int(MapId.VICTORY_ROAD_2F)
    raw.status_flags_1 = 0 if fault == "inactive" else 1
    ui = SimpleNamespace(open=True)
    emulator = SimpleNamespace(frame_count=0)
    emulator.save_state_bytes = lambda: state if ui.open else b"field"
    boulder = CurrentStrengthBoulder(13, (16, 23), 2, 184, 16)

    def read_boulders():
        if ui.open:
            return (boulder,)
        changes = {
            "moved": {"at": (16, 24)}, "hidden": {"image_index": 255},
            "moving": {"movement_status": 1},
        }
        return (replace(boulder, **changes.get(fault, {"image_index": 180})),)

    reader = SimpleNamespace(
        read=lambda: raw,
        read_bottom_dialogue_box_visible=lambda: ui.open,
        read_screen_text_rows=lambda: ("Other text",) if fault == "text" else (" This requires ", " STRENGTH to move "),
        read_current_strength_boulders=read_boulders,
    )
    runtime = SimpleNamespace(reader=reader, emulator=emulator)
    monkeypatch.setattr(recovery, "_field_ready", lambda candidate: not ui.open)
    actions = SimpleNamespace(actions_executed=0)

    def execute(macro):
        actions.actions_executed += 1
        emulator.frame_count += 1
        if macro.kind == MacroActionKind.CANCEL and fault != "stuck":
            ui.open = False
            if fault == "lost_strength":
                raw.status_flags_1 = 0
            if fault == "cash":
                raw.player_money += 1

    actions.execute = execute
    inventory = recovery.strength_dialogue_inventory(runtime, actions, tmp_path)
    if fault in ("text", "stale", "action", "inactive"):
        assert inventory is None and actions.actions_executed == 0
    elif fault in ("cash", "stuck", "lost_strength", "moved", "hidden", "moving"):
        with pytest.raises(ValueError, match="protected field boundary"):
            inventory.bindings[0].execute()
    else:
        binding = inventory.bindings[0]
        report = binding.execute()
        assert actions.actions_executed == 2 and not ui.open
        assert binding.verify(report).status is GoalDecisionOutcome.SUCCEEDED
