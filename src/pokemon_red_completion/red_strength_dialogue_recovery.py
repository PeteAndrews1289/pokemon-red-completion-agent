"""Recover field control from an authenticated Strength boulder message."""

from hashlib import sha256
import json
from pathlib import Path

from .actions import MacroAction, MacroActionKind
from .gen1_field_moves import STRENGTH_ACTIVE_MASK
from .goal_manager import GoalAvailability, GoalFailureReason, GoalKind, GoalOpportunity, GoalUnavailableReason
from .goal_manager_runtime import ExecutableGoalBinding, GoalBindingSet, GoalExecutionReport, GoalVerification
from .observation import MapId
from .red_player_field_goals import _field_ready

_BOULDER_TEXT = ("This requires", "STRENGTH to move")
_PROTECTED = (
    "map_id", "player_y", "player_x", "badge_bits", "event_flags", "party_species_ids",
    "party_hp", "party_max_hp", "party_levels", "party_status", "party_moves", "party_pp",
    "bag_items", "player_money", "battle_state",
)


def _screen_lines(reader):
    return tuple(line.strip() for line in reader.read_screen_text_rows() if line.strip())


def _field_state(raw):
    return tuple(getattr(raw, key) for key in _PROTECTED)


def _boulder_state(reader):
    # The same visible boulder can redraw with a different image as text closes.
    return tuple(
        (rock.sprite_index, rock.at, rock.movement_status, rock.visible, rock.movement_byte_2)
        for rock in reader.read_current_strength_boulders()
    )


def strength_dialogue_inventory(runtime, actions, parent):
    if not parent or actions is None or getattr(runtime, "reader", None) is None:
        return None
    raw = runtime.reader.read()
    if getattr(raw, "map_id", None) != int(MapId.VICTORY_ROAD_2F) or raw.battle_state != 0:
        return None
    if not (raw.status_flags_1 or 0) & STRENGTH_ACTIVE_MASK:
        return None
    if not runtime.reader.read_bottom_dialogue_box_visible() or _screen_lines(runtime.reader) != _BOULDER_TEXT:
        return None

    parent = Path(parent)
    result_file = parent / "RESULT.json"
    save = parent / "terminal.state"
    steps = sorted(parent.glob("native/episode/step-*/outcome.json"))
    if not result_file.is_file() or not save.is_file() or not steps:
        return None
    last = steps[-1]
    outcome = json.loads(last.read_bytes())
    choice = json.loads(last.with_name("execution-started.json").read_bytes())
    if outcome.get("error_type") != "StrengthPlanningError" or not str(choice.get("selected_binding_ref")).startswith("pokemon.red:victory-road:final-switch:"):
        return None
    physical = runtime.emulator.save_state_bytes()
    fingerprint = sha256(physical).hexdigest()
    result = json.loads(result_file.read_bytes())
    if fingerprint != outcome.get("terminal_state_sha256") or fingerprint != result.get("state_sha256") or physical != save.read_bytes():
        return None

    before = _field_state(raw)
    boulders = _boulder_state(runtime.reader)
    terminal = None

    def execute():
        nonlocal terminal
        if runtime.emulator.save_state_bytes() != physical:
            raise ValueError("Strength dialogue source changed")
        frame, action = runtime.emulator.frame_count, actions.actions_executed
        for _ in range(3):
            if not runtime.reader.read_bottom_dialogue_box_visible():
                break
            if _screen_lines(runtime.reader) != _BOULDER_TEXT:
                raise ValueError("Strength recovery reached a different dialogue")
            actions.execute(MacroAction(MacroActionKind.CANCEL))
            actions.execute(MacroAction(MacroActionKind.WAIT, repeat=120))
        settled = runtime.reader.read()
        if (
            not _field_ready(runtime)
            or _field_state(settled) != before
            or _boulder_state(runtime.reader) != boulders
            or not (settled.status_flags_1 or 0) & STRENGTH_ACTIVE_MASK
        ):
            raise ValueError("Strength recovery changed the protected field boundary")
        terminal = runtime.emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - action, runtime.emulator.frame_count - frame,
            dict(dialogue=list(_BOULDER_TEXT), cleared=True, source=fingerprint, model_queries=0),
        )

    def verify(report):
        if terminal is None or runtime.emulator.save_state_bytes() != terminal or not _field_ready(runtime):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()

    binding = ExecutableGoalBinding(
        "pokemon.red:strength-dialogue-recovery:" + fingerprint, GoalKind.RECOVER_CONTROL,
        0.04, 0.02, execute, verify,
    )
    blocked = GoalOpportunity(
        binding.binding_ref + ":settlement-only", GoalKind.ADVANCE_STORY,
        GoalAvailability.UNAVAILABLE, unavailable_reason=GoalUnavailableReason.TEMPORARILY_BLOCKED,
    )
    return GoalBindingSet((binding.opportunity, blocked), (binding,))
