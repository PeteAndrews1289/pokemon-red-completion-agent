"""Bounded clean-start teacher for the opening through a verified starter.

The qualified corridors and semantic gates are derived from pret/pokered commit
``1e96034092686d006e863cace09e87273051a3d8`` and independently verified on
the supported ROM. The concluded predecessor contributes only the already
attributed clean-power-on bootstrap; it did not publish this route.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.bootstrap import (
    DEFAULT_NEW_GAME_TIMING,
    NewGameTiming,
    is_bedroom_input_ready,
    is_clean_bedroom_start,
    play_new_game_intro,
)
from pokemon_red_completion.emulator import PyBoyAdapter
from pokemon_red_completion.executor import (
    CountingExecutor,
    ExecutedAction,
    FrameSafeExecutor,
)
from pokemon_red_completion.navigation import Coordinate, path_to_directions
from pokemon_red_completion.observation import (
    SQUIRTLE_SPECIES_ID,
    MapId,
    OpeningControlState,
    OpeningPhase,
    PokemonRedStateReader,
    RawGameState,
    SemanticStateTracker,
    game_mode,
    location_label,
)
from pokemon_red_completion.rom import RomFingerprint
from pokemon_red_completion.route import COMPLETION_QUEST

PRET_POKERED_COMMIT = "1e96034092686d006e863cace09e87273051a3d8"
OPENING_CHECKPOINT_COUNT = 6
SQUIRTLE_LABEL = "squirtle"

BEDROOM_CORRIDOR = (
    Coordinate(3, 6),
    Coordinate(4, 6),
    Coordinate(5, 6),
    Coordinate(5, 5),
    Coordinate(5, 4),
    Coordinate(5, 3),
    Coordinate(5, 2),
    Coordinate(5, 1),
    Coordinate(6, 1),
    Coordinate(7, 1),
)
HOUSE_1F_CORRIDOR = (
    Coordinate(7, 1),
    Coordinate(6, 1),
    Coordinate(6, 2),
    Coordinate(6, 3),
    Coordinate(6, 4),
    Coordinate(6, 5),
    Coordinate(6, 6),
    Coordinate(6, 7),
    Coordinate(5, 7),
    Coordinate(4, 7),
    Coordinate(3, 7),
)
PALLET_CORRIDOR = (
    Coordinate(5, 6),
    Coordinate(6, 6),
    Coordinate(7, 6),
    Coordinate(8, 6),
    Coordinate(8, 5),
    Coordinate(8, 4),
    Coordinate(8, 3),
    Coordinate(8, 2),
    Coordinate(9, 2),
    Coordinate(10, 2),
    Coordinate(10, 1),
)
SQUIRTLE_APPROACH = (
    Coordinate(5, 3),
    Coordinate(5, 4),
    Coordinate(6, 4),
    Coordinate(7, 4),
)


class OpeningChapterError(RuntimeError):
    """Raised when the bounded opening teacher misses a semantic gate."""


@dataclass(frozen=True, slots=True)
class OpeningTiming:
    transition_wait_frames: int = 120
    oak_trigger_wait_frames: int = 360
    dialogue_wait_frames: int = 240
    starter_text_wait_frames: int = 180
    max_escort_pulses: int = 32
    max_starter_confirm_pulses: int = 12
    max_starter_cancel_pulses: int = 12
    max_bedroom_recovery_pulses: int = 32
    bedroom_recovery_wait_frames: int = 240

    def __post_init__(self) -> None:
        for name, value in (
            ("transition_wait_frames", self.transition_wait_frames),
            ("oak_trigger_wait_frames", self.oak_trigger_wait_frames),
            ("dialogue_wait_frames", self.dialogue_wait_frames),
            ("starter_text_wait_frames", self.starter_text_wait_frames),
            ("max_escort_pulses", self.max_escort_pulses),
            ("max_starter_confirm_pulses", self.max_starter_confirm_pulses),
            ("max_starter_cancel_pulses", self.max_starter_cancel_pulses),
            ("max_bedroom_recovery_pulses", self.max_bedroom_recovery_pulses),
            ("bedroom_recovery_wait_frames", self.bedroom_recovery_wait_frames),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


DEFAULT_OPENING_TIMING = OpeningTiming()


@dataclass(frozen=True, slots=True)
class OpeningProgress:
    checkpoint_id: str
    label: str
    completed: int
    total: int
    frames_executed: int


ProgressSink = Callable[[OpeningProgress], None]


@dataclass(frozen=True, slots=True)
class OpeningChapterReport:
    rom: RomFingerprint
    pyboy_version: str
    emulator_window: str
    emulator_speed: int
    clean_power_on: bool
    bedroom_recovery_pulses: int
    bedroom: RawGameState
    downstairs: RawGameState
    outside: RawGameState
    oak_triggered: RawGameState
    selection_ready: RawGameState
    starter: RawGameState
    selection_control: OpeningControlState
    starter_control: OpeningControlState
    facts: frozenset[str]
    verified_objectives: tuple[str, ...]
    next_objective: str | None
    frames_executed: int
    actions_executed: int
    controller_released: bool
    native_options: dict[str, object] | None = None

    @property
    def passed(self) -> bool:
        return (
            self.clean_power_on
            and self.bedroom_recovery_pulses >= 0
            and is_clean_bedroom_start(self.bedroom)
            and self.downstairs.map_id == MapId.REDS_HOUSE_1F
            and self.outside.map_id == MapId.PALLET_TOWN
            and self.selection_control.phase is OpeningPhase.STARTER_SELECTION_READY
            and self.starter_control.phase is OpeningPhase.STARTER_OBTAINED
            and self.starter_control.first_party_species == SQUIRTLE_SPECIES_ID
            and "party:starter_obtained" in self.facts
            and self.controller_released
        )

    def public_dict(self) -> dict[str, object]:
        checkpoints = (
            ("bedroom_ready", "Bedroom input ready", self.bedroom),
            ("downstairs", "Reached Red's house first floor", self.downstairs),
            ("outside", "Exited into Pallet Town", self.outside),
            ("oak_triggered", "Triggered Professor Oak", self.oak_triggered),
            ("selection_ready", "Reached the starter selection gate", self.selection_ready),
            ("starter_obtained", "Selected and verified Squirtle", self.starter),
        )
        return {
            "schema": "opening-chapter-v1",
            "status": "ok" if self.passed else "failed",
            "rom": self.rom.public_dict(),
            "emulator": {
                "name": "PyBoy",
                "version": self.pyboy_version,
                "window": self.emulator_window,
                "speed": self.emulator_speed,
                "human_input": False,
                "save_on_exit": False,
            },
            "clean_power_on": self.clean_power_on,
            "bedroom_recovery_pulses": self.bedroom_recovery_pulses,
            "checkpoints": [
                {
                    "id": checkpoint_id,
                    "label": label,
                    "status": "verified",
                    "state": _public_state(state),
                }
                for checkpoint_id, label, state in checkpoints
            ],
            "starter": {
                "species": SQUIRTLE_LABEL,
                "species_id": SQUIRTLE_SPECIES_ID,
                "party_count": self.starter.party_count,
                "event_verified": self.starter_control.starter_obtained,
                "controls_ready": self.starter_control.all_controls_allowed,
            },
            "facts": sorted(self.facts),
            "objective_progress": {
                "verified": len(self.verified_objectives),
                "total": len(COMPLETION_QUEST),
                "verified_ids": list(self.verified_objectives),
                "next": self.next_objective,
            },
            "frames_executed": self.frames_executed,
            "actions_executed": self.actions_executed,
            "controller_released": self.controller_released,
            "native_options": self.native_options,
        }



_RED_US_REV0 = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"
_NATIVE_OPTIONS_ADDRESS = 0xD355
_DEFAULT_OPTIONS = 0x03
_FAST_OFF_SHIFT = 0x81
_MENU_CURSOR = 0xCC30
_TOP_MENU_Y = 0xCC24
_SCREEN = 0xC3A0


def _native_game_options(emulator):
    return emulator.read_u8(_NATIVE_OPTIONS_ADDRESS)


def _native_names(emulator):
    # Player name precedes party count D163. Rival follows the money BCD D347.
    return tuple(
        bytes(emulator.read_u8(start + offset) for offset in range(11))
        for start in (0xD158, 0xD34A)
    )


def _live_cursor_at(emulator, row, column):
    cursor = emulator.read_u8(_MENU_CURSOR) | (emulator.read_u8(_MENU_CURSOR + 1) << 8)
    shown = _SCREEN + 20 * row + column
    return cursor == shown and emulator.read_u8(shown) == 0xED


def _bedroom_start_menu_index(reader, emulator):
    # The native start screen has six rows before Oak issues the Pokédex.
    try:
        cursor = reader.read_menu_cursor_state()
    except ValueError:
        return None
    if (
        (cursor.top_y, cursor.top_x, cursor.maximum_visible_index) != (2, 11, 6)
        or not 0 <= cursor.selected_visible_index < 6
    ):
        return None
    rows = reader.read_screen_text_rows()
    expected = {4: "ITEM", 8: "SAVE", 10: "OPTION", 12: "EXIT"}
    for row, label in expected.items():
        if rows[row][12:].strip() != label:
            return None
    index = cursor.selected_visible_index
    return index if _live_cursor_at(emulator, 2 + 2 * index, 11) else None


def _options_cursor_visible(reader, emulator, row, column, options):
    if (emulator.read_u8(_TOP_MENU_Y), emulator.read_u8(_TOP_MENU_Y + 1)) != (row, column):
        return False
    rows = reader.read_screen_text_rows()
    if tuple(rows[i].strip() for i in (1, 6, 11, 16)) != (
        "TEXT SPEED", "BATTLE ANIMATION", "BATTLE STYLE", "CANCEL",
    ):
        return False
    return _native_game_options(emulator) == options and _live_cursor_at(emulator, row, column)


def _wait_for_options_witness(executor, predicate, label):
    for attempt in range(9):
        if predicate():
            return
        if attempt < 8:
            _wait(executor, 8)
    raise OpeningChapterError(f"Native Options did not expose {label} within its declared bound")


def _apply_native_fast_options(executor, reader, emulator, bedroom):
    def bedroom_ready(raw):
        return (
            is_bedroom_input_ready(raw, reader.read_bedroom_input_state())
            and reader.read_opening_control_state(raw).phase is OpeningPhase.BEDROOM_READY
            and reader.read_input_readiness().ready
            and not reader.read_bottom_dialogue_box_visible()
            and not emulator.pressed_buttons
        )

    if (
        emulator.fingerprint.sha256 != _RED_US_REV0
        or (bedroom.map_id, bedroom.player_x, bedroom.player_y, bedroom.party_count)
            != (int(MapId.REDS_HOUSE_2F), 3, 6, 0)
        or not bedroom_ready(bedroom)
        or _native_game_options(emulator) != _DEFAULT_OPTIONS
    ):
        raise OpeningChapterError("Native Options requires the authenticated fresh bedroom and default settings")

    options_start_frame = emulator.frame_count
    options_start_actions = executor.actions_executed
    names = _native_names(emulator)

    executor.execute(MacroAction(MacroActionKind.OPEN_MENU))
    _wait_for_options_witness(executor, lambda: _bedroom_start_menu_index(reader, emulator) == 0, "the pre-Pokédex START menu")
    for index in range(1, 5):
        executor.execute(MacroAction(MacroActionKind.MOVE, "down"))
        _wait_for_options_witness(executor, lambda: _bedroom_start_menu_index(reader, emulator) == index, "the next START cursor")
    executor.execute(MacroAction(MacroActionKind.CONFIRM))
    _wait_for_options_witness(executor, lambda: _options_cursor_visible(reader, emulator, 3, 7, 0x03), "TEXT SPEED MEDIUM with default options")

    for direction, row, column, options, label in (
        ("left", 3, 1, 0x01, "TEXT SPEED FAST"),
        ("down", 8, 1, 0x01, "BATTLE ANIMATION ON"),
        ("right", 8, 10, _FAST_OFF_SHIFT, "BATTLE ANIMATION OFF with SHIFT preserved"),
    ):
        executor.execute(MacroAction(MacroActionKind.MOVE, direction))
        _wait_for_options_witness(executor, lambda: _options_cursor_visible(reader, emulator, row, column, options), label)

    executor.execute(MacroAction(MacroActionKind.CANCEL))
    _wait_for_options_witness(executor, lambda: _bedroom_start_menu_index(reader, emulator) == 4, "the returning START menu")
    # Restore the same remembered START cursor the stock opening would leave.
    for index in range(3, -1, -1):
        executor.execute(MacroAction(MacroActionKind.MOVE, "up"))
        _wait_for_options_witness(executor, lambda: _bedroom_start_menu_index(reader, emulator) == index, "the previous START cursor")
    executor.execute(MacroAction(MacroActionKind.CANCEL))
    _wait_for_options_witness(executor, lambda: bedroom_ready(reader.read()), "the original ready bedroom")

    if (
        reader.read() != bedroom
        or _native_names(emulator) != names
        or _native_game_options(emulator) != _FAST_OFF_SHIFT
    ):
        raise OpeningChapterError("Native Options changed the bedroom facts or failed to persist")
    return {
        "authority": "declared_ordinary_cartridge_options",
        "input_only": True,
        "before": _DEFAULT_OPTIONS,
        "after": _FAST_OFF_SHIFT,
        "map_id": bedroom.map_id,
        "player_x": bedroom.player_x,
        "player_y": bedroom.player_y,
        "names_preserved": True,
        "starter_combat_choice_authority_unchanged": True,
        "controller_actions": executor.actions_executed - options_start_actions,
        "controller_frames": emulator.frame_count - options_start_frame,
    }


class OpeningExecutor(Protocol):
    def execute(self, action: MacroAction) -> ExecutedAction: ...


def run_opening_chapter(
    rom_path: str | Path,
    *,
    watch: bool = False,
    speed: int | None = None,
    new_game_timing: NewGameTiming = DEFAULT_NEW_GAME_TIMING,
    opening_timing: OpeningTiming = DEFAULT_OPENING_TIMING,
    progress: ProgressSink | None = None,
    _emulator: PyBoyAdapter | None = None,
    _executor: OpeningExecutor | None = None,
) -> OpeningChapterReport:
    emulator_context = (
        PyBoyAdapter(rom_path, watch=watch, speed=speed)
        if _emulator is None
        else nullcontext(_emulator)
    )
    with emulator_context as emulator:
        reader = PokemonRedStateReader(emulator)
        initial = reader.read()
        tracker = SemanticStateTracker(initial)
        executor = CountingExecutor(
            _executor or FrameSafeExecutor(emulator, new_game_timing.controller_timing())
        )

        play_new_game_intro(executor, timing=new_game_timing)
        bedroom, bedroom_recovery_pulses = _advance_to_bedroom_ready(
            executor,
            reader,
            opening_timing,
        )
        _emit(progress, emulator, "bedroom_ready", "Bedroom input ready", 1)

        native_options = _apply_native_fast_options(executor, reader, emulator, bedroom)

        downstairs = _follow_corridor(
            executor,
            reader,
            MapId.REDS_HOUSE_2F,
            BEDROOM_CORRIDOR,
            final_map=MapId.REDS_HOUSE_1F,
        )
        _wait(executor, opening_timing.transition_wait_frames)
        downstairs = reader.read()
        if (
            downstairs.map_id != MapId.REDS_HOUSE_1F
            or downstairs.player_x != 7
            or downstairs.player_y != 1
            or reader.read_opening_control_state(downstairs).phase is not OpeningPhase.DOWNSTAIRS
        ):
            raise OpeningChapterError("The clean run missed Red's house first-floor gate.")
        _emit(progress, emulator, "downstairs", "Reached Red's house first floor", 2)

        _follow_corridor(
            executor,
            reader,
            MapId.REDS_HOUSE_1F,
            HOUSE_1F_CORRIDOR,
        )
        executor.execute(MacroAction(MacroActionKind.MOVE, "down"))
        if reader.read().map_id != MapId.PALLET_TOWN:
            raise OpeningChapterError("The clean run failed the front-door transition.")
        _wait(executor, opening_timing.transition_wait_frames)
        outside = reader.read()
        if (
            outside.map_id != MapId.PALLET_TOWN
            or outside.player_x != 5
            or outside.player_y != 6
            or reader.read_opening_control_state(outside).phase is not OpeningPhase.PALLET_FREE
        ):
            raise OpeningChapterError("The clean run missed the stable Pallet Town gate.")
        _emit(progress, emulator, "outside", "Exited into Pallet Town", 3)

        oak_triggered = _follow_corridor(
            executor,
            reader,
            MapId.PALLET_TOWN,
            PALLET_CORRIDOR,
        )
        oak_control = reader.read_opening_control_state(oak_triggered)
        if oak_control.phase is not OpeningPhase.OAK_ESCORT:
            raise OpeningChapterError("The clean run failed to trigger Professor Oak.")
        _emit(progress, emulator, "oak_triggered", "Triggered Professor Oak", 4)

        _wait(executor, opening_timing.oak_trigger_wait_frames)
        selection_ready, selection_control = _advance_until_phase(
            executor,
            reader,
            OpeningPhase.STARTER_SELECTION_READY,
            opening_timing.max_escort_pulses,
            opening_timing.dialogue_wait_frames,
            prefer_cancel=False,
        )
        _emit(
            progress,
            emulator,
            "selection_ready",
            "Reached the starter selection gate",
            5,
        )

        _follow_corridor(
            executor,
            reader,
            MapId.OAKS_LAB,
            SQUIRTLE_APPROACH,
        )
        executor.execute(MacroAction(MacroActionKind.MOVE, "up"))
        faced_ball = reader.read()
        if (
            faced_ball.map_id != MapId.OAKS_LAB
            or faced_ball.player_x != 7
            or faced_ball.player_y != 4
        ):
            raise OpeningChapterError("The teacher failed to face Squirtle's Poké Ball.")
        executor.execute(MacroAction(MacroActionKind.INTERACT))
        _wait(executor, opening_timing.dialogue_wait_frames)

        _advance_until_party(
            executor,
            reader,
            opening_timing.max_starter_confirm_pulses,
            opening_timing.starter_text_wait_frames,
        )
        starter, starter_control = _advance_until_phase(
            executor,
            reader,
            OpeningPhase.STARTER_OBTAINED,
            opening_timing.max_starter_cancel_pulses,
            opening_timing.dialogue_wait_frames,
            prefer_cancel=True,
        )
        if starter_control.first_party_species != SQUIRTLE_SPECIES_ID:
            raise OpeningChapterError("The verified starter is not Squirtle.")
        if _native_game_options(emulator) != _FAST_OFF_SHIFT:
            raise OpeningChapterError("Native Options did not persist through the Squirtle opening")
        state = tracker.observe(starter)
        _emit(progress, emulator, "starter_obtained", "Selected and verified Squirtle", 6)

        verified_objectives = tuple(
            objective.id
            for objective in COMPLETION_QUEST.topological_order()
            if objective.completion_facts.issubset(state.facts)
        )
        available = COMPLETION_QUEST.available_objectives(state)
        next_objective = available[0].id if available else None
        report = OpeningChapterReport(
            rom=emulator.fingerprint,
            pyboy_version=emulator.pyboy_version,
            emulator_window=emulator.window_name,
            emulator_speed=emulator.speed,
            clean_power_on="system:clean_power_on" in state.facts,
            bedroom_recovery_pulses=bedroom_recovery_pulses,
            bedroom=bedroom,
            downstairs=downstairs,
            outside=outside,
            oak_triggered=oak_triggered,
            selection_ready=selection_ready,
            starter=starter,
            selection_control=selection_control,
            starter_control=starter_control,
            facts=state.facts,
            verified_objectives=verified_objectives,
            next_objective=next_objective,
            frames_executed=emulator.frame_count,
            actions_executed=executor.actions_executed,
            controller_released=not emulator.pressed_buttons,
            native_options=native_options,
        )
        if not report.passed:
            raise OpeningChapterError("Opening chapter evidence failed its public contract.")
        return report


def _advance_to_bedroom_ready(
    executor: OpeningExecutor,
    reader: PokemonRedStateReader,
    timing: OpeningTiming,
) -> tuple[RawGameState, int]:
    """Recover a timing-shifted intro until the exact bedroom gate is ready."""

    actions = (
        MacroActionKind.OPEN_MENU,
        MacroActionKind.CONFIRM,
        MacroActionKind.CONFIRM,
        MacroActionKind.CONFIRM,
    )
    input_pulses = 0
    settling_waits = 0
    while True:
        state = reader.read()
        input_state = reader.read_bedroom_input_state()
        control = reader.read_opening_control_state(state)
        if (
            is_bedroom_input_ready(state, input_state)
            and control.phase is OpeningPhase.BEDROOM_READY
        ):
            return state, input_pulses
        if state.game_started and not is_clean_bedroom_start(state):
            raise OpeningChapterError(
                "The timing-shifted intro entered an unexpected in-game boundary."
            )
        if is_clean_bedroom_start(state):
            if settling_waits == timing.max_bedroom_recovery_pulses:
                break
            settling_waits += 1
            _wait(executor, timing.bedroom_recovery_wait_frames)
            continue
        if input_pulses == timing.max_bedroom_recovery_pulses:
            break
        executor.execute(MacroAction(actions[input_pulses % len(actions)]))
        input_pulses += 1
        _wait(executor, timing.bedroom_recovery_wait_frames)
    raise OpeningChapterError("The clean run missed the bounded input-ready bedroom gate.")


def _follow_corridor(
    executor: CountingExecutor,
    reader: PokemonRedStateReader,
    map_id: MapId,
    path: tuple[Coordinate, ...],
    *,
    final_map: MapId | None = None,
) -> RawGameState:
    state = reader.read()
    if state.map_id != map_id or state.player_x != path[0].x or state.player_y != path[0].y:
        raise OpeningChapterError(
            f"Qualified corridor has unexpected origin for {map_id.name.lower()}."
        )

    directions = path_to_directions(path)
    for index, direction in enumerate(directions, start=1):
        executor.execute(MacroAction(MacroActionKind.MOVE, direction.value))
        state = reader.read()
        expected_map = final_map if final_map is not None and index == len(directions) else map_id
        expected = path[index]
        if (
            state.map_id != expected_map
            or state.player_x != expected.x
            or state.player_y != expected.y
        ):
            raise OpeningChapterError(
                f"Qualified corridor diverged at step {index} in {map_id.name.lower()}."
            )
    return state


def _advance_until_phase(
    executor: CountingExecutor,
    reader: PokemonRedStateReader,
    target: OpeningPhase,
    max_pulses: int,
    wait_frames: int,
    *,
    prefer_cancel: bool,
) -> tuple[RawGameState, OpeningControlState]:
    for pulse in range(max_pulses + 1):
        raw = reader.read()
        control = reader.read_opening_control_state(raw)
        if control.phase is target:
            return raw, control
        if pulse == max_pulses:
            break
        if prefer_cancel and control.cancel_allowed:
            executor.execute(MacroAction(MacroActionKind.CANCEL))
        elif not prefer_cancel and control.confirm_allowed:
            executor.execute(MacroAction(MacroActionKind.CONFIRM))
        else:
            _wait(executor, 24)
        _wait(executor, wait_frames)
    raise OpeningChapterError(f"Opening dialogue failed to reach {target.value}.")


def _advance_until_party(
    executor: CountingExecutor,
    reader: PokemonRedStateReader,
    max_pulses: int,
    wait_frames: int,
) -> RawGameState:
    for pulse in range(max_pulses + 1):
        raw = reader.read()
        control = reader.read_opening_control_state(raw)
        if raw.party_count:
            if control.first_party_species != SQUIRTLE_SPECIES_ID:
                raise OpeningChapterError("Starter selection produced an unexpected species.")
            return raw
        if pulse == max_pulses:
            break
        if control.confirm_allowed:
            executor.execute(MacroAction(MacroActionKind.CONFIRM))
        else:
            _wait(executor, 24)
        _wait(executor, wait_frames)
    raise OpeningChapterError("Starter selection failed to populate the party.")


def _wait(executor: OpeningExecutor, frames: int) -> None:
    executor.execute(MacroAction(MacroActionKind.WAIT, repeat=frames))


def _emit(
    sink: ProgressSink | None,
    emulator: PyBoyAdapter,
    checkpoint_id: str,
    label: str,
    completed: int,
) -> None:
    if sink is not None:
        sink(
            OpeningProgress(
                checkpoint_id=checkpoint_id,
                label=label,
                completed=completed,
                total=OPENING_CHECKPOINT_COUNT,
                frames_executed=emulator.frame_count,
            )
        )


def _public_state(state: RawGameState) -> dict[str, object]:
    return {
        "mode": game_mode(state).value,
        "map_id": state.map_id,
        "location": location_label(state.map_id),
        "player_x": state.player_x,
        "player_y": state.player_y,
        "party_count": state.party_count,
        "battle_state": state.battle_state,
    }
