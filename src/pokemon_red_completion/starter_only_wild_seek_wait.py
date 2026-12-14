"""Bounded polling only after already-settled strict-solo nonencounter moves."""

from collections import Counter

from .actions import MacroAction, MacroActionKind
from .battle_recovery import _menu_cursor_active
from .gen1_route_runtime import Gen1TraversalObserver
from .observation import OverworldMovementMode
from .red_party import PokemonRedPartyReader
from .starter_only_start_menu import start_menu_contents


_STOCK_WAIT = 120
_POLL = 12
_DY = {"up": -1, "down": 1}
_ALLOWED_MODES = (OverworldMovementMode.WALKING, OverworldMovementMode.SURFING)


class WildFieldWait:
    """Only alter the post-input waits of one admitted wild-training outing."""

    def __init__(self, actions, reader, emulator, trainee_ref):
        self.actions = actions
        self.reader = reader
        self.emulator = emulator
        self.trainee_ref = trainee_ref
        self.party = PokemonRedPartyReader(emulator)
        self.observer = Gen1TraversalObserver(reader)
        self.counts = {phase: Counter() for phase in ("seek",)}

    def summary(self):
        return {phase: dict(counts) for phase, counts in self.counts.items()}

    def _same_head(self):
        return tuple(self.party.preparation_specimen_refs()[:1]) == (self.trainee_ref,)

    def _wait(self, phase, frames):
        counts = self.counts[phase]
        counts["wait_actions"] += 1
        counts["requested_wait_frames"] += frames
        self.actions.execute(MacroAction(MacroActionKind.WAIT, repeat=frames))

    def _stock(self, phase):
        counts = self.counts[phase]
        counts["waits"] += 1
        counts["stock_frames_for_same_wait_count"] += _STOCK_WAIT
        counts["stock_fallbacks"] += 1
        self._wait(phase, _STOCK_WAIT)

    def _blocked_menu(self):
        return (
            _menu_cursor_active(self.emulator)
            or self.reader.read_fly_menu_state() is not None
            or start_menu_contents(self.reader.read_screen_text_rows()) is not None
        )

    def _field(self, raw, map_id, at, mode):
        if (
            raw.battle_state != 0 or raw.map_id != map_id
            or (raw.player_y, raw.player_x) != at
            or self.emulator.pressed_buttons
            or not self.reader.read_input_readiness().ready
            or self.reader.read_bottom_dialogue_box_visible()
            or self.reader.read_overworld_movement_mode() != mode
            or self._blocked_menu()
        ):
            return None
        readback = self.observer.observe()
        if (
            readback.map_id != map_id or readback.at != at
            or readback.interruption is not None or not readback.ready
            or readback.mode != mode.traversal_mode or not self._same_head()
        ):
            return None
        return ("field", map_id, at, mode, raw.party_hp, raw.party_status)

    def seek(self, raw, corridor, direction):
        start = (raw.player_y, raw.player_x)
        goal = corridor.terminal_at if start == corridor.origin_at else corridor.origin_at
        mode = self.reader.read_overworld_movement_mode()
        move = MacroAction(MacroActionKind.MOVE, direction)
        if mode not in _ALLOWED_MODES or goal != (start[0] + _DY[direction], start[1]):
            self.actions.execute(move)
            self._stock("seek")
            return
        if self._field(raw, corridor.map_id, start, mode) is None:
            raise RuntimeError("accelerated wild seek lacks its verified departure")
        self.actions.execute(move)
        current = self.reader.read()
        if current.battle_state == 1:
            self.counts["seek"]["battle_introduction_stock_waits"] += 1
            self._stock("seek")
            return
        first = self._field(current, corridor.map_id, goal, mode)
        if first is None:
            self._stock("seek")
            return

        counts = self.counts["seek"]
        counts["waits"] += 1
        counts["stock_frames_for_same_wait_count"] += _STOCK_WAIT
        self._wait("seek", _POLL)
        current = self.reader.read()
        if self._field(current, corridor.map_id, goal, mode) == first:
            counts["early_nonencounter_acknowledgements"] += 1
            counts["frames_skipped_at_acknowledged_waits"] += _STOCK_WAIT - _POLL
            return
        counts["late_stock_duration_fallbacks"] += 1
        if current.battle_state == 1:
            counts["late_battle_stock_duration_fallbacks"] += 1
        self._wait("seek", _STOCK_WAIT - _POLL)
