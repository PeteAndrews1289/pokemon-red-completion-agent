"""Private, bounded native Red SAVE and forced-helper recovery on one cartridge.

The owner supplies its existing action executor, frame/input-metered primitive
controller, native 60 Hz clock reader, and durable event sink. No emulator
savestate, CPU reset, hard reset, RAM write, or unmetered controller is needed.
"""
from dataclasses import asdict, dataclass
from hashlib import sha256

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.battle_recovery import _forced_party_menu_ready, _menu_cursor_active
from pokemon_red_completion.observation import BattleMenuPhase, RamAddress
from pokemon_red_completion.provenance import canonical_sha256
from pokemon_red_completion.red_party import PokemonRedPartyReader
from pokemon_red_completion.red_postgame import continue_action, continue_menu_visible
from .starter_only_start_menu import live_start_rows, start_menu_contents

CHORD = ("a", "b", "select", "start")
CHORD_HOLD_FRAMES = 16
CHORD_RELEASE_FRAMES = 32
CONTINUE_DRAW_FRAMES = 32
WAIT_PULSE = 8
SAVE_BOUND = 100
CONTINUE_BOUND = 260
STARTER_SPECIES = (177, 179, 28)


class SaveRecoveryError(RuntimeError):
    """A native save or restore lacks exact control or custody proof."""


@dataclass(frozen=True, slots=True)
class NativeSaveAnchor:
    snapshot: dict
    clock_before_save: int
    clock_after_save: int
    saved_at_frame: int
    save_bank_sha256: str

    @property
    def digest(self):
        return canonical_sha256(asdict(self))


def _normal(value):
    return " ".join(value.replace(">", " ").split()).casefold()


def _start_save_index(rows, cursor):
    live = live_start_rows(rows, cursor)
    return live[2] if live is not None else None


def _known_save_screen(rows):
    return (_normal(rows[2][5:11]) == "player"
            and _normal(rows[4][5:11]) == "badges")


def _is_save_prompt(rows):
    return (_known_save_screen(rows)
            and [_normal(rows[index][1:19]).rstrip("?") for index in (14, 16)]
                == ["would you like to", "save the game"])


def _visible_yes_no(rows, cursor):
    if (cursor is None or (cursor.top_x, cursor.top_y, cursor.maximum_visible_index) != (1, 8, 1)
            or cursor.selected_visible_index not in (0, 1)):
        return False
    return any(
        _normal(rows[8][2:5]) == "yes" and _normal(rows[8+stride][2:5]) == "no"
        and rows[8+cursor.selected_visible_index*stride][1] == ">"
        for stride in (1, 2)
    )


def _save_complete(rows):
    last_lines = [_normal(rows[index][1:19]).rstrip("!") for index in (14, 16)]
    player = _normal(rows[2][12:19])
    return _known_save_screen(rows) and bool(player) and last_lines == [f"{player} saved", "the game"]


class NativeSaveRecovery:
    """Own the most recent authenticated SAVE in one live emulator session.

    The helper can be sent out by neither this component nor its fixtures. Call
    reset only at the observed forced replacement menu after the starter faints.
    """

    def __init__(self, runtime, actions, metered_controller, read_clock, record):
        self.runtime = runtime
        self.reader = runtime.reader
        self.emulator = runtime.emulator
        self.actions = actions
        self.controller = metered_controller
        self.read_clock = read_clock
        self.record = record
        self.last_save = None
        self._last_save_digest = None

    def _clock(self):
        ticks = self.read_clock()
        if type(ticks) is not int or ticks < 0:
            raise SaveRecoveryError("native play-clock reading is invalid")
        return ticks

    def _rows(self):
        rows = self.reader.read_screen_text_rows()
        if len(rows) != 18 or any(len(row) != 20 for row in rows):
            raise SaveRecoveryError("visible Red screen geometry differs")
        return rows

    def _cursor(self):
        try:
            return self.reader.read_menu_cursor_state()
        except ValueError:
            # Unsettled VRAM and inactive menu bytes are common in fades.
            return None

    def _field_ready(self):
        raw = self.reader.read()
        if not (raw.game_started and raw.battle_state == 0 and self.reader.read_input_readiness().ready
                and not self.reader.read_bottom_dialogue_box_visible() and not self.emulator.pressed_buttons
                and not _menu_cursor_active(self.emulator)):
            return False
        rows = self._rows()
        return (start_menu_contents(rows) is None
                and not any("new game" in _normal(row) for row in rows))

    def _pulse(self, kind, value=None):
        self.actions.execute(MacroAction(kind, value))
        self._wait()

    def _wait(self, frames=WAIT_PULSE):
        self.actions.execute(MacroAction(MacroActionKind.WAIT, repeat=frames))

    def _assert_shared_controller(self):
        if (self.controller.frame_count != self.emulator.frame_count
                or self.controller.pressed_buttons != self.emulator.pressed_buttons
                or self.emulator.pressed_buttons):
            raise SaveRecoveryError("controller and live cartridge do not share a released boundary")

    def _save_bank(self):
        # Bank 1 is the cartridge's main save, distinct from emulator savestates
        # and safe to inspect through the restricted read-only SRAM interface.
        frame = self.emulator.frame_count
        saved = self.controller.read_cartridge_ram(1, 0xA000, 0x2000)
        if not isinstance(saved, bytes) or len(saved) != 0x2000 or self.emulator.frame_count != frame:
            raise SaveRecoveryError("native save bank observation differs")
        return sha256(saved).hexdigest()

    def _party_refs(self):
        return PokemonRedPartyReader(self.emulator).preparation_specimen_refs()

    def _snapshot(self):
        frame = self.emulator.frame_count
        raw = self.reader.read()
        refs = self._party_refs()
        party_keys = (
            "party_species_ids", "party_levels", "party_hp", "party_max_hp",
            "party_stats", "party_status", "party_moves", "party_pp",
        )
        fields = {key: getattr(raw, key) for key in party_keys}
        if (not 1 <= len(refs) <= 6 or len(refs) != len(set(refs)) or len(refs) != raw.party_count
                or any(value is None or len(value) != raw.party_count for value in fields.values())
                or not isinstance(raw.event_flags, bytes) or raw.bag_items is None or raw.player_money is None
                or any(type(getattr(raw, name)) is not int for name in ("map_id", "player_y", "player_x", "badge_bits"))):
            raise SaveRecoveryError("save custody observation is incomplete")
        party = PokemonRedPartyReader(self.emulator).read()
        boxes = self.reader.read_all_box_states()
        pokedex = self.reader.read_pokedex_state()
        snapshot = {
            "field": [raw.map_id, raw.player_y, raw.player_x],
            "refs": list(refs),
            "party": [asdict(member) for member in party.members],
            "party_resources": fields,
            "cash": raw.player_money,
            "bag": raw.bag_items,
            "badge_bits": raw.badge_bits,
            "event_flags": raw.event_flags.hex(),
            "pokedex": {"owned_species": sorted(pokedex.owned_species),
                        "seen_species": sorted(pokedex.seen_species)},
            "boxes": asdict(boxes),
            "boxed_specimens": [asdict(specimen) for specimen in self.reader.read_box_specimen_identities()],
            "boxed_move_members": [
                [asdict(member) for member in self.reader.read_box_move_members(box_index)]
                for box_index, count in enumerate(boxes.counts)
                if count
            ],
            "pc_items": self.reader.read_pc_items(),
        }
        if self.emulator.frame_count != frame or self.emulator.pressed_buttons:
            raise SaveRecoveryError("save custody inspection changed native control")
        return snapshot

    def save(self, *, starter_ref):
        self._assert_shared_controller()
        if not self._field_ready():
            raise SaveRecoveryError("native SAVE requires a settled ready field")
        before = self._snapshot()
        starter = before["party_resources"]
        if (not starter_ref or before["refs"][0] != starter_ref
                or starter["party_species_ids"][0] not in STARTER_SPECIES or starter["party_hp"][0] <= 0):
            raise SaveRecoveryError("native SAVE origin lacks the healthy starter in party slot one")
        before_frame = self.emulator.frame_count
        clock_before = self._clock()
        bank_before = self._save_bank()
        event_ref = canonical_sha256(before)
        self.record("native-save-start", dict(frame=before_frame, cartridge_clock=clock_before, snapshot_sha256=event_ref))
        self.last_save = None  # A partly committed save invalidates an earlier witness.
        self._last_save_digest = None
        try:
            self._pulse(MacroActionKind.OPEN_MENU)
            self._select_save()
            self._confirm_save()
            self._settle_save_result()
            if self._snapshot() != before:
                raise SaveRecoveryError("native SAVE changed protected party, field, story or storage")
            anchor = NativeSaveAnchor(before, clock_before, self._clock(), self.emulator.frame_count, self._save_bank())
            if anchor.clock_after_save < clock_before or anchor.save_bank_sha256 == bank_before:
                raise SaveRecoveryError("native SAVE did not verify a fresh cartridge-bank commit")
            self.record("native-save-verified", dict(anchor_sha256=anchor.digest, frame=anchor.saved_at_frame,
                        spent_frames=anchor.saved_at_frame-before_frame, cartridge_clock=anchor.clock_after_save,
                        bank_sha256=anchor.save_bank_sha256, snapshot_sha256=event_ref))
        except Exception as error:
            self.record("native-save-failed", dict(frame=self.emulator.frame_count,
                        spent_frames=self.emulator.frame_count-before_frame, reason=str(error)))
            raise
        self.last_save = anchor
        self._last_save_digest = anchor.digest
        return anchor

    def _select_save(self):
        for _ in range(SAVE_BOUND):
            rows = self._rows()
            cursor = self._cursor()
            to = _start_save_index(rows, cursor)
            if to is None:
                self._wait()
            elif cursor.selected_visible_index == to:
                self._pulse(MacroActionKind.CONFIRM)
                return
            else:
                self._pulse(MacroActionKind.MOVE, "down" if to > cursor.selected_visible_index else "up")
        raise SaveRecoveryError("verified SAVE Start-menu row did not settle")

    def _confirm_save(self):
        for _ in range(SAVE_BOUND):
            rows = self._rows()
            cursor = self._cursor()
            if _is_save_prompt(rows) and _visible_yes_no(rows, cursor):
                if cursor.selected_visible_index == 0:
                    self._pulse(MacroActionKind.CONFIRM)
                    return
                self._pulse(MacroActionKind.MOVE, "up")
            else:
                self._wait()
        raise SaveRecoveryError("verified native SAVE confirmation did not settle")

    def _settle_save_result(self):
        proof = False
        dismissed_label_column = False
        refreshed_label_column = False
        for _ in range(SAVE_BOUND):
            rows = self._rows()
            if any("older file" in _normal(row) for row in rows[13:]):
                raise SaveRecoveryError("native SAVE offered to overwrite a different save")
            if _save_complete(rows):
                proof = True
                self._pulse(MacroActionKind.CANCEL)
                continue
            if proof and self._field_ready():
                return
            if not proof or start_menu_contents(rows) is None:
                self._wait()
            elif _start_save_index(rows, self._cursor()) is not None:
                self._pulse(MacroActionKind.CANCEL)
            elif not dismissed_label_column:
                self._pulse(MacroActionKind.CANCEL)
                dismissed_label_column = True
            elif not refreshed_label_column and not _menu_cursor_active(self.emulator):
                self._pulse(MacroActionKind.OPEN_MENU)
                refreshed_label_column = True
            else:
                self._wait()
        raise SaveRecoveryError("successful native SAVE and return to field were not both observed")

    def _require_forced_helper(self, anchor):
        """The caller has the private authenticated forced-replacement refusal."""
        raw=self.reader.read()
        refs=self._party_refs()
        health=raw.party_hp or ()
        # The caller already authenticated refusal of a forced helper switch.
        # Both HP bars can be at zero after a native trainer loss.
        recorded_dual_faint = (
            raw.battle_state == 2 and raw.battle_result == 1
            and raw.active_party_index == 0 and raw.active_party_hp == 0
            and type(raw.enemy_hp) is int and raw.enemy_hp == 0
        )
        if (not raw.game_started or raw.battle_state not in (1, 2)
                or raw.party_count!=len(refs) or list(refs)!=anchor.snapshot["refs"]
                or not 2<=len(refs)==len(health)<=6 or health[0]!=0 or not any(health[1:])
                or (not recorded_dual_faint
                    and (type(raw.enemy_hp) is not int or raw.enemy_hp<=0))
                or self.emulator.pressed_buttons):
            raise SaveRecoveryError("Native forced recovery lacks a verified original starter faint")
        return raw

    def _button_event(self, transition, name):
        before = self.emulator.frame_count
        self.record("native-reset-button", dict(transition=transition, button=name, frame=before, phase="attempt"))
        if transition == "down":
            self.controller.press(name)
        else:
            self.controller.release(name)
        if self.emulator.frame_count != before or ((name in self.emulator.pressed_buttons) != (transition=="down")):
            raise SaveRecoveryError("metered reset button transition did not verify")
        self.record("native-reset-button", dict(transition=transition, button=name, frame=before, phase="verified"))

    def _reset_tick(self, frames):
        before = self.emulator.frame_count
        self.record("native-reset-frames", dict(start=before, requested=frames, held=sorted(self.emulator.pressed_buttons), phase="attempt"))
        try:
            self.controller.tick(frames)
        finally:
            observed = self.emulator.frame_count-before
            self.record("native-reset-frames", dict(start=before, requested=frames, observed=observed, phase="observed"))
        if observed != frames:
            raise SaveRecoveryError("metered reset did not execute the requested frames")

    def _record_native_reset_boundary(self, phase):
        """Read and record the public reset boundary without sending controls."""
        frame = self.emulator.frame_count
        buttons = sorted(self.emulator.pressed_buttons)
        details = dict(phase=phase, frame=frame, pressed_buttons=buttons)
        try:
            raw = self.reader.read()
            cursor = self._cursor()
            readiness = self.reader.read_input_readiness()
            details.update(
                game_started=raw.game_started, battle_state=raw.battle_state,
                battle_result=raw.battle_result, map_id=raw.map_id,
                position_yx=(raw.player_y, raw.player_x), party_hp=raw.party_hp,
                party_status=raw.party_status, active_party_index=raw.active_party_index,
                active_party_level=raw.active_party_level,
                active_party_hp=raw.active_party_hp, active_party_status=raw.active_party_status,
                enemy_species_id=raw.enemy_species_id, enemy_hp=raw.enemy_hp,
                enemy_status=raw.enemy_status, player_confused=raw.player_confused,
                enemy_confused=raw.enemy_confused, player_disable_turns=raw.player_disable_turns,
                player_disabled_move_slot=raw.player_disabled_move_slot,
                enemy_using_trapping_move=raw.enemy_using_trapping_move,
                cursor=None if cursor is None else asdict(cursor),
                visible_menu_cursor=_menu_cursor_active(self.emulator),
                released_input_ready=readiness.ready,
                joy_ignore=self.emulator.read_u8(RamAddress.JOY_IGNORE),
                bottom_dialogue_visible=self.reader.read_bottom_dialogue_box_visible(),
                native_clock_ticks=self._clock(), screen_text_rows=self._rows(),
            )
        except Exception as error:
            # A transient boot/fade can make a read incomplete. The existing
            # Continue path still owns all control and error decisions.
            details["observer_read_error"] = type(error).__name__
        details["controller_boundary_unchanged"] = (
            frame == self.emulator.frame_count and buttons == sorted(self.emulator.pressed_buttons)
        )
        try:
            self.record("native-reset-boundary-observation", details)
        except OSError:
            # A diagnostic write must never interfere with normal recovery.
            pass

    def _chord(self):
        self._record_native_reset_boundary("pre_chord")
        try:
            for name in CHORD:
                self._button_event("down", name)
            if self.emulator.pressed_buttons != frozenset(CHORD):
                raise SaveRecoveryError("native four-button chord did not arm")
            self._reset_tick(CHORD_HOLD_FRAMES)
            self._record_native_reset_boundary("end_held")
        finally:
            errors = []
            for name in reversed(CHORD):
                if name not in self.emulator.pressed_buttons:
                    continue
                try:
                    self._button_event("up", name)
                except BaseException as error:
                    errors.append(error)
                    if name in self.emulator.pressed_buttons:
                        try:
                            self.controller.release(name)
                        except BaseException as release_error:
                            errors.append(release_error)
            if errors:
                raise SaveRecoveryError("native reset chord release reporting failed") from errors[0]
        self._assert_shared_controller()
        self._reset_tick(CHORD_RELEASE_FRAMES)
        self._record_native_reset_boundary("end_released")

    def _continue(self):
        phase = "boot"
        for _ in range(CONTINUE_BOUND):
            raw = self.reader.read()
            rows = self._rows()
            if any("file data" in _normal(row) for row in rows):
                raise SaveRecoveryError("native Continue reported invalid cartridge data")
            if phase == "field":
                tileset=self.reader.read_current_map_tileset()
                if type(tileset) is int and not tileset & 0x80 and self._field_ready():
                    return
                self._wait()
                continue
            if phase == "boot":
                reset_observed = (
                    not raw.game_started and raw.battle_state in (None, 0)
                    and raw.party_count in (None, 0) and self._clock() == 0
                )
                if not continue_menu_visible(rows) and not reset_observed:
                    # The chord must physically leave the forced-party scene.
                    # Let a pending reset settle without pressing individual keys.
                    self._wait()
                    continue
                self.record("native-reset-boot-observed", dict(frame=self.emulator.frame_count, rows=list(rows)))
                phase = "title"
            if phase in ("title","summary") and "new game" in " ".join(_normal(r) for r in rows):
                if not continue_menu_visible(rows):
                    raise SaveRecoveryError("Continue absent on native title menu")
            cursor = self._cursor()
            if continue_menu_visible(rows) and cursor is None:
                self._wait()
                continue
            next_phase, action = continue_action(
                phase, rows, raw, None, cursor,
                dialogue=self.reader.read_bottom_dialogue_box_visible(), saw_reset=True,
            )
            if next_phase != phase:
                self.record("native-reset-continue-verified-screen", dict(
                    before=phase, after=next_phase, frame=self.emulator.frame_count, rows=list(rows)))
            phase = next_phase
            if action is None:
                self._wait()
            else:
                self.actions.execute(action)
                # The native Continue summary draws for 30 frames before it
                # polls A. Its visible labels can arrive ahead of this wait.
                self._wait(CONTINUE_DRAW_FRAMES if phase == "summary" else WAIT_PULSE)
        raise SaveRecoveryError("native Continue did not return to a settled field")

    def _settle_verified_faint(self,anchor):
        # Preserve the normal key-free wait. At the old timeout, acknowledge
        # only the completed drain text on an already authenticated faint.
        for _ in range(128):
            if any("faint" in _normal(row) for row in self._rows()[13:17]):
                return 0
            self._require_forced_helper(anchor)
            self._reset_tick(8)
        raw=self._require_forced_helper(anchor)
        rows=self._rows()
        if any("faint" in _normal(row) for row in rows[13:17]):
            return 0
        if _drain_message(raw,rows):
            self.record("starter-drain-text-acknowledgement",dict(
                frame=self.emulator.frame_count, text=[rows[14],rows[16]], slot=0,
                map_id=raw.map_id, species=raw.party_species_ids[0]))
            self._button_event('down','b')
            try:
                self._reset_tick(2)
            finally:
                self._button_event('up','b')
            for _ in range(96):
                self._reset_tick(4)
                self._require_forced_helper(anchor)
                if any("faint" in _normal(row) for row in self._rows()[13:17]):
                    return 2
        raise SaveRecoveryError("The original starter faint text did not settle before reset")

    def reset_forced_helper(self):
        self._assert_shared_controller()
        anchor = self.last_save
        if anchor is None or anchor.digest != self._last_save_digest:
            raise SaveRecoveryError("strict rotation reset requires this live session's own verified SAVE")
        raw = self._require_forced_helper(anchor)
        if self._save_bank() != anchor.save_bank_sha256:
            raise SaveRecoveryError("the native SAVE was overwritten before forced recovery")
        before_frame = self.emulator.frame_count
        pre_reset_clock = self._clock()
        if pre_reset_clock < anchor.clock_after_save or before_frame <= anchor.saved_at_frame:
            raise SaveRecoveryError("the observed trainer loss does not follow the verified native SAVE")
        self.record("native-reset-start", dict(anchor_sha256=anchor.digest, frame=before_frame,
                    native_pre_reset_clock=pre_reset_clock, map_id=raw.map_id,
                    starter_hp=0, preserved_helpers=list(anchor.snapshot["refs"][1:])))
        self.last_save = None
        restored_clock = None
        verified = False
        try:
            pressed=self._settle_verified_faint(anchor)
            self.record("native-reset-faint-message-settled",dict(frame=self.emulator.frame_count,
                        idle_frames=self.emulator.frame_count-before_frame-pressed,acknowledgement_frames=pressed))
            self._chord()
            self._continue()
            restored_clock = self._clock()
            if self._save_bank() != anchor.save_bank_sha256 or self._snapshot() != anchor.snapshot:
                raise SaveRecoveryError("Continue restored different field, specimens, flags, cash, bag or deposits")
            if not anchor.clock_before_save <= restored_clock <= pre_reset_clock:
                raise SaveRecoveryError("Continue clock did not match the verified native SAVE ancestry")
            verified = True
        finally:
            reset_frames = self.emulator.frame_count-before_frame
            rollback = pre_reset_clock-restored_clock if verified else None
            result = dict(
                anchor_sha256=anchor.digest, verified=verified,
                native_pre_reset_clock=pre_reset_clock, resumed_native_clock=restored_clock,
                lost_clock_debit=rollback, reset_frames=reset_frames,
                paid_clock_debit=(rollback+reset_frames if verified else None),
                field_ready_proof=canonical_sha256(anchor.snapshot) if verified else None,
                needs_failed_attempt_accounting=not verified,
            )
            self.record("native-reset-result", result)
        # The same native SAVE is reusable if the next trainer attempt again
        # ends at its own exact, properly charged forced-replacement boundary.
        self.last_save = anchor
        self._last_save_digest = anchor.digest
        return result

def _drain_message(raw,rows):
    names={28:'BLASTOISE',179:'WARTORTLE'}
    return (raw.game_started and raw.battle_state==2 and raw.active_party_index==0
        and raw.active_party_hp==0 and raw.party_hp[0]==0 and any(raw.party_hp[1:])
        and raw.enemy_hp is not None and raw.enemy_hp>0 and raw.party_species_ids[0] in names
        and tuple(x.strip() for x in rows[13:18])==('','Sucked health from','',names[raw.party_species_ids[0]],''))
