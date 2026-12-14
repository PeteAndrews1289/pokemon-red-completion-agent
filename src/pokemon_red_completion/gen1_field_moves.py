"""Bounded Generation I compilers for route-planner field actions.

The route executor is intentionally game-neutral: it can request a semantic
``field_move`` but must not know how Red's START, party, and member menus are
laid out.  This adapter owns that title-specific work and returns only after
live RAM acknowledges the exact coordinate and locomotion-mode transition.

Surf permission is deliberately conservative. Forced Cycling Road state is
observed directly; Seafoam requires both observed current-control systems.
A topological water edge is never permission by itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.gen1_cut import CUT_PASSAGE_TILES
from pokemon_red_completion.gen1_traversal import (
    CUT_MOVE_ID,
    STRENGTH_MOVE_ID,
    SURF_MOVE_ID,
    cut_capabilities,
    strength_capabilities,
    surf_capabilities,
)
from pokemon_red_completion.observation import (
    RED_FLY_TOWN_NAMES,
    Badge,
    EventFlag,
    MapId,
    OverworldMovementMode,
    PokemonRedStateReader,
    RamAddress,
    RawGameState,
    ReadOnlyMemory,
)
from pokemon_red_completion.route_executor import RouteActionPort

from .route_executor import RouteActionInterrupted

FLY_MOVE_ID = 0x13
DIG_MOVE_ID = 0x5B
FLASH_MOVE_ID = 0x94
TELEPORT_MOVE_ID = 0x64
SOFTBOILED_MOVE_ID = 0x87

# Exact usable entries in Red/Blue's FieldMoveDisplayData.  The table also
# contains ANIM_B4, an unused id outside the real move catalogue.
GEN1_FIELD_MOVE_IDS = frozenset(
    {
        CUT_MOVE_ID,
        FLY_MOVE_ID,
        SURF_MOVE_ID,
        STRENGTH_MOVE_ID,
        FLASH_MOVE_ID,
        DIG_MOVE_ID,
        TELEPORT_MOVE_ID,
        SOFTBOILED_MOVE_ID,
    }
)

ALWAYS_ON_BIKE_MASK = 1 << 5
SEAFOAM_ISLANDS_B4F_MAP_ID = 0xA2
_DIRECTION_DELTAS = {
    "up": (-1, 0),
    "right": (0, 1),
    "down": (1, 0),
    "left": (0, -1),
}
STRENGTH_ACTIVE_MASK = 1 << 0
# The flag is set before Red has dismissed both Strength text boxes. Ordinary
# input-readiness bytes are already clear at that point, so two acknowledged A
# pulses are part of the live activation boundary rather than optional delay.
STRENGTH_POST_FLAG_CONFIRMATIONS = 2


class Gen1FieldMoveError(RuntimeError):
    """Raised when a field macro cannot prove its requested state change."""


class Gen1FieldMoveInterrupted(RouteActionInterrupted, Gen1FieldMoveError):
    """Yield native battle ownership before sending another field-menu input."""


@dataclass(frozen=True, slots=True)
class SurfPermission:
    allowed: bool
    reason: str

    def __post_init__(self) -> None:
        if not self.reason:
            raise ValueError("Surf permission needs an evidence reason")


@dataclass(frozen=True, slots=True)
class Gen1FieldMoveTiming:
    face_frames: int = 120
    menu_frames: int = 180
    settle_frames: int = 180
    max_menu_moves: int = 20
    max_confirmations: int = 10

    def __post_init__(self) -> None:
        for name, value in (
            ("face_frames", self.face_frames),
            ("menu_frames", self.menu_frames),
            ("settle_frames", self.settle_frames),
            ("max_menu_moves", self.max_menu_moves),
            ("max_confirmations", self.max_confirmations),
        ):
            if type(value) is not int or value <= 0:  # noqa: E721
                raise ValueError(f"{name} must be a positive integer")


DEFAULT_GEN1_FIELD_MOVE_TIMING = Gen1FieldMoveTiming()


@dataclass(frozen=True, slots=True)
class Gen1FlyReceipt:
    source_map: int
    destination_map: int
    party_index: int
    submenu_row: int
    observed_destinations: tuple[int, ...]
    flight_confirmations: int = 1


@dataclass(frozen=True, slots=True)
class Gen1SurfReceipt:
    source_map: int
    source_at: tuple[int, int]
    target_at: tuple[int, int]
    direction: str
    party_index: int
    submenu_row: int
    confirmation_count: int
    permission_reason: str


@dataclass(frozen=True, slots=True)
class Gen1CutReceipt:
    """Exact native block mutation; tile values are the engine front-tile cache.

    The cache can remain stale after a successful Cut. It is retained truthfully
    as diagnostic evidence, never required to acknowledge the fresh block buffer.
    """

    source_map: int
    source_at: tuple[int, int]
    target_at: tuple[int, int]
    direction: str
    party_index: int
    submenu_row: int
    confirmation_count: int
    target_tile_before: int
    target_tile_after: int
    block_at: tuple[int, int]
    block_before: int
    block_after: int


@dataclass(frozen=True, slots=True)
class Gen1StrengthReceipt:
    source_map: int
    source_at: tuple[int, int]
    party_index: int
    submenu_row: int
    confirmation_count: int
    already_active: bool


def surf_permission(memory: ReadOnlyMemory, raw: RawGameState) -> SurfPermission:
    """Observe the restrictions needed before the Surf menu may be opened."""

    if memory.read_u8(RamAddress.STATUS_FLAGS_6) & ALWAYS_ON_BIKE_MASK:
        return SurfPermission(False, "forced_bicycle_state")
    from .gen1_seafoam import seafoam_currents_settled

    if raw.map_id == SEAFOAM_ISLANDS_B4F_MAP_ID and not seafoam_currents_settled(raw):
        return SurfPermission(False, "seafoam_b4_story_gate_unmodelled")
    return SurfPermission(True, "no_observed_title_restriction")


def gen1_field_capabilities(
    memory: ReadOnlyMemory,
    raw: RawGameState,
) -> frozenset[str]:
    """Project only field moves that the observed party may legally execute.

    Route construction and field-move execution must see the same capability
    boundary. Cut derives its badge/holder check; Strength retains a living-holder check
    from the party observation; Surf additionally requires the live title
    restriction check above.  Keeping this composition here prevents callers
    from silently building a land-only graph for a party that can cross water.
    """

    permission = surf_permission(memory, raw)
    from .gen1_seafoam import seafoam_currents_settled
    from .gen1_story_routing import SEAFOAM_CURRENT_CONTROL

    current_control = (
        frozenset({SEAFOAM_CURRENT_CONTROL}) if seafoam_currents_settled(raw) else frozenset()
    )
    return (
        cut_capabilities(raw)
        .union(strength_capabilities(raw))
        .union(surf_capabilities(raw, surf_allowed=permission.allowed))
        .union(current_control)
    )


def surf_menu_indices(raw: RawGameState) -> tuple[int, int]:
    """Return a living Surf holder and Surf's row among its field moves."""

    return _field_move_menu_indices(raw, SURF_MOVE_ID, "Surf")


def cut_menu_indices(raw: RawGameState) -> tuple[int, int]:
    """Return a Cut holder (including fainted) and its observed field-move row."""

    return _field_move_menu_indices(raw, CUT_MOVE_ID, "Cut", require_living=False)


def strength_menu_indices(raw: RawGameState) -> tuple[int, int]:
    """Return a living Strength holder and Strength's row among field moves."""

    return _field_move_menu_indices(raw, STRENGTH_MOVE_ID, "Strength")


def fly_menu_indices(raw: RawGameState, *, allow_fainted=False) -> tuple[int, int]:
    """Select an observed living Fly holder, independent of species or party slot."""
    if allow_fainted:
        try:
            return _field_move_menu_indices(raw, FLY_MOVE_ID, "Fly")
        except Gen1FieldMoveError:
            return _field_move_menu_indices(raw, FLY_MOVE_ID, "Fly", require_living=False)
    return _field_move_menu_indices(raw, FLY_MOVE_ID, "Fly")


def _field_move_menu_indices(
    raw: RawGameState,
    move_id: int,
    label: str,
    *,
    require_living: bool = True,
) -> tuple[int, int]:
    hp = raw.party_hp or ()
    moves = raw.party_moves or ()
    if raw.party_count is None or raw.party_count != len(hp) or len(hp) != len(moves):
        raise Gen1FieldMoveError(f"{label} menu selection lacks a complete observed party")
    for party_index, (current_hp, known) in enumerate(zip(hp, moves, strict=True)):
        if (require_living and current_hp <= 0) or move_id not in known:
            continue
        field_moves = tuple(move for move in known if move in GEN1_FIELD_MOVE_IDS)
        return party_index, field_moves.index(move_id)
    qualifier = "living " if require_living else ""
    raise Gen1FieldMoveError(f"no {qualifier}party member knows {label}")


@dataclass(slots=True)
class Gen1FieldMovePort:
    """Compile supported field macros and delegate ordinary route actions."""

    delegate: RouteActionPort
    reader: PokemonRedStateReader
    memory: ReadOnlyMemory
    timing: Gen1FieldMoveTiming = DEFAULT_GEN1_FIELD_MOVE_TIMING
    cut_block_swaps: Mapping[int, int] = field(default_factory=dict)
    receipts: list[Gen1SurfReceipt] = field(default_factory=list, init=False)
    cut_receipts: list[Gen1CutReceipt] = field(default_factory=list, init=False)
    strength_receipts: list[Gen1StrengthReceipt] = field(default_factory=list, init=False)
    fly_receipts: list[Gen1FlyReceipt] = field(default_factory=list, init=False)
    allow_fainted_fly: bool = False

    def execute(self, action: MacroAction) -> object:
        if action.kind is not MacroActionKind.FIELD_MOVE:
            return self.delegate.execute(action)
        if not isinstance(action.value, str):
            raise Gen1FieldMoveError("a Gen I field action needs a semantic value")
        if action.repeat != 1:
            raise Gen1FieldMoveError("a field action cannot be repeated implicitly")
        if action.value.startswith("fly:"):
            town = action.value.removeprefix("fly:")
            destinations = tuple(name.lower().replace(" ", "_") for name in RED_FLY_TOWN_NAMES)
            if town not in destinations:
                raise Gen1FieldMoveError("unsupported Fly destination")
            receipt = self._fly(destinations.index(town))
            self.fly_receipts.append(receipt)
            return receipt
        if action.value == "strength:activate":
            strength_receipt = self._strength()
            self.strength_receipts.append(strength_receipt)
            return strength_receipt
        move, separator, direction = action.value.partition(":")
        if separator != ":" or direction not in _DIRECTION_DELTAS:
            raise Gen1FieldMoveError(f"unsupported Gen I field action {action.value!r}")
        if move == "surf":
            surf_receipt = self._surf(direction)
            self.receipts.append(surf_receipt)
            return surf_receipt
        if move == "cut":
            cut_receipt = self._cut(direction)
            self.cut_receipts.append(cut_receipt)
            return cut_receipt
        raise Gen1FieldMoveError(f"unsupported Gen I field action {action.value!r}")

    def _fly(self, destination: int) -> Gen1FlyReceipt:
        """Confirm only an observed destination; never search by trying landings."""
        before = self.reader.read()
        retained_menu = self.reader.read_fly_menu_state()
        source_map, source_at = _require_overworld(before, "Fly source")
        if (
            not 0 <= source_map <= 0x24
            or source_map == 0x0B
            or source_map == destination
            or not int(before.badge_bits or 0) & int(Badge.THUNDER)
            or self.reader.read_overworld_movement_mode() is not OverworldMovementMode.WALKING
            or not self.reader.read_input_readiness().ready
            or self.reader.read_bottom_dialogue_box_visible()
            or self.reader.read_pending_trainer_battle_identity() is not None
        ):
            raise Gen1FieldMoveError(
                "Fly requires an idle outdoor walking boundary and Thunder Badge"
            )
        available = self.reader.read_fly_destinations()
        if destination not in available:
            raise Gen1FieldMoveError("Fly destination is not observed as visited")
        count = before.party_count
        fields = (
            "party_species_ids",
            "party_hp",
            "party_max_hp",
            "party_status",
            "party_moves",
            "party_pp",
            "party_levels",
        )
        if (
            count is None
            or not 1 <= count <= 6
            or any(
                getattr(before, name) is None or len(getattr(before, name)) != count
                for name in fields
            )
            or before.bag_items is None
            or before.player_money is None
            or before.event_flags is None
        ):
            raise Gen1FieldMoveError("Fly lacks complete protected party/resource observation")
        party_index, submenu_row = (fly_menu_indices(before, allow_fainted=True)
                                    if self.allow_fainted_fly else fly_menu_indices(before))

        def protected(*, departure: bool) -> None:
            after = self.reader.read()
            _require_protected_field_state("Fly", before, after)
            if any(
                getattr(before, name) != getattr(after, name)
                for name in (
                    "party_species_ids",
                    "party_max_hp",
                    "party_levels",
                    "player_money",
                    "badge_bits",
                )
            ) or not fly_story_events_preserved(before, after, destination, departure=departure):
                raise Gen1FieldMoveError("Fly changed protected party or story resources")
            if after.battle_state != 0:
                raise Gen1FieldMoveError("Fly entered an unexpected battle")
            if departure and _overworld_position(after) != (source_map, source_at):
                raise Gen1FieldMoveError("Fly departed before destination confirmation")

        if retained_menu is None:
            self._pulse(MacroAction(MacroActionKind.OPEN_MENU), self.timing.menu_frames)
            for target, label in (
                (1, "START-menu POKEMON"),
                (party_index, "Fly holder"),
                (submenu_row, "Fly field command"),
            ):
                self._select_cursor(target, label)
                protected(departure=True)
                self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.menu_frames)
        menu = self.reader.read_fly_menu_state()
        if menu is None or menu.available_maps != available:
            raise Gen1FieldMoveError("Fly menu did not expose the declared visited towns")
        observed = [menu.selected_map]
        for _ in range(len(available)):
            protected(departure=True)
            if menu.selected_map == destination:
                break
            current = available.index(menu.selected_map)
            target = available.index(destination)
            up = (target - current) % len(available)
            down = (current - target) % len(available)
            direction, delta = ("up", 1) if up <= down else ("down", -1)
            expected = available[(current + delta) % len(available)]
            self._pulse(MacroAction(MacroActionKind.MOVE, direction), self.timing.menu_frames)
            menu = self.reader.read_fly_menu_state()
            if menu is None or menu.available_maps != available or menu.selected_map != expected:
                raise Gen1FieldMoveError("Fly cursor did not acknowledge its expected destination")
            observed.append(menu.selected_map)
        else:
            raise Gen1FieldMoveError("Fly destination selection exceeded its town bound")
        # Re-observe immediately before the sole irreversible flight confirmation.
        protected(departure=True)
        if self.reader.read_fly_menu_state() != menu or menu.selected_map != destination:
            raise Gen1FieldMoveError("Fly destination changed before confirmation")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.settle_frames)
        for _ in range(self.timing.max_confirmations):
            protected(departure=False)
            after = self.reader.read()
            if after.map_id not in {source_map, destination}:
                raise Gen1FieldMoveError("Fly landed on the wrong map; no repeat flight")
            if (
                after.map_id == destination
                and after.game_started
                and _overworld_position(after) is not None
                and self.reader.read_overworld_movement_mode() is OverworldMovementMode.WALKING
                and self.reader.read_fly_menu_state() is None
                and self.reader.read_input_readiness().ready
                and not self.reader.read_bottom_dialogue_box_visible()
                and self.reader.read_pending_trainer_battle_identity() is None
            ):
                return Gen1FlyReceipt(
                    source_map, destination, party_index, submenu_row, tuple(observed)
                )
            self.delegate.execute(
                MacroAction(MacroActionKind.WAIT, repeat=self.timing.settle_frames)
            )
        raise Gen1FieldMoveError("Fly landing did not settle; no repeat confirmation")

    def _strength(self) -> Gen1StrengthReceipt:
        before = self.reader.read()
        source_map, source_at = _require_overworld(before, "Strength source")
        if not strength_capabilities(before):
            raise Gen1FieldMoveError("Strength requires Rainbow Badge and a living move holder")
        if self.reader.read_overworld_movement_mode() is not OverworldMovementMode.WALKING:
            raise Gen1FieldMoveError("Strength requires ordinary walking mode")
        party_index, submenu_row = strength_menu_indices(before)
        if self.memory.read_u8(RamAddress.STATUS_FLAGS_1) & STRENGTH_ACTIVE_MASK:
            if (
                not self.reader.read_input_readiness().ready
                or self.reader.read_bottom_dialogue_box_visible()
            ):
                raise Gen1FieldMoveError("active Strength boundary is not ready for input")
            return Gen1StrengthReceipt(
                source_map,
                source_at,
                party_index,
                submenu_row,
                0,
                True,
            )

        from .starter_only_runtime import starter_only_enabled

        if starter_only_enabled():
            from .starter_only_start_menu import select_strength_pokemon

            select_strength_pokemon(self, source_map, source_at, Gen1FieldMoveError)
        else:
            self._pulse(MacroAction(MacroActionKind.OPEN_MENU), self.timing.menu_frames)
            self._select_cursor(1, "START-menu POKEMON")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.menu_frames)
        self._select_cursor(party_index, "party Strength holder")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.menu_frames)
        self._select_cursor(submenu_row, "Strength field command")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.settle_frames)

        for confirmations in range(self.timing.max_confirmations + 1):
            after = self.reader.read()
            if after.battle_state not in {0, None}:
                raise Gen1FieldMoveError("Strength field macro entered a battle")
            if _overworld_position(after) != (source_map, source_at):
                raise Gen1FieldMoveError("Strength changed the player's activation position")
            if (
                self.memory.read_u8(RamAddress.STATUS_FLAGS_1) & STRENGTH_ACTIVE_MASK
                and confirmations >= STRENGTH_POST_FLAG_CONFIRMATIONS
                and self.reader.read_input_readiness().ready
                and not self.reader.read_bottom_dialogue_box_visible()
            ):
                _require_protected_field_state("Strength", before, after)
                return Gen1StrengthReceipt(
                    source_map,
                    source_at,
                    party_index,
                    submenu_row,
                    confirmations,
                    False,
                )
            if confirmations == self.timing.max_confirmations:
                break
            self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.settle_frames)
        raise Gen1FieldMoveError("Strength did not acknowledge its active field flag")

    def _surf(self, direction: str) -> Gen1SurfReceipt:
        before = self.reader.read()
        source_map, source_at = _require_overworld(before, "Surf source")
        permission = surf_permission(self.memory, before)
        if not permission.allowed:
            raise Gen1FieldMoveError(f"Surf is closed by {permission.reason}")
        if not surf_capabilities(before, surf_allowed=True):
            raise Gen1FieldMoveError("Surf requires Soul Badge and a living move holder")
        if self.reader.read_overworld_movement_mode() is OverworldMovementMode.SURFING:
            raise Gen1FieldMoveError("Surf boarding cannot begin in water mode")
        party_index, submenu_row = surf_menu_indices(before)
        dy, dx = _DIRECTION_DELTAS[direction]
        target_at = source_at[0] + dy, source_at[1] + dx

        # A blocked directional press establishes facing without inventing a
        # direct controller primitive outside the shared action vocabulary.
        self._pulse(MacroAction(MacroActionKind.MOVE, direction), self.timing.face_frames)
        faced = self.reader.read()
        if _overworld_position(faced) != (source_map, source_at):
            raise Gen1FieldMoveError("Surf facing input moved away from its planned source")
        if self.reader.read_overworld_movement_mode() is OverworldMovementMode.SURFING:
            raise Gen1FieldMoveError("Surf mode changed before the field move was selected")

        self._pulse(MacroAction(MacroActionKind.OPEN_MENU), self.timing.menu_frames)
        self._select_cursor(1, "START-menu POKEMON")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.menu_frames)
        self._select_cursor(party_index, "party Surf holder")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.menu_frames)
        self._select_cursor(submenu_row, "Surf field command")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.settle_frames)

        for confirmations in range(self.timing.max_confirmations + 1):
            after = self.reader.read()
            if after.battle_state not in {0, None}:
                raise Gen1FieldMoveError("Surf field macro entered a battle")
            mode = self.reader.read_overworld_movement_mode()
            if (
                _overworld_position(after) == (source_map, target_at)
                and mode is OverworldMovementMode.SURFING
            ):
                _require_protected_surf_state(before, after)
                return Gen1SurfReceipt(
                    source_map=source_map,
                    source_at=source_at,
                    target_at=target_at,
                    direction=direction,
                    party_index=party_index,
                    submenu_row=submenu_row,
                    confirmation_count=confirmations,
                    permission_reason=permission.reason,
                )
            if _overworld_position(after) != (source_map, source_at):
                raise Gen1FieldMoveError(
                    "Surf changed position without entering its planned water square"
                )
            if confirmations == self.timing.max_confirmations:
                break
            self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.settle_frames)
        raise Gen1FieldMoveError("Surf did not acknowledge the planned water-mode transition")

    def _cut(self, direction: str) -> Gen1CutReceipt:
        before = self.reader.read()
        source_map, source_at = _require_overworld(before, "Cut source")
        if not cut_capabilities(before):
            raise Gen1FieldMoveError("Cut requires Cascade Badge and a living move holder")
        if self.reader.read_overworld_movement_mode() is not OverworldMovementMode.WALKING:
            raise Gen1FieldMoveError("Cut requires ordinary walking mode")
        party_index, submenu_row = cut_menu_indices(before)
        dy, dx = _DIRECTION_DELTAS[direction]
        target_at = source_at[0] + dy, source_at[1] + dx

        self._pulse(MacroAction(MacroActionKind.MOVE, direction), self.timing.face_frames)
        faced = self.reader.read()
        if _overworld_position(faced) != (source_map, source_at):
            raise Gen1FieldMoveError("Cut facing input moved away from its planned source")
        tileset = self.memory.read_u8(RamAddress.CURRENT_MAP_TILESET)
        target_tile_before = self.memory.read_u8(RamAddress.TILE_IN_FRONT_OF_PLAYER)
        if target_tile_before not in CUT_PASSAGE_TILES.get(tileset, frozenset()):
            raise Gen1FieldMoveError(
                f"Cut target tile {target_tile_before:#04x} is not a passage tree "
                f"for tileset {tileset}"
            )
        blocks_before = self.reader.read_current_map_blocks()
        if blocks_before.map_id != source_map:
            raise Gen1FieldMoveError("Cut block buffer does not match the observed map")
        block_at = target_at[0] // 2, target_at[1] // 2
        if not (0 <= block_at[0] < blocks_before.height and 0 <= block_at[1] < blocks_before.width):
            raise Gen1FieldMoveError("Cut target falls outside the current block buffer")
        block_before = blocks_before.at(*block_at)
        block_after = self.cut_block_swaps.get(block_before)
        if block_after is None:
            raise Gen1FieldMoveError(
                f"Cut target block {block_before:#04x} has no decoded replacement"
            )
        if block_after == block_before:
            raise Gen1FieldMoveError("Cut target has a non-mutating decoded replacement")
        expected_rows = [list(row) for row in blocks_before.rows]
        expected_rows[block_at[0]][block_at[1]] = block_after
        expected_blocks_after = tuple(tuple(row) for row in expected_rows)

        self._pulse(MacroAction(MacroActionKind.OPEN_MENU), self.timing.menu_frames)
        self._select_cursor(1, "START-menu POKEMON")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.menu_frames)
        self._select_cursor(party_index, "party Cut holder")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.menu_frames)
        self._select_cursor(submenu_row, "Cut field command")
        self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.settle_frames)

        for confirmations in range(self.timing.max_confirmations + 1):
            after = self.reader.read()
            if after.battle_state not in {0, None}:
                raise Gen1FieldMoveError("Cut field macro entered a battle")
            if _overworld_position(after) != (source_map, source_at):
                raise Gen1FieldMoveError("Cut changed the player's planned source position")
            blocks_after = self.reader.read_current_map_blocks()
            target_tile_after = self.memory.read_u8(RamAddress.TILE_IN_FRONT_OF_PLAYER)
            # wTileInFrontOfPlayer is an engine cache, not a refreshed map
            # observation. The exact cartridge-derived block replacement below
            # proves completion without sending extra confirmations into field.
            if (
                blocks_after.map_id == source_map
                and blocks_after.rows == expected_blocks_after
                and self.reader.read_input_readiness().ready
            ):
                _require_protected_field_state("Cut", before, after)
                return Gen1CutReceipt(
                    source_map=source_map,
                    source_at=source_at,
                    target_at=target_at,
                    direction=direction,
                    party_index=party_index,
                    submenu_row=submenu_row,
                    confirmation_count=confirmations,
                    target_tile_before=target_tile_before,
                    target_tile_after=target_tile_after,
                    block_at=block_at,
                    block_before=block_before,
                    block_after=block_after,
                )
            if blocks_after.map_id != source_map:
                raise Gen1FieldMoveError("Cut changed maps without acknowledging its mutation")
            if blocks_after.rows != blocks_before.rows and (
                blocks_after.rows != expected_blocks_after
            ):
                raise Gen1FieldMoveError("Cut changed a block other than its exact replacement")
            if confirmations == self.timing.max_confirmations:
                break
            self._pulse(MacroAction(MacroActionKind.CONFIRM), self.timing.settle_frames)
        raise Gen1FieldMoveError("Cut did not acknowledge its exact block mutation")

    def _select_cursor(self, target: int, label: str) -> None:
        for _ in range(self.timing.max_menu_moves):
            self._yield_live_battle()
            current = self.memory.read_u8(RamAddress.CURRENT_MENU_ITEM)
            maximum = self.memory.read_u8(RamAddress.MAX_MENU_ITEM)
            if current <= maximum and target <= maximum:
                if current == target:
                    return
                direction = "down" if current < target else "up"
                self._pulse(MacroAction(MacroActionKind.MOVE, direction), self.timing.menu_frames)
                continue
            self.delegate.execute(MacroAction(MacroActionKind.WAIT, repeat=self.timing.menu_frames))
        raise Gen1FieldMoveError(
            f"could not select {label}: target={target}, "
            f"current={self.memory.read_u8(RamAddress.CURRENT_MENU_ITEM)}, "
            f"maximum={self.memory.read_u8(RamAddress.MAX_MENU_ITEM)}"
        )

    def _yield_live_battle(self) -> None:
        battle = self.reader.read().battle_state
        if battle in (1, 2):
            raise Gen1FieldMoveInterrupted("wild_battle" if battle == 1 else "trainer_battle")

    def _pulse(self, action: MacroAction, frames: int) -> None:
        self._yield_live_battle()
        self.delegate.execute(action)
        self._yield_live_battle()
        self.delegate.execute(MacroAction(MacroActionKind.WAIT, repeat=frames))
        self._yield_live_battle()


def fly_story_events_preserved(
    before: RawGameState, after: RawGameState, destination: int, *, departure: bool
) -> bool:
    """Permit exact native Cinnabar resets and the seven-badge Viridian unlock.

    pret/pokered 1e960340, ViridianCityCheckGymOpenScript sets this single
    event on map entry iff the badge byte is exactly all except Earth.
    Cinnabar permits only its two script resets; unrelated changes stay closed.
    """
    # CinnabarIsland_Script (pret/pokered 1e960340) resets these two
    # ephemeral mechanisms on map entry. Requiring total event equality rejects
    # an earned flight out of Mansion after using its switch. Departure and
    # every other event remain protected; this never writes native flags.
    if not departure and destination == MapId.CINNABAR_ISLAND and after.map_id == destination:
        if (before.event_flags is None or after.event_flags is None
                or before.badge_bits != after.badge_bits):
            return False
        expected = bytearray(before.event_flags)
        for flag in (EventFlag.MANSION_SWITCH_ON, EventFlag.LAB_STILL_REVIVING_FOSSIL):
            event = int(flag)
            if len(expected) <= event // 8:
                return False
            expected[event // 8] &= ~(1 << (event % 8))
        return bytes(expected) == after.event_flags
    if before.event_flags == after.event_flags:
        return before.event_flags is not None
    if (
        departure
        or destination != MapId.VIRIDIAN_CITY
        or after.map_id != destination
        or before.badge_bits != 0xFF ^ int(Badge.EARTH)
        or after.badge_bits != before.badge_bits
        or before.event_flags is None
        or after.event_flags is None
    ):
        return False
    expected = bytearray(before.event_flags)
    event = int(EventFlag.VIRIDIAN_GYM_OPEN)
    if len(expected) <= event // 8 or expected[event // 8] & (1 << (event % 8)):
        return False
    expected[event // 8] |= 1 << (event % 8)
    return bytes(expected) == after.event_flags


def _require_overworld(raw: RawGameState, label: str) -> tuple[int, tuple[int, int]]:
    position = _overworld_position(raw)
    if not raw.game_started or position is None or raw.battle_state != 0:
        raise Gen1FieldMoveError(f"{label} is not a complete controllable overworld state")
    return position


def _overworld_position(raw: RawGameState) -> tuple[int, tuple[int, int]] | None:
    if raw.map_id is None or raw.player_y is None or raw.player_x is None:
        return None
    return raw.map_id, (raw.player_y, raw.player_x)


def _require_protected_surf_state(before: RawGameState, after: RawGameState) -> None:
    _require_protected_field_state("Surf", before, after)


def _require_protected_field_state(
    field_label: str,
    before: RawGameState,
    after: RawGameState,
) -> None:
    for state_label, before_value, after_value in (
        ("party count", before.party_count, after.party_count),
        ("party HP", before.party_hp, after.party_hp),
        ("party status", before.party_status, after.party_status),
        ("party moves", before.party_moves, after.party_moves),
        ("party PP", before.party_pp, after.party_pp),
        ("bag", before.bag_items, after.bag_items),
    ):
        if before_value != after_value:
            raise Gen1FieldMoveError(f"field {field_label} changed protected {state_label}")
