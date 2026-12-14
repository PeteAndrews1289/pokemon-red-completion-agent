from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import cast

import pytest

from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.gen1_field_moves import (
    ALWAYS_ON_BIKE_MASK,
    FLASH_MOVE_ID,
    GEN1_FIELD_MOVE_IDS,
    SEAFOAM_ISLANDS_B4F_MAP_ID,
    Gen1FieldMoveError,
    Gen1FieldMovePort,
    cut_menu_indices,
    gen1_field_capabilities,
    strength_menu_indices,
    surf_menu_indices,
    surf_permission,
)
from pokemon_red_completion.gen1_traversal import (
    CUT_MOVE_ID,
    STRENGTH_MOVE_ID,
    SURF_MOVE_ID,
)
from pokemon_red_completion.observation import (
    Badge,
    CurrentMapBlocks,
    InputReadiness,
    OverworldMovementMode,
    PokemonRedStateReader,
    RamAddress,
    RawGameState,
    ReadOnlyMemory,
)
from pokemon_red_completion.route_executor import RouteActionPort

TACKLE_MOVE_ID = 0x21


def test_field_capabilities_join_cut_surf_and_strength_from_live_truth() -> None:
    raw = replace(
        surf_state(
            hp=(15,),
            moves=((CUT_MOVE_ID, SURF_MOVE_ID, STRENGTH_MOVE_ID),),
        ),
        badge_bits=int(Badge.CASCADE | Badge.SOUL | Badge.RAINBOW),
    )
    world = MenuWorld(raw=raw)

    assert gen1_field_capabilities(world, raw) == frozenset(
        {"move:cut", "move:surf", "move:strength"}
    )


def test_field_capabilities_close_only_surf_under_live_title_restriction() -> None:
    raw = replace(
        surf_state(
            hp=(15,),
            moves=((CUT_MOVE_ID, SURF_MOVE_ID, STRENGTH_MOVE_ID),),
        ),
        badge_bits=int(Badge.CASCADE | Badge.SOUL | Badge.RAINBOW),
    )
    world = MenuWorld(raw=raw, status_flags_6=ALWAYS_ON_BIKE_MASK)

    assert gen1_field_capabilities(world, raw) == frozenset(
        {"move:cut", "move:strength"}
    )


def surf_state(
    *,
    map_id: int = 0,
    hp: tuple[int, ...] = (15, 25),
    moves: tuple[tuple[int, ...], ...] = (
        (TACKLE_MOVE_ID,),
        (FLASH_MOVE_ID, SURF_MOVE_ID),
    ),
) -> RawGameState:
    return RawGameState(
        game_started=True,
        map_id=map_id,
        player_x=4,
        player_y=17,
        party_count=len(hp),
        battle_state=0,
        badge_bits=int(Badge.SOUL),
        bag_items=((1, 1),),
        party_hp=hp,
        party_status=tuple(0 for _ in hp),
        party_moves=moves,
        party_pp=tuple(tuple(10 for _ in known) for known in moves),
    )


@dataclass
class MenuWorld:
    raw: RawGameState = field(default_factory=surf_state)
    mode: OverworldMovementMode = OverworldMovementMode.WALKING
    status_flags_6: int = 0
    stage: str = "field"
    cursor: int = 0
    actions: list[MacroAction] = field(default_factory=list)

    def read(self) -> RawGameState:
        return self.raw

    def read_overworld_movement_mode(self) -> OverworldMovementMode:
        return self.mode

    def read_u8(self, address: int) -> int:
        if address == RamAddress.STATUS_FLAGS_6:
            return self.status_flags_6
        if address == RamAddress.CURRENT_MENU_ITEM:
            return self.cursor
        if address == RamAddress.MAX_MENU_ITEM:
            return {
                "start": 5,
                "party": int(self.raw.party_count or 0) - 1,
                "submenu": 4,
            }.get(self.stage, 0)
        return 0

    def execute(self, action: MacroAction) -> object:
        self.actions.append(action)
        if action.kind is MacroActionKind.WAIT:
            return action
        if self.stage == "field":
            if action.kind is MacroActionKind.MOVE:
                return action  # collision only changes facing
            if action.kind is MacroActionKind.OPEN_MENU:
                self.stage, self.cursor = "start", 0
                return action
        if action.kind is MacroActionKind.MOVE:
            assert isinstance(action.value, str)
            self.cursor += 1 if action.value == "down" else -1
            return action
        if action.kind is MacroActionKind.CONFIRM:
            if self.stage == "start" and self.cursor == 1:
                self.stage, self.cursor = "party", 0
            elif self.stage == "party" and self.cursor == 1:
                self.stage, self.cursor = "submenu", 0
            elif self.stage == "submenu" and self.cursor == 1:
                self.stage = "surf_dialogue"
            elif self.stage == "surf_dialogue":
                self.raw = replace(self.raw, player_x=5)
                self.mode = OverworldMovementMode.SURFING
                self.stage = "field"
            return action
        raise AssertionError(f"unexpected action {action!r} in {self.stage}")


def cut_state(
    *,
    hp: tuple[int, ...] = (25,),
    moves: tuple[tuple[int, ...], ...] = ((FLASH_MOVE_ID, CUT_MOVE_ID),),
) -> RawGameState:
    return RawGameState(
        game_started=True,
        map_id=0,
        player_x=1,
        player_y=0,
        party_count=len(hp),
        battle_state=0,
        badge_bits=int(Badge.CASCADE),
        bag_items=((1, 1),),
        party_hp=hp,
        party_status=tuple(0 for _ in hp),
        party_moves=moves,
        party_pp=tuple(tuple(10 for _ in known) for known in moves),
    )


@dataclass
class CutMenuWorld:
    raw: RawGameState = field(default_factory=cut_state)
    mode: OverworldMovementMode = OverworldMovementMode.WALKING
    stage: str = "field"
    cursor: int = 0
    tile_in_front: int = 0x3D
    blocks: CurrentMapBlocks = CurrentMapBlocks(0, ((0x01, 0x35),))
    corrupt_replacement: bool = False
    actions: list[MacroAction] = field(default_factory=list)

    def read(self) -> RawGameState:
        return self.raw

    def read_overworld_movement_mode(self) -> OverworldMovementMode:
        return self.mode

    def read_current_map_blocks(self) -> CurrentMapBlocks:
        return self.blocks

    def read_input_readiness(self) -> InputReadiness:
        return InputReadiness(0, 0, 0, 0, 0)

    def read_u8(self, address: int) -> int:
        if address == RamAddress.CURRENT_MAP_TILESET:
            return 0
        if address == RamAddress.TILE_IN_FRONT_OF_PLAYER:
            return self.tile_in_front
        if address == RamAddress.CURRENT_MENU_ITEM:
            return self.cursor
        if address == RamAddress.MAX_MENU_ITEM:
            return {"start": 5, "party": 0, "submenu": 2}.get(self.stage, 0)
        return 0

    def execute(self, action: MacroAction) -> object:
        self.actions.append(action)
        if action.kind is MacroActionKind.WAIT:
            return action
        if self.stage == "field":
            if action.kind is MacroActionKind.MOVE:
                return action
            if action.kind is MacroActionKind.OPEN_MENU:
                self.stage, self.cursor = "start", 0
                return action
        if action.kind is MacroActionKind.MOVE:
            assert isinstance(action.value, str)
            self.cursor += 1 if action.value == "down" else -1
            return action
        if action.kind is MacroActionKind.CONFIRM:
            if self.stage == "start" and self.cursor == 1:
                self.stage, self.cursor = "party", 0
            elif self.stage == "party" and self.cursor == 0:
                self.stage, self.cursor = "submenu", 0
            elif self.stage == "submenu" and self.cursor == 1:
                self.stage = "cut_dialogue"
            elif self.stage == "cut_dialogue":
                self.tile_in_front = 0x2C
                self.blocks = CurrentMapBlocks(
                    0,
                    ((0x02 if self.corrupt_replacement else 0x01, 0x4C),),
                )
                self.stage = "field"
            return action
        raise AssertionError(f"unexpected action {action!r} in {self.stage}")


@dataclass
class StrengthMenuWorld:
    raw: RawGameState = field(
        default_factory=lambda: replace(
            cut_state(moves=((FLASH_MOVE_ID, STRENGTH_MOVE_ID),)),
            badge_bits=int(Badge.RAINBOW),
        )
    )
    mode: OverworldMovementMode = OverworldMovementMode.WALKING
    stage: str = "field"
    cursor: int = 0
    status_flags_1: int = 0
    actions: list[MacroAction] = field(default_factory=list)

    def read(self) -> RawGameState:
        return self.raw

    def read_overworld_movement_mode(self) -> OverworldMovementMode:
        return self.mode

    def read_bottom_dialogue_box_visible(self) -> bool:
        return self.stage in {"strength_dialogue", "boulder_text"}

    def read_input_readiness(self) -> InputReadiness:
        return InputReadiness(0, 0, 0, 0, 0)

    def read_u8(self, address: int) -> int:
        if address == RamAddress.STATUS_FLAGS_1:
            return self.status_flags_1
        if address == RamAddress.CURRENT_MENU_ITEM:
            return self.cursor
        if address == RamAddress.MAX_MENU_ITEM:
            return {"start": 5, "party": 0, "submenu": 2}.get(self.stage, 0)
        return 0

    def execute(self, action: MacroAction) -> object:
        self.actions.append(action)
        if action.kind is MacroActionKind.WAIT:
            return action
        if self.stage == "field" and action.kind is MacroActionKind.OPEN_MENU:
            self.stage, self.cursor = "start", 0
            return action
        if action.kind is MacroActionKind.MOVE:
            assert isinstance(action.value, str)
            self.cursor += 1 if action.value == "down" else -1
            return action
        if action.kind is MacroActionKind.CONFIRM:
            if self.stage == "start" and self.cursor == 1:
                self.stage, self.cursor = "party", 0
            elif self.stage == "party" and self.cursor == 0:
                self.stage, self.cursor = "submenu", 0
            elif self.stage == "submenu" and self.cursor == 1:
                self.stage = "strength_dialogue"
            elif self.stage == "strength_dialogue":
                self.status_flags_1 |= 1
                self.stage = "field"
            return action
        raise AssertionError(f"unexpected action {action!r} in {self.stage}")


def real_reader(world: MenuWorld) -> PokemonRedStateReader:
    return cast(PokemonRedStateReader, world)


def action_port(world: MenuWorld) -> RouteActionPort:
    return cast(RouteActionPort, world)


def memory(world: MenuWorld) -> ReadOnlyMemory:
    return cast(ReadOnlyMemory, world)


def test_surf_row_counts_every_real_field_move_before_it() -> None:
    assert frozenset({0x0F, 0x13, 0x39, 0x46, 0x5B, 0x64, 0x87, 0x94}) == (GEN1_FIELD_MOVE_IDS)
    assert surf_menu_indices(surf_state()) == (1, 1)


def test_cut_row_counts_the_holder_field_moves_in_observed_order() -> None:
    assert cut_menu_indices(cut_state()) == (0, 1)


def test_strength_row_counts_the_holder_field_moves_in_observed_order() -> None:
    assert strength_menu_indices(
        replace(
            cut_state(moves=((FLASH_MOVE_ID, STRENGTH_MOVE_ID),)),
            badge_bits=int(Badge.RAINBOW),
        )
    ) == (0, 1)


def test_surf_menu_selection_skips_a_fainted_holder() -> None:
    raw = surf_state(
        hp=(0, 20),
        moves=((SURF_MOVE_ID,), (TACKLE_MOVE_ID, SURF_MOVE_ID)),
    )

    assert surf_menu_indices(raw) == (1, 0)


def test_surf_permission_fails_closed_on_forced_bike_and_seafoam_b4() -> None:
    world = MenuWorld(status_flags_6=ALWAYS_ON_BIKE_MASK)
    assert surf_permission(memory(world), world.raw).reason == "forced_bicycle_state"

    world.status_flags_6 = 0
    world.raw = replace(world.raw, map_id=SEAFOAM_ISLANDS_B4F_MAP_ID)
    permission = surf_permission(memory(world), world.raw)
    assert not permission.allowed
    assert permission.reason == "seafoam_b4_story_gate_unmodelled"


def test_field_port_compiles_surf_and_waits_for_exact_water_acknowledgement() -> None:
    world = MenuWorld()
    port = Gen1FieldMovePort(action_port(world), real_reader(world), memory(world))

    receipt = port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "surf:right"))

    assert receipt.source_at == (17, 4)
    assert receipt.target_at == (17, 5)
    assert receipt.party_index == 1
    assert receipt.submenu_row == 1
    assert receipt.confirmation_count == 1
    assert port.receipts == [receipt]
    assert world.mode is OverworldMovementMode.SURFING
    assert (world.raw.player_y, world.raw.player_x) == (17, 5)
    assert [action.kind for action in world.actions if action.kind is not MacroActionKind.WAIT] == [
        MacroActionKind.MOVE,
        MacroActionKind.OPEN_MENU,
        MacroActionKind.MOVE,
        MacroActionKind.CONFIRM,
        MacroActionKind.MOVE,
        MacroActionKind.CONFIRM,
        MacroActionKind.MOVE,
        MacroActionKind.CONFIRM,
        MacroActionKind.CONFIRM,
    ]


def test_field_port_rejects_closed_or_unknown_macros_before_pressing_buttons() -> None:
    world = MenuWorld(status_flags_6=ALWAYS_ON_BIKE_MASK)
    port = Gen1FieldMovePort(action_port(world), real_reader(world), memory(world))

    with pytest.raises(Gen1FieldMoveError, match="forced_bicycle_state"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "surf:right"))
    assert world.actions == []

    world.status_flags_6 = 0
    with pytest.raises(Gen1FieldMoveError, match="unsupported"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "strength:up"))
    assert world.actions == []


@pytest.mark.parametrize("holder_hp", [25, 0])
def test_field_port_cut_requires_exact_live_block_and_tile_acknowledgement(holder_hp) -> None:
    world = CutMenuWorld(raw=cut_state(hp=(holder_hp,)))
    port = Gen1FieldMovePort(
        cast(RouteActionPort, world),
        cast(PokemonRedStateReader, world),
        cast(ReadOnlyMemory, world),
        cut_block_swaps={0x35: 0x4C},
    )

    receipt = port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "cut:right"))

    assert receipt.source_at == (0, 1)
    assert receipt.target_at == (0, 2)
    assert receipt.party_index == 0
    assert receipt.submenu_row == 1
    assert receipt.confirmation_count == 1
    assert receipt.target_tile_before == 0x3D
    assert receipt.target_tile_after == 0x2C
    assert receipt.block_at == (0, 1)
    assert (receipt.block_before, receipt.block_after) == (0x35, 0x4C)
    assert port.cut_receipts == [receipt]
    assert port.receipts == []
    assert (world.raw.player_y, world.raw.player_x) == (0, 1)


def test_field_port_cut_fails_closed_before_menu_without_capability_or_swap() -> None:
    no_capability = CutMenuWorld(raw=replace(cut_state(), badge_bits=0))
    port = Gen1FieldMovePort(
        cast(RouteActionPort, no_capability),
        cast(PokemonRedStateReader, no_capability),
        cast(ReadOnlyMemory, no_capability),
        cut_block_swaps={0x35: 0x4C},
    )
    with pytest.raises(Gen1FieldMoveError, match="Cascade Badge"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "cut:right"))
    assert no_capability.actions == []

    no_swap = CutMenuWorld()
    port = Gen1FieldMovePort(
        cast(RouteActionPort, no_swap),
        cast(PokemonRedStateReader, no_swap),
        cast(ReadOnlyMemory, no_swap),
    )
    with pytest.raises(Gen1FieldMoveError, match="no decoded replacement"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "cut:right"))
    pressed = [
        action.kind for action in no_swap.actions if action.kind is not MacroActionKind.WAIT
    ]
    assert pressed == [MacroActionKind.MOVE]


def test_field_port_cut_refuses_any_second_block_mutation() -> None:
    world = CutMenuWorld(corrupt_replacement=True)
    port = Gen1FieldMovePort(
        cast(RouteActionPort, world),
        cast(PokemonRedStateReader, world),
        cast(ReadOnlyMemory, world),
        cut_block_swaps={0x35: 0x4C},
    )

    with pytest.raises(Gen1FieldMoveError, match="other than its exact replacement"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "cut:right"))
    assert port.cut_receipts == []


def test_field_port_activates_strength_and_acknowledges_the_exact_live_flag() -> None:
    world = StrengthMenuWorld()
    port = Gen1FieldMovePort(
        cast(RouteActionPort, world),
        cast(PokemonRedStateReader, world),
        cast(ReadOnlyMemory, world),
    )

    receipt = port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "strength:activate"))

    assert receipt.source_at == (0, 1)
    assert receipt.party_index == 0
    assert receipt.submenu_row == 1
    assert receipt.confirmation_count == 2
    assert not receipt.already_active
    assert world.status_flags_1 & 1
    assert port.strength_receipts == [receipt]



@dataclass
class LingeringBoulderTextWorld(StrengthMenuWorld):
    remaining_text_inputs: int = 2

    def execute(self, action: MacroAction) -> object:
        if action.kind is MacroActionKind.CONFIRM and self.stage == "boulder_text":
            self.actions.append(action)
            self.remaining_text_inputs -= 1
            if self.remaining_text_inputs == 0:
                self.stage = "field"
            return action
        previous = self.stage
        result = super().execute(action)
        if previous == "strength_dialogue" and self.stage == "field":
            self.stage = "boulder_text"
        return result


def test_strength_finishes_pending_boulder_text_before_releasing_movement() -> None:
    world = LingeringBoulderTextWorld()
    port = Gen1FieldMovePort(
        cast(RouteActionPort, world),
        cast(PokemonRedStateReader, world),
        cast(ReadOnlyMemory, world),
    )

    receipt = port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "strength:activate"))

    assert receipt.confirmation_count == 3
    assert world.status_flags_1 & 1
    assert world.stage == "field"


def test_strength_cannot_claim_a_ready_field_with_persistent_dialogue() -> None:
    world = LingeringBoulderTextWorld(remaining_text_inputs=100)
    port = Gen1FieldMovePort(
        cast(RouteActionPort, world),
        cast(PokemonRedStateReader, world),
        cast(ReadOnlyMemory, world),
    )

    with pytest.raises(Gen1FieldMoveError):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "strength:activate"))
    assert world.stage == "boulder_text"
    assert port.strength_receipts == []


def test_already_active_strength_rejects_an_open_dialogue_without_input() -> None:
    world = StrengthMenuWorld(stage="boulder_text", status_flags_1=1)
    port = Gen1FieldMovePort(
        cast(RouteActionPort, world),
        cast(PokemonRedStateReader, world),
        cast(ReadOnlyMemory, world),
    )

    with pytest.raises(Gen1FieldMoveError, match="not ready"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "strength:activate"))
    assert world.actions == []


def test_field_port_strength_is_idempotent_but_still_checks_capability() -> None:
    active = StrengthMenuWorld(status_flags_1=1)
    port = Gen1FieldMovePort(
        cast(RouteActionPort, active),
        cast(PokemonRedStateReader, active),
        cast(ReadOnlyMemory, active),
    )
    receipt = port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "strength:activate"))
    assert receipt.already_active
    assert active.actions == []

    missing_badge = StrengthMenuWorld(
        raw=replace(StrengthMenuWorld().raw, badge_bits=0),
        status_flags_1=1,
    )
    port = Gen1FieldMovePort(
        cast(RouteActionPort, missing_badge),
        cast(PokemonRedStateReader, missing_badge),
        cast(ReadOnlyMemory, missing_badge),
    )
    with pytest.raises(Gen1FieldMoveError, match="Rainbow Badge"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "strength:activate"))
    assert missing_badge.actions == []


class NativeStaleFrontTileCutWorld(CutMenuWorld):
    """The retained native tree changes52to111;front-tile cache stays3d."""
    def execute(self, action):
        was_dialogue = self.stage == "cut_dialogue"
        result = super().execute(action)
        if was_dialogue and self.stage == "field":
            self.blocks = CurrentMapBlocks(0, ((0x01, 0x6F),))
            self.tile_in_front = 0x3D
        return result


def test_cut_acknowledges_exact_native_block_when_front_tile_cache_is_stale():
    world = NativeStaleFrontTileCutWorld(blocks=CurrentMapBlocks(0, ((0x01, 0x34),)))
    port = Gen1FieldMovePort(world, world, world, cut_block_swaps={0x34: 0x6F})
    receipt = port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "cut:right"))
    assert (receipt.block_before, receipt.block_after) == (0x34, 0x6F)
    assert receipt.target_tile_before == receipt.target_tile_after == 0x3D
    assert receipt.confirmation_count == 1
    assert world.stage == "field" and len(port.cut_receipts) == 1
    # Completion sends no additional confirmation into the released field.
    assert sum(a.kind is MacroActionKind.CONFIRM for a in world.actions) == 4


@pytest.mark.parametrize("refresh_cache", [False, True])
def test_cut_does_not_accept_tile_cache_or_idle_state_without_block_mutation(refresh_cache):
    class NoBlockMutation(CutMenuWorld):
        def execute(self, action):
            was_dialogue = self.stage == "cut_dialogue"
            result = super().execute(action)
            if was_dialogue and self.stage == "field":
                self.blocks = CurrentMapBlocks(0, ((0x01, 0x35),))
                self.tile_in_front = 0x2C if refresh_cache else 0x3D
            return result
    world = NoBlockMutation()
    port = Gen1FieldMovePort(world, world, world, cut_block_swaps={0x35: 0x4C})
    with pytest.raises(Gen1FieldMoveError, match="did not acknowledge"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "cut:right"))
    assert port.cut_receipts == []


def test_cut_rejects_nonmutating_swap_before_opening_a_menu():
    world = CutMenuWorld()
    port = Gen1FieldMovePort(world, world, world, cut_block_swaps={0x35: 0x35})
    with pytest.raises(Gen1FieldMoveError, match="mutating"):
        port.execute(MacroAction(MacroActionKind.FIELD_MOVE, "cut:right"))
    assert not any(a.kind is MacroActionKind.OPEN_MENU for a in world.actions)
