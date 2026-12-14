"""Explicit Route12 Flute adapter reusing the ordinary one-off capture runtime."""

from functools import lru_cache

from .gen1_acquisition import route16_snorlax_consumption_flag, static_encounters
from .gen1_traversal import map_object_events
from .observation import EventFlag, ItemId, MapId
from .red_static_capture import RedStaticCaptureTarget
from .rom import verify_rom_bytes


@lru_cache(maxsize=2)
def route12_snorlax_target(rom: bytes) -> RedStaticCaptureTarget:
    """Bind pinned script species/level, cartridge object and observed native event."""
    verify_rom_bytes(rom)
    entries = [
        e for e in static_encounters(rom) if e.species == 143 and e.map_id == int(MapId.ROUTE_12)
    ]
    objects = [o for o in map_object_events(rom, {int(MapId.ROUTE_12)}) if o.sprite_id == 67]
    if len(entries) != 1 or len(objects) != 1:
        raise ValueError("Route12 Snorlax cartridge source differs")
    entry, obj = entries[0], objects[0]
    if entry.at != obj.at or entry.level != 30 or obj.is_trainer:
        raise ValueError("Route12 Snorlax script/object identity differs")
    return RedStaticCaptureTarget(
        143,
        132,
        30,
        obj.map_id,
        obj.object_index,
        obj.sprite_id,
        obj.at,
        int(EventFlag.BEAT_ROUTE12_SNORLAX),
    )


@lru_cache(maxsize=2)
def route16_snorlax_target(rom: bytes) -> RedStaticCaptureTarget:
    """Bind the exact second native source, retaining independent consumption."""
    verify_rom_bytes(rom)
    entries = [e for e in static_encounters(rom) if (e.species, e.map_id) == (143, 27)]
    objects = [o for o in map_object_events(rom, {27}) if o.sprite_id == 67]
    if len(entries) != 1 or len(objects) != 1:
        raise ValueError("Route16 Snorlax cartridge source differs")
    entry, obj = entries[0], objects[0]
    if entry.at != obj.at or obj.at != (10, 26) or entry.level != 30 or obj.is_trainer:
        raise ValueError("Route16 Snorlax script/object identity differs")
    return RedStaticCaptureTarget(
        143, 132, 30, 27, obj.object_index, 67, obj.at,
        route16_snorlax_consumption_flag(rom),
    )


def activate_snorlax(actions, reader, emulator):
    """Use the held Flute once; introduction/target verification belongs to caller."""
    from .actions import MacroActionKind
    from .lavender import DEFAULT_LAVENDER_TIMING, _open_bag, _select_bag_item
    from .surge import _pulse

    raw = reader.read()
    if raw.battle_state or not dict(raw.bag_items or ()).get(int(ItemId.POKE_FLUTE)):
        raise ValueError("Snorlax activation requires the held Flute in the field")
    _open_bag(actions, emulator, DEFAULT_LAVENDER_TIMING)
    _select_bag_item(actions, emulator, ItemId.POKE_FLUTE, DEFAULT_LAVENDER_TIMING)
    _pulse(actions, MacroActionKind.CONFIRM, frames=120)

def route12_snorlax_passage_binding(runtime, actions, *, rom):
    """Offer to open the physical road with the earned Flute and a native Run."""
    from hashlib import sha256

    from .goal_manager import GoalFailureReason, GoalKind
    from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
    from .observation import event_flag_is_set
    from .red_player_field_goals import _field_ready
    from .red_player_wild_recovery import static_escape_expected_events

    reader, emulator = runtime.reader, runtime.emulator
    before = reader.read()
    if (
        before.map_id != MapId.ROUTE_12
        or not before.event_flags
        or not before.first_party_hp
        or not dict(before.bag_items or ()).get(int(ItemId.POKE_FLUTE))
        or not _field_ready(runtime)
    ):
        return None
    target = route12_snorlax_target(rom)
    if event_flag_is_set(before.event_flags, target.event_flag):
        return None
    row, column = before.player_y, before.player_x
    if row is None or column is None:
        return None
    delta = target.at[0] - row, target.at[1] - column
    direction = {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right"}.get(delta)
    if direction is None or not _visible_target(reader, target):
        return None

    expected_events = static_escape_expected_events(before, target)
    owned = reader.read_pokedex_state().owned_species
    source = emulator.save_state_bytes()
    origin = before.map_id, row, column
    terminal = None
    attempted = False

    def passage_settled():
        end = reader.read()
        protected = (
            "player_money", "bag_items", "badge_bits", "party_hp",
            "party_status", "party_species_ids", "party_levels", "party_moves", "party_pp",
        )
        return (
            _field_ready(runtime)
            and (end.map_id, end.player_y, end.player_x) == origin
            and end.event_flags == expected_events
            and not _visible_target(reader, target)
            and reader.read_pokedex_state().owned_species == owned
            and all(getattr(end, name) == getattr(before, name) for name in protected)
        )

    def execute():
        nonlocal attempted, terminal
        if attempted or emulator.save_state_bytes() != source:
            raise ValueError("The quoted Route 12 passage is stale")
        attempted = True
        first_action, first_frame = actions.actions_executed, emulator.frame_count
        escape = _wake_and_leave_route12(runtime, actions, rom, target, direction)
        if not passage_settled():
            raise ValueError("The Route 12 passage changed protected resources")
        terminal = emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - first_action, emulator.frame_count - first_frame,
            {"support": "native_route12_flute_and_run", "escape": escape,
             "objective": "reach_fuchsia", "objective_completed": False,
             "blocker_cleared": True, "captured": False},
        )

    def verify(_report):
        if terminal is None or emulator.save_state_bytes() != terminal or not passage_settled():
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()

    return ExecutableGoalBinding(
        "pokemon.red:route12-flute-passage:" + sha256(source).hexdigest(),
        GoalKind.ADVANCE_STORY, 0.06, 0.03, execute, verify,
        story_objective_ref="reach_fuchsia", maximum_cash_debit=0, story_approach_only=True,
    )


def _visible_target(reader, target):
    return any(
        row.sprite_index == target.object_index and row.at == target.at and row.visible
        for row in reader.read_current_map_objects()
    )


def _wake_and_leave_route12(runtime, actions, rom, target, direction):
    from .actions import MacroAction, MacroActionKind
    from .battle_runtime import advance_battle_to_policy_boundary
    from .goal_manager import GoalDecisionOutcome
    from .red_pc_storage import face_pc_boundary
    from .red_player_wild_recovery import interrupted_wild_binding

    reader, emulator = runtime.reader, runtime.emulator
    face_pc_boundary(actions, reader, direction)
    activate_snorlax(actions, reader, emulator)
    for _ in range(24):
        raw = reader.read()
        if raw.map_id != target.map_id or raw.battle_state not in (0, 1):
            raise ValueError("The Route 12 Flute left its verified native scene")
        if raw.battle_state == 1:
            break
        actions.execute(MacroAction(MacroActionKind.CONFIRM))
        actions.execute(MacroAction(MacroActionKind.WAIT, repeat=120))
    else:
        raise ValueError("The Route 12 Flute did not open the encounter")
    advance_battle_to_policy_boundary(
        reader, actions, expected_map=target.map_id, expected_battle_state=1, label="Route 12 Snorlax",
    )
    escape = interrupted_wild_binding(
        runtime, actions, consumed_static_target=target, rom=rom, allow_static_party_faints=True,
    )
    if escape is None:
        raise ValueError("The Route 12 encounter has no admitted native escape")
    report = escape.execute()
    if escape.verify(report).status is not GoalDecisionOutcome.SUCCEEDED:
        raise ValueError("The Route 12 escape did not settle")
    return report.evidence["escape"]
