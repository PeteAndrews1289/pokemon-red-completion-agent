"""Offer the measured TM26 pickup and lesson at its authenticated campaign field."""

from dataclasses import asdict, replace
from hashlib import sha256

from .actions import MacroAction, MacroActionKind
from .gen1_field_moves import Gen1FieldMovePort
from .goal_manager import GoalFailureReason, GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .observation import ItemId, MapId
from .red_field_item import collect_visible_field_item, field_item_is_available, red_field_items
from .red_machine_teaching import execute_machine_lesson, plan_machine_lesson
from .red_pc_storage import face_pc_boundary
from .red_player_field_goals import _field_ready
from .red_training_ground_route import RedVermilionGroundTransition

_FUCHSIA_AT = (28, 19)
_SAFFRON_AT = (30, 9)
_SILPH_10F = 234
_TM26 = 226


def silph_earthquake_probe(runtime, actions, *, source_sha256, rom):
    """Offer an isolated supply and lesson, then return to the same field tile."""
    if not _field_ready(runtime):
        return None
    reader, emulator = runtime.reader, runtime.emulator
    before = reader.read()
    if (
        (before.map_id, before.player_y, before.player_x) != (MapId.FUCHSIA_CITY, *_FUCHSIA_AT)
        or before.bag_items is None
        or before.party_species_ids is None
        or before.party_moves is None
        or before.party_species_ids[0] != 28
        or tuple(before.party_moves[0]) != (34, 39, 91, 57)
    ):
        return None
    source = emulator.save_state_bytes()
    stock = dict(before.bag_items)
    if (
        sha256(source).hexdigest() != source_sha256
        or stock.get(int(ItemId.CARD_KEY), 0) != 1
        or stock.get(_TM26, 0)
        or len(stock) >= 20
    ):
        return None
    target, = red_field_items(rom, _TM26)
    if (target.map_id, target.at) != (_SILPH_10F, (12, 2)) or not field_item_is_available(rom, reader, target):
        return None
    route = replace(RedVermilionGroundTransition.from_rom(rom), full_event_offsets=True, observe_terrain=True)
    terminal = None

    def travel(destination, at):
        replace(route, destination_map=int(destination), destination_at=at)(actions,reader,emulator)

    def execute():
        nonlocal terminal
        if terminal is not None or not _field_ready(runtime) or emulator.save_state_bytes() != source:
            raise ValueError("Silph Earthquake comparison requires the original unused field")
        first_actions, first_frames = actions.actions_executed, emulator.frame_count
        fields = Gen1FieldMovePort(actions, reader, emulator)
        fields.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:saffron_city"))
        travel(_SILPH_10F, (9, 10))
        face_pc_boundary(actions, reader, "up")
        adjacent = reader.read()
        if (adjacent.map_id, adjacent.player_y, adjacent.player_x) != (_SILPH_10F, 9, 10):
            raise RuntimeError("Silph TM26 door stance changed")
        before_door = reader.read_current_map_blocks()
        actions.execute(MacroAction(MacroActionKind.INTERACT))
        actions.execute(MacroAction(MacroActionKind.WAIT, repeat=120))
        for _ in range(24):
            if _field_ready(runtime):
                break
            actions.execute(MacroAction(MacroActionKind.CANCEL))
            actions.execute(MacroAction(MacroActionKind.WAIT, repeat=60))
        door = reader.read()
        if (
            not _field_ready(runtime)
            or reader.read_current_map_blocks() == before_door
            or door.bag_items != adjacent.bag_items
            or door.party_hp != adjacent.party_hp
        ):
            raise RuntimeError("Silph TM26 door did not settle as an ordinary Card Key use")

        travel(_SILPH_10F, (12, 1))
        face_pc_boundary(actions, reader, "right")
        collect_visible_field_item(actions, reader, target)
        if dict(reader.read().bag_items or ()) != stock | {_TM26: 1}:
            raise RuntimeError("Silph did not supply exactly one native TM26")
        lesson = plan_machine_lesson(rom, reader, item_id=_TM26, party_slot=1, replace_slot=2)
        if lesson.move_id != 89:
            raise RuntimeError("The owned Silph machine did not offer Earthquake")
        execute_machine_lesson(emulator, actions, reader, lesson, rom=rom)

        travel(MapId.SAFFRON_CITY, _SAFFRON_AT)
        fields.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:fuchsia_city"))
        travel(MapId.FUCHSIA_CITY, _FUCHSIA_AT)
        after = reader.read()
        if (
            not _field_ready(runtime)
            or (after.map_id, after.player_y, after.player_x) != (before.map_id, *_FUCHSIA_AT)
            or dict(after.bag_items or ()) != stock
            or tuple(after.party_moves) != ((34, 89, 91, 57),) + tuple(before.party_moves[1:])
            or tuple(after.party_pp) != ((before.party_pp[0][0], 10, *before.party_pp[0][2:]),) + tuple(before.party_pp[1:])
        ):
            raise RuntimeError("Silph Earthquake probe failed to preserve the original field and PP")
        for name in ("party_hp", "party_status", "badge_bits", "player_money", "party_levels",
                     "party_species_ids", "party_count"):
            if getattr(after, name) != getattr(before, name):
                raise RuntimeError(f"Silph Earthquake probe changed protected {name}")
        terminal = emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - first_actions,
            emulator.frame_count - first_frames,
            dict(owned_machine=asdict(lesson), acquired_quantity=1, move_id=89, new_pp=10,
                 source_sha256=source_sha256, terminal_sha256=sha256(terminal).hexdigest(),
                 measured_supply_action=True),
        )

    def verify(_report):
        if terminal is not None and _field_ready(runtime) and emulator.save_state_bytes() == terminal:
            return GoalVerification.succeeded()
        return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)

    return ExecutableGoalBinding(
        f"pokemon.red:silph-earthquake-probe:{source_sha256}", GoalKind.RESUPPLY, 0.25, 0.0,
        execute, verify, maximum_cash_debit=0,
    )
