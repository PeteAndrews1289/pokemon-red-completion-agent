"""Scoped native X Accuracy comparison from the authenticated pre-rival field."""

from dataclasses import replace
from hashlib import sha256

from .goal_manager import GoalFailureReason, GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .observation import BattleMenuPhase, ItemId, MapId
from .actions import MacroAction, MacroActionKind
from .red_field_item import collect_visible_field_item, field_item_is_available, red_field_items
from .red_pc_storage import face_pc_boundary
from .red_player_field_goals import _field_ready
from .red_training_ground_route import RedVermilionGroundTransition


_verified_accuracy_bags = None


def silph_accuracy_probe(runtime, actions, *, source_sha256, rom):
    """Use the Card Key and collect one finite item from Silph's sixth floor."""
    if not _field_ready(runtime):
        return None
    reader, emulator = runtime.reader, runtime.emulator
    before = reader.read()
    item = int(ItemId.X_ACCURACY)
    source = emulator.save_state_bytes()
    stock = dict(before.bag_items or ())
    if (
        (before.map_id, before.player_y, before.player_x) != (MapId.SILPH_CO_3F, 3, 3)
        or sha256(source).hexdigest() != source_sha256
        or stock.get(int(ItemId.CARD_KEY)) != 1 or stock.get(item) or len(stock) >= 20
        or not before.event_flags or before.event_flags[231] & 128
    ):
        return None
    target, = tuple(t for t in red_field_items(rom, item) if t.map_id == 211)
    if target.at != (15, 2) or not field_item_is_available(rom, reader, target):
        return None
    route = replace(RedVermilionGroundTransition.from_rom(rom), full_event_offsets=True, observe_terrain=True)
    terminal = None

    def move_to(map_id, at):
        replace(route, destination_map=int(map_id), destination_at=at)(actions, reader, emulator)
        raw = reader.read()
        if not _field_ready(runtime) or (raw.map_id, raw.player_y, raw.player_x) != (map_id, *at):
            raise RuntimeError("Silph accuracy route missed its declared field stance")

    def execute():
        nonlocal terminal
        if terminal is not None or not _field_ready(runtime) or emulator.save_state_bytes() != source:
            raise ValueError("Silph accuracy pickup requires the authenticated original field")
        start_actions, start_frames = actions.actions_executed, emulator.frame_count
        move_to(211, (13, 6))
        face_pc_boundary(actions, reader, "left")
        closed = reader.read_current_map_blocks()
        actions.execute(MacroAction(MacroActionKind.INTERACT))
        actions.execute(MacroAction(MacroActionKind.WAIT, repeat=120))
        for _ in range(18):
            if _field_ready(runtime):
                break
            actions.execute(MacroAction(MacroActionKind.CANCEL))
            actions.execute(MacroAction(MacroActionKind.WAIT, repeat=60))
        if not _field_ready(runtime) or reader.read_current_map_blocks() == closed:
            raise RuntimeError("Silph sixth-floor Card Key use did not settle")
        move_to(211, (16, 2))
        face_pc_boundary(actions, reader, "up")
        collect_visible_field_item(actions, reader, target)
        move_to(MapId.SILPH_CO_3F, (3, 3))
        after = reader.read()
        flags = bytearray(before.event_flags)
        flags[231] |= 128
        if (
            field_item_is_available(rom, reader, target)
            or after.event_flags != bytes(flags)
            or dict(after.bag_items) != stock | {item: 1}
        ):
            raise RuntimeError("Silph accuracy pickup did not produce its exact item and door changes")
        for name in ("party_hp", "party_status", "party_pp", "party_moves", "party_species_ids",
                     "party_levels", "party_count", "player_money", "badge_bits"):
            if getattr(after, name) != getattr(before, name):
                raise RuntimeError(f"Silph accuracy pickup changed protected {name}")
        terminal = emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - start_actions,
            emulator.frame_count - start_frames,
            dict(measured_supply_action=True, item_id=item, acquired_quantity=1,
                 source_sha256=source_sha256, terminal_sha256=sha256(terminal).hexdigest()),
        )

    def verify(_report):
        if terminal is not None and _field_ready(runtime) and emulator.save_state_bytes() == terminal:
            return GoalVerification.succeeded()
        return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)

    return ExecutableGoalBinding(
        f"pokemon.red:silph-accuracy-probe:{source_sha256}", GoalKind.RESUPPLY, 0.2, 0.0,
        execute, verify, maximum_cash_debit=0,
    )


def available_at_rival_prompt(reader, raw):
    """Offer the one measured treatment after a visible loss of accuracy."""
    return (
        raw.map_id == MapId.SILPH_CO_7F
        and raw.battle_state == 2
        and raw.active_party_index == 0
        and raw.battler_status == 0
        and raw.player_confused is False
        and raw.battler_hp >= max(55, raw.battler_max_hp // 2)
        and raw.player_accuracy_stage is not None
        and 1 <= raw.player_accuracy_stage < 7
        and dict(raw.bag_items or ()).get(int(ItemId.X_ACCURACY)) == 1
        and reader.read_active_trainer_identity() == (242, 42, 8)
        and reader.read_battle_menu_state(raw).phase is BattleMenuPhase.MAIN
    )


def apply_at_rival_prompt(actions, reader, emulator, before):
    from .lorelei import _battle_x_accuracy

    global _verified_accuracy_bags
    if _verified_accuracy_bags is not None:
        raise ValueError("the declared earned X Accuracy has already been spent")
    if reader.read() != before or not available_at_rival_prompt(reader, before):
        raise ValueError("Silph accuracy action requires the same owned rival prompt")
    _battle_x_accuracy(reader, actions, emulator)
    after = reader.read()
    stock = dict(before.bag_items)
    del stock[int(ItemId.X_ACCURACY)]
    if (
        dict(after.bag_items or ()) != stock
        or after.map_id != before.map_id or after.battle_state != before.battle_state
        or after.active_party_index != before.active_party_index
        or reader.read_active_trainer_identity() != (242, 42, 8)
        or reader.read_battle_menu_state(after).phase is not BattleMenuPhase.MAIN
    ):
        raise RuntimeError("Silph accuracy action failed the exact owned-item debit")
    for name in ("player_money", "badge_bits", "event_flags", "party_moves", "party_pp", "party_species_ids"):
        if getattr(after, name) != getattr(before, name):
            raise RuntimeError(f"Silph accuracy action changed protected {name}")
    _verified_accuracy_bags = (before.bag_items, after.bag_items)
    return after, dict(item_id=int(ItemId.X_ACCURACY), count=1, party_slot=1,
                       accuracy_stage_before=before.player_accuracy_stage - 7,
                       hp_before=before.battler_hp, hp_after_enemy_turn=after.battler_hp,
                       supplied_native_action=True, fit_allowed=False)


def verified_rival_accuracy_bag(initial_bag, *, trainer_identity, opening_map):
    """Return the already verified debit for this exact admitted battle only."""
    if (
        _verified_accuracy_bags is None
        or opening_map != MapId.SILPH_CO_7F
        or trainer_identity != (242, 42, 8)
        or initial_bag != _verified_accuracy_bags[0]
    ):
        return None
    return _verified_accuracy_bags[1]
