"""Bound a measured native Elixir pickup to its authenticated field opening."""

from dataclasses import replace
from hashlib import sha256

from .actions import MacroAction, MacroActionKind
from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_sight import Gen1TrainerSightProjector
from .goal_manager import GoalFailureReason, GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .observation import ItemId, MapId
from .red_pc_storage import face_pc_boundary
from .red_player_field_goals import _field_ready
from .red_training_ground_route import RedVermilionGroundTransition, ground_route_capability_projector

_SOURCE_AT = (5, 8)
_PICKUP_STANCE = (2, 10)


def route25_elixir_probe(runtime, actions, *, source_sha256, rom):
    """Offer one native interaction and return to the original Route 25 field tile."""
    if not _field_ready(runtime):
        return None
    reader, emulator = runtime.reader, runtime.emulator
    before = reader.read()
    if (
        before.map_id != MapId.ROUTE_25
        or (before.player_y, before.player_x) != _SOURCE_AT
        or before.party_status is None
        or any(before.party_status)
        or before.bag_items is None
    ):
        return None
    source = emulator.save_state_bytes()
    stock = dict(before.bag_items)
    item = int(ItemId.ELIXIR)
    if sha256(source).hexdigest() != source_sha256 or stock.get(item, 0) or len(stock) >= 20:
        return None

    route = replace(RedVermilionGroundTransition.from_rom(rom), full_event_offsets=True, observe_terrain=True)
    live = Gen1TraversalObserver(
        reader,
        hazard_projector=Gen1TrainerSightProjector(rom, reader, full_event_offsets=True),
        capability_projector=ground_route_capability_projector(route, emulator),
    ).observe()
    approach = route.route_world.with_current_observation(reader).plan_feasible_to_map(
        live, int(MapId.ROUTE_25), goal_at=_PICKUP_STANCE,
    )
    if approach.cost != 5 or approach.segments:
        return None

    terminal = None

    def execute():
        nonlocal terminal
        if terminal is not None or not _field_ready(runtime) or emulator.save_state_bytes() != source:
            raise ValueError("Route 25 Elixir probe requires the declared unused field state")
        initial_actions, initial_frames = actions.actions_executed, emulator.frame_count
        boxes, dex, pc = reader.read_all_box_states(), reader.read_pokedex_state(), reader.read_pc_items()
        replace(route, destination_map=int(MapId.ROUTE_25), destination_at=_PICKUP_STANCE)(
            actions, reader, emulator
        )
        face_pc_boundary(actions, reader, "up")
        adjacent = reader.read()
        if (adjacent.player_y, adjacent.player_x, reader.read_player_facing()) != (*_PICKUP_STANCE, "up"):
            raise RuntimeError("Route 25 pickup stance could not be verified")
        expected = stock | {item: 1}
        actions.execute(MacroAction(MacroActionKind.INTERACT))
        actions.execute(MacroAction(MacroActionKind.WAIT, repeat=120))
        for _ in range(16):
            current = reader.read()
            if dict(current.bag_items or ()) == expected and _field_ready(runtime):
                break
            if not reader.read_bottom_dialogue_box_visible():
                raise RuntimeError("Route 25 item did not appear after the observed interaction")
            actions.execute(MacroAction(MacroActionKind.CANCEL))
            actions.execute(MacroAction(MacroActionKind.WAIT, repeat=60))
        else:
            raise RuntimeError("Route 25 item interaction did not settle")

        replace(route, destination_map=int(MapId.ROUTE_25), destination_at=_SOURCE_AT)(
            actions, reader, emulator
        )
        final = reader.read()
        if (
            (final.map_id, final.player_y, final.player_x) != (before.map_id, *_SOURCE_AT)
            or dict(final.bag_items or ()) != expected
            or not _field_ready(runtime)
            or reader.read_all_box_states() != boxes
            or reader.read_pokedex_state() != dex
            or reader.read_pc_items() != pc
        ):
            raise RuntimeError("Route 25 pickup did not preserve the field and native inventory")
        for prop in (
            "battle_state", "party_count", "party_species_ids", "party_moves", "party_pp",
            "party_levels", "party_hp", "party_max_hp", "party_status", "player_money", "badge_bits",
        ):
            if getattr(final, prop) != getattr(before, prop):
                raise RuntimeError(f"Route 25 pickup changed protected {prop}")
        terminal = emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - initial_actions,
            emulator.frame_count - initial_frames,
            dict(source_sha256=source_sha256, terminal_sha256=sha256(terminal).hexdigest(),
                 map_id=int(MapId.ROUTE_25), item_id=item, quantity_gained=1, measured_supply_action=True),
        )

    def verify(_report):
        if terminal is not None and _field_ready(runtime) and emulator.save_state_bytes() == terminal:
            return GoalVerification.succeeded()
        return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)

    return ExecutableGoalBinding(
        f"pokemon.red:route25-elixir-probe:{source_sha256}", GoalKind.RESUPPLY, 0.03, 0.0,
        execute, verify, maximum_cash_debit=0,
    )
