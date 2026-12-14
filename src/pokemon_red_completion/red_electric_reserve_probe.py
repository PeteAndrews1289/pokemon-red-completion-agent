"""Signed Power Plant treatment using native travel, capture, and party custody."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256

from .actions import MacroAction, MacroActionKind
from .gen1_field_moves import GEN1_FIELD_MOVE_IDS, Gen1FieldMovePort, surf_permission
from .gen1_route_runtime import Gen1TraversalObserver
from .goal_manager import GoalDecisionOutcome, GoalFailureReason, GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .lavender import DEFAULT_LAVENDER_TIMING, _buy_mart_item, _close_menus, _pulse, _select_cursor, _use_bag_item
from .observation import ItemId, MapId
from .party_preparation import PreparationPurpose
from .red_dig_recovery import execute_dig_escape, plan_dig_escape
from .red_field_carrier import CarrierQuote, _carrier_binding, _party_resources
from .red_pc_storage import face_pc_boundary
from .red_player_field_goals import _field_ready
from .red_player_party_loan import _stock
from .red_static_capture import red_static_capture_targets
from .red_static_capture_goal import RedStaticCaptureGoalProvider
from .red_training_ground_route import RedVermilionGroundTransition
from .route_executor import RouteExecutionError

_HOME = (MapId.FUCHSIA_CITY, 28, 19)
_OBJECTIVE = "enter_hall_of_fame"
_REPEL = int(ItemId.SUPER_REPEL)
_BALL = int(ItemId.MASTER_BALL)
_REPEL_EXPIRY = (MapId.POWER_PLANT, 14, 30)
_STOCK_FIELDS = ("badge_bits", "player_money", "bag_items")


def _at(raw):
    return raw.map_id, raw.player_y, raw.player_x


def _buy_fuchsia_repel(actions, reader, emulator, runtime, original_bag, original_cash):
    timing = DEFAULT_LAVENDER_TIMING
    face_pc_boundary(actions, reader, "left")
    _pulse(actions, MacroActionKind.INTERACT, frames=240)
    _select_cursor(actions, emulator, 0, timing)
    _pulse(actions, MacroActionKind.CONFIRM, frames=240)
    _buy_mart_item(actions, emulator, timing, absolute_index=5, item=_REPEL, quantity=1, target_bag_quantity=1)
    _close_menus(actions, reader, timing)
    for _ in range(6):
        if _field_ready(runtime):
            break
        _pulse(actions, MacroActionKind.CANCEL, frames=60)
    raw = reader.read()
    if (
        not _field_ready(runtime)
        or dict(raw.bag_items or ()) != original_bag | {_REPEL: 1}
        or raw.player_money != original_cash - 500
    ):
        raise ValueError("Power Plant Super Repel purchase differs from the owned supply quote")


def _settle_repel_expiry(runtime, actions):
    reader = runtime.reader
    actions.execute(MacroAction(MacroActionKind.WAIT, repeat=120))
    if "REPEL" not in " ".join(reader.read_screen_text_rows()).upper():
        raise ValueError("Power Plant interruption is not the observed Repel expiry")
    for _ in range(8):
        if _field_ready(runtime):
            return
        actions.execute(MacroAction(MacroActionKind.CANCEL))
        actions.execute(MacroAction(MacroActionKind.WAIT, repeat=60))
    raise ValueError("Power Plant Repel expiry did not settle")


def return_electric_reserve(runtime, actions, *, rom, route, reserve, donor_slot, preparation, on_commit,
                            source_sha256, dig_landing=_HOME):
    reader, emulator = runtime.reader, runtime.emulator
    if dig_landing not in (_HOME, (MapId.INDIGO_PLATEAU, 6, 9)):
        raise ValueError("Power Plant return requires an observed Fuchsia or Indigo Dig anchor")
    before = reader.read()
    box = reader.read_current_box_state()
    moves = next(row for row in reader.read_box_move_members(box.box_index) if row.box_slot == reserve.box_slot)
    escape = plan_dig_escape(route.route_world, reader, before, Gen1TraversalObserver(reader).observe())
    if escape is None or (escape.anchor, *escape.landing) != dig_landing:
        raise ValueError("Power Plant Dig does not reach the declared native landing")
    execute_dig_escape(route.route_world, reader, emulator, actions, escape)
    if dig_landing[0] != MapId.FUCHSIA_CITY:
        Gen1FieldMovePort(actions, reader, emulator).execute(
            MacroAction(MacroActionKind.FIELD_MOVE, value="fly:fuchsia_city")
        )
        if reader.read().map_id != MapId.FUCHSIA_CITY:
            raise ValueError("The verified Dig landing did not allow Fly back to Fuchsia")
    refs = runtime.adapter.party_guard.reader.preparation_specimen_refs()
    quote = CarrierQuote(
        reserve.preparation_ref, reserve.box_index, reserve.box_slot, reserve.species_id,
        reserve.level, reserve.experience, refs[donor_slot - 1], donor_slot, int(MapId.FUCHSIA_POKECENTER),
        moves.moves, moves.pp, None, _OBJECTIVE, source_sha256,
    )
    exchange = _carrier_binding(
        runtime, actions, rom, route, quote, emulator.save_state_bytes(),
        preparation, on_commit, required_move=None,
    )
    report = exchange.execute()
    if exchange.verify(report).status is not GoalDecisionOutcome.SUCCEEDED:
        raise ValueError("Power Plant party custody did not verify")
    return report


def electric_reserve_binding(runtime, actions, *, source_sha256, rom, preparation, on_commit, capture_directory,
                             dig_landing=_HOME):
    """From one signed opening, catch the observed bird with one already-owned ball."""
    reader, emulator = runtime.reader, runtime.emulator
    source = emulator.save_state_bytes()
    if sha256(source).hexdigest() != source_sha256 or not _field_ready(runtime):
        return None
    guard = runtime.adapter.party_guard
    guard.verify_active_roster_restored()
    original = reader.read()
    original_bag = dict(original.bag_items or ())
    original_dex = reader.read_pokedex_state()
    original_box = reader.read_current_box_state()
    if (
        _at(original) != _HOME or original.party_count != 6 or preparation is None
        or guard.field_carrier is not None or 145 in original_dex.owned_species
        or original_bag.get(_BALL) != 1 or _REPEL in original_bag or len(original_bag) >= 20
        or original.player_money < 500 or original.repel_remaining_steps
        or len(original_box.species_ids) > 18 or not surf_permission(emulator, original).allowed
    ):
        return None
    refs = guard.reader.preparation_specimen_refs()
    roles = {row.specimen_ref: row.purpose for row in preparation.roster}
    eligible = [
        i for i, ref in enumerate(refs)
        if i != original.active_party_index and ref in roles and roles[ref] is not PreparationPurpose.COMBAT
        and not set(original.party_moves[i]) & GEN1_FIELD_MOVE_IDS
    ]
    if not eligible or set(roles) != set(refs):
        return None
    outgoing = min(eligible, key=lambda i: (original.party_levels[i], i))
    target, = (target for target in red_static_capture_targets(rom) if target.species_number == 145)
    if (target.map_id, target.at, target.level) != (MapId.POWER_PLANT, (9, 4), 50):
        raise ValueError("Power Plant target differs from the cartridge witness")
    route = replace(RedVermilionGroundTransition.from_rom(rom), observe_terrain=True,
                    full_event_offsets=True, allow_surf=True, maximum_flees=8)
    water = replace(route, excluded_maps=frozenset({int(MapId.ROCK_TUNNEL_1F), int(MapId.ROCK_TUNNEL_B1F)}))
    terminal = report = None
    used = False

    def travel(plan, map_id, destination):
        replace(plan, destination_map=int(map_id), destination_at=destination)(actions, reader, emulator)
        if _at(reader.read()) != (map_id, *destination) or not _field_ready(runtime):
            raise ValueError("Power Plant travel did not reach the settled quoted field")

    def execute():
        nonlocal terminal, report, used
        if used or emulator.save_state_bytes() != source or not _field_ready(runtime):
            raise ValueError("Power Plant treatment opening is stale or consumed")
        used = True
        a, f = actions.actions_executed, emulator.frame_count
        stock, resources, pc = _stock(runtime), _party_resources(runtime), reader.read_pc_items()
        travel(route, MapId.FUCHSIA_MART, (5, 2))
        _buy_fuchsia_repel(actions, reader, emulator, runtime, original_bag, original.player_money)
        travel(route, MapId.FUCHSIA_CITY, _HOME[1:])
        movement = Gen1FieldMovePort(actions, reader, emulator)
        movement.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:cerulean_city"))
        if reader.read().map_id != MapId.CERULEAN_CITY:
            raise ValueError("Fly did not reach Cerulean")
        travel(water, MapId.ROUTE_10, (4, 7))
        _use_bag_item(actions, reader, emulator, DEFAULT_LAVENDER_TIMING, _REPEL)
        raw = reader.read()
        if raw.repel_remaining_steps != 200 or dict(raw.bag_items or ()) != original_bag:
            raise ValueError("Power Plant approach did not activate the earned Super Repel")
        movement.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="surf:up"))
        if _at(reader.read()) != (MapId.ROUTE_10, 3, 7):
            raise ValueError("Power Plant approach did not board the observed north shore")
        try:
            travel(water, MapId.POWER_PLANT, (9, 3))
        except RouteExecutionError:
            raw = reader.read()
            if _at(raw) != _REPEL_EXPIRY or raw.repel_remaining_steps or not reader.read_bottom_dialogue_box_visible():
                raise
            _settle_repel_expiry(runtime, actions)
            travel(water, MapId.POWER_PLANT, (9, 3))
        face_pc_boundary(actions, reader, "right")
        capture = RedStaticCaptureGoalProvider(
            rom, target, ItemId.MASTER_BALL, 1, reader, runtime.adapter, emulator, actions,
            capture_directory, prepare_status=False, preserve_viable_active=False,
        ).offer(runtime.adapter.observe()).binding
        if capture is None:
            raise ValueError("Power Plant capture is unavailable at the native stance")
        captured = capture.execute()
        if capture.verify(captured).status is not GoalDecisionOutcome.SUCCEEDED:
            raise ValueError("Power Plant capture was not independently verified")

        raw = reader.read()
        guard.verify_active_roster_restored()
        box = reader.read_current_box_state()
        if (
            box.box_index != original_box.box_index or len(box.species_ids) != len(original_box.species_ids) + 1
            or box.species_ids.count(target.internal_species) != 1 or _party_resources(runtime) != resources
        ):
            raise ValueError("The earned Zapdos did not enter the original full-party box")
        identities = [member for member in reader.read_box_specimen_identities()
                      if member.box_index == box.box_index and member.species_id == target.internal_species]
        if len(identities) != 1 or identities[0].level != target.level:
            raise ValueError("Power Plant capture identity differs from the verified specimen")
        reserve = identities[0]
        exchanged = return_electric_reserve(
            runtime, actions, rom=rom, route=route, reserve=reserve, donor_slot=outgoing+1,
            source_sha256=source_sha256, preparation=preparation, on_commit=on_commit,
            dig_landing=dig_landing,
        )
        travel(route, MapId.FUCHSIA_CITY, _HOME[1:])

        after = reader.read()
        final_resources = _party_resources(runtime)
        expected_stock = stock + Counter({(reserve.preparation_ref, reserve.species_id, reserve.level, reserve.experience): 1})
        expected = dict(
            badge_bits=original.badge_bits, player_money=original.player_money - 500,
            bag_items={key: value for key, value in original_bag.items() if key != _BALL},
        )
        observed = {field: getattr(after, field) for field in _STOCK_FIELDS}
        observed["bag_items"] = dict(observed["bag_items"] or ())
        if (
            observed != expected or _stock(runtime) != expected_stock or reader.read_pc_items() != pc
            or reader.read_pokedex_state().owned_species != original_dex.owned_species | {target.species_number}
            or any(final_resources[ref] != resources[ref] for ref in refs if ref != refs[outgoing])
            or after.party_levels[-1] != target.level or after.party_hp[-1] <= 0
        ):
            raise ValueError("Power Plant party reserve changed protected resources")
        terminal = emulator.save_state_bytes()
        report = GoalExecutionReport(
            actions.actions_executed - a, emulator.frame_count - f,
            dict(
                mechanic="earned_power_plant_league_reserve", captured=True, species_number=target.species_number,
                throws_committed=captured.evidence["throws_committed"], receipts=captured.evidence["receipts"],
                custody_sha256=exchanged.evidence["custody_sha256"], level=after.party_levels[-1],
                hp=after.party_hp[-1], move_ids=list(after.party_moves[-1]), pp=list(after.party_pp[-1]),
                money_spent=500, source_sha256=source_sha256, terminal_sha256=sha256(terminal).hexdigest(),
            ),
        )
        return report

    def verify(candidate):
        if report is None or candidate is not report or emulator.save_state_bytes() != terminal or not _field_ready(runtime):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        runtime.adapter.party_guard.verify_authorized_active_roster()
        return GoalVerification.succeeded()

    return ExecutableGoalBinding(
        "pokemon.red:earned-electric-reserve:" + source_sha256, GoalKind.ACQUIRE_SPECIES,
        0.10, 0.15, execute, verify, maximum_cash_debit=500,
    )




def indigo_electric_reserve_binding(runtime, actions, *, source_sha256, rom, preparation, on_commit,
                                   capture_directory):
    """Start and finish at the signed pre-League lobby, with one owned TM stored."""
    from .silph import DEFAULT_SILPH_TIMING, _deposit_pc_item

    reader, emulator = runtime.reader, runtime.emulator
    opening = emulator.save_state_bytes()
    lobby = (MapId.INDIGO_PLATEAU_LOBBY, 5, 2)
    landing = (MapId.INDIGO_PLATEAU, 6, 9)
    raw = reader.read()
    bide = int(ItemId.TM34_BIDE)
    stock, pc = dict(raw.bag_items or ()), dict(reader.read_pc_items())
    if (
        sha256(opening).hexdigest() != source_sha256 or not _field_ready(runtime)
        or _at(raw) != lobby or raw.badge_bits != 255 or raw.party_count != 6
        or stock.get(bide) != 1 or len(stock) != 20 or len(pc) >= 50 or stock.get(_BALL) != 1
        or int(MapId.INDIGO_PLATEAU) not in reader.read_fly_destinations()
        or int(MapId.FUCHSIA_CITY) not in reader.read_fly_destinations()
    ):
        return None

    route = replace(RedVermilionGroundTransition.from_rom(rom), full_event_offsets=True, observe_terrain=True)
    terminal = report = None
    used = False

    def travel(to):
        replace(route, destination_map=int(to[0]), destination_at=to[1:])(actions, reader, emulator)
        if _at(reader.read()) != to or not _field_ready(runtime):
            raise ValueError("Indigo reserve trip did not settle at the native travel boundary")

    def execute():
        nonlocal used, terminal, report
        if used or emulator.save_state_bytes() != opening or not _field_ready(runtime):
            raise ValueError("Indigo reserve trip opening is stale or consumed")
        used = True
        a, f = actions.actions_executed, emulator.frame_count
        movement = Gen1FieldMovePort(actions, reader, emulator)
        travel(landing)
        movement.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:fuchsia_city"))
        travel((MapId.FUCHSIA_POKECENTER, 4, 13))
        _deposit_pc_item(actions, reader, emulator, ItemId.TM34_BIDE, DEFAULT_SILPH_TIMING)
        expected_pc = pc | {bide: pc.get(bide, 0) + 1}
        expected_bag = {item: count for item, count in stock.items() if item != bide}
        if dict(reader.read().bag_items or ()) != expected_bag or dict(reader.read_pc_items()) != expected_pc:
            raise ValueError("Indigo reserve bag space was not earned by the actual PC deposit")
        travel(_HOME)
        capture = electric_reserve_binding(
            runtime, actions, source_sha256=sha256(emulator.save_state_bytes()).hexdigest(),
            rom=rom, preparation=preparation, on_commit=on_commit, capture_directory=capture_directory,
            dig_landing=landing,
        )
        if capture is None:
            raise ValueError("Indigo reserve trip did not reach its observed Fuchsia opening")
        result = capture.execute()
        if capture.verify(result).status is not GoalDecisionOutcome.SUCCEEDED:
            raise ValueError("Indigo reserve trip did not verify the real capture and exchange")
        movement.execute(MacroAction(MacroActionKind.FIELD_MOVE, value="fly:indigo_plateau"))
        travel(lobby)
        after = reader.read()
        del expected_bag[_BALL]
        if (
            dict(after.bag_items or ()) != expected_bag or dict(reader.read_pc_items()) != expected_pc
            or after.player_money != raw.player_money - 500 or after.badge_bits != raw.badge_bits
        ):
            raise ValueError("Indigo reserve trip changed protected resources")
        runtime.adapter.party_guard.verify_authorized_active_roster()
        terminal = emulator.save_state_bytes()
        report = GoalExecutionReport(
            actions.actions_executed-a, emulator.frame_count-f,
            dict(result.evidence) | dict(
                phase="post_victory_road_indigo_reserve", item_deposited=bide,
                source_sha256=source_sha256, terminal_sha256=sha256(terminal).hexdigest(),
            ),
        )
        return report

    def verify(candidate):
        if report is None or candidate is not report or emulator.save_state_bytes() != terminal or not _field_ready(runtime):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        runtime.adapter.party_guard.verify_authorized_active_roster()
        return GoalVerification.succeeded()

    return ExecutableGoalBinding(
        "pokemon.red:indigo-earned-electric-reserve:" + source_sha256, GoalKind.ACQUIRE_SPECIES,
        0.10, 0.15, execute, verify, maximum_cash_debit=500,
    )
