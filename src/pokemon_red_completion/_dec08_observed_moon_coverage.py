"""Offer an earned Mega Punch lesson from the observed Mt. Moon route junction."""
from dataclasses import replace
from hashlib import sha256

from pokemon_red_completion.goal_manager import GoalDecisionOutcome, GoalFailureReason, GoalKind
from pokemon_red_completion.goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from pokemon_red_completion.observation import ItemId, MapId, WARTORTLE_SPECIES_ID
from pokemon_red_completion.red_field_item import collect_visible_field_item, field_item_is_available, red_field_items
from pokemon_red_completion.red_machine_teaching import execute_machine_lesson, plan_machine_lesson
from pokemon_red_completion.red_pc_storage import face_pc_boundary
from pokemon_red_completion.red_player_field_goals import _field_ready
from pokemon_red_completion.red_training_ground_route import RedVermilionGroundTransition

JUNCTION = (MapId.MT_MOON_B1F, 5, 5)
ITEM_STANCE = (MapId.MT_MOON_B2F, 6, 29)
OLD = (33, 39, 145, 55)
NEW = (33, 5, 145, 55)
ITEM = int(ItemId.TM01_MEGA_PUNCH)
PROTECTED = (
    "party_hp", "party_max_hp", "party_status", "party_levels", "party_species_ids",
    "badge_bits", "player_money", "bag_items",
)


def at(raw):
    return raw.map_id, raw.player_y, raw.player_x



from pokemon_red_completion.observation import PokemonRedStateReader
from pokemon_red_completion.encounters import is_wild_encounter
from pokemon_red_completion.red_collection import red_internal_species_number

def _wild_number(raw):
    if not is_wild_encounter(raw) or raw.map_id not in (JUNCTION[0], ITEM_STANCE[0]):
        return None
    return red_internal_species_number(raw.enemy_species_id)

def _verified_stock(before, after, witnessed):
    boxes, dex, items = before
    other_boxes, other_dex, other_items = after
    if other_boxes != boxes or other_items != items:
        return False
    if dex.owned_species != other_dex.owned_species:
        return False
    # Only the observed Mt Moon wild encounters can add seen flags.
    # Checking full equality after substituting the proved additions retains other invariants.
    expected = dex.seen_species | frozenset(witnessed)
    return replace(dex, seen_species=expected) == other_dex



from pokemon_red_completion.red_pc_storage import RedPCStorageError
from pokemon_red_completion.gen1_route_runtime import flee_wild

def _turn_encounter(raw):
    return (at(raw)==ITEM_STANCE and raw.battle_state==1 and raw.first_party_hp>0
            and raw.party_species_ids==(WARTORTLE_SPECIES_ID,) and _wild_number(raw) is not None)

def _face_item(actions, reader):
    receipts=[]
    for turn in range(3):
        try:
            face_pc_boundary(actions, reader, "up")
            return receipts
        except RedPCStorageError:
            encounter=reader.read()
            if turn>=2 or not _turn_encounter(encounter):
                raise
            result=flee_wild(actions,reader,encounter,expected_map_id=int(ITEM_STANCE[0]),
                             route_name="Mt Moon item stance",stabilization_frames=120,error_type=ValueError)
            current=reader.read()
            if (result is None or not result.verified or current.battle_state!=0
                    or at(current)!=ITEM_STANCE or reader.trainer_engagement_active()
                    or not reader.read_input_readiness().ready
                    or any(getattr(current,key)!=getattr(encounter,key) for key in PROTECTED+("party_pp","party_moves"))):
                raise ValueError("TM01 turn failed to settle after the wild encounter")
            receipts.append(result.public_dict())
    raise ValueError("Unsettled TM01 turn")

def strategy_option(runtime, actions, rom):
    reader, emulator = runtime.reader, runtime.emulator
    baseline = reader.read()
    if (
        at(baseline) != JUNCTION or not _field_ready(runtime) or baseline.badge_bits != 1
        or baseline.party_species_ids != (WARTORTLE_SPECIES_ID,) or baseline.party_moves != (OLD,)
        or baseline.party_hp[0] <= 0 or baseline.party_status[0] != 0
        or ITEM in dict(baseline.bag_items) or len(baseline.bag_items) >= 20
    ):
        return None
    item, = red_field_items(rom, ITEM)
    if (item.map_id, *item.at) != (MapId.MT_MOON_B2F, 5, 29):
        raise ValueError("The native TM01 source quote changed")
    if not field_item_is_available(rom, reader, item):
        return None
    opening = emulator.save_state_bytes()
    route = replace(RedVermilionGroundTransition.from_rom(rom), full_event_offsets=True, observe_terrain=True)
    terminal = report = None
    attempted = False

    from pokemon_red_completion.gen1_cartridge import wild_tables
    tables=wild_tables(rom)
    witnessed=set()
    wild_views=set()
    # Qualify only live species + level pairs from the cartridge on those two floors.
    # The native identity can lag the encounter flag, especially while text is scrolling.
    class WalkingReader(PokemonRedStateReader):
        def read(self):
            raw = reader.read()
            if raw.map_id in (JUNCTION[0],ITEM_STANCE[0]) and raw.battle_state==1:
                species=_confirmed_view(raw,tables)
                if species is not None:
                    seen=reader.read_pokedex_state().seen_species
                    wild_views.add((int(raw.map_id),raw.enemy_level,species,species in seen))
                    if species in seen:
                        witnessed.add(species)
            return raw

    walk_reader = WalkingReader(emulator)
    def travel(to):
        replace(route, destination_map=int(to[0]), destination_at=to[1:])(actions, walk_reader, emulator)
        if not _field_ready(runtime) or at(reader.read()) != to:
            raise ValueError("The native TM01 route did not settle at its quoted tile")

    def execute():
        nonlocal terminal, report, attempted
        if attempted or emulator.save_state_bytes() != opening or not _field_ready(runtime):
            raise ValueError("The physical TM01 opening is stale")
        attempted = True
        start_actions, start_frames = actions.actions_executed, emulator.frame_count
        stock = reader.read_all_box_states(), reader.read_pokedex_state(), reader.read_pc_items()
        travel(ITEM_STANCE)
        turn_flees = _face_item(actions, walk_reader)
        collect_visible_field_item(actions, reader, item)
        lesson = plan_machine_lesson(rom, reader, item_id=ITEM, party_slot=1, replace_slot=2)
        execute_machine_lesson(emulator, actions, reader, lesson, rom=rom)
        travel(JUNCTION)
        raw = reader.read()
        expected_pp = (baseline.party_pp[0][0], 20, *baseline.party_pp[0][2:])
        if (
            raw.party_moves != (NEW,) or raw.party_pp != (expected_pp,)
            or field_item_is_available(rom, reader, item)
            or any(getattr(raw, name) != getattr(baseline, name) for name in PROTECTED)
            or not _verified_stock(stock, (reader.read_all_box_states(), reader.read_pokedex_state(), reader.read_pc_items()), witnessed)
        ):
            raise ValueError("TM01 invariant failed. Seen changes %s, witnessed %s, views %s" % (
                sorted(reader.read_pokedex_state().seen_species-stock[1].seen_species),sorted(witnessed),sorted(wild_views)))
        terminal = emulator.save_state_bytes()
        report = GoalExecutionReport(
            actions.actions_executed - start_actions, emulator.frame_count - start_frames,
            dict(source="mt_moon_field_item", earned_item=ITEM, lesson=5, replace_slot=2, replaced_move=39,
                 new_pp=20, turn_flees=turn_flees, wild_views=sorted(wild_views), witnessed_wild_dex=sorted(witnessed), added_seen_dex=sorted(witnessed-stock[1].seen_species), start_level=baseline.party_levels[0], field=[int(JUNCTION[0]), *JUNCTION[1:]],
                 source_sha256=sha256(opening).hexdigest(), terminal_sha256=sha256(terminal).hexdigest()),
        )
        return report

    def verify(candidate):
        if report is not None and candidate is report and _field_ready(runtime) and emulator.save_state_bytes() == terminal:
            return GoalVerification.succeeded()
        return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)

    return ExecutableGoalBinding("native-mt-moon-coverage:" + sha256(opening).hexdigest(), GoalKind.DEVELOP_TEAM,
                                 0.02, 0.0, execute, verify, maximum_cash_debit=0)

def _confirmed_view(raw,tables):
    if raw.map_id not in (JUNCTION[0],ITEM_STANCE[0]) or raw.battle_state!=1:
        return None
    if (raw.enemy_level,raw.enemy_species_id) not in tables[raw.map_id]:
        return None
    return _wild_number(raw)
