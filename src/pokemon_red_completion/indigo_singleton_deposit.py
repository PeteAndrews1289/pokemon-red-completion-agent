"""One disclosed native deposit of the existing field helper after Victory Road."""
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256

from .gen1_route_runtime import Gen1TraversalObserver
from .observation import MapId
from .red_party import PokemonRedPartyReader
from .red_pc_storage import close_generic_pc_session, deposit_party_member, face_pc_boundary, open_bills_pc
from .red_training_ground_route import RedVermilionGroundTransition

LOBBY = int(MapId.INDIGO_PLATEAU_LOBBY)
BLACKOUT = int(MapId.INDIGO_PLATEAU)
START = (5, 2)
PC = (8, 15)
ROM_SHA256 = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"


def field_position(raw):
    return raw.map_id, (raw.player_y, raw.player_x)


def settled(reader):
    return (
        reader.read().battle_state == 0
        and reader.read_input_readiness().ready
        and not reader.read_generic_pc_session_active()
        and not reader.read_bottom_dialogue_box_visible()
    )


def walking_quote(reader, rom, at):
    if sha256(rom).hexdigest() != ROM_SHA256:
        raise ValueError("Indigo storage requires the signed native cartridge")
    if not settled(reader) or reader.read().map_id != LOBBY or at not in (PC, START):
        raise ValueError("Indigo storage requires ready current-lobby walking")
    route = RedVermilionGroundTransition.from_rom(rom)
    world = route.route_world.with_current_blocks(reader.read_current_map_blocks())
    lobby = world.terrain[LOBBY]
    center = world.terrain[int(MapId.SAFFRON_POKECENTER)]
    if (lobby.tiles[7][15] != center.tiles[3][13] or lobby.tiles[7][15] != 0x52
            or not lobby.walkable[8][15]):
        raise ValueError("Retained Indigo lobby PC tile does not match the cartridge")
    start = Gen1TraversalObserver(reader).observe()
    native = replace(route, destination_map=LOBBY, destination_at=at, observe_terrain=True,
                     full_event_offsets=True, maximum_flees=0, require_cash_safe=True)
    plan = native._initial_plan(world, start)
    if (plan.terminal_map != LOBBY or plan.terminal_at != at or plan.cost != 16
            or any(step.kind != "walk" for step in plan.steps)):
        raise ValueError("Indigo same-map PC approach exceeds its signed safety bound")
    return native, plan


def member_identity(member):
    return member.preparation_ref, member.species_id, member.level, member.experience


def stable_resources(raw):
    return raw.player_money, raw.bag_items, raw.badge_bits, raw.event_flags


def _metered_action_count(actions):
    # In an episode, CountingExecutor counts completed actions around
    # _RecordedActions. Bootstrap directly wraps a ControllerActionLimiter.
    count = getattr(actions, "actions_executed", None)
    if count is None:
        count = actions.delegate.attempted_actions
    if type(count) is not int or count < 0:
        raise ValueError("Indigo transfer action counter is invalid")
    return count


def apply_deposit(controller, actions, reader, rom, expected):
    """Apply one native slot-2 transfer, preserving the starter and all resources."""
    before = reader.read()
    specimens = PokemonRedPartyReader(reader._memory)
    before_party = specimens.read().members
    refs = list(specimens.preparation_specimen_refs())
    helper = len(before_party) == 2 and before_party[1]
    box = reader.read_current_box_state()
    original_pc = reader.read_pc_items()
    original_dex = reader.read_pokedex_state()
    original_storage = Counter(map(member_identity, reader.read_box_specimen_identities()))
    if (
        not settled(reader) or field_position(before) != (LOBBY, START)
        or reader.read_last_blackout_map() != BLACKOUT or reader.read_league_challenge_started()
        or refs != expected["specimen_refs"] or not helper
        or before.party_species_ids != tuple(expected["party_species_ids"])
        or before.party_levels != tuple(expected["party_levels"])
        or before.party_hp != before.party_max_hp or any(before.party_status)
        or before.player_money != expected["cash"]
        or tuple(map(tuple, expected["bag"])) != before.bag_items
        or len(box.species_ids) >= 20 or box.box_index != expected["box_index"]
        or list(box.species_ids) != expected["current_box_species"]
    ):
        raise ValueError("Indigo storage live setup differs from its signed native SAVE")
    starter = before_party[0]
    if starter.experience != expected["starter_experience"] or helper.experience != expected["helper_experience"]:
        raise ValueError("Indigo storage changed previously earned party experience")
    native, quote = walking_quote(reader, rom, PC)
    if quote.cost != expected["to_pc_moves"]:
        raise ValueError("Indigo PC path differs from its retained quote")
    initial_frames = controller.frame_count
    initial_actions = _metered_action_count(actions)
    native(actions, reader, controller)
    if not settled(reader) or field_position(reader.read()) != (LOBBY, PC):
        raise ValueError("Indigo storage did not reach the exact PC approach")
    face_pc_boundary(actions, reader, "up")
    open_bills_pc(actions, reader)
    receipt = deposit_party_member(actions, reader, party_slot=2, expected_species_id=helper.species_id)
    if not receipt.passed:
        raise ValueError("Bill's PC did not accept the exact named helper")
    close_generic_pc_session(actions, reader)
    home, return_quote = walking_quote(reader, rom, START)
    home(actions, reader, controller)
    now = reader.read()
    if (
        not settled(reader) or field_position(now) != (LOBBY, START)
        or reader.read_last_blackout_map() != BLACKOUT or reader.read_league_challenge_started()
        or specimens.read().members != (starter,)
        or list(specimens.preparation_specimen_refs()) != [refs[0]]
        or stable_resources(before) != stable_resources(now)
        or reader.read_pc_items() != original_pc or reader.read_pokedex_state() != original_dex
        or Counter(map(member_identity, reader.read_box_specimen_identities()))
                != original_storage + Counter([(refs[1], helper.species_id, helper.level, helper.experience)])
        or controller.pressed_buttons
    ):
        raise ValueError("Indigo deposit did not preserve the original starter and exact box custody")
    return {
        "schema": "pokemon.red.indigo-singleton-pc-transfer.v1",
        "before_refs": refs, "after_refs": [refs[0]], "stored_ref": refs[1],
        "cart_actions": _metered_action_count(actions) - initial_actions,
        "cart_frames": controller.frame_count - initial_frames,
        "original_starter_exp": starter.experience, "box_transfer": asdict(receipt),
        "last_blackout_map": BLACKOUT, "pc_at": list(PC), "restored_ready_tile": list(START),
        "to_pc_moves": quote.cost, "return_moves": return_quote.cost,
        "money": now.player_money, "native_release": False,
    }
