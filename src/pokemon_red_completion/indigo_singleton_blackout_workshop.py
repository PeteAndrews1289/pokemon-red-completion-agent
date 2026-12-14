"""Use ordinary Indigo movement before a verified singleton retry workshop."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from .gen1_route_runtime import Gen1TraversalObserver
from .goal_manager import GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .indigo_singleton_deposit import BLACKOUT, LOBBY, START, field_position, member_identity, settled
from .red_league_funding import projected_fresh_league_events
from .red_party import PokemonRedPartyReader
from .red_party_pp import decode_red_party_pp
from .red_training_ground_route import RedVermilionGroundTransition

LEAGUE = {
    "defeat_lorelei", "defeat_bruno", "defeat_agatha", "defeat_lance", "defeat_champion",
}
EXTERIOR_BLACKOUT_TILE = (6, 9)
ROM = Path("private-workspace/windows-seven-goal-implementation-20261017/battle-pp-readiness-20261116-2147/observed-components-package-v145/data/storage-migration/roms/PokemonRoms/Pokemon Red.gb")
ROM_SHA256 = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"


def pending_singleton_workshop(active, runtime):
    if active is None or active.indigo_boxed_helper is None:
        return False
    debt = active.workshop.target
    reader = runtime.reader
    raw = reader.read()
    if (
        debt is None or debt.specimen_ref != active.workshop.starter_ref
        or raw.map_id not in (BLACKOUT, LOBBY) or not settled(reader)
        or reader.read_last_blackout_map() != BLACKOUT
        or raw.party_count != 1 or raw.party_hp != raw.party_max_hp or raw.party_hp[0] <= 0
        or raw.party_status != (0,) or raw.party_levels[0] >= debt.level
    ):
        return False
    if debt.aftermath is None:
        if debt.trainer_objective == "native_wild_blackout":
            if (reader.read_league_challenge_started() or not active.indigo_singleton_enabled
                    or len(debt.source_sha256)!=64 or raw.badge_bits!=255):
                return False
        elif raw.map_id != LOBBY or debt.trainer_objective != "starter_fainted_with_field_helper":
            return False
    elif (
        debt.trainer_objective not in LEAGUE or debt.aftermath.result.value != "lost"
        or debt.aftermath.party_size != 1 or debt.aftermath.terminal_fainted_count != 1
    ):
        return False
    if any(move.current_pp < move.maximum_pp for move in
           decode_red_party_pp(raw.party_moves[0], raw.party_pp[0]).moves):
        return False
    party = PokemonRedPartyReader(reader._memory)
    return (
        party.preparation_specimen_refs() == (debt.specimen_ref,)
        and active.indigo_boxed_helper in {member_identity(mon) for mon in reader.read_box_specimen_identities()}
    )


def lobby_approach(active, runtime, actions):
    """Quote the stock exterior door and walk into Indigo without any battle."""
    if not pending_singleton_workshop(active, runtime):
        return None
    reader = runtime.reader
    origin = reader.read()
    wild = active.workshop.target.trainer_objective == "native_wild_blackout"
    started = reader.read_league_challenge_started()
    if field_position(origin) != (BLACKOUT, EXTERIOR_BLACKOUT_TILE) or started == wild:
        return None
    expected_flags, resets = projected_fresh_league_events(origin.event_flags, challenge_started=started)
    if (not wild and not resets) or (wild and (resets or expected_flags != origin.event_flags)):
        return None
    rom = ROM.read_bytes()
    if sha256(rom).hexdigest() != ROM_SHA256:
        raise ValueError("Indigo paid workshop requires the exact stock cartridge")
    route = replace(
        RedVermilionGroundTransition.from_rom(rom),
        destination_map=LOBBY, destination_at=START, observe_terrain=True,
        full_event_offsets=True, maximum_flees=0, require_cash_safe=True,
    )
    observation = Gen1TraversalObserver(reader).observe()
    world = route.route_world.with_current_blocks(reader.read_current_map_blocks())
    plan = route._initial_plan(world, observation)
    if (
        plan.terminal_map != LOBBY or plan.terminal_at != START or plan.cost != 13 or len(plan.steps) != 12
        or plan.steps[0].kind != "warp" or plan.steps[0].action != "up"
        or not all(step.kind == "walk" for step in plan.steps[1:])
    ):
        return None
    party = PokemonRedPartyReader(reader._memory)
    before = party.read().members
    payload = runtime.emulator.save_state_bytes()
    frame = runtime.emulator.frame_count
    target = active.workshop.target
    used = False

    def execute():
        nonlocal used
        if used or payload != runtime.emulator.save_state_bytes() or frame != runtime.emulator.frame_count:
            raise ValueError("Indigo workshop walk changed before the first button")
        if active.workshop.target is not target:
            raise ValueError("Indigo workshop walk lost its mandatory debt")
        used = True
        used_actions = actions.actions_executed
        route(actions, reader, runtime.emulator)
        return GoalExecutionReport(
            actions.actions_executed - used_actions, runtime.emulator.frame_count - frame,
            dict(stock_native_lobby_walk=True, route_steps=len(plan.steps), trainer_objective=target.trainer_objective,
                 retained_required_level=target.level, expected_lobby_reset=started),
        )

    def verify(_):
        now = reader.read()
        if (
            not used or not pending_singleton_workshop(active, runtime)
            or field_position(now) != (LOBBY, START) or reader.read_league_challenge_started()
            or now.event_flags != expected_flags or now.badge_bits != origin.badge_bits
            or now.player_money != origin.player_money or now.bag_items != origin.bag_items
            or party.read().members != before or active.workshop.target is not target
            or runtime.emulator.pressed_buttons
        ):
            raise ValueError("Indigo native door did not preserve the singleton workshop and reset League events")
        return GoalVerification.succeeded()

    return ExecutableGoalBinding(
        "paid-indigo-singleton-workshop-lobby:" + sha256(payload).hexdigest(),
        GoalKind.RECOVER_CONTROL, 0.1, 0.0, execute, verify, maximum_cash_debit=0,
    )
