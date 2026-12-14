"""Include a reachable Mansion during earned recovery, with an authenticated return Center."""
from dataclasses import dataclass, replace
from hashlib import sha256

from .gen1_traversal import SURF_CAPABILITY
from .observation import MapId
from .provenance import canonical_sha256
from .red_goal_skills import _raw_party_fully_restored
from .red_living_dex_provider_plan import RedLivingDexProviderPlanError, red_living_dex_route_terminal_snapshot
from .red_party import PokemonRedPartyReader
from .route_plan import RoutePlanningError
from .starter_only_campaign import _ACTIVE as CAMPAIGN, scoped_native_faint_workshop

MANSION = int(MapId.POKEMON_MANSION_3F)
SOURCE = "wild:PokemonMansion3F:grass"
ROUTE21 = "wild:Route21:grass"
VIRIDIAN = int(MapId.VIRIDIAN_POKECENTER)
CINNABAR = int(MapId.CINNABAR_POKECENTER)
AT = (3, 3)

@dataclass(frozen=True)
class NativeRoute22Workshop:
    source_sha256: str
    starter_ref: str
    faint_level: int
    required_level: int
    first_saved_experience: int
    specimen_refs: tuple[str, ...]
    home: int = VIRIDIAN


def _route22_replacement(session, faint, reset, origin_hash):
    """Qualify only the trainer replacement boundary witnessed by the reset owner."""
    if (faint.battle_result!=0 or faint.map_id!=int(MapId.ROUTE_22)
            or not isinstance(origin_hash,str) or len(origin_hash)!=64 or faint.battle_state!=2
            or faint.active_party_index!=0 or tuple(faint.party_hp[:1])!=(0,)
            or len(faint.party_hp)!=2 or faint.party_hp[1]<=0 or faint.enemy_hp<=0
            or faint.badge_bits!=255 or reset.get("verified") is not True
            or reset.get("needs_failed_attempt_accounting") is not False):
        return False
    stamp=session.recovered_battle_boundaries.get(origin_hash)
    if (not stamp or stamp.get("reset") is not reset or stamp.get("logged") is not False
            or stamp.get("anchor")!=reset.get("anchor_sha256")):
        return False
    if (not 0 < reset["reset_frames"] <= reset["paid_clock_debit"]
            or reset["lost_clock_debit"]!=reset["native_pre_reset_clock"]-reset["resumed_native_clock"]
            or reset["paid_clock_debit"]!=reset["lost_clock_debit"]+reset["reset_frames"]):
        return False
    saved=session.runtime.reader.read()
    return (stamp["after"]==sha256(session.runtime.emulator.save_state_bytes()).hexdigest()
            and saved.badge_bits==255 and saved.map_id==VIRIDIAN and (saved.player_y,saved.player_x)==AT
            and saved.battle_state==0 and _raw_party_fully_restored(saved)
            and len(saved.party_hp)==2 and saved.party_levels[1]==faint.party_levels[1])


def observe_verified_route22_recovery(session, faint, reset, *, origin_hash=None):
    """Bind a +3 obligation to the verified reset and genuine home nurse."""
    target = session.workshop.target
    if (
        not reset.get("verified")
        or faint.battle_state != 2 or (faint.battle_result != 1 and not _route22_replacement(session, faint, reset, origin_hash))
        or faint.active_party_index != 0 or faint.first_party_hp != 0
        or target is None or target.aftermath is not None
        or target.trainer_objective != "starter_fainted_with_field_helper"
        or target.specimen_ref != session.workshop.starter_ref
        or target.source_sha256 != reset.get("anchor_sha256")
        or target.level != min(100, faint.first_party_level + 3)
    ):
        return None
    if faint.map_id == int(MapId.ROUTE_22):
        home = VIRIDIAN
    else:
        saved = session.runtime.reader.read()
        centers = {int(x) for x in MapId if x.name.endswith("_POKECENTER")}
        # Non-rival recovery must originate at a real nurse after earning Surf.
        if (
            saved.map_id not in centers or (saved.player_y, saved.player_x) != AT
            or saved.battle_state != 0 or saved.badge_bits & 16 != 16
            or not _raw_party_fully_restored(saved)
        ):
            return None
        home = saved.map_id
    refs = PokemonRedPartyReader(session.runtime.emulator).preparation_specimen_refs()
    if not refs or refs[0] != target.specimen_ref or refs.count(target.specimen_ref) != 1:
        return None
    proof = NativeRoute22Workshop(target.source_sha256, target.specimen_ref, faint.first_party_level,
                                  target.level, target.starting_experience, refs, home)
    session.record("route22-native-faint-workshop-qualified" if faint.map_id == int(MapId.ROUTE_22)
                   else "native-center-faint-workshop-qualified", dict(home_map=home,
        reset_anchor=proof.source_sha256, starter_ref=proof.starter_ref,
        raw_faint_level=proof.faint_level, absolute_owed_level=proof.required_level))
    return proof


def target_at_opening():
    session = CAMPAIGN.get()
    if session is None or not scoped_native_faint_workshop():
        return None
    proof = session.route22_mansion_workshop
    target = session.workshop.target
    return proof if (
        proof is not None and target.level == proof.required_level
        and target.specimen_ref == proof.starter_ref and target.source_sha256 == proof.source_sha256
        and target.starting_experience == proof.first_saved_experience
    ) else None

def offer_mansion(runtime, raw, field, completed):
    scope = target_at_opening()
    if scope is None or raw.map_id not in (scope.home, CINNABAR) or (raw.player_y, raw.player_x) != AT:
        return False
    return (
        raw.badge_bits & 16 == 16 and "defeat_koga" in completed and "obtain_surf" in completed
        and (scope.home != VIRIDIAN or ("reach_cinnabar" in completed and raw.badge_bits == 255))
        and raw.battle_state == 0
        and field.map_id == raw.map_id and field.ready and field.interruption is None
        and SURF_CAPABILITY in field.capabilities and _raw_party_fully_restored(raw)
        and PokemonRedPartyReader(runtime.emulator).preparation_specimen_refs() == scope.specimen_refs
    )


def quote_round_trip(world, start, nurse_route, grass_route):
    scope = target_at_opening()
    if scope is None or start.map_id not in (scope.home, CINNABAR) or tuple(start.at) != AT:
        return None
    try:
        local_nurse = red_living_dex_route_terminal_snapshot(world, start, nurse_route)
        if (local_nurse.map_id, local_nurse.at) != (CINNABAR, AT):
            return None
        grass = red_living_dex_route_terminal_snapshot(world, local_nurse, grass_route)
        if grass.map_id != MANSION:
            return None
        return_local = world.plan_feasible_to_map(grass, CINNABAR, goal_at=AT)
        restored = red_living_dex_route_terminal_snapshot(world, grass, return_local)
        return_original = world.plan_feasible_to_map(restored, scope.home, goal_at=AT)
        terminal = red_living_dex_route_terminal_snapshot(world, restored, return_original)
        if (terminal.map_id, terminal.at) != (scope.home, AT):
            return None
        return return_local.cost, return_original.cost
    except (RoutePlanningError, RedLivingDexProviderPlanError):
        return None


def record_venue_selection(record):
    if target_at_opening() is None:
        return record

    def note(kind, detail):
        record(kind, detail)
        scope = target_at_opening()
        if kind != "ordinary-preparation-venue-choice" or scope is None:
            return
        weighted = detail.get("highest_encounter_level") or {}
        sources = {row["source"]: row["weighted_level"] for row in weighted.get("legal_venues", ())}
        chosen = detail["venues"][detail["selected_index"]]
        CAMPAIGN.get().record("route22-workshop-venue-inventory" if scope.home == VIRIDIAN
                              else "native-center-workshop-venue-inventory", dict(home_map=scope.home,
            legal_venue_weights=sources, selected_index=detail["selected_index"], selected=chosen,
            targets=detail["member_target"], learned_ranker_used=detail["model_selected"],
            stock_route21_visible=ROUTE21 in sources, no_new_goal_selection_rule=True))

    return note


def return_after_earned_venue_course(runtime, actions, route, corridor, trainer, record, restore):
    scope = target_at_opening()
    if scope is None or corridor.map_id != MANSION or trainer != scope.starter_ref:
        return None
    raw = runtime.reader.read()
    original = PokemonRedPartyReader(runtime.emulator)
    starter = original.read().members[0]
    if starter.level < scope.required_level:
        return None
    if raw.map_id == scope.home and (raw.player_y, raw.player_x) == AT:
        return None
    if raw.map_id != CINNABAR or (raw.player_y, raw.player_x) != AT or not _raw_party_fully_restored(raw):
        raise ValueError("Selected course did not settle at its genuine Cinnabar nurse")
    refs = original.preparation_specimen_refs()
    if refs != scope.specimen_refs:
        raise ValueError("The completed course replaced the enrolled starter or changed the held field roster")
    actions_before, frames_before = actions.actions_executed, runtime.emulator.frame_count
    state_before = sha256(runtime.emulator.save_state_bytes()).hexdigest()
    record("starter-workshop-center-return-start", dict(
        from_field=[CINNABAR, *AT], to_field=[scope.home, *AT], before=state_before, level=starter.level))
    transport = replace(route, destination_map=scope.home, destination_at=AT, observe_terrain=True, allow_surf=True)
    transport(actions, runtime.reader, runtime.emulator)
    restored_here = False
    raw = runtime.reader.read()
    if (raw.map_id, raw.player_y, raw.player_x) != (scope.home, *AT):
        raise ValueError("The selected course did not return to the matched native Center")
    if not _raw_party_fully_restored(raw):
        from .red_goal_skills import RedCenterRestoreGoalProvider

        offer = RedCenterRestoreGoalProvider(actions, runtime.reader, runtime.emulator, runtime.adapter,
                                            require_full_pp_restore=True).offer(runtime.adapter.observe())
        if offer.binding is None:
            raise ValueError("Return travel consumed resources and no legal Center recovery was available")
        restore(offer.binding)
        restored_here = True
    after = runtime.reader.read()
    current = original.read().members[0]
    if (
        (after.map_id, after.player_y, after.player_x) != (scope.home, *AT)
        or not _raw_party_fully_restored(after)
        or original.preparation_specimen_refs() != refs
        or tuple(move.move_id for move in current.known_moves) != tuple(move.move_id for move in starter.known_moves)
        or (current.species_id, current.level, current.experience) != (starter.species_id, starter.level, starter.experience)
        or not runtime.reader.read_input_readiness().ready or runtime.emulator.pressed_buttons
    ):
        raise ValueError("Return did not preserve the earned native progress and same ready endpoint")
    evidence = dict(actions=actions.actions_executed - actions_before, frames=runtime.emulator.frame_count - frames_before,
        start_state_sha256=state_before, end_state_sha256=sha256(runtime.emulator.save_state_bytes()).hexdigest(),
        endpoint=[scope.home, *AT], restored_after_return=restored_here, earned_required_level=(current.level >= scope.required_level))
    record("starter-workshop-center-return-complete", evidence)
    return evidence

def verified_viridian_return(runtime, after, entry, specimen, target, report, completion_state, completion_digest):
    """Validate only the exact current, metered alternate home for the authorized full course."""
    scope = target_at_opening()
    if scope is None or entry.map_id != CINNABAR or target > scope.required_level:
        return False
    result = report.evidence.get("completed_target_endpoint") or {}
    movement = result.get("matched_viridian_return" if scope.home == VIRIDIAN else "matched_center_return") or {}
    if (
        not result.get("target_reached") or not result.get("fully_restored")
        or result.get("trainee_ref") != specimen or specimen != scope.starter_ref
        or result.get("target_level") != target or not movement.get("earned_required_level")
        or movement.get("endpoint") != [scope.home, *AT]
        or not isinstance(movement.get("frames"), int) or not 0 < movement["frames"] <= report.frames_executed
        or not isinstance(movement.get("actions"), int) or not 0 < movement["actions"] <= report.actions_executed
        or completion_state != movement.get("end_state_sha256")
        or result.get("terminal_sha256") != completion_state
        or canonical_sha256(dict(report.evidence)) != completion_digest
        or (after.raw.map_id, after.raw.player_y, after.raw.player_x) != (scope.home, *AT)
        or not _raw_party_fully_restored(after.raw)
        or runtime.emulator.pressed_buttons or runtime.reader.read_bottom_dialogue_box_visible()
        or not runtime.reader.read_input_readiness().ready
    ):
        return False
    party = PokemonRedPartyReader(runtime.emulator)
    starter = party.read().members[0]
    return (
        starter.level >= scope.required_level and party.preparation_specimen_refs() == scope.specimen_refs
        and sha256(runtime.emulator.save_state_bytes()).hexdigest() == completion_state
    )
