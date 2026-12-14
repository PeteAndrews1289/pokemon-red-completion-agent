"""Admit a native solo-party handoff only on the authenticated first League offer."""
from collections import Counter
from hashlib import sha256
import json

from .goal_manager import GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .indigo_singleton_deposit import BLACKOUT, LOBBY, START, apply_deposit, field_position, member_identity, settled, walking_quote
from .observation import EventFlag, event_flag_is_set
from .provenance import canonical_sha256
from .ready_native_battery import observe_serialized_state, verified_bytes
from .red_party import PokemonRedPartyReader
from .starter_only_indigo_lobby_save import lobby_anchor_matches_current_field
from .starter_only_native_save import NativeSaveRecovery, SaveRecoveryError


LEAGUE_FLAGS = (
    EventFlag.BEAT_LORELEI, EventFlag.BEAT_BRUNO, EventFlag.BEAT_AGATHA,
    EventFlag.BEAT_LANCE, EventFlag.BEAT_CHAMPION_RIVAL,
)
REQUIRED_TRAVEL = {"defeat_giovanni", "cross_victory_road"}
PARTY_SAVE_OFFSET = 0x2F2C
ACTIVE_BOX_SAVE_OFFSET = 0x30C0


def declared_indigo_singleton(plan):
    ref = plan.get("fresh_indigo_singleton_handoff")
    if ref is None:
        return False
    doc = json.loads(verified_bytes(ref))
    signature = doc.pop("record_sha256")
    if (
        canonical_sha256(doc) != signature
        or doc["schema"] != "pokemon.red.prospective-fresh-indigo-singleton-handoff.v1"
        or doc["case"] != plan["build_label"] or doc["seed"] != plan["seed"]
        or plan["maximum_state_loads"] != 0 or plan["new_campaign"] is not True
        or plan.get("native_battery_recovery") is not None
        or plan.get("training_admission") is not False
    ):
        raise ValueError("The fresh Indigo singleton scope differs from its signed declaration")
    return True


def ready_ordinary_lobby(active, before):
    if active.runtime is None or active.actions is None or active.workshop.target is not None:
        return None
    runtime = active.runtime
    raw = runtime.reader.read()
    if (
        not settled(runtime.reader) or active.controller.pressed_buttons
        or before.facts.get("battle_state") != 0 or before.facts.get("input_ready") is not True
        or before.facts.get("buttons_released") is not True
        or raw.map_id != LOBBY or raw.badge_bits != 255 or not isinstance(raw.event_flags, bytes)
        or not REQUIRED_TRAVEL <= set(before.facts.get("completed_objectives") or ())
        or runtime.reader.read_last_blackout_map() != BLACKOUT
        or runtime.reader.read_league_challenge_started()
        or any(event_flag_is_set(raw.event_flags, int(flag)) for flag in LEAGUE_FLAGS)
        or sha256(runtime.emulator.save_state_bytes()).hexdigest() != before.sha256
    ):
        return None
    return raw


def singleton_lobby_save_eligible(active, before):
    stored = active.indigo_boxed_helper
    if stored is None or not active.indigo_singleton_enabled:
        return False
    raw = ready_ordinary_lobby(active, before)
    if raw is None or raw.party_count != 1 or not raw.party_hp[0]:
        return False
    member = PokemonRedPartyReader(active.runtime.emulator)
    return (member.preparation_specimen_refs() == (active.workshop.starter_ref,)
            and any(member_identity(x) == stored for x in active.runtime.reader.read_box_specimen_identities()))


def candidate(active, before, *, rom=None):
    if not active.indigo_singleton_enabled or active.indigo_boxed_helper is not None:
        return None
    runtime = active.runtime
    raw = ready_ordinary_lobby(active, before)
    if raw is None or field_position(raw) != (LOBBY, START) or raw.party_count != 2 or tuple(raw.party_species_ids) != (28,185):
        return None
    if raw.party_hp != raw.party_max_hp or min(raw.party_hp) <= 0 or any(raw.party_status):
        return None
    reader = runtime.reader
    box = reader.read_current_box_state()
    if len(box.species_ids) >= 20:
        return None
    party = PokemonRedPartyReader(runtime.emulator)
    refs = party.preparation_specimen_refs()
    members = party.read().members
    if len(refs) != 2 or refs[0] != active.workshop.starter_ref or len(set(refs)) != 2:
        return None
    if rom is None:
        rom = active.indigo_singleton_rom
    if type(rom) is not bytes:
        raise SaveRecoveryError("Enabled Indigo singleton handoff lacks its native cartridge")
    try:
        _, quote = walking_quote(reader, rom, (8, 15))
    except ValueError:
        return None
    setup = dict(specimen_refs=list(refs), party_species_ids=raw.party_species_ids, party_levels=raw.party_levels,
                 cash=raw.player_money, bag=raw.bag_items, box_index=box.box_index,
                 current_box_species=list(box.species_ids), starter_experience=members[0].experience,
                 helper_experience=members[1].experience, to_pc_moves=quote.cost)
    boxed_before = Counter(map(member_identity, reader.read_box_specimen_identities()))
    helper = (refs[1], members[1].species_id, members[1].level, members[1].experience)
    old_state = active.controller.save_state_bytes()
    old_bank = observe_serialized_state(old_state)
    frame = active.controller.frame_count
    if not old_bank["checksum_valid"] or not old_bank["player_name_persisted"]:
        return None
    used = False
    report_state = None

    def execute():
        from .starter_only_campaign import read_clock

        nonlocal used, report_state
        if used or active.controller.frame_count != frame or ready_ordinary_lobby(active, before) != raw:
            raise SaveRecoveryError("Indigo singleton offer is stale")
        used = True
        start_actions = active.actions.actions_executed
        transfer = apply_deposit(active.controller, active.actions, reader, rom, setup)
        if (
            transfer["stored_ref"] != refs[1] or transfer["after_refs"] != [refs[0]]
            or party.read().members != members[:1] or field_position(reader.read()) != (LOBBY, START)
            or observe_serialized_state(active.controller.save_state_bytes())["main_bank_sha256"] != old_bank["main_bank_sha256"]
            or Counter(map(member_identity, reader.read_box_specimen_identities())) != boxed_before + Counter([helper])
        ):
            raise SaveRecoveryError("Fresh Indigo PC transfer did not preserve the enrolled starter and helper custody")
        if active.recovery is None:
            active.recovery = NativeSaveRecovery(runtime, active.actions, active.controller,
                                                lambda: read_clock(active.controller), active.record)
        anchor = active.recovery.save(starter_ref=refs[0])
        bank = observe_serialized_state(active.controller.save_state_bytes())
        battery = bank["battery"]
        after_box = reader.read_current_box_state()
        n = battery[ACTIVE_BOX_SAVE_OFFSET]
        if (
            not lobby_anchor_matches_current_field(active) or bank["main_bank_sha256"] != anchor.save_bank_sha256
            or bank["main_bank_sha256"] == old_bank["main_bank_sha256"] or not bank["checksum_valid"]
            or not bank["player_name_persisted"] or bank["persisted_ticks"] < old_bank["persisted_ticks"]
            or battery[PARTY_SAVE_OFFSET] != 1 or battery[PARTY_SAVE_OFFSET+1] != members[0].species_id
            or int.from_bytes(battery[PARTY_SAVE_OFFSET+22:PARTY_SAVE_OFFSET+25], "big") != members[0].experience
            or n != len(after_box.species_ids)
            or tuple(battery[ACTIVE_BOX_SAVE_OFFSET+1:ACTIVE_BOX_SAVE_OFFSET+1+n]) != tuple(after_box.species_ids)
            or Counter(map(member_identity, reader.read_box_specimen_identities())) != boxed_before + Counter([helper])
        ):
            raise SaveRecoveryError("Fresh Indigo singleton SAVE did not persist the unchanged starter and boxed helper")
        active.indigo_boxed_helper = helper
        active.deferred_native_save_map = None
        report_state = sha256(active.controller.save_state_bytes()).hexdigest()
        proof = dict(checkpoint=anchor.digest, native_save=True, starter_only=True, required_league_lobby_save=True,
                     indigo_singleton_pc_saved=True, separate_pc_custody=transfer, starter_ref=refs[0],
                     saved_at_native_clock=bank["cartridge_ticks"], sram_persisted_clock=bank["persisted_ticks"],
                     verified_bank_sha256=bank["main_bank_sha256"], state_sha256=report_state)
        commit_party_storage(active, runtime, proof)
        active.record("fresh-indigo-singleton-pc-and-save-verified", proof)
        return GoalExecutionReport(active.actions.actions_executed-start_actions,
                                   active.controller.frame_count-frame, proof)

    def verify(report):
        if (report_state is None or not report.evidence.get("indigo_singleton_pc_saved")
                or not lobby_anchor_matches_current_field(active)
                or sha256(active.controller.save_state_bytes()).hexdigest() != report_state):
            raise SaveRecoveryError("Fresh Indigo singleton could not release its existing League menu")
        return GoalVerification.succeeded()

    return ExecutableGoalBinding("starter-only-native-indigo-singleton:"+before.sha256,
                                 GoalKind.RECOVER_CONTROL, 1.0, 0.0, execute, verify, maximum_cash_debit=0)

def commit_party_storage(active, runtime, proof):
    """Apply the already-proven native exchange to the current retained scope."""
    from dataclasses import replace
    from .red_player_party_guard import RedPlayerPartyGuard
    from .starter_only_campaign import _ACTIVE
    guard = runtime.adapter.party_guard
    transfer = proof['separate_pc_custody']
    primary = active.workshop.starter_ref
    stored = active.indigo_boxed_helper
    if (_ACTIVE.get() is not active or runtime is not active.runtime or not active.indigo_singleton_enabled
            or not isinstance(guard, RedPlayerPartyGuard) or not stored or not proof['native_save']
            or not proof['indigo_singleton_pc_saved'] or not proof['starter_only']
            or not proof['required_league_lobby_save'] or proof['starter_ref'] != primary
            or proof['state_sha256'] != sha256(active.controller.save_state_bytes()).hexdigest()
            or transfer['before_refs'] != [primary,stored[0]] or transfer['after_refs'] != [primary]
            or transfer['stored_ref'] != stored[0] or guard.refs != (primary,stored[0])
            or guard.storage_reader is None or guard.field_carrier is not None or not guard.loanable_refs <= {primary}):
        raise SaveRecoveryError("Indigo commitment needs the enrolled party and exact native deposit")
    bank = observe_serialized_state(active.controller.save_state_bytes())
    if (not bank['checksum_valid'] or proof['verified_bank_sha256'] != bank['main_bank_sha256']
            or proof['sram_persisted_clock'] != bank['persisted_ticks']
            or proof['saved_at_native_clock'] != bank['cartridge_ticks']):
        raise SaveRecoveryError("Indigo commitment must match the same native SAVE")
    guard.verify_active_roster_restored()
    # Keep the original starter baseline. The campaign checks the helper in
    # storage on every later observation, including after guest renewal.
    solo = replace(guard, before=replace(guard.before, members=guard.before.members[:1]),
                   refs=(primary,), loanable_refs=frozenset(), retained_story_origin=None)
    solo.verify_active_roster_restored()
    runtime.adapter.party_guard = solo
    active.record('indigo-permanent-storage-committed',
                  dict(active_ref=primary, stored_ref=stored[0], storage_level=stored[2],
                       storage_xp=stored[3], native_state=proof['state_sha256']))

