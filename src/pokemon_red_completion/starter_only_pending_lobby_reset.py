"""Admit one exact in-process League-to-Indigo native reset boundary."""

from dataclasses import dataclass, replace
from hashlib import sha256

from .observation import MapId
from .provenance import canonical_sha256
from .starter_only_runtime import starter_ref

_LEAGUE_ROOMS = frozenset({
    MapId.LORELEIS_ROOM, MapId.BRUNOS_ROOM, MapId.AGATHAS_ROOM,
    MapId.LANCES_ROOM, MapId.CHAMPIONS_ROOM,
})


@dataclass(frozen=True, slots=True)
class PendingLobbyReset:
    state_sha256: str
    settled_frame: int
    anchor_sha256: str
    snapshot_sha256: str
    refs: tuple[str, ...]
    starter_level: int
    starter_experience: int
    required_level: int | None
    paid_ticks: int


def _verify_receipt(anchor, receipt):
    keys = ("native_pre_reset_clock", "resumed_native_clock", "lost_clock_debit",
            "reset_frames", "paid_clock_debit")
    if (
        receipt.get("verified") is not True
        or receipt.get("needs_failed_attempt_accounting") is not False
        or receipt.get("anchor_sha256") != anchor.digest
        or receipt.get("field_ready_proof") != canonical_sha256(anchor.snapshot)
        or any(type(receipt.get(key)) is not int or receipt[key] < 0 for key in keys)
    ):
        raise ValueError("in-process native reset receipt differs")
    before, after, rollback, frames, paid = (receipt[key] for key in keys)
    if not (frames > 0 and before - after == rollback and rollback + frames == paid):
        raise ValueError("in-process native reset debit differs")
    return paid


def stage_lobby_reset(active, faint, receipt, state_sha256):
    """Called only by the scoped native reset owner after its signed Continue."""
    recovery = active.recovery
    anchor = recovery.last_save
    if (
        faint.battle_state != 2 or faint.map_id not in _LEAGUE_ROOMS
        or anchor is None or anchor.snapshot.get("field", [None])[0] != MapId.INDIGO_PLATEAU_LOBBY
    ):
        return None
    paid = _verify_receipt(anchor, receipt)
    if active.pending_lobby_reset is not None:
        raise ValueError("previous native lobby reset evidence remains unconsumed")
    snapshot = anchor.snapshot
    refs = tuple(snapshot["refs"])
    member = snapshot["party"][0]
    xp, level = member["experience"], member["level"]
    if (not refs or refs[0] != starter_ref() or refs[0] != active.workshop.starter_ref
            or type(xp) is not int or not 1 <= level <= faint.party_levels[0]
            or faint.party_hp[0] != 0):
        raise ValueError("native lobby reset lacks the original starter progression")
    return PendingLobbyReset(
        state_sha256, active.controller.frame_count, anchor.digest, receipt["field_ready_proof"],
        refs, level, xp, min(100, faint.party_levels[0] + 3) if faint.party_levels[0] < 100 else None, paid,
    )


def claim_lobby_reset(active, runtime, state, decision_guard):
    """Consume only the bound lobby boundary, then allow local guard rebasing."""
    if active is None or active.pending_lobby_reset is None:
        return False
    pending = active.pending_lobby_reset
    recovery = active.recovery
    anchor = recovery.last_save
    from .red_player_party_guard import RedPlayerPartyGuard, RetainedPartyGoalStateAdapter

    adapter = runtime.adapter
    chunk_guard = adapter.party_guard if isinstance(adapter, RetainedPartyGoalStateAdapter) else None
    if not isinstance(decision_guard, RedPlayerPartyGuard) or not isinstance(
        chunk_guard, RedPlayerPartyGuard
    ):
        raise ValueError("pending native lobby reset requires both retained party guards")
    if (
        anchor is None or anchor.digest != pending.anchor_sha256
        or canonical_sha256(anchor.snapshot) != pending.snapshot_sha256
        or runtime.emulator is not recovery.emulator
        or active.controller.frame_count != pending.settled_frame
        or sha256(state).hexdigest() != pending.state_sha256
        or runtime.emulator.save_state_bytes() != state
        or not recovery._field_ready()
        or recovery._snapshot() != anchor.snapshot
        or tuple(decision_guard.refs) != pending.refs
        or not pending.refs or pending.refs[0] != starter_ref()
    ):
        raise ValueError("pending native lobby reset does not match the current signed boundary")
    if (
        tuple(recovery._party_refs()) != pending.refs
        or anchor.snapshot["party"][0]["experience"] != pending.starter_experience
        or anchor.snapshot["party"][0]["level"] != pending.starter_level
    ):
        raise ValueError("pending native lobby reset changed the saved starter XP or roster")
    old = decision_guard.before.members[0]
    if (
        type(old.experience) is not int
        or old.experience < pending.starter_experience
        or old.level < pending.starter_level
        or old.species_id != anchor.snapshot["party"][0]["species_id"]
    ):
        raise ValueError("pending native lobby reset conflicts with the prior guarded starter")
    target = active.workshop.target
    if pending.required_level is None:
        if target is not None:
            raise ValueError("capped native lobby reset unexpectedly has a workshop target")
    else:
        if (
            target is None or target.specimen_ref != pending.refs[0]
            or target.level != pending.required_level or target.source_sha256 != pending.anchor_sha256
            or target.starting_experience != pending.starter_experience
            or target.aftermath is not None
            or target.trainer_objective != "starter_fainted_with_field_helper"
        ):
            raise ValueError("pending native lobby reset lost its mandatory workshop target")
    rebase = old.experience > pending.starter_experience or old.level > pending.starter_level
    chunk_before = chunk_guard.before.members
    present = chunk_guard.reader.read()
    if (
        not chunk_guard.refs or not set(chunk_guard.refs) <= set(pending.refs)
        or chunk_guard.refs[0] != pending.refs[0]
        or chunk_guard.field_carrier is not None
        or tuple(chunk_guard.reader.preparation_specimen_refs()) != pending.refs
        or present.members[0].species_id != chunk_before[0].species_id
        or present.members[0].experience != pending.starter_experience
        or present.members[0].level != pending.starter_level
        or type(chunk_before[0].experience) is not int
        or chunk_before[0].experience > old.experience or chunk_before[0].level > old.level
    ):
        raise ValueError("pending native lobby reset conflicts with the chunk starter custody")
    chunk_rebase = (
        chunk_before[0].experience > pending.starter_experience
        or chunk_before[0].level > pending.starter_level
    )
    if chunk_rebase:
        # Only the enrolled starter can roll back. Existing helper baselines,
        # guards, storage reservations, and ROM evolution edges remain in force.
        replacement = replace(
            chunk_guard,
            before=replace(chunk_guard.before, members=(present.members[0], *chunk_before[1:])),
        )
        replacement.verify()
        adapter.party_guard = replacement
    else:
        chunk_guard.verify()
    active.pending_lobby_reset = None
    active.record("starter-lobby-reset-party-evidence", {
        "anchor_sha256": pending.anchor_sha256,
        "terminal_state_sha256": pending.state_sha256,
        "starter_ref": pending.refs[0],
        "prior_level": old.level,
        "saved_level": pending.starter_level,
        "prior_experience": old.experience,
        "saved_experience": pending.starter_experience,
        "required_level": target.level if target is not None else None,
        "paid_ticks": pending.paid_ticks,
        "per_decision_guard_rebased": rebase,
        "chunk_guard_rebased": chunk_rebase,
        "prior_chunk_starter_level": chunk_before[0].level,
        "prior_chunk_starter_experience": chunk_before[0].experience,
    })
    return rebase or chunk_rebase
