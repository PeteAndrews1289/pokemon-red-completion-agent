"""Return a verified native field faint to the model without choosing its recovery."""
from hashlib import sha256

from .goal_manager_runtime import GoalExecutionReport
from .red_routed_recovery import (
    SETTLED_ROUTE_FIELD_RECOVERY_SCHEMA, SettledNativeFieldRecovery,
    settled_route_field_recovery_evidence,
)


class NativeFieldFaintStop:
    """Keep the existing route handler; stop only after its strict faint certificate."""

    def __init__(self, inner, actions, reader, emulator):
        self.inner, self.actions, self.reader, self.emulator = inner, actions, reader, emulator
        self._pending_faint = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def handle(self, interruption):
        state = self.emulator.save_state_bytes()
        a, f = self.actions.actions_executed, self.emulator.frame_count
        cash = self.reader.read().player_money
        pending = self._pending_faint
        if pending is not None and (
            interruption.interruption != "wild_battle"
            or state != pending["boundary"]
            or (interruption.map_id, interruption.at) != pending["position"]
        ):
            raise RuntimeError("pending field faint lost its observed wild encounter")
        receipt = self.inner.handle(interruption)
        after = self.reader.read()
        escape = None
        if pending is not None:
            if (
                receipt.kind != "wild_battle"
                or receipt.details.get("verified") is not True
                or receipt.details.get("pending_interruption_kind") is not None
                or after.battle_state != 0
                or (receipt.resumed_map, receipt.resumed_at) != pending["position"]
            ):
                raise RuntimeError("field faint successor did not verify a settled wild escape")
            escape = dict(receipt.details)
            state, a, f, cash, receipt = pending["origin"]
            self._pending_faint = None
        elif receipt.details.get("native_field_faint") is not True:
            return receipt
        elif receipt.details.get("pending_interruption_kind") is not None:
            if (
                receipt.details.get("verified") is not True
                or receipt.details["pending_interruption_kind"] != "wild_battle"
                or after.battle_state != 1
            ):
                raise RuntimeError("field faint successor lacks a verified wild encounter")
            self._pending_faint = dict(
                boundary=self.emulator.save_state_bytes(),
                position=(receipt.resumed_map, receipt.resumed_at),
                origin=(state, a, f, cash, receipt),
            )
            return receipt
        terminal = self.emulator.save_state_bytes()
        evidence = dict(
            schema=SETTLED_ROUTE_FIELD_RECOVERY_SCHEMA, verified=True,
            support="native_field_poison_faint", learned_recovery=False, model_queries=0,
            protected_resources_verified=True,
            source_sha256=sha256(state).hexdigest(), terminal_sha256=sha256(terminal).hexdigest(),
            cash_before=cash, cash_after=after.player_money,
            actions=self.actions.actions_executed-a, frames=self.emulator.frame_count-f,
            party_hp=list(after.party_hp or ()),
            new_fainted_slots=receipt.details.get("new_fainted_slots"),
        )
        if escape is not None:
            evidence["wild_escape_after_faint"] = escape
        if receipt.details.get("verified") is not True or not settled_route_field_recovery_evidence(evidence):
            raise RuntimeError("native field faint lacks its verified metered certificate")
        raise SettledNativeFieldRecovery(GoalExecutionReport(evidence["actions"], evidence["frames"], evidence))


class FieldTripReader:
    """Observe the same native reads as the walking executor, with no additional inputs."""
    def __init__(self, reader, before):
        self.reader = reader
        self.before = before
        self.lobby = None

    def __getattr__(self, name):
        return getattr(self.reader, name)

    def read(self):
        from .observation import MapId
        from .red_player_static_approach import _static_approach_events_preserved
        raw = self.reader.read()
        if (self.lobby is None and raw.map_id == int(MapId.SILPH_CO_1F)
                and raw.event_flags != self.before.event_flags
                and _static_approach_events_preserved(self.before, raw)):
            self.lobby = raw
        return raw


def _observed_trip_flags(before, after, lobby):
    if before.event_flags == after.event_flags:
        return True
    if lobby is None or after.event_flags != lobby.event_flags:
        return False
    from .red_player_static_approach import _static_approach_events_preserved
    return _static_approach_events_preserved(before, lobby)


def certify_story_field_recovery(recovery, before, after, source, terminal, objective, *, lobby=None):
    """Keep a failed travel receipt only with unchanged custody and protected resources."""
    cert = dict(recovery.report.evidence)
    if (
        type(recovery) is not SettledNativeFieldRecovery
        or not settled_route_field_recovery_evidence(cert)
        or cert["terminal_sha256"] != sha256(terminal).hexdigest()
        or after.party_hp != tuple(cert["party_hp"])
        or not _observed_trip_flags(before, after, lobby)
        or any(getattr(before, k) != getattr(after, k) for k in (
            "player_money", "bag_items", "badge_bits", "party_count",
            "party_species_ids", "party_levels", "party_max_hp", "party_stats", "party_pp", "party_moves",
        ))
    ):
        raise RuntimeError("native story field faint changed protected resources")
    return dict(
        schema="pokemon.red.story-field-recovery.v1", objective=objective,
        objective_completed=False, support="native_story_field_faint", automatic_objectives=[],
        purchases=0, trainer_battles=0,
        source_sha256=sha256(source).hexdigest(), terminal_sha256=sha256(terminal).hexdigest(),
        native_story_field_recovery=cert,
        observed_lobby_entry=({"map_id": lobby.map_id, "event_flags": lobby.event_flags.hex()}
                              if before.event_flags != after.event_flags else None),
        incidental_map_entry_events=(["silph_receptionist_returns_to_desk"]
                                     if before.event_flags != after.event_flags else []),
    )

def settled_trip_event_flags(before, terminal, evidence):
    """Recheck the precise observed map-entry effect against the bound snapshots."""
    from types import SimpleNamespace
    source_flags = before.facts.get("movement_event_flags")
    end_flags = terminal.facts.get("movement_event_flags")
    if source_flags == end_flags:
        return True
    entry = evidence.get("observed_lobby_entry")
    if (evidence.get("incidental_map_entry_events") != ["silph_receptionist_returns_to_desk"]
            or not isinstance(entry, dict) or set(entry) != {"map_id","event_flags"}
            or entry.get("event_flags") != end_flags
            or not isinstance(source_flags, str) or not isinstance(end_flags, str)):
        return False
    try:
        old = SimpleNamespace(map_id=before.facts["diagnostics"]["map_id"],event_flags=bytes.fromhex(source_flags))
        lobby = SimpleNamespace(map_id=entry["map_id"],event_flags=bytes.fromhex(end_flags))
    except (ValueError,TypeError,KeyError):
        return False
    return _observed_trip_flags(old, lobby, lobby)
