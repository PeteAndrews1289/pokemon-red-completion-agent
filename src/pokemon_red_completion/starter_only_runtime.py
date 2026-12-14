"""Private, opt-in starter combatant restriction for a native campaign."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from re import fullmatch


class StarterOnlyBoundaryError(RuntimeError):
    """The current native boundary cannot honor the admitted starter-only rule."""


class StarterOnlyForcedReplacement(StarterOnlyBoundaryError):
    """The starter fainted with a living reserve. No replacement was sent."""


_STARTER_EVOLUTION_IDS = frozenset({177, 179, 28})
_STARTER_EVOLUTION_REFS = frozenset(f"pokemon.red.gb.us.rev0:species:{species:03d}" for species in _STARTER_EVOLUTION_IDS)
_SCOPE = ContextVar("starter_only_combat_scope", default=None)


@dataclass(slots=True)
class _StarterOnlyCombatScope:
    specimen_ref: str | None
    audit: object = None
    last_loss_record: tuple | None = None


def _valid_specimen(ref):
    return isinstance(ref, str) and fullmatch(r"red-preparation:[0-9a-f]{64}", ref) is not None


@contextmanager
def starter_only_scope(starter_ref=None, *, audit=None):
    """Bind one campaign context. The caller carries a signed ref on continuation."""
    if _SCOPE.get() is not None:
        raise StarterOnlyBoundaryError("starter-only scope is already active")
    if starter_ref is not None and not _valid_specimen(starter_ref):
        raise StarterOnlyBoundaryError("the retained starter specimen reference is invalid")
    if audit is not None and not callable(audit):
        raise TypeError("starter-only audit sink must be callable")
    state=_StarterOnlyCombatScope(starter_ref,audit)
    token=_SCOPE.set(state)
    try:
        yield state
    finally:
        _SCOPE.reset(token)


def starter_only_enabled():
    return _SCOPE.get() is not None


def starter_ref():
    state=_SCOPE.get()
    return state.specimen_ref if state is not None else None


def _report(state, event, **data):
    if state.audit is not None:
        state.audit(dict(event=event,schema="pokemon.red.starter-only-combat.v1",**data))


def _reader_specimen_refs(reader):
    """Use the pinned party reader on the state reader's own read-only memory."""
    from .red_party import PartyReadError, PokemonRedPartyReader

    observed = getattr(reader, "preparation_specimen_refs", None)
    if not callable(observed):
        memory = getattr(reader, "_memory", None)
        if memory is None or not callable(getattr(memory, "read_u8", None)):
            raise StarterOnlyBoundaryError("native state reader has no read-only party memory")
        observed = PokemonRedPartyReader(memory).preparation_specimen_refs
    try:
        return tuple(observed())
    except PartyReadError as error:
        raise StarterOnlyBoundaryError("native starter specimen identity could not be read") from error


def bind_observed_starter(reader):
    """Bind only at the caller's authenticated native choice-of-starter release."""
    state=_SCOPE.get()
    if state is None or state.specimen_ref is not None:
        raise StarterOnlyBoundaryError("a unique fresh starter enrollment is required")
    raw=reader.read()
    refs=_reader_specimen_refs(reader)
    if (tuple(raw.party_species_ids or ())!=(177,) or raw.party_count!=1
            or raw.battle_state!=0 or len(refs)!=1 or not _valid_specimen(refs[0])
            or not raw.party_hp or raw.party_hp[0]<=0):
        raise StarterOnlyBoundaryError("the observed post-choice single Squirtle is unavailable")
    state.specimen_ref=refs[0]
    _report(state,"starter_enrolled",specimen_ref=refs[0],slot=1,species_id=177)
    return state.specimen_ref


def _read_party(state,reader,raw):
    if not _valid_specimen(state.specimen_ref):
        raise StarterOnlyBoundaryError("the authentic starter identity has not been enrolled")
    refs=_reader_specimen_refs(reader)
    hp=tuple(raw.party_hp or ())
    species=tuple(raw.party_species_ids or ())
    if (len(refs)!=len(hp) or len(refs)!=len(species) or len(set(refs))!=len(refs)
            or state.specimen_ref not in refs):
        raise StarterOnlyBoundaryError("native party does not have unique bound starter custody")
    slot=refs.index(state.specimen_ref)
    if species[slot] not in _STARTER_EVOLUTION_IDS or any(type(h) is not int or h<0 for h in hp):
        raise StarterOnlyBoundaryError("native starter species or party health differs")
    return slot,hp,species


def verify_starter_field_entry(reader, raw=None, *, sole_living=False, label="battle_entry"):
    """Gate a native approach or send-out before the field executor commits."""
    state=_SCOPE.get()
    if state is None:
        return None
    if raw is None:
        raw=reader.read()
    if raw.battle_state!=0:
        raise StarterOnlyBoundaryError("starter field entry requires a battlefield-free boundary")
    slot,hp,species=_read_party(state,reader,raw)
    living=tuple(i for i,h in enumerate(hp) if h>0)
    if slot!=0 or not living or living[0]!=slot or (sole_living and living!=(slot,)):
        _report(state,"unsafe_opening_refused",label=label,starter_slot=slot+1,living_slots=[i+1 for i in living])
        raise StarterOnlyBoundaryError("starter must occupy the first living field entry slot")
    state.last_loss_record=None
    _report(state,"starter_field_entry",label=label,starter_slot=slot+1,
            starter_species=species[slot],sole_living=living==(slot,),starter_hp=hp[slot],map_id=raw.map_id)
    return slot


def require_native_actor(reader, raw, *, purpose):
    """Prove an active starter, or leave a native no-living-party loss untouched."""
    state=_SCOPE.get()
    if state is None or raw.battle_state not in (1,2):
        return None
    slot,hp,species=_read_party(state,reader,raw)
    living=tuple(i for i,h in enumerate(hp) if h>0)
    if not living:
        marker=(raw.battle_state,raw.map_id,slot)
        if state.last_loss_record!=marker:
            _report(state,"starter_blackout_pending",label=purpose,map_id=raw.map_id,starter_slot=slot+1,
                    starter_species=species[slot],starter_hp=0)
        state.last_loss_record=marker
        return None
    active=raw.active_party_index
    if type(active) is not int or active!=slot:
        _report(state,"nonstarter_active_refused",label=purpose,map_id=raw.map_id,
                starter_slot=slot+1,active_slot=active+1 if type(active) is int else None)
        raise StarterOnlyBoundaryError("an unbound nonstarter occupies the active battle slot")
    if hp[slot]==0 or raw.battler_hp==0:
        _report(state,"forced_nonstarter_refused",label=purpose,map_id=raw.map_id,
                starter_slot=slot+1,living_slots=[i+1 for i in living])
        raise StarterOnlyForcedReplacement("the starter fainted with living reserves; no replacement was sent")
    if type(raw.battler_hp) is not int or raw.battler_hp<1:
        raise StarterOnlyBoundaryError("starter native active HP is unavailable")
    state.last_loss_record=None
    return slot


def guard_native_switch(reader, raw, target_index, *, purpose):
    """Deny nonstarter sends before any native menu input."""
    state=_SCOPE.get()
    if state is None:
        return
    slot,_,_=_read_party(state,reader,raw)
    if type(target_index) is not int or target_index!=slot:
        _report(state,"native_nonstarter_switch_refused",label=purpose,map_id=raw.map_id,starter_slot=slot+1,
                attempted_slot=target_index+1 if type(target_index) is int else None)
        raise StarterOnlyBoundaryError("native switch target is outside starter custody")
    require_native_actor(reader,raw,purpose=purpose)


def guard_native_optional(reader, raw, target_index, *, purpose):
    state=_SCOPE.get()
    if state is None:
        return
    if target_index is not None:
        slot,_,_=_read_party(state,reader,raw)
        _report(state,"native_optional_accept_refused",label=purpose,
                starter_slot=slot+1,attempted_slot=target_index+1 if type(target_index) is int else None)
        raise StarterOnlyBoundaryError("starter-only scope declines native replacement prompts")
    require_native_actor(reader,raw,purpose=purpose)


def require_public_starter(observation):
    """Validate policy species without exporting the private fingerprint."""
    state=_SCOPE.get()
    if state is None:
        return
    if state.specimen_ref is None:
        raise StarterOnlyBoundaryError("no captured starter is enrolled in this policy scope")
    party=observation.get("features",{}).get("party",{})
    lead=party.get("lead",{})
    if lead.get("species_ref") not in _STARTER_EVOLUTION_REFS or type(lead.get("hp")) is not int or lead["hp"]<=0:
        raise StarterOnlyBoundaryError("policy did not receive a living Squirtle-family active lead")


def decline_or_refuse_replacement(observation, options, *, forced, may_decline):
    """Keep accepted optional No intact. A forced branch with reserves cannot act."""
    state=_SCOPE.get()
    if state is None:
        raise StarterOnlyBoundaryError("starter-only replacement invoked without scope")
    if forced:
        _report(state,"learned_forced_switch_refused",native_legal_slots=list(options))
        raise StarterOnlyForcedReplacement("starter-only actor will not send a reserve after faint")
    if not may_decline:
        raise StarterOnlyBoundaryError("starter-only replacement has no optional decline")
    require_public_starter(observation)
    _report(state,"optional_switch_declined",native_legal_slots=list(options))
    return None


def annotate_decision(event_sink, retained, *, mode):
    """Mirror accepted native decision sets without changing the model input."""
    state=_SCOPE.get()
    if state is None:
        return
    _report(state,"native_battle_choice",mode=mode,**retained)
    if event_sink is not None:
        payload=dict(event="starter_only_native_choice",mode=mode,**retained)
        event_sink(payload)
