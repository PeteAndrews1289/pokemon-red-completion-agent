"""Pokémon Red adapter for the game-neutral party observation contract.

This module is the only place that knows how Red stores a party.  It projects
the revision-specific 44-byte party structure into
:class:`~pokemon_red_completion.party.PartyObservation` so planners and the
balanced-training policy never read raw addresses.

Every offset below is derived from the same pinned pret/pokered structure that
already backs :class:`~pokemon_red_completion.observation.RamAddress`.  The
named first-slot symbols in that enum are re-derived here from ``STRUCT_BASE``
plus an offset, and :mod:`tests.test_red_party` asserts the two agree, so a
future edit to either cannot silently drift.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256

from .observation import PARTY_LIMIT, RamAddress, RawGameState, ReadOnlyMemory
from .party import (
    MOVE_SLOT_LIMIT,
    MoveObservation,
    PartyMemberObservation,
    PartyObservation,
    PartyRole,
    StatusCondition,
)
from .team_training import RosterSlot, TeamRosterPlan

STRUCT_BASE = int(RamAddress.PARTY_MON_1)
PARTY_STRUCT_STRIDE = 44

SPECIES_OFFSET = 0
HP_OFFSET = 1
STATUS_OFFSET = 4
MOVES_OFFSET = 8
EXPERIENCE_OFFSET = 14
ORIGINAL_TRAINER_OFFSET = 12
DETERMINANT_VALUES_OFFSET = 27
PP_OFFSET = 29
LEVEL_OFFSET = 33
MAX_HP_OFFSET = 34

EXPERIENCE_BYTES = 3
PP_VALUE_MASK = 0x3F

SLEEP_COUNTER_MASK = 0x07
POISON_MASK = 0x08
BURN_MASK = 0x10
FREEZE_MASK = 0x20
PARALYSIS_MASK = 0x40

BLASTOISE_SPECIES_ID = 0x1C
HITMONLEE_SPECIES_ID = 0x2B
DUX_SPECIES_ID = 0x40
JOLTEON_SPECIES_ID = 0x68
DUGTRIO_SPECIES_ID = 0x76
SNORLAX_SPECIES_ID = 0x84


class PartyReadError(RuntimeError):
    """Raised when observed party memory cannot describe a coherent party."""


def _move_observations(move_ids, packed_pp):
    """Expose exact PP capacity within the Red adapter, preserving unknowns.

    Import lazily because the shared decoder imports this adapter's PP mask.
    Legacy semantic callers may supply fewer than four slots; padding is only
    for the title decoder and never adds moves to their returned observation.
    """
    from .red_battle_catalog import RedBattleCatalogError
    from .red_party_pp import RedPartyPpError, decode_red_party_pp

    move_ids, packed_pp = tuple(move_ids), tuple(packed_pp)
    if len(move_ids) != len(packed_pp) or len(move_ids) > MOVE_SLOT_LIMIT:
        raise PartyReadError("Red move and PP slot counts differ")
    padding = (0,) * (MOVE_SLOT_LIMIT - len(move_ids))
    try:
        try:
            decoded = decode_red_party_pp(move_ids + padding, packed_pp + padding).moves
            return tuple(
                MoveObservation(item.move_id, item.current_pp,
                                item.maximum_pp if item.move_id else None)
                for item in decoded[:len(move_ids)]
            )
        except RedBattleCatalogError:
            # Preserve an unrecognized move as unknown capacity, never a
            # guessed maximum. Known siblings still receive exact capacities.
            result = []
            for move_id, packed in zip(move_ids, packed_pp, strict=True):
                try:
                    item = decode_red_party_pp((move_id, 0, 0, 0), (packed, 0, 0, 0)).moves[0]
                except RedBattleCatalogError:
                    result.append(MoveObservation(move_id, packed & PP_VALUE_MASK))
                else:
                    result.append(MoveObservation(item.move_id, item.current_pp,
                                                  item.maximum_pp if item.move_id else None))
            return tuple(result)
    except RedPartyPpError as error:
        raise PartyReadError("Red party carries incoherent move PP") from error


def party_observation_from_raw(raw: RawGameState) -> PartyObservation:
    """Project the party already present in one coherent Red observation.

    ``PokemonRedPartyReader`` remains the richer adapter because it can include
    experience.  The goal manager instead values a single-frame view: reading
    the party again after story/control state could combine two different game
    frames.  This projection deliberately uses only fields captured by
    :meth:`PokemonRedStateReader.read`.
    """

    if not isinstance(raw, RawGameState):
        raise TypeError("raw must be a RawGameState")
    if not raw.game_started:
        return PartyObservation()
    count = raw.party_count
    if type(count) is not int or not 0 <= count <= PARTY_LIMIT:  # noqa: E721
        raise PartyReadError("raw party count is unavailable or invalid")
    fields = {
        "species": raw.party_species_ids,
        "levels": raw.party_levels,
        "hp": raw.party_hp,
        "maximum hp": raw.party_max_hp,
        "status": raw.party_status,
        "moves": raw.party_moves,
        "pp": raw.party_pp,
    }
    for name, values in fields.items():
        if values is None or len(values) != count:
            raise PartyReadError(f"raw party {name} does not match its count")
    assert raw.party_species_ids is not None
    assert raw.party_levels is not None
    assert raw.party_hp is not None
    assert raw.party_max_hp is not None
    assert raw.party_status is not None
    assert raw.party_moves is not None
    assert raw.party_pp is not None
    members = tuple(
        PartyMemberObservation(
            slot=index + 1,
            species_id=raw.party_species_ids[index],
            level=raw.party_levels[index],
            hp=raw.party_hp[index],
            max_hp=raw.party_max_hp[index],
            status=decode_status(raw.party_status[index]),
            moves=_move_observations(raw.party_moves[index], raw.party_pp[index]),
        )
        for index in range(count)
    )
    return PartyObservation(members=members)


#: The declared balanced roster for Pokémon Red.
#:
#: Each role is bound to a species the route recruits before its long-form
#: balancing block: Blastoise is the starter, Dugtrio evolves from the captured
#: Diglett, DUX is the traded Farfetch'd, Eevee evolves into Jolteon, Snorlax is
#: caught on Route 12, and the Fighting Dojo gift supplies Hitmonlee.
#:
#: No slot is a substitution, so no slot carries a substitution reason.  Any
#: future deviation must set ``is_substitution`` and record why.
RED_BALANCED_ROSTER = TeamRosterPlan(
    (
        RosterSlot(PartyRole.LEAD_ATTACKER, BLASTOISE_SPECIES_ID),
        RosterSlot(PartyRole.SPEED_CONTROL, DUGTRIO_SPECIES_ID),
        RosterSlot(PartyRole.FIELD_UTILITY, DUX_SPECIES_ID),
        RosterSlot(PartyRole.SPECIAL_SWEEPER, JOLTEON_SPECIES_ID),
        RosterSlot(PartyRole.BULKY_ABSORBER, SNORLAX_SPECIES_ID),
        RosterSlot(PartyRole.PHYSICAL_SWEEPER, HITMONLEE_SPECIES_ID),
    )
)


def decode_status(status_byte: int) -> StatusCondition:
    """Translate Red's packed status byte into a portable condition.

    The low three bits are a sleep counter rather than a flag, so a sleeping
    Pokémon is detected by a non-zero counter.  Red sets at most one persistent
    condition at a time; sleep is checked first because its counter shares the
    byte with nothing else.
    """

    if status_byte & SLEEP_COUNTER_MASK:
        return StatusCondition.SLEEP
    if status_byte & POISON_MASK:
        return StatusCondition.POISON
    if status_byte & BURN_MASK:
        return StatusCondition.BURN
    if status_byte & FREEZE_MASK:
        return StatusCondition.FREEZE
    if status_byte & PARALYSIS_MASK:
        return StatusCondition.PARALYSIS
    return StatusCondition.HEALTHY


def member_field_address(index: int, offset: int) -> int:
    """Return the absolute address of one field of the ``index``-th party member."""

    if not 0 <= index < PARTY_LIMIT:
        raise ValueError(f"party index must be between 0 and {PARTY_LIMIT - 1}")
    return STRUCT_BASE + index * PARTY_STRUCT_STRIDE + offset


@dataclass(frozen=True, slots=True)
class PokemonRedPartyReader:
    """Projects Red's party memory into the game-neutral contract."""

    memory: ReadOnlyMemory

    def read_with_level_progress(self, cartridge) -> PartyObservation:
        """Add observed XP-curve facts without exposing RAM to the learner."""
        party = self.read()
        members = []
        for member in party.members:
            species = cartridge.species(member.species_id)
            members.append(replace(member,
                experience_floor=species.experience_at_level(member.level),
                experience_next=(species.experience_at_level(member.level + 1)
                                 if member.level < 100 else None)))
        return replace(party, members=tuple(members))

    def preparation_specimen_refs(self) -> tuple[str, ...]:
        """Session-local identity bindings, stable across swaps and evolution.

        Red has no unique specimen ID. OT ID plus DVs is only a fingerprint,
        not proof of global uniqueness. Reject collisions before preparation;
        the closed block also forbids catches, trades, storage and replacement.
        These private bindings must never become model features.
        """
        count = self.memory.read_u8(RamAddress.PARTY_COUNT)
        if not 1 <= count <= PARTY_LIMIT:
            raise PartyReadError("preparation party count is invalid")
        refs = tuple(
            "red-preparation:" + sha256(bytes(
                self._read_u8(index, offset)
                for offset in (ORIGINAL_TRAINER_OFFSET, ORIGINAL_TRAINER_OFFSET + 1,
                               DETERMINANT_VALUES_OFFSET, DETERMINANT_VALUES_OFFSET + 1)
            )).hexdigest()
            for index in range(count)
        )
        if len(set(refs)) != count:
            raise PartyReadError("ambiguous preparation specimen fingerprints")
        return refs

    def _read_u8(self, index: int, offset: int) -> int:
        return self.memory.read_u8(member_field_address(index, offset))

    def _read_u16_be(self, index: int, offset: int) -> int:
        high = self._read_u8(index, offset)
        low = self._read_u8(index, offset + 1)
        return (high << 8) | low

    def _read_experience(self, index: int) -> int:
        value = 0
        for byte in range(EXPERIENCE_BYTES):
            value = (value << 8) | self._read_u8(index, EXPERIENCE_OFFSET + byte)
        return value

    def _read_moves(self, index: int) -> tuple[MoveObservation, ...]:
        move_ids, packed_pp = [], []
        for slot in range(MOVE_SLOT_LIMIT):
            move_ids.append(self._read_u8(index, MOVES_OFFSET + slot))
            packed_pp.append(self._read_u8(index, PP_OFFSET + slot))
        return _move_observations(move_ids, packed_pp)

    def _read_member(self, index: int) -> PartyMemberObservation:
        species_id = self._read_u8(index, SPECIES_OFFSET)
        if species_id <= 0:
            raise PartyReadError(f"party slot {index + 1} is counted but holds no species")
        max_hp = self._read_u16_be(index, MAX_HP_OFFSET)
        if max_hp <= 0:
            raise PartyReadError(f"party slot {index + 1} reports no maximum health")
        hp = self._read_u16_be(index, HP_OFFSET)
        if hp > max_hp:
            raise PartyReadError(f"party slot {index + 1} reports health above its maximum")
        return PartyMemberObservation(
            slot=index + 1,
            species_id=species_id,
            level=self._read_u8(index, LEVEL_OFFSET),
            hp=hp,
            max_hp=max_hp,
            status=decode_status(self._read_u8(index, STATUS_OFFSET)),
            moves=self._read_moves(index),
            experience=self._read_experience(index),
        )

    def read(self) -> PartyObservation:
        """Read every counted active-party member.

        A party count above the game's own limit is clamped rather than trusted,
        matching the existing state reader's treatment of the same symbol.
        """

        count = min(self.memory.read_u8(RamAddress.PARTY_COUNT), PARTY_LIMIT)
        members = tuple(self._read_member(index) for index in range(count))
        return PartyObservation(members=members)



@dataclass(frozen=True, slots=True)
class TrainerSnapshotObservation:
    map_id: int
    battle_state: int
    identity: tuple[int, int, int] | None
    refs: tuple[str, ...]
    party: PartyObservation


def observe_detached_trainer_snapshot(rom_path, payload, *, emulator_factory=None):
    """Observe authenticated state bytes without ticking or using the live guest."""
    from .emulator import PyBoyAdapter
    from .observation import PokemonRedStateReader

    factory = PyBoyAdapter if emulator_factory is None else emulator_factory
    with factory(rom_path) as guest:
        guest.load_state_bytes(payload)
        if guest.frame_count or guest.pressed_buttons or guest.save_state_bytes() != payload:
            raise ValueError("detached trainer state cannot be read back exactly")
        reader = PokemonRedStateReader(guest)
        raw = reader.read()
        trainer = reader.read_active_trainer_identity() if raw.battle_state == 2 else None
        party = PokemonRedPartyReader(guest)
        observed = TrainerSnapshotObservation(
            raw.map_id, raw.battle_state, trainer, party.preparation_specimen_refs(), party.read()
        )
        if guest.frame_count or guest.pressed_buttons or guest.save_state_bytes() != payload:
            raise ValueError("detached trainer observation changed the state")
        return observed
