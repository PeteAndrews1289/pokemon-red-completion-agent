"""Disclosed starter-only machine replacement preserving field use and attack types."""
from collections import Counter
from dataclasses import dataclass

from .gen1_field_moves import GEN1_FIELD_MOVE_IDS
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_party import PokemonRedPartyReader
from .starter_only_runtime import starter_ref

_SPECIAL_DAMAGE = frozenset({'counter', 'fixed_damage', 'ohko', 'self_destruct'})
_STAT_ONLY = frozenset({'boost', 'debuff'})


@dataclass(frozen=True, slots=True)
class MoveReplacement:
    slot: int
    move_id: int
    reason: str


@dataclass(frozen=True, slots=True)
class StarterMachineProjection:
    recipient: str
    moves_before: tuple[int, ...]
    incoming_move: int
    eligible: tuple[MoveReplacement, ...]
    preserved: tuple[MoveReplacement, ...]

    @property
    def selected(self):
        return self.eligible[0] if self.eligible else None


def _ordinary_attack(move):
    return move.power > 0 and not (move.effect_flags & _SPECIAL_DAMAGE)


def starter_replacement_projection(runtime, raw, *, party_slot, incoming_move):
    """Read the existing strict combatant and quote safe replacement slots without inputs."""
    refs = PokemonRedPartyReader(runtime.emulator).preparation_specimen_refs()
    enrolled = starter_ref()
    party = raw.party_moves or ()
    hp = raw.party_hp or ()
    if (
        enrolled is None or raw.battle_state != 0 or type(party_slot) is not int
        or len(refs) != len(party) or len(hp) != len(party)
        or not 1 <= party_slot <= len(party) or refs.count(enrolled) != 1
        or refs[party_slot - 1] != enrolled or hp[party_slot - 1] <= 0
    ):
        return None
    moves = tuple(party[party_slot - 1])
    if len(moves) != 4 or any(type(move) is not int or not 0 <= move <= 165 for move in moves):
        return None
    if incoming_move in moves:
        return StarterMachineProjection(enrolled, moves, incoming_move, (), ())
    if 0 in moves:
        empty = moves.index(0)
        if any(moves[empty:]):
            return None
        return StarterMachineProjection(enrolled, moves, incoming_move,
                                         (MoveReplacement(empty + 1, 0, 'first_empty_slot'),), ())
    incoming = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(incoming_move))
    known = [RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(move)) for move in moves]
    coverage = Counter(move.type_name for move in known if _ordinary_attack(move))
    if _ordinary_attack(incoming):
        coverage[incoming.type_name] += 1
    stat_only = []
    redundant = []
    protected = []
    for slot, (move_id, move) in enumerate(zip(moves, known, strict=True), 1):
        if move_id in GEN1_FIELD_MOVE_IDS:
            protected.append(MoveReplacement(slot, move_id, 'native_field_move'))
        elif _ordinary_attack(move):
            if coverage[move.type_name] == 1:
                protected.append(MoveReplacement(slot, move_id, 'only_ordinary_attack_of_type'))
            else:
                redundant.append((move.power, slot, MoveReplacement(slot, move_id, 'same_type_attack_remains')))
        elif move.category == 'status' and move.effect_flags and move.effect_flags <= _STAT_ONLY:
            stat_only.append(MoveReplacement(slot, move_id, 'preserve_every_known_damaging_move'))
        else:
            protected.append(MoveReplacement(slot, move_id, 'unpriced_special_effect'))
    eligible = tuple(stat_only) + tuple(entry for _, _, entry in sorted(redundant))
    return StarterMachineProjection(enrolled, moves, incoming_move, eligible, tuple(protected))


def verify_starter_machine_lesson(runtime, lesson, projection):
    """Fail before opening the Bag if the earned lesson changed its observed target."""
    refs = PokemonRedPartyReader(runtime.emulator).preparation_specimen_refs()
    if (
        projection.selected is None or not 1 <= lesson.party_slot <= len(refs)
        or refs[lesson.party_slot - 1] != projection.recipient
        or starter_ref() != projection.recipient
        or lesson.before_moves != projection.moves_before
        or lesson.replace_slot != projection.selected.slot or lesson.move_id != projection.incoming_move
    ):
        raise ValueError('The owned machine lesson no longer matches its protected starter quote')
