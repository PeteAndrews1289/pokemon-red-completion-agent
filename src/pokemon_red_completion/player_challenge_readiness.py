"""Damage PP and reserve readiness from one semantic Red party observation."""

from dataclasses import dataclass

from .battle_semantics import SpeciesMechanics
from .party import MOVE_SLOT_LIMIT, PartyMemberObservation, PartyObservation, StatusCondition
from .red_battle_catalog import (
    RED_BATTLE_CATALOG,
    RedBattleCatalogError,
    pokemon_red_move_ref,
)

# These effects do not have an ordinary type-scaled damage formula.
_NONSTANDARD_DAMAGE = frozenset({"fixed_damage", "ohko", "counter"})


@dataclass(frozen=True, slots=True)
class DamagePp:
    """Observed PP for damaging moves, with a separate optional type screen.

    The type screen covers ordinary power damage. It measures neither turn
    availability nor damage dealt. Fixed or conditional damage still counts in
    the overall stock. A type-screen value of None means no opponent was supplied.
    """

    total: int
    largest_move: int
    nonimmune_power: int | None
    super_effective_power: int | None
    capacity: int | None = None

    def sort_key(self) -> tuple[int, ...]:
        return (
            self.total,
            self.largest_move,
            -1 if self.nonimmune_power is None else self.nonimmune_power,
            -1 if self.super_effective_power is None else self.super_effective_power,
            -1 if self.capacity is None else self.capacity,
        )


@dataclass(frozen=True, slots=True)
class FighterReadiness:
    level: int
    hp_ratio: float
    status: StatusCondition
    damage_pp: DamagePp | None

    def sort_key(self) -> tuple[float, int, str, tuple[int, ...]]:
        return (
            self.hp_ratio,
            self.level,
            self.status.value,
            self.damage_pp.sort_key() if self.damage_pp is not None else (),
        )


@dataclass(frozen=True, slots=True)
class ChallengeReadiness:
    """Lead and unordered reserve observations with no species or slot identities."""

    lead: FighterReadiness | None
    reserves: tuple[FighterReadiness, ...]


def _damage_pp(
    member: PartyMemberObservation, opponent: SpeciesMechanics | None
) -> DamagePp | None:
    if len(member.moves) != MOVE_SLOT_LIMIT:
        return None
    damage: list[int] = []
    capacities: list[int] = []
    nonimmune = 0
    super_effective = 0
    for record in member.moves:
        if record.current_pp > 63 or (not record.is_known and record.current_pp):
            raise ValueError("incoherent Red move PP")
        if not record.is_known:
            continue
        try:
            move = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(record.move_id))
        except RedBattleCatalogError:
            return None
        if move.category == "status":
            continue
        damage.append(record.current_pp)
        if record.max_pp is not None:
            capacities.append(record.max_pp)
        if opponent is not None and move.power and not move.effect_flags & _NONSTANDARD_DAMAGE:
            effectiveness = RED_BATTLE_CATALOG.type_effectiveness(move.type_name, opponent.types)
            if effectiveness > 0:
                nonimmune += record.current_pp
            if effectiveness > 1:
                super_effective += record.current_pp

    return DamagePp(
        total=sum(damage),
        largest_move=max(damage, default=0),
        nonimmune_power=nonimmune if opponent is not None else None,
        super_effective_power=super_effective if opponent is not None else None,
        capacity=sum(capacities) if len(capacities) == len(damage) else None,
    )


def project_challenge_readiness(
    party: PartyObservation, *, lead_slot: int = 1, opponent: SpeciesMechanics | None = None
) -> ChallengeReadiness:
    """Use an observed party and optional verified opponent species mechanics.

    The lead slot is used only to associate the actual lead with its resources.
    Reserve order and move-menu order have no effect on the result. Exact PP
    remains unknown when the four-slot observation or move mechanics are absent.
    """

    if not isinstance(party, PartyObservation):
        raise TypeError("challenge readiness requires a semantic party observation")
    if opponent is not None and not isinstance(opponent, SpeciesMechanics):
        raise TypeError("opponent requires semantic species mechanics")
    if type(lead_slot) is not int or not 1 <= lead_slot <= max(1, party.size):
        raise ValueError("challenge readiness requires the observed lead slot")
    lead = None
    reserves = []
    for member in party.members:
        readiness = FighterReadiness(
            level=member.level,
            hp_ratio=member.hp_ratio,
            status=member.status,
            damage_pp=_damage_pp(member, opponent),
        )
        if member.slot == lead_slot:
            lead = readiness
        else:
            reserves.append(readiness)
    return ChallengeReadiness(lead, tuple(sorted(reserves, key=FighterReadiness.sort_key)))
