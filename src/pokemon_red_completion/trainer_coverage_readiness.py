"""Read-only opening coverage for a known native trainer roster.

This adapter takes a ready lead, the observed native opening legality, and a
cartridge-derived trainer quote. PP shared across type groups stays shared.
The result has no goal, selection, controller or training authority.
"""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from pokemon_red_completion.gen1_trainer_parties import TrainerPartyQuote
from pokemon_red_completion.red_battle_catalog import (
    PokemonRedBattleCatalog,
    RedBattleCatalogError,
    pokemon_red_move_ref,
    pokemon_red_species_ref,
)
from pokemon_red_completion.red_battle_scenario import red_battle_move_is_refreshable_model_supported


@dataclass(frozen=True, slots=True)
class LeadMove:
    slot: int
    move_id: int
    current_pp: int
    max_pp: int
    native_legal: bool
    learner_supported: bool

    def __post_init__(self):
        if (
            type(self.slot) is not int or not 1 <= self.slot <= 4
            or type(self.move_id) is not int or not 0 <= self.move_id <= 165
            or any(type(n) is not int for n in (self.current_pp, self.max_pp))
            or not 0 <= self.current_pp <= self.max_pp <= 63
            or type(self.native_legal) is not bool or type(self.learner_supported) is not bool
            or self.move_id == 0 and self.max_pp != 0
            or (self.native_legal or self.learner_supported) and self.current_pp == 0
            or self.learner_supported and not self.native_legal
        ):
            raise ValueError('Malformed observed opening move or PP')


@dataclass(frozen=True, slots=True)
class RecoveryQuote:
    binding_ref: str
    estimated_effort: float
    estimated_risk: float

    def __post_init__(self):
        if not self.binding_ref.startswith('pokemon.red:routed-restoration:') or any(
            not isfinite(n) or not 0 <= n <= 1 for n in (self.estimated_effort, self.estimated_risk)
        ):
            raise ValueError('A native priced Center binding is required')


@dataclass(frozen=True, slots=True)
class AttackCoverage:
    slot: int
    move_id: int
    move_type: str
    type_multiplier: float
    power: int
    delayed: bool
    pp_now: int
    pp_if_nurse_restored: int


@dataclass(frozen=True, slots=True)
class OpponentTypeCoverage:
    defending_types: tuple[str, ...]
    opponents: int
    attacks: tuple[AttackCoverage, ...]
    effective_pp_now: int
    effective_pp_if_nurse_restored: int
    super_effective_pp_now: int
    super_effective_pp_if_nurse_restored: int

    @property
    def exhausted_super_effective_coverage(self):
        return self.super_effective_pp_now == 0 and self.super_effective_pp_if_nurse_restored > 0


def project_type_coverage(moves, opposition, catalog):
    """Compare viable type-scaled PP now with capacity if a nurse refill succeeds.

    The input is for a clean opening. Empty slots and normally unsupported or
    non-type-scaled moves contribute no damage coverage. Native legal masks
    are retained at the opening. For the refill, only an observed native
    legal supported move or one zero-PP ordinary refreshable move is eligible.
    """
    if not isinstance(opposition, TrainerPartyQuote) or not opposition.party:
        raise ValueError('A known native trainer roster is required')
    if tuple(move.slot for move in moves) != (1, 2, 3, 4):
        raise ValueError('Four observed lead move slots are required')
    types = Counter(
        tuple(dict.fromkeys(catalog.resolve_species(pokemon_red_species_ref(member.internal_species)).types))
        for member in opposition.party
    )
    rows = []
    for defending, count in sorted(types.items()):
        qualified = []
        for move in moves:
            if not move.move_id or not move.max_pp:
                continue
            if move.native_legal and move.learner_supported:
                available = move.current_pp
            elif move.current_pp == 0 and red_battle_move_is_refreshable_model_supported(
                move.move_id, catalog=catalog
            ):
                available = 0
            else:
                continue
            reference = pokemon_red_move_ref(move.move_id)
            try:
                attacking = catalog.switch_entry_attack_type(reference)
            except RedBattleCatalogError:
                continue
            if attacking is None:
                continue
            multiplier = catalog.type_effectiveness(attacking, defending)
            if multiplier == 0:
                continue
            mechanics = catalog.resolve_move(reference)
            qualified.append(AttackCoverage(
                move.slot, move.move_id, attacking, multiplier, mechanics.power,
                'charge' in mechanics.effect_flags, available, move.max_pp,
            ))
        rows.append(OpponentTypeCoverage(
            defending, count, tuple(qualified),
            sum(move.pp_now for move in qualified),
            sum(move.pp_if_nurse_restored for move in qualified),
            sum(move.pp_now for move in qualified if move.type_multiplier > 1),
            sum(move.pp_if_nurse_restored for move in qualified if move.type_multiplier > 1),
        ))
    return tuple(rows)
