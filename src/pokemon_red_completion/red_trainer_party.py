"""Party-dependent preparation, not a trainer victory prediction.

The roster comes from the cartridge; health and moves come from the current
party. Shared semantic matchup features choose an opening lead without an
opponent-name, species, or party-slot recipe. This is deterministic support,
not a learned switch policy or permission to enter a battle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .battle_matchups import PartyMatchupProfile, project_party_matchups
from .gen1_trainer_parties import TrainerPartyQuote
from .party import PartyObservation, StatusCondition
from .red_battle_catalog import (
    RED_BATTLE_CATALOG,
    pokemon_red_move_ref,
    pokemon_red_species_ref,
)
from .red_capture_lead import RedCaptureLeadPlan

if TYPE_CHECKING:
    from .executor import CountingExecutor
    from .red_goal_context import RedGoalContextRuntime


class RedTrainerPartyError(ValueError):
    """The current party cannot support the declared preparation contract."""


def trainer_entry_candidates(
    party: PartyObservation,
    candidates: tuple[PartyMatchupProfile, ...],
    *,
    incoming_moves: tuple[int, ...],
    enemy_level: int | None = None,
    entry_speeds: tuple[int, tuple[int, ...]] | None = None,
    mirror_move_reset_qualified: bool = False,
    incoming_commitment_bounds: tuple[int, ...] | None = None,
) -> tuple[PartyMatchupProfile, ...]:
    """Screen ordinary coverage and qualified fixed incoming HP loss.

    Preparation scores only approximate incoming pressure using opponent types.
    Entry screening must also consider coverage moves. Preserve the caller's
    ranking and existing health/PP/level requirements; never call this a survival
    bound. Fixed damage must leave positive HP; ordinary neutral damage,
    criticals, multi-hit and status remain unresolved.
    Unsupported effects reject the screen, rather than becoming zero damage.
    """
    if (
        not isinstance(incoming_moves, tuple)
        or len(incoming_moves) != 4
        or any(type(move) is not int or not 0 <= move <= 165 for move in incoming_moves)
        or not any(incoming_moves)
    ):
        raise RedTrainerPartyError("incoming move inventory is unavailable")
    attacking_types: list[str | None] = []
    fixed_bound = 0
    trapping = False
    if incoming_commitment_bounds is not None and (
        not isinstance(incoming_commitment_bounds, tuple)
        or len(incoming_commitment_bounds) != party.size
        or any(type(bound) is not int or bound < 0 for bound in incoming_commitment_bounds)
    ):
        raise RedTrainerPartyError("incoming commitment bounds differ from the observed party")
    if 119 in incoming_moves and mirror_move_reset_qualified is not True:
        raise RedTrainerPartyError("Mirror Move entry requires no committed copied move")
    has_ohko = any(move in (12, 32, 90) for move in incoming_moves)
    if has_ohko and (
        not isinstance(entry_speeds, tuple)
        or len(entry_speeds) != 2
        or type(entry_speeds[0]) is not int
        or not 1 <= entry_speeds[0] <= 1023
        or not isinstance(entry_speeds[1], tuple)
        or len(entry_speeds[1]) != party.size
        or any(type(speed) is not int or not 1 <= speed <= 999 for speed in entry_speeds[1])
    ):
        raise RedTrainerPartyError("OHKO entry requires observed current enemy and party speeds")
    for move in incoming_moves:
        if not move:
            continue
        if move == 119:
            # Switch-entry ONLY: SendOutMon clears both used-move bytes before
            # the reply, so MirrorMoveCopyMove fails. Never a general bound.
            continue
        if move in (12, 32, 90):
            continue  # Per-candidate strict speed predicate below, not zero damage.
        ref = pokemon_red_move_ref(move)
        fixed = RED_BATTLE_CATALOG.incoming_fixed_damage_bound(ref, enemy_level=enemy_level)
        if fixed is not None:
            fixed_bound = max(fixed_bound, fixed)
        elif (
            RED_BATTLE_CATALOG.resolve_move(ref).effect_flags == frozenset({"trapping"})
            and incoming_commitment_bounds is not None
        ):
            # The type-only API still rejects trapping. This explicit caller
            # also proves the entire five-hit/critical/residual commitment with
            # the existing live incoming_damage_bounds API before any switch.
            trapping = True
            attacking_types.append(RED_BATTLE_CATALOG.resolve_move(ref).type_name)
        else:
            attacking_types.append(RED_BATTLE_CATALOG.switch_entry_attack_type(ref))
    return tuple(
        candidate
        for candidate in candidates
        if (
            not has_ohko
            or (
                entry_speeds is not None
                and party.members[candidate.party_slot - 1].status is StatusCondition.HEALTHY
                and entry_speeds[1][candidate.party_slot - 1] > entry_speeds[0]
            )
        )
        and party.members[candidate.party_slot - 1].hp > fixed_bound
        and all(
            attack_type is None
            or RED_BATTLE_CATALOG.type_effectiveness(
                attack_type,
                RED_BATTLE_CATALOG.resolve_species(
                    pokemon_red_species_ref(
                        party.members[candidate.party_slot - 1].species_id,
                    )
                ).types,
            )
            <= 1.0
            for attack_type in attacking_types
        )
        and (
            not trapping
            or (
                incoming_commitment_bounds is not None
                and party.members[candidate.party_slot - 1].hp
                > incoming_commitment_bounds[candidate.party_slot - 1]
            )
        )
    )


def trainer_matchup_candidates(
    party: PartyObservation,
    *,
    opponent_species: int,
    opponent_level: int,
    minimum_hp_ratio: float = 0.5,
    maximum_level_deficit: int = 5,
    allow_status: bool = False,
) -> tuple[PartyMatchupProfile, ...]:
    """Healthy, usable, non-immune matchups within five levels of an opponent.

    The five-level tolerance and shared half-HP floor are disclosed preparation
    heuristics, not calibrated survival bounds. Opponent moves, stats, critical
    hits and switch damage are not predicted here. A later executor must still
    observe every turn. Empty, fixed-damage, status-only and sacrificial moves
    cannot qualify a candidate through this ordinary offensive interface.
    """
    if not isinstance(party, PartyObservation) or not party.members:
        raise RedTrainerPartyError("trainer preparation requires an observed party")
    if minimum_hp_ratio not in (0.0, 0.5):
        raise RedTrainerPartyError("unsupported trainer HP screening mode")
    if type(maximum_level_deficit) is not int or not 0 <= maximum_level_deficit <= 100:
        raise RedTrainerPartyError("invalid explicit preparation level deficit")
    if type(allow_status) is not bool:
        raise RedTrainerPartyError("status allowance must be explicit boolean")
    members: list[dict[str, object]] = []
    for member in party.members:
        moves: list[dict[str, object]] = []
        for move in member.moves:
            if not move.is_known:
                if move.current_pp:
                    raise RedTrainerPartyError("empty move has nonzero PP")
                continue
            ref = pokemon_red_move_ref(move.move_id)
            mechanics = RED_BATTLE_CATALOG.resolve_move(ref)
            if move.current_pp > 63:
                raise RedTrainerPartyError("ordinary move PP exceeds its observed range")
            if mechanics.effect_flags & {"self_destruct", "fixed_damage", "ohko"}:
                continue
            moves.append({"move_ref": ref, "pp": move.current_pp})
        members.append(
            {
                "species_ref": pokemon_red_species_ref(member.species_id),
                "level": member.level,
                "hp": member.hp,
                "max_hp": member.max_hp,
                "status": None if member.status is StatusCondition.HEALTHY else member.status.value,
                "moves": moves,
            }
        )
    profiles = project_party_matchups(
        {
            "features": {
                "party": {"members": members},
                "battle": {
                    "opponent_species_ref": pokemon_red_species_ref(opponent_species),
                    "opponent_level": opponent_level,
                },
            }
        },
        RED_BATTLE_CATALOG,
    )
    return tuple(
        sorted(
            (
                profile
                for profile in profiles
                if profile.hp_ratio > 0
                and profile.hp_ratio >= minimum_hp_ratio
                and (allow_status or not profile.has_status)
                and profile.level_margin >= -maximum_level_deficit / 100
                and profile.offensive_power > 0
            ),
            key=PartyMatchupProfile.switch_rank,
            reverse=True,
        )
    )


@dataclass(frozen=True, slots=True)
class RedTrainerPartyPlan:
    party: PartyObservation
    quote: TrainerPartyQuote
    matchups: tuple[tuple[PartyMatchupProfile, ...], ...]
    minimum_hp_ratio: float = 0.5
    allow_fainted_reserves: bool = False
    maximum_level_deficit: int = 5
    allow_status: bool = False
    allow_uncovered_later: bool = False

    forced_struggle_entry: bool = False
    underleveled_opening: bool = False

    @property
    def lead(self) -> RedCaptureLeadPlan:
        if self.forced_struggle_entry:
            first_living = next(m for m in self.party.members if m.hp > 0)
            return RedCaptureLeadPlan(first_living.slot - 1, self.party)
        return RedCaptureLeadPlan(self.matchups[0][0].party_slot - 1, self.party)

    def require_current(self, party: PartyObservation, quote: TrainerPartyQuote) -> None:
        """Recompute, so neither a stale roster nor a forged plan may swap."""
        if self != plan_trainer_party(
            party,
            quote,
            minimum_hp_ratio=self.minimum_hp_ratio,
            allow_fainted_reserves=self.allow_fainted_reserves,
            maximum_level_deficit=self.maximum_level_deficit,
            allow_status=self.allow_status,
            allow_uncovered_later=self.allow_uncovered_later,
            allow_forced_struggle_entry=self.forced_struggle_entry,
            allow_underleveled_opening=self.underleveled_opening,
        ):
            raise RedTrainerPartyError("trainer party, roster or preparation plan changed")

    def public_dict(self) -> dict[str, object]:
        return {
            "schema": "pokemon.red.trainer-party-preparation.v1",
            "authority": "native-forced-struggle-entry" if self.forced_struggle_entry else "deterministic-matchup-preparation",
            "opponent_count": len(self.matchups),
            "candidate_counts": [len(candidates) for candidates in self.matchups],
            "opening_party_slot": self.lead.target_index + 1,
            "preferred_party_slots": [candidates[0].party_slot if candidates else None for candidates in self.matchups],
            "requires_lead_swap": self.lead.requires_swap,
            "minimum_hp_ratio": self.minimum_hp_ratio,
            "allow_fainted_reserves": self.allow_fainted_reserves,
            "victory_predicted": False,
            "battle_execution_qualified": False,
            "training_examples": 0,
            **({"underleveled_opening": True} if self.underleveled_opening else {}),
            **({"uncovered_roster_positions": [i for i, candidates in enumerate(self.matchups, 1) if not candidates]}
               if self.allow_uncovered_later else {}),
            **(
                {"maximum_level_deficit": self.maximum_level_deficit}
                if self.maximum_level_deficit != 5
                else {}
            ),
            **({"allow_status": True, "status_cured": False} if self.allow_status else {}),
        }


def plan_trainer_party(
    party: PartyObservation,
    quote: TrainerPartyQuote,
    *,
    minimum_hp_ratio: float = 0.5,
    allow_fainted_reserves: bool = False,
    maximum_level_deficit: int = 5,
    allow_status: bool = False,
    allow_uncovered_later: bool = False,
    allow_forced_struggle_entry: bool = False,
    allow_underleveled_opening: bool = False,
) -> RedTrainerPartyPlan:
    """Require at least one observed matchup per quoted opponent, then plan the lead.

    Multiple opponents can share a candidate. This is *coverage*, not cumulative
    HP/PP sufficiency or a promise that switching during the battle is supported.
    """
    if not isinstance(quote, TrainerPartyQuote) or not 1 <= len(quote.party) <= 6:
        raise RedTrainerPartyError("trainer preparation requires a nonempty bounded roster")
    if type(allow_fainted_reserves) is not bool:
        raise RedTrainerPartyError("fainted-reserve allowance must be boolean")
    if (
        not isinstance(party, PartyObservation)
        or not party.members
        or (party.fainted_count and not allow_fainted_reserves)
    ):
        raise RedTrainerPartyError("trainer preparation requires a fully living party")
    matchups = tuple(
        trainer_matchup_candidates(
            party,
            opponent_species=member.internal_species,
            opponent_level=member.level,
            minimum_hp_ratio=minimum_hp_ratio,
            maximum_level_deficit=maximum_level_deficit,
            allow_status=allow_status,
        )
        for member in quote.party
    )
    if type(allow_underleveled_opening) is not bool or (
        allow_underleveled_opening and not (allow_uncovered_later and allow_fainted_reserves)
    ):
        raise RedTrainerPartyError("underleveled opening requires partial coverage and fainted reserves")
    underleveled_opening = False
    if (allow_underleveled_opening and not matchups[0] and party.fainted_count):
        opening = quote.party[0]
        candidates = trainer_matchup_candidates(
            party, opponent_species=opening.internal_species, opponent_level=opening.level,
            minimum_hp_ratio=minimum_hp_ratio, maximum_level_deficit=100, allow_status=allow_status,
        )
        if candidates:
            # Keep a real damaging move and every other screen. The locked
            # party may legally fight despite the reserve's level disadvantage.
            matchups = (candidates, *matchups[1:])
            underleveled_opening = True
    uncovered = tuple(index + 1 for index, candidates in enumerate(matchups) if not candidates)
    if type(allow_uncovered_later) is not bool:
        raise RedTrainerPartyError("uncovered-later-matchup allowance must be boolean")
    if type(allow_forced_struggle_entry) is not bool:
        raise RedTrainerPartyError("forced Struggle entry requires a boolean")
    living = tuple(member for member in party.members if member.hp > 0)
    forced_struggle = bool(
        allow_forced_struggle_entry and allow_uncovered_later and allow_fainted_reserves
        and living and not any(matchups)
        and all(any(move.is_known for move in member.moves)
                and all(move.current_pp == 0 for move in member.moves) for member in living)
    )
    if uncovered and (not allow_uncovered_later or not matchups[0]) and not forced_struggle:
        raise RedTrainerPartyError(
            f"no qualified offensive matchup for roster positions {uncovered}"
        )
    return RedTrainerPartyPlan(
        party,
        quote,
        matchups,
        minimum_hp_ratio,
        allow_fainted_reserves,
        maximum_level_deficit,
        allow_status,
        allow_uncovered_later,
        forced_struggle,
        underleveled_opening,
    )


from contextlib import contextmanager
from contextvars import ContextVar

_timed_league_lead = ContextVar("timed_league_lead", default=None)


@contextmanager
def timed_league_lead_scope(memory, record, *, completed=()):
    token = _timed_league_lead.set((memory, record, frozenset(completed)))
    try:
        yield
    finally:
        _timed_league_lead.reset(token)


def _timed_opening_lead(runtime, plan, current_quote):
    lead = plan.lead
    scope = _timed_league_lead.get()
    if scope is None or scope[0].reviewed_league_lead or plan.forced_struggle_entry:
        return lead
    from .red_player_league_options import LEAGUE_PLAYER_TARGETS

    owner = getattr(runtime, "league_story_battle_controller", None)
    if owner is None or owner.contract.objective_id != LEAGUE_PLAYER_TARGETS[-1].objective_id:
        return lead
    if owner.contract.objective_id in scope[2]:
        return lead
    trainer, _, roster = owner.contract.trainer_identity
    if (trainer, roster) != (current_quote.opponent_id, current_quote.trainer_set):
        return lead
    # The current native roster plan has already verified each distinct matchup.
    slots = tuple(dict.fromkeys(row.party_slot for row in plan.matchups[0]))
    first = lead.target_index + 1
    if len(slots) < 2:
        return lead
    alternate = 1 if first != 1 and 1 in slots else next(slot for slot in slots if slot != first)
    memory, record, _ = scope
    record(dict(ordinary_slot=first, selected_slot=alternate, eligible_slots=list(slots),
                native_objective=owner.contract.objective_id))
    memory.record_league_lead_review()
    return RedCaptureLeadPlan(alternate - 1, plan.party)


def prepare_trainer_lead(
    runtime: RedGoalContextRuntime,
    actions: CountingExecutor,
    plan: RedTrainerPartyPlan,
    *,
    current_quote: TrainerPartyQuote,
) -> bool:
    """Execute only the opening field swap; no battle, healing or route input."""
    from .red_capture_preparation import prepare_observed_lead

    if not isinstance(plan, RedTrainerPartyPlan):
        raise TypeError("plan must be a RedTrainerPartyPlan")
    plan.require_current(runtime.adapter.observe().party, current_quote)
    return prepare_observed_lead(
        runtime,
        actions,
        _timed_opening_lead(runtime, plan, current_quote),
        label="cartridge-roster matchup lead",
    )
