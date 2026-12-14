"""Public-information tactical comparator for Red trainer battles.

The estimate charges a turn for switching and accounts for usable attacking PP.
It makes no claim about unseen enemy attacks, future RNG, or exact damage.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import ceil

from .battle_actions import BattleAction, BattleActionKind
from .battle_semantics import BattleFeatureBatch, BattleFeatureProjector, BattleMechanicsCatalog
from .red_trainer_practice_features import project_trainer_move_features
from .red_trainer_proposed_control import estimated_finishing_features


@dataclass(frozen=True, slots=True)
class AttackQuote:
    slot: int
    pp: int
    expected_foe_hp_fraction: float


@dataclass(frozen=True, slots=True)
class TacticalChoice:
    action: BattleAction
    hp: int
    hp_ratio: float
    type_exposure: float
    estimated_turns: int | None
    best_attack_fraction: float

    def public_dict(self) -> dict[str, object]:
        return dict(
            action=self.action.public_dict(),
            hp=self.hp,
            hp_ratio=self.hp_ratio,
            opponent_stab_type_exposure=self.type_exposure,
            estimated_turns_to_finish=self.estimated_turns,
            best_attack_fraction=self.best_attack_fraction,
        )


def _attack_quotes(
    observation: Mapping[str, object],
    catalog: BattleMechanicsCatalog,
    base: BattleFeatureBatch,
    slots: tuple[int, ...],
) -> tuple[AttackQuote, ...]:
    if not slots:
        return ()
    shapes = project_trainer_move_features(observation, base)
    moves = observation["features"]["party"]["lead"]["moves"]
    by_slot = {move["slot_index"] + 1: move for move in moves}
    result = []
    for slot in slots:
        i = shapes.candidate_slots.index(slot)
        if not base.legal_mask[i]:
            continue
        supported, fraction, _ = estimated_finishing_features(
            observation, shapes.candidate_vectors[i]
        )
        move = by_slot[slot]
        accuracy = catalog.resolve_move(move["move_ref"]).accuracy
        damage = 4 * fraction * accuracy
        if supported and damage > 0 and move["pp"] > 0:
            result.append(AttackQuote(slot, move["pp"], damage))
    return tuple(result)


def _turns(attacks: tuple[AttackQuote, ...], first: AttackQuote | None = None) -> int | None:
    available = sorted(attacks, key=lambda attack: -attack.expected_foe_hp_fraction)
    outstanding = 1.0 - first.expected_foe_hp_fraction if first else 1.0
    spent = 1 if first else 0
    if outstanding <= 0:
        return spent
    for attack in available:
        count = attack.pp - int(first is not None and attack.slot == first.slot)
        need = ceil(outstanding / attack.expected_foe_hp_fraction)
        if need <= count:
            return spent + need
        outstanding -= count * attack.expected_foe_hp_fraction
        spent += count
    return None


def _reserve_observation(observation: Mapping[str, object], slot: int) -> dict:
    features = observation["features"]
    party = features["party"]
    battle = features["battle"]
    # The incoming Pokémon has its own visible stats and PP. The current
    # Pokémon's temporary attack, accuracy and Disable state do not transfer.
    return {
        **observation,
        "features": {
            **features,
            "party": {**party, "lead": party["members"][slot - 1], "active_index": slot - 1},
            "battle": {
                **battle,
                "player_attack_stage": 0,
                "player_special_stage": 0,
                "player_accuracy_stage": 0,
                "player_disabled_move_slot": None,
            },
        },
    }


def rank_tactical_choices(
    observation: Mapping[str, object],
    base: BattleFeatureBatch,
    catalog: BattleMechanicsCatalog,
    *,
    move_slots: tuple[int, ...],
    switch_slots: tuple[int, ...],
) -> tuple[TacticalChoice, ...]:
    """Rank the supplied legal choices by estimated PP-limited finish time."""
    features = observation["features"]
    party = features["party"]
    foe_types = catalog.resolve_species(features["battle"]["opponent_species_ref"]).types

    def quote(action, member, attacks, first=None):
        types = catalog.resolve_species(member["species_ref"]).types
        exposure = max(catalog.type_effectiveness(kind, types) for kind in foe_types)
        turns = _turns(attacks, first)
        if turns is not None and action.kind is BattleActionKind.SWITCH:
            turns += 1
        fraction = (
            first.expected_foe_hp_fraction if first
            else max(attack.expected_foe_hp_fraction for attack in attacks)
        )
        return TacticalChoice(action, member["hp"], member["hp_ratio"], exposure, turns, fraction)

    active = _attack_quotes(observation, catalog, base, move_slots)
    options = [quote(BattleAction.move(attack.slot), party["lead"], active, attack) for attack in active]
    projector = BattleFeatureProjector(catalog)
    for slot in switch_slots:
        member = party["members"][slot - 1]
        if slot - 1 == party["active_index"] or member["hp"] <= 0:
            continue
        projected = _reserve_observation(observation, slot)
        choices = projector.project(projected)
        slots = tuple(i + 1 for i, legal in zip(choices.slot_indices, choices.legal_mask, strict=True) if legal)
        attacks = _attack_quotes(projected, catalog, choices, slots)
        if attacks:
            options.append(quote(BattleAction.switch(slot), member, attacks))

    def ordering(value: TacticalChoice):
        return (
            value.estimated_turns is None,
            value.estimated_turns or 0,
            value.action.kind is BattleActionKind.SWITCH,
            value.type_exposure,
            -value.hp_ratio,
            -value.best_attack_fraction,
        )

    return tuple(sorted(options, key=ordering))


def tactical_prompt_switch_slots(
    observation: Mapping[str, object],
    catalog: BattleMechanicsCatalog,
    *,
    legal_party_slots: tuple[int, ...],
) -> tuple[tuple[int, ...], dict[str, object] | None]:
    """Screen fragile, slower reserves when declining an optional switch is legal."""
    if not legal_party_slots:
        return legal_party_slots, None
    features = observation["features"]
    lead = features["party"]["lead"]
    battle = features["battle"]
    if (
        lead["hp_ratio"] < 0.5
        or lead.get("status") is not None
        or (battle.get("status_context") or {}).get("player_confused") is True
        or battle.get("player_disabled_move_slot") is not None
        or battle.get("opponent_using_trapping_move") is not False
        or not battle.get("opponent_hp")
    ):
        return legal_party_slots, None

    # The optional prompt itself offers no attack button. Quote the ordinary
    # move menu it will lead to after a native decline.
    projected = {**observation, "features": {**features, "menu": {"kind": "battle_main"}}}
    base = BattleFeatureProjector(catalog).project(projected)
    moves = tuple(slot + 1 for slot, valid in zip(base.slot_indices, base.legal_mask, strict=True) if valid)
    quotes = rank_tactical_choices(projected, base, catalog, move_slots=moves, switch_slots=legal_party_slots)
    stay = next((q for q in quotes if q.action.kind is BattleActionKind.SELECT_MOVE), None)
    if stay is None or stay.estimated_turns is None or stay.estimated_turns > 3:
        return legal_party_slots, None
    removed = tuple(
        q for q in quotes
        if q.action.kind is BattleActionKind.SWITCH
        and q.type_exposure > 0
        and 2 * q.hp < stay.hp
        and (q.estimated_turns is None or q.estimated_turns > stay.estimated_turns + 1)
    )
    if not removed:
        return legal_party_slots, None
    declined = {q.action.party_slot for q in removed}
    kept = tuple(slot for slot in legal_party_slots if slot not in declined)
    return kept, {
        "schema": "pokemon.red.experimental-optional-switch-comparison.v1",
        "staying_quote": stay.public_dict(),
        "removed_switch_quotes": [q.public_dict() for q in removed],
        "supplied_comparison": True,
    }


def tactical_stay_offer(
    observation: Mapping[str, object],
    base: BattleFeatureBatch,
    catalog: BattleMechanicsCatalog,
    *,
    move_slots: tuple[int, ...],
    switch_slot: int,
    proposed_move_slot: int | None,
) -> tuple[BattleAction, dict[str, object]] | None:
    """Reject a slower, more exposed voluntary replacement on a clear healthy turn.

    This experimental comparator has no authority over mandatory switches,
    resource treatment, or uncertain forecasts. It preserves the model's own
    attacking proposal whenever the comparison supports it.
    """
    features = observation["features"]
    lead = features["party"]["lead"]
    battle = features["battle"]
    context = battle.get("status_context") or {}
    if (
        lead.get("status") is not None
        or lead["hp_ratio"] < 0.5
        or context.get("player_confused") is not False
        or battle.get("player_disabled_move_slot") is not None
        or battle.get("opponent_using_trapping_move") is True
        or proposed_move_slot not in move_slots
    ):
        return None
    choices = rank_tactical_choices(
        observation, base, catalog, move_slots=move_slots, switch_slots=(switch_slot,)
    )
    incumbent = BattleAction.switch(switch_slot)
    proposed = BattleAction.move(proposed_move_slot)
    stay = next((x for x in choices if x.action == proposed), None)
    switch = next((x for x in choices if x.action == incumbent), None)
    if stay is None or switch is None or stay.estimated_turns is None:
        return None
    if (
        switch.estimated_turns is not None
        and switch.estimated_turns <= stay.estimated_turns
    ) or switch.hp >= stay.hp or switch.type_exposure < stay.type_exposure:
        return None
    return proposed, {
        "schema": "pokemon.red.experimental-tactical-stay.v1",
        "ordinary": incumbent.public_dict(),
        "executed": proposed.public_dict(),
        "stay": stay.public_dict(),
        "switch": switch.public_dict(),
        "supplied_comparison": True,
    }

def shorter_attack_choices(observation, base, catalog, legal_moves):
    """Compare ordinary attacks using the existing PP-limited turn estimate."""
    features = observation["features"]
    battle, lead = features["battle"], features["party"]["lead"]
    context = battle.get("status_context") or {}
    if (
        len(legal_moves) < 2
        or battle.get("kind") != "trainer"
        or not battle.get("opponent_hp")
        or lead.get("status") is not None
        or context.get("player_confused") is not False
        or battle.get("player_disabled_move_slot") is not None
        or battle.get("opponent_using_trapping_move") is not False
    ):
        return legal_moves, ()

    foe = catalog.resolve_species(battle["opponent_species_ref"])
    moves = {row["slot_index"] + 1: catalog.resolve_move(row["move_ref"]) for row in lead["moves"]}
    quotes = rank_tactical_choices(observation, base, catalog, move_slots=legal_moves, switch_slots=())
    ordinary = {
        quote.action.move_slot: quote
        for quote in quotes
        if quote.estimated_turns is not None
        and moves[quote.action.move_slot].power > 0
        and not moves[quote.action.move_slot].effect_flags & {"charge", "fixed_damage", "ohko", "counter"}
    }

    removed = []
    for slot, quote in ordinary.items():
        current = moves[slot]
        if not 0 < catalog.type_effectiveness(current.type_name, foe.types) < 1:
            continue
        for other_slot, other in ordinary.items():
            better = moves[other_slot]
            if (
                catalog.type_effectiveness(better.type_name, foe.types) >= 1
                and better.accuracy >= max(0.9, current.accuracy)
                and other.estimated_turns < quote.estimated_turns
                and other.best_attack_fraction >= 1.75 * quote.best_attack_fraction
            ):
                removed.append(slot)
                break
    return tuple(slot for slot in legal_moves if slot not in removed), tuple(removed)
