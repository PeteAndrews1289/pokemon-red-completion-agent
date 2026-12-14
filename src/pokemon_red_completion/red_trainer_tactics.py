"""Public-information tactical comparator for Red trainer battles.

The estimate charges a turn for switching and accounts for usable attacking PP.
It makes no claim about unseen enemy attacks, future RNG, or exact damage.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from itertools import accumulate
from dataclasses import dataclass

from .battle_actions import BattleAction, BattleActionKind
from .battle_semantics import BattleFeatureBatch, BattleFeatureProjector, BattleMechanicsCatalog
from .red_trainer_practice_features import MOVE_FEATURE_NAMES, project_trainer_move_features
from .red_trainer_proposed_control import estimated_finishing_features


@dataclass(frozen=True, slots=True)
class AttackQuote:
    slot: int
    pp: int
    expected_foe_hp_fraction: float
    turns: int


@dataclass(frozen=True, slots=True)
class TacticalChoice:
    action: BattleAction
    hp: int
    hp_ratio: float
    type_exposure: float
    estimated_turns: int | None
    best_attack_fraction: float
    first_action_pp: int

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
        move = by_slot[slot]
        mechanics = catalog.resolve_move(move["move_ref"])
        vector = shapes.candidate_vectors[i]
        turns = 2 if "charge" in mechanics.effect_flags else 1
        if turns == 2:
            # The marginal hit uses the ordinary damage estimate. The skipped
            # charge flag is still represented in the predicted native turn cost.
            index = MOVE_FEATURE_NAMES.index("move.effect.charge")
            vector = (*vector[:index], 0.0, *vector[index + 1:])
        supported, fraction, _ = estimated_finishing_features(observation, vector)
        accuracy = mechanics.accuracy
        damage = 4 * fraction * accuracy
        if supported and damage > 0 and move["pp"] > 0:
            result.append(AttackQuote(slot, move["pp"], damage, turns))
    return tuple(result)


def _turns(attacks: tuple[AttackQuote, ...], first: AttackQuote | None = None) -> int | None:
    outstanding = 1.0 - first.expected_foe_hp_fraction if first else 1.0
    spent = first.turns if first else 0
    if outstanding <= 0:
        return spent
    by_length: dict[int, list[float]] = {1: [], 2: []}
    for attack in attacks:
        remaining = attack.pp - int(first is not None and attack.slot == first.slot)
        by_length[attack.turns].extend([attack.expected_foe_hp_fraction] * remaining)
    single_turn = [0.0, *accumulate(sorted(by_length[1], reverse=True))]
    two_turn = [0.0, *accumulate(sorted(by_length[2], reverse=True))]
    costs = []
    for count, damage in enumerate(two_turn):
        direct_turns = bisect_left(single_turn, outstanding - damage - 1e-12)
        if direct_turns < len(single_turn):
            costs.append(spent + 2 * count + direct_turns)
    return min(costs, default=None)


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
        return TacticalChoice(action, member["hp"], member["hp_ratio"], exposure, turns, fraction, first.pp if first else 0)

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
            -value.first_action_pp,
            -value.best_attack_fraction,
        )

    return tuple(sorted(options, key=ordering))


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
