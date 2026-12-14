"""Public tactical baseline for native trainer-battle comparisons."""

from __future__ import annotations

from collections.abc import Mapping

from .battle_actions import BattleAction
from .red_battle_catalog import PokemonRedBattleCatalog
from .red_battle_scenario import PreparedRedBattleScenario
from .red_trainer_tactics import rank_tactical_choices


def living_reserve_slots(observation: Mapping[str, object]) -> tuple[int, ...]:
    features = observation.get("features")
    party = features.get("party") if isinstance(features, Mapping) else None
    members = party.get("members") if isinstance(party, Mapping) else None
    active = party.get("active_index") if isinstance(party, Mapping) else None
    if not isinstance(members, list) or type(active) is not int:
        raise ValueError("trainer baseline has no observable switch target")
    slots = []
    for member in members:
        if not isinstance(member, Mapping):
            continue
        index, hp = member.get("party_index"), member.get("hp")
        if type(index) is int and type(hp) is int and index != active and hp > 0:
            slots.append(index + 1)
    return tuple(slots)


def first_living_switch(observation: Mapping[str, object]) -> int:
    slots = living_reserve_slots(observation)
    if not slots:
        raise ValueError("trainer baseline has no living switch target")
    return slots[0]


class RedTrainerTacticalBaseline:
    """Choose from public damage and PP quotes at ordinary native prompts."""

    policy_id = "public-tactical-first-legal-forced"

    def __init__(self):
        self.catalog = PokemonRedBattleCatalog()
        self.last_decision_diagnostics: dict[str, object] = {}

    def choose_main(
        self, observation: Mapping[str, object], prepared: PreparedRedBattleScenario
    ) -> BattleAction:
        legal = tuple(
            slot + 1
            for slot, supported in zip(
                prepared.features.slot_indices, prepared.supported_candidate_mask, strict=True
            )
            if supported
        )
        candidates = rank_tactical_choices(
            observation,
            prepared.features,
            self.catalog,
            move_slots=legal,
            switch_slots=(() if _starter_only.starter_only_enabled() else living_reserve_slots(observation)),
        )
        if candidates:
            self.last_decision_diagnostics = {
                "control_rule": "public_tactical_baseline",
                "tactical_quotes": [item.public_dict() for item in candidates],
            }
            return candidates[0].action
        if legal:
            self.last_decision_diagnostics = {"control_rule": "first_legal_attack"}
            return BattleAction.move(legal[0])
        if _starter_only.starter_only_enabled():
            raise _starter_only.StarterOnlyBoundaryError("starter has no supported ordinary tactical attack")
        self.last_decision_diagnostics = {"control_rule": "forced_switch_no_attack_pp"}
        return BattleAction.switch(first_living_switch(observation))

    def choose_switch(self, _observation, legal_party_slots, *, forced, may_decline):
        if _starter_only.starter_only_enabled():
            result = _starter_only.decline_or_refuse_replacement(
                _observation, legal_party_slots, forced=forced, may_decline=may_decline,
            )
            self.last_decision_diagnostics = {"control_rule": "declared_starter_only_decline"}
            return result
        if forced:
            self.last_decision_diagnostics = {"control_rule": "first_legal_forced"}
            return legal_party_slots[0]
        if not may_decline:
            raise ValueError("tactical baseline received an unbound replacement prompt")
        self.last_decision_diagnostics = {"control_rule": "decline_optional"}
        return None


from . import starter_only_runtime as _starter_only
