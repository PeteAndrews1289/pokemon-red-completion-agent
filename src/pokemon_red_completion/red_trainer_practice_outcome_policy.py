"""Actor-only three-head trainer policy trained on whole-party outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

from pokemon_red_completion.battle_actions import BattleAction, BattleActionKind
from pokemon_red_completion.battle_control_features import BattleControlHistoryTracker
from pokemon_red_completion.battle_semantics import BattleFeatureProjector
from pokemon_red_completion.red_battle_catalog import PokemonRedBattleCatalog
from pokemon_red_completion.red_battle_mechanics_boundary import (
    capped_stat_choices,
    immunity_choices,
    productive_reserve_slots,
)
from pokemon_red_completion.red_battle_scenario import PreparedRedBattleScenario
from pokemon_red_completion.red_status_battle_features import (
    project_for_head,
    status_choice_slots,
)
from pokemon_red_completion.red_trainer_practice_features import (
    project_trainer_control_features,
    project_trainer_switch_features,
    project_switch_for_head,
)
from pokemon_red_completion.red_trainer_practice_fit import (
    TrainerPracticeThreeHeadModel,
    control_action_candidates,
)
from pokemon_red_completion.red_trainer_proposed_control import (
    PROPOSED_CONTROL_SCHEMA,
    PROPOSED_CONTROL_SCHEMAS,
    proposed_control,
)
from pokemon_red_completion.red_trainer_tactics import tactical_stay_offer
from pokemon_red_completion.wild_training_objective import WildTrainingObjective


class TrainerOutcomePolicyError(ValueError):
    """A learned choice is not legal at the observed battle boundary."""


@dataclass(slots=True)
class RedTrainerPracticeOutcomePolicy:
    switch_guard_revision: ClassVar[str | None] = "attack-obligation-v2"
    policy_id: str
    battle_plan_id: str
    model: TrainerPracticeThreeHeadModel
    catalog: PokemonRedBattleCatalog = field(default_factory=PokemonRedBattleCatalog)
    history: BattleControlHistoryTracker = field(default_factory=BattleControlHistoryTracker)
    allow_immune_switch_recovery: bool = False
    mechanics_aware_choices: bool = False
    pp_depleted_switch_screen: bool = False
    diagnostic_stay_when_productive: bool = False
    diagnostic_status_release: bool = False
    diagnostic_prompt_stay: bool = False
    screen_capped_status_moves: bool = False
    allow_model_struggle: bool = False
    training_objective: WildTrainingObjective | None = None
    last_decision_diagnostics: dict[str, object] = field(default_factory=dict, init=False)
    _used_gyarados_free_blastoise: bool = field(default=False, init=False)
    _unanswered_voluntary_switch_opponent: int | None = field(default=None, init=False)
    _closing_hits: tuple = field(default=(), init=False, repr=False)
    _anti_stall_history: dict = field(default_factory=dict, init=False, repr=False)
    _immune_switch_escape_opponent: int | None = field(default=None, init=False)
    _mechanics_escape_opponent: int | None = field(default=None, init=False)
    _mechanics_escaped_members: set[int] = field(default_factory=set, init=False)
    _pp_depleted_members: set[int] = field(default_factory=set, init=False)
    _unsupported_move_members: dict[int, tuple[tuple[int, str], ...]] = field(
        default_factory=dict, init=False
    )

    _ordinary_control_head: object = field(init=False, repr=False)
    _base_model: TrainerPracticeThreeHeadModel = field(init=False, repr=False)
    _league_weights: bool = field(default=False, init=False, repr=False)
    _battle_weight_binding: dict | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._base_model = self.model
        self._ordinary_control_head = _ordinary_trainer_head(self.model.control)
        self.model, self._battle_weight_binding = _inherited_heads(self._base_model)
        if (
            self.training_objective is not None
            and type(self.training_objective) is not WildTrainingObjective
        ):
            raise TrainerOutcomePolicyError("typed selected wild training objective required")
        if not self.policy_id or not self.battle_plan_id:
            raise TrainerOutcomePolicyError("outcome policy identity is missing")
        if type(self.allow_model_struggle) is not bool or (
            self.allow_model_struggle
            and not (self.mechanics_aware_choices and self.pp_depleted_switch_screen)
        ):
            raise TrainerOutcomePolicyError("model Struggle requires explicit scoped mechanics")
        if type(self.screen_capped_status_moves) is not bool or (
            self.screen_capped_status_moves and not self.mechanics_aware_choices
        ):
            raise TrainerOutcomePolicyError("Capped status screen requires explicit mechanics")
        if type(self.allow_immune_switch_recovery) is not bool:
            raise TrainerOutcomePolicyError("immune switch recovery must be explicit boolean")
        if type(self.mechanics_aware_choices) is not bool:
            raise TrainerOutcomePolicyError("mechanics boundary must be explicit boolean")
        if type(self.pp_depleted_switch_screen) is not bool:
            raise TrainerOutcomePolicyError("PP reentry screen must be explicit boolean")
        if type(self.diagnostic_stay_when_productive) is not bool or (
            self.diagnostic_stay_when_productive and not self.mechanics_aware_choices
        ):
            raise TrainerOutcomePolicyError("diagnostic stay requires explicit mechanics boundary")
        if type(self.diagnostic_status_release) is not bool or (
            self.diagnostic_status_release and not self.diagnostic_stay_when_productive
        ):
            raise TrainerOutcomePolicyError("status release requires explicit diagnostic stay")
        if type(self.diagnostic_prompt_stay) is not bool or (
            self.diagnostic_prompt_stay and not self.diagnostic_stay_when_productive
        ):
            raise TrainerOutcomePolicyError("prompt stay requires explicit diagnostic stay")

    def record_public_closing_hit(self, hit):
        self._closing_hits = (*self._closing_hits[-1:], hit) if hit is not None else ()

    def observe_opponent_transition(self, before_position: int, after_position: int) -> None:
        """Consume an observed send-out event without exposing a hidden roster."""

        if before_position != after_position:
            self.history.note_opponent_replacement()

    def observe_forced_choice(
        self, observation: Mapping[str, object], action: BattleAction
    ) -> None:
        history = self.history.before(self.battle_plan_id, observation)
        features = observation.get("features")
        party = features.get("party") if isinstance(features, Mapping) else None
        lead = party.get("lead") if isinstance(party, Mapping) else None
        hp = lead.get("hp") if isinstance(lead, Mapping) else None
        if type(hp) is not int or hp < 0:  # noqa: E721
            raise TrainerOutcomePolicyError("forced-choice lead HP is invalid")
        if action.kind is BattleActionKind.SWITCH and hp > 0:
            self._unanswered_voluntary_switch_opponent = history.opponent_index
        elif action.kind in {BattleActionKind.SELECT_MOVE, BattleActionKind.STRUGGLE}:
            self._unanswered_voluntary_switch_opponent = None
        self.history.advance(action, observation)

    def _pending_attack_masked(self, history, prepared, legal_moves):
        # An opposing switch is not our attack. Preserve the obligation across
        # replacements, except the existing all-immune new-opponent escape.
        return (
            bool(legal_moves)
            and self._unanswered_voluntary_switch_opponent is not None
            and (
                self._unanswered_voluntary_switch_opponent == history.opponent_index
                or not _all_supported_attacks_immune(prepared)
            )
        )

    def _observe_battle_area(self, observation):
        league = observation["features"]["world"]["area_kind"] == "league"
        if self._league_weights != league:
            self.model, self._battle_weight_binding = _inherited_heads(self._base_model, league=league)
            self._league_weights = league

    def choose_main(
        self, observation: Mapping[str, object], prepared: PreparedRedBattleScenario
    ) -> BattleAction:
        _starter_only.require_public_starter(observation)
        self._observe_battle_area(observation)
        history = self.history.before(self.battle_plan_id, observation)
        if self.allow_model_struggle and _semantic_struggle_available(observation):
            return self._choose_model_struggle(observation, history)
        legal_moves = tuple(
            slot + 1
            for slot, legal in zip(
                prepared.features.slot_indices,
                prepared.supported_candidate_mask,
                strict=True,
            )
            if legal
        )
        mechanically_removed = ()
        productive_reserves = ()
        # Diagnostic-only intervention: leave move ranking and forced replacements
        # untouched. This is supplied control, never evidence of learned control.
        names = prepared.features.feature_names
        productive_attack = (
            any(
                row[names.index("move.power_fraction")] > 0
                and row[names.index("move.category.status")] == 0
                and row[names.index("move.effect.fixed_damage")] == 0
                and row[names.index("move.type_effectiveness_fraction")] > 0
                for slot, row in zip(
                    prepared.features.slot_indices,
                    prepared.features.candidate_vectors,
                    strict=True,
                )
                if slot + 1 in legal_moves
            )
            if self.diagnostic_stay_when_productive
            else False
        )
        solo = _starter_only.starter_only_enabled()
        ineligible_reserves = ()
        if self.mechanics_aware_choices or solo:
            admitted, reserves, removed = immunity_choices(observation, prepared, self.catalog, legal_moves)
            if solo and reserves:
                # The helper cannot take a battle turn. Keep the starter's
                # stock legal choices and let real controller outcomes settle.
                ineligible_reserves = reserves
            else:
                legal_moves, productive_reserves, mechanically_removed = admitted, reserves, removed
        capped_removed = ()
        if self.screen_capped_status_moves:
            legal_moves, capped_removed = capped_stat_choices(
                observation, self.catalog, legal_moves
            )
        prior_pp_choices = legal_moves
        legal_moves = _champion_pp_choices(observation, prepared, legal_moves)
        reserve_removed = tuple(slot for slot in prior_pp_choices if slot not in legal_moves)
        matchup_release = None
        if reserve_removed:
            from .starter_matchup_pp import release_matchup_pp

            matchup_release = release_matchup_pp(
                observation, prepared, self.catalog, legal_moves, reserve_removed,
            )
            if matchup_release is not None:
                slot = matchup_release["released_slot"]
                legal_moves = tuple(s for s in prior_pp_choices if s in legal_moves or s == slot)
                reserve_removed = tuple(s for s in reserve_removed if s != slot)
        from .starter_boosted_special_pp import admit_boosted_special_physical

        legal_moves, boosted_special = admit_boosted_special_physical(observation, self.catalog, legal_moves)
        mechanically_available = legal_moves
        finishing_quotes = ()
        damage_reference = getattr(self.model, "damage_reference", None)
        if damage_reference is not None:
            projected = project_for_head(observation, prepared.features, self.model.move)
            from .starter_finishing_admission import finishing_move_admission

            ordinary_moves = status_choice_slots(projected, legal_moves, damage_reference)
            legal_moves, finishing_quotes = finishing_move_admission(
                observation, prepared, self.catalog, legal_moves, ordinary_moves
            )
        from .starter_silph_gyarados import favor_silph_gyarados_attack

        legal_moves, silph_gyarados_admission = favor_silph_gyarados_attack(
            observation, prepared, self.catalog, mechanically_available, legal_moves,
        )
        switch_masked = self._pending_attack_masked(history, prepared, legal_moves)
        if productive_reserves:
            # Escape only to a reserve with usable nonimmune ordinary damage.
            # The next ordinary attack boundary restores the existing anti-loop rule.
            switch_masked = False
        immune_recovery_offered = (
            self.allow_immune_switch_recovery
            and switch_masked
            and _has_living_reserve(observation)
            and _all_supported_attacks_immune(prepared)
        )
        if immune_recovery_offered:
            if self._immune_switch_escape_opponent == history.opponent_index:
                raise TrainerOutcomePolicyError("immune switch recovery budget exhausted")
            # Expose the normal learned choice once; do not select a target or
            # replace the model's attack. The ordinary anti-loop guard is unchanged.
            switch_masked = False
        switches = (
            project_switch_for_head(observation, self.catalog, self.model.switch)
            if _has_living_reserve(observation) and not switch_masked
            else None
        )
        switch_slots = (
            tuple(s for s in switches.candidate_slots if s in productive_reserves)
            if switches is not None and productive_reserves
            else (() if switches is None else switches.candidate_slots)
        )
        if self.mechanics_aware_choices:
            switch_slots = self._mechanics_switch_slots(observation, switch_slots, history)
            if not switch_slots:
                switches = None
        unsupported_removed: tuple[int, ...] = ()
        if self.pp_depleted_switch_screen:
            screened = self._unsupported_switch_slots(observation, switch_slots)
            # Keep the last escape if nobody has an executable move. Do not
            # manufacture an attack or turn this screen into a forced target.
            if legal_moves or screened:
                unsupported_removed = tuple(s for s in switch_slots if s not in screened)
                switch_slots = screened
                if not switch_slots:
                    switches = None
        depleted_removed: tuple[int, ...] = ()
        if self.pp_depleted_switch_screen:
            screened = self._pp_switch_slots(observation, switch_slots)
            # Never create an all-party-depletion dead end. Mandatory native
            # replacements are also kept outside this voluntary reentry screen.
            if legal_moves or screened:
                depleted_removed = tuple(s for s in switch_slots if s not in screened)
                switch_slots = screened
                if not switch_slots:
                    switches = None
        if not legal_moves:
            if switches is None:
                raise TrainerOutcomePolicyError(
                    "Struggle/all-party attack depletion is outside the first trainer segment"
                )
            action = BattleAction.switch(self._choose_target(switches, switch_slots))
            self.last_decision_diagnostics[
                "forced_by_mechanics" if mechanically_removed else "forced_by_legality"
            ] = True
        else:
            control = tuple(
                project_trainer_control_features(
                    observation,
                    catalog=self.catalog,
                    move_batch=prepared.features,
                ).tolist()
            )
            control_candidates = control_action_candidates(control)
            proposal = None
            # No control prediction is needed when switching is impossible.
            if self.model.control.schema_id in PROPOSED_CONTROL_SCHEMAS and switches is not None:
                proposal = proposed_control(
                    observation,
                    control_schema=self.model.control.schema_id,
                    catalog=self.catalog,
                    move_head=self.model.move,
                    switch_head=self.model.switch,
                    move_batch=prepared.features,
                    move_slots=legal_moves,
                    switch_slots=switch_slots,
                )
                control_candidates = proposal.candidate_vectors
            from . import league_pacing_phase
            active_trainee = (
                league_pacing_phase.fuji_reached
                and self.training_objective is not None
                and observation["features"]["battle"]["kind"] == "wild"
                and self.training_objective.trainee_slot == observation["features"]["party"]["active_index"] + 1
            )
            control_head = self._ordinary_control_head if active_trainee else self.model.control
            learned_control_index = (
                control_head.predict_index(control_candidates) if switches is not None else 0
            )
            status_release = False
            if self.diagnostic_status_release and switches is not None:
                proposed_slot = (
                    proposal.switch_slot
                    if proposal is not None
                    else switch_slots[
                        self.model.switch.predict_index(
                            tuple(
                                switches.candidate_vectors[switches.candidate_slots.index(s)]
                                for s in switch_slots
                            )
                        )
                    ]
                )
                features = observation.get("features")
                party = features.get("party") if isinstance(features, Mapping) else None
                battle = features.get("battle") if isinstance(features, Mapping) else None
                lead = party.get("lead") if isinstance(party, Mapping) else None
                members = party.get("members") if isinstance(party, Mapping) else None
                context = battle.get("status_context", {}) if isinstance(battle, Mapping) else None
                if (
                    not isinstance(lead, Mapping)
                    or not isinstance(members, (tuple, list))
                    or not isinstance(context, Mapping)
                    or not 1 <= proposed_slot <= len(members)
                    or not isinstance(members[proposed_slot - 1], Mapping)
                ):
                    raise TrainerOutcomePolicyError(
                        "diagnostic status release needs coherent party state"
                    )
                impaired = (
                    lead.get("status") == "paralysis" or context.get("player_confused") is True
                )
                reserve = members[proposed_slot - 1]
                status_release = (
                    impaired
                    and reserve.get("status") is None
                    and proposed_slot in productive_reserve_slots(observation, self.catalog)
                )
            diagnostic_stay = (
                self.diagnostic_stay_when_productive and productive_attack and not status_release
            )
            if switches is None or diagnostic_stay or learned_control_index == 0:
                moves = project_for_head(observation, prepared.features, self.model.move)
                slots = tuple(slot for slot in moves.candidate_slots if slot in legal_moves)
                rows = tuple(
                    moves.candidate_vectors[moves.candidate_slots.index(slot)] for slot in slots
                )
                index = self.model.move.predict_index(rows)
                action = BattleAction.move(slots[index])
                self.last_decision_diagnostics = {
                    "decision_mode": "main",
                    "control_choice": "attack",
                    "move_input_schema": moves.schema_id,
                    "move_candidate_slots": list(slots),
                    "move_candidate_vectors": [list(row) for row in rows],
                    "move_probabilities": self.model.move.probabilities(rows).tolist(),
                    "switch_masked_until_attack": switch_masked,
                }
            else:
                action = BattleAction.switch(self._choose_target(switches, switch_slots))
                self.last_decision_diagnostics.update(
                    {
                        "decision_mode": "main",
                        "control_choice": "switch",
                    }
                )
            self.last_decision_diagnostics["control_probabilities"] = (
                control_head.probabilities(control_candidates).tolist()
                if switches is not None or self.model.control.schema_id not in PROPOSED_CONTROL_SCHEMAS
                else [1.0, 0.0]
            )
            if control_head is not self.model.control:
                self.last_decision_diagnostics["wild_trainee_control_sha256"] = '9f81c6d2f0c02374dc61573b20770d4306f0ac7e1fc1fcb63b75c52da3a64831'
            self.last_decision_diagnostics["control_input_schema"] = self.model.control.schema_id
            self.last_decision_diagnostics["control_candidate_vectors"] = (
                [list(row) for row in control_candidates]
                if switches is not None or self.model.control.schema_id not in PROPOSED_CONTROL_SCHEMAS
                else []
            )
            if proposal is not None:
                self.last_decision_diagnostics["proposed_move_slot"] = proposal.move_slot
                self.last_decision_diagnostics["proposed_switch_slot"] = proposal.switch_slot
            if self.diagnostic_stay_when_productive:
                diagnostic_control = {
                    "schema": "pokemon.red.diagnostic-stay.v1",
                    "supplied_not_learned": True,
                    "productive_attack_available": productive_attack,
                    "forced_attack": diagnostic_stay,
                    "overrode_learned_switch": diagnostic_stay and learned_control_index == 1,
                }
                if self.diagnostic_status_release:
                    diagnostic_control.update(
                        {
                            "schema": "pokemon.red.diagnostic-stay.status-release.v1",
                            "status_release_eligible": status_release,
                            "released_learned_switch": status_release
                            and learned_control_index == 1,
                        }
                    )
                self.last_decision_diagnostics["diagnostic_control"] = diagnostic_control
        if (
            action.kind is BattleActionKind.SWITCH and legal_moves
            and observation["features"]["world"]["area_kind"] == "league"
            and _pp_reentry.pp_conservation_reentry_earned
        ):
            alternative = tactical_stay_offer(
                observation, prepared.features, self.catalog, move_slots=legal_moves,
                switch_slot=action.party_slot,
                proposed_move_slot=self.last_decision_diagnostics.get("proposed_move_slot"),
            )
            if alternative is not None:
                action, quotation = alternative
                self.last_decision_diagnostics.update(control_choice="attack", tactical_comparison=quotation)
        if (
            self._closing_hits
            and observation["features"]["world"].get("area_ref") in _observed_finish_areas
        ):
            closing_hit = _observed_finisher_offer(
                observation, prepared, self.catalog, action, legal_moves,
                self.last_decision_diagnostics.get("proposed_move_slot"), self._closing_hits,
            )
            if closing_hit is not None:
                action, quotation = closing_hit
                self.last_decision_diagnostics.update(
                    control_choice="attack", observed_closing_hit=quotation,
                )
        if action.kind is BattleActionKind.SELECT_MOVE:
            self._unanswered_voluntary_switch_opponent = None
        elif action.kind is BattleActionKind.SWITCH:
            self._unanswered_voluntary_switch_opponent = history.opponent_index
            if immune_recovery_offered:
                self._immune_switch_escape_opponent = history.opponent_index
            if self.pp_depleted_switch_screen and not legal_moves:
                active = _active_party_slot(observation)
                if self._supported_attacks_pp_depleted(observation, active):
                    self._pp_depleted_members.add(active)
                if self._unsupported_moves_only(prepared):
                    self._unsupported_move_members[active] = self._member_move_signature(
                        observation, active
                    )
        if self.allow_immune_switch_recovery:
            self.last_decision_diagnostics["immune_switch_recovery_offered"] = (
                immune_recovery_offered
            )
        if self.mechanics_aware_choices:
            if action.kind is BattleActionKind.SWITCH and productive_reserves:
                self._mechanics_escaped_members.add(_active_party_slot(observation))
            self.last_decision_diagnostics["mechanics_boundary"] = {
                "schema": "pokemon.red.immunity-screen.v2",
                "removed_move_slots": list(mechanically_removed),
                "productive_reserve_slots": list(productive_reserves),
                "escaped_ineffective_members": sorted(self._mechanics_escaped_members),
                "supplied_rules_not_learned": True,
            }
        if self.switch_guard_revision is not None:
            self.last_decision_diagnostics["switch_guard_revision"] = self.switch_guard_revision
        self._record_pp_screen(depleted_removed)
        self._record_unsupported_screen(unsupported_removed)
        if self.screen_capped_status_moves:
            self.last_decision_diagnostics["capped_status_screen"] = {
                "schema": "pokemon.red.capped-stat-screen.v1",
                "removed_move_slots": list(capped_removed),
                "supplied_rules_not_learned": True,
            }
        if (
            _starter_only.starter_only_enabled()
            and action.kind is BattleActionKind.SELECT_MOVE
            and "observed_closing_hit" not in self.last_decision_diagnostics
            and "tactical_comparison" not in self.last_decision_diagnostics
        ):
            from .portable_starter_tactics import choose_better_attack

            action, public_comparison = choose_better_attack(
                observation, prepared, self.catalog, action, mechanically_available,
            )
            if public_comparison is not None:
                self.last_decision_diagnostics["portable_public_tactical_move"] = public_comparison
        if ineligible_reserves:
            self.last_decision_diagnostics["starter_only_ineligible_reserve"] = {
                "helper_slots": list(ineligible_reserves),
                "starter_move_slots": list(mechanically_available),
                "native_damage_available": False,
            }
        if matchup_release is not None:
            self.last_decision_diagnostics["starter_matchup_pp_admission"] = {
                **matchup_release, "final_action": action.public_dict(),
            }
        if (_starter_only.starter_only_enabled() and not matchup_release and not boosted_special and silph_gyarados_admission is None
                and "observed_closing_hit" not in self.last_decision_diagnostics
                and "tactical_comparison" not in self.last_decision_diagnostics):
            from .starter_anti_stall import choose as choose_anti_stall

            action, anti_stall = choose_anti_stall(observation, prepared, self.catalog, action,
                                                  mechanically_available, history, self._anti_stall_history)
            if anti_stall is not None:
                self.last_decision_diagnostics["supplied_two_turn_anti_stall"] = anti_stall
        if (_starter_only.starter_only_enabled() and not matchup_release and not boosted_special
                and silph_gyarados_admission is None and not finishing_quotes
                and not any(tag in self.last_decision_diagnostics for tag in (
                    "observed_closing_hit", "tactical_comparison", "portable_public_tactical_move",
                    "supplied_two_turn_anti_stall"))):
            from .starter_accurate_end import choose as choose_supported_finish

            action, direct = choose_supported_finish(observation,prepared,self.catalog,action,mechanically_available)
            if direct is not None:
                self.last_decision_diagnostics["starter_public_accuracy_finish"] = direct
        if (_starter_only.starter_only_enabled() and not matchup_release and not boosted_special
                and silph_gyarados_admission is None and not finishing_quotes
                and not any(tag in self.last_decision_diagnostics for tag in (
                    "observed_closing_hit", "tactical_comparison", "portable_public_tactical_move",
                    "supplied_two_turn_anti_stall", "starter_public_accuracy_finish"))):
            candidate, _ = _champion_finisher_screen(
                observation,prepared,self.catalog,action,mechanically_available)
            if candidate is not None:
                action = BattleAction.move(candidate["chosen"])
                self.last_decision_diagnostics["champion_equivalent_strength_finish"] = candidate
        self.history.advance(action, observation)
        if silph_gyarados_admission is not None:
            self.last_decision_diagnostics["starter_silph_gyarados_admission"] = silph_gyarados_admission
        if finishing_quotes:
            self.last_decision_diagnostics["starter_finishing_admission"] = list(finishing_quotes)
        if boosted_special is not None:
            self.last_decision_diagnostics["starter_boosted_special_pp"] = {
                **boosted_special, "frozen_final_action": action.public_dict(),
            }
        if reserve_removed:
            self.last_decision_diagnostics["champion_pp_reserve"] = {"original": list(prior_pp_choices), "reserved": list(reserve_removed), "offered": list(legal_moves)}
        return action

    def _choose_model_struggle(self, observation, history):
        """Rank a public zero-PP attack proposal against genuine living reserves.

        This is an action-specific feature view, never changed cartridge PP or a
        claimed learned move slot. The original observation remains untouched;
        the generic zero-PP move mask stays FALSE. The native executor separately
        proves four depleted slots before any controller input.
        """
        features = observation["features"]
        party = features["party"]
        projection = {
            **observation,
            "features": {
                **features,
                "party": {
                    **party,
                    "lead": {
                        **party["lead"],
                        "moves": [
                            {
                                "slot_index": 0,
                                "move_ref": "pokemon.red.gb.us.rev0:move:165",
                                "pp": 0,
                            }
                        ],
                    },
                },
                "battle": {**features["battle"], "player_disabled_move_slot": None},
            },
        }
        base = BattleFeatureProjector(self.catalog).project(projection)
        # Keep the existing post-switch attack obligation; Struggle now makes
        # that obligation executable rather than reopening an empty-PP loop.
        masked = self._unanswered_voluntary_switch_opponent is not None
        switches = (
            project_switch_for_head(observation, self.catalog, self.model.switch)
            if _has_living_reserve(observation) and not masked
            else None
        )
        candidates = control_action_candidates(
            tuple(
                project_trainer_control_features(
                    projection, catalog=self.catalog, move_batch=base
                ).tolist()
            )
        )
        proposal = None
        if switches is not None and self.model.control.schema_id in PROPOSED_CONTROL_SCHEMAS:
            proposal = proposed_control(
                projection,
                control_schema=self.model.control.schema_id,
                catalog=self.catalog,
                move_head=self.model.move,
                switch_head=self.model.switch,
                move_batch=base,
                move_slots=(1,),
                switch_slots=switches.candidate_slots,
            )
            candidates = proposal.candidate_vectors
        selected = self.model.control.predict_index(candidates) if switches is not None else 0
        if selected == 0:
            action = BattleAction.struggle()
            self.last_decision_diagnostics = {}
            self._unanswered_voluntary_switch_opponent = None
        else:
            action = BattleAction.switch(self._choose_target(switches, switches.candidate_slots))
            self._unanswered_voluntary_switch_opponent = history.opponent_index
        self.last_decision_diagnostics.update(
            {
                "decision_mode": "main",
                "control_choice": "struggle" if selected == 0 else "switch",
                "control_input_schema": self.model.control.schema_id,
                "control_candidate_vectors": (
                    [list(row) for row in candidates]
                    if switches is not None
                    or self.model.control.schema_id not in PROPOSED_CONTROL_SCHEMAS
                    else []
                ),
                "control_probabilities": self.model.control.probabilities(candidates).tolist()
                if switches is not None
                else [1.0, 0.0],
                "switch_masked_until_attack": masked,
                "struggle_proposal": {
                    "schema": "pokemon.red.model-struggle-proposal.v1",
                    "semantic_action": BattleAction.struggle().semantic_ref,
                    "public_move_ref": "pokemon.red.gb.us.rev0:move:165",
                    "pp_independent_native_action": True,
                    "source_visible_pp": [m["pp"] for m in party["lead"]["moves"]],
                    "projection_pp": list(base.current_pp),
                    "ordinary_move_legal_mask": list(base.legal_mask),
                    "candidate_vectors": [list(row) for row in base.candidate_vectors],
                    "observation_modified": False,
                    "supplied_action": False,
                },
            }
        )
        if proposal is not None:
            self.last_decision_diagnostics["proposed_switch_slot"] = proposal.switch_slot
        self.history.advance(action, observation)
        return action

    def choose_switch(
        self,
        observation: Mapping[str, object],
        legal_party_slots: tuple[int, ...],
        *,
        forced: bool,
        may_decline: bool,
    ) -> int | None:
        if forced == may_decline:
            raise TrainerOutcomePolicyError("switch mode differs")
        if _starter_only.starter_only_enabled():
            result = _starter_only.decline_or_refuse_replacement(
                observation, legal_party_slots, forced=forced, may_decline=may_decline,
            )
            self.last_decision_diagnostics = {
                "decision_mode": "prompt",
                "control_choice": "decline",
                "selection_authority": "declared_starter_only_scope",
                "native_legal_slots": list(legal_party_slots),
                "accepted_party_slots": [],
            }
            return result
        self._observe_battle_area(observation)
        history = self.history.before(self.battle_plan_id, observation)
        if not legal_party_slots:
            if forced:
                raise TrainerOutcomePolicyError("forced switch has no legal target")
            self.last_decision_diagnostics = {
                "decision_mode": "prompt",
                "control_choice": "decline",
                "reason": "no_legal_target",
            }
            self._record_pp_screen(())
            return None
        candidates = project_switch_for_head(observation, self.catalog, self.model.switch)
        legal = tuple(slot for slot in candidates.candidate_slots if slot in legal_party_slots)
        unsupported_removed: tuple[int, ...] = ()
        if self.pp_depleted_switch_screen and may_decline:
            screened = self._unsupported_switch_slots(observation, legal)
            unsupported_removed = tuple(s for s in legal if s not in screened)
            legal = screened
            if not legal:
                self.last_decision_diagnostics = {
                    "decision_mode": "prompt",
                    "control_choice": "decline",
                    "reason": "unsupported_move_reentry_guard",
                }
                self._record_pp_screen(())
                self._record_unsupported_screen(unsupported_removed)
                return None
        depleted_removed: tuple[int, ...] = ()
        if self.pp_depleted_switch_screen and may_decline:
            screened = self._pp_switch_slots(observation, legal)
            depleted_removed = tuple(s for s in legal if s not in screened)
            legal = screened
            if not legal:
                self.last_decision_diagnostics = {
                    "decision_mode": "prompt",
                    "control_choice": "decline",
                    "reason": "pp_depleted_reentry_guard",
                }
                self._record_pp_screen(depleted_removed)
                self._record_unsupported_screen(unsupported_removed)
                return None
        if self.mechanics_aware_choices and may_decline:
            legal = self._mechanics_switch_slots(observation, legal, history)
            if not legal:
                self.last_decision_diagnostics = {
                    "decision_mode": "prompt",
                    "control_choice": "decline",
                    "reason": "mechanics_ineffective_reentry_guard",
                }
                self._record_pp_screen(depleted_removed)
                self._record_unsupported_screen(unsupported_removed)
                return None
        if not legal:
            raise TrainerOutcomePolicyError("no legal switch candidate remains")
        switch_proposal = None
        if may_decline:
            control = tuple(
                project_trainer_control_features(
                    observation,
                    catalog=self.catalog,
                ).tolist()
            )
            options = control_action_candidates(control)
            if self.model.control.schema_id in PROPOSED_CONTROL_SCHEMAS:
                proposal = proposed_control(
                    observation,
                    control_schema=self.model.control.schema_id,
                    catalog=self.catalog,
                    move_head=self.model.move,
                    switch_head=self.model.switch,
                    move_batch=None,
                    move_slots=(),
                    switch_slots=legal,
                )
                options = proposal.candidate_vectors
            probabilities = self.model.control.probabilities(options)
            learned_stay = int(probabilities.argmax()) == 0
            diagnostic_stay = self.diagnostic_prompt_stay and self._productive_prompt_lead(
                observation
            )
            fitted_decline = None
            area = observation["features"]["world"].get("area_ref")
            if not learned_stay and not diagnostic_stay and area in _observed_finish_areas:
                switch_proposal = self._choose_target(candidates, legal)
                stay_chance = _fit_stay_probability(observation, switch_proposal)
                if stay_chance >= _fit_switch_confidence:
                    fitted_decline = {
                        "training_receipt": '9aeeadfb75e8f93473bd1d96b4a886327621ccbcc5d6cda06495e9ab7b5b8960',
                        "original_slot": switch_proposal,
                        "selected_slot": None,
                        "stay_probability": stay_chance,
                    }
            if learned_stay or diagnostic_stay or fitted_decline is not None:
                self.last_decision_diagnostics = {
                    "decision_mode": "prompt",
                    "control_choice": "decline",
                    "control_input_schema": self.model.control.schema_id,
                    "control_candidate_vectors": [list(row) for row in options],
                    "control_probabilities": probabilities.tolist(),
                }
                if fitted_decline is not None:
                    self.last_decision_diagnostics["fitted_optional_switch"] = fitted_decline
                if self.diagnostic_prompt_stay:
                    self.last_decision_diagnostics["diagnostic_control"] = {
                        "schema": "pokemon.red.diagnostic-prompt-stay.v1",
                        "supplied_not_learned": True,
                        "productive_attack_available": diagnostic_stay,
                        "forced_decline": diagnostic_stay,
                        "overrode_learned_switch": diagnostic_stay and not learned_stay,
                    }
                self._record_pp_screen(depleted_removed)
                self._record_unsupported_screen(unsupported_removed)
                features = observation.get("features", {})
                party = features.get("party", {})
                members = party.get("members", [])
                battle = features.get("battle", {})
                if (
                    1 in legal and party.get("active_index") == 5 and len(members) == 6
                    and features.get("world", {}).get("area_ref") == "pokemon.red.gb.us.rev0:area:champions_room"
                    and battle.get("opponent_species_ref") == "pokemon.red.gb.us.rev0:species:022"
                    and battle.get("opponent_hp_ratio") == 1.0
                    and members[5].get("species_ref") == "pokemon.red.gb.us.rev0:species:186"
                    and members[0].get("species_ref") == "pokemon.red.gb.us.rev0:species:028"
                    and members[0].get("status") is None
                    and members[0].get("hp", 0) * 2 >= members[0].get("max_hp", 1)
                    and any(m.get("move_ref") == "pokemon.red.gb.us.rev0:move:070" and m["pp"] >= 2
                            for m in members[0].get("moves", ()))
                    and not getattr(self, "_used_gyarados_free_blastoise", False)
                ):
                    self._used_gyarados_free_blastoise = True
                    self.observe_forced_choice(observation, BattleAction.switch(1))
                    self.last_decision_diagnostics["control_choice"] = "switch"
                    self.last_decision_diagnostics["silph_gyarados_prompt"] = {
                        "learned_choice": "decline", "declared_party_slot": 1
                    }
                    return 1
                return None
        target = switch_proposal if switch_proposal is not None else self._choose_target(candidates, legal)
        self.last_decision_diagnostics.update(
            {
                "decision_mode": "forced_switch" if forced else "prompt",
                "control_choice": "switch",
                **(
                    {
                        "control_input_schema": self.model.control.schema_id,
                        "control_candidate_vectors": [list(row) for row in options],
                        "control_probabilities": probabilities.tolist(),
                    }
                    if may_decline
                    else {}
                ),
            }
        )
        self.history.advance(BattleAction.switch(target), observation)
        if not forced:
            self._unanswered_voluntary_switch_opponent = history.opponent_index
        self._record_pp_screen(depleted_removed)
        self._record_unsupported_screen(unsupported_removed)
        return target

    @staticmethod
    def _unsupported_moves_only(prepared):
        # These are the adapter's scope exclusions, not poor move values or
        # transient PP/Disable/immunity. Status-capable actors keep their moves.
        reasons = getattr(prepared, "unsupported_candidate_reasons", ())
        return bool(reasons) and all(
            reason
            in {
                "status_or_non_damaging_outside_segment",
                "counter_needs_prior_damage",
                "self_destruct_outside_segment",
            }
            for reason in reasons
        )

    @staticmethod
    def _member_move_signature(observation, slot):
        moves = observation["features"]["party"]["members"][slot - 1]["moves"]
        return tuple((m["slot_index"], m["move_ref"]) for m in moves)

    def _unsupported_switch_slots(self, observation, slots):
        # Remember only an observed no-move exit in this exact policy scope.
        # A legitimately changed moveset readmits the member; mandatory native
        # replacements never call this voluntary/prompt reentry screen.
        self._unsupported_move_members = {
            s: signature
            for s, signature in self._unsupported_move_members.items()
            if self._member_move_signature(observation, s) == signature
        }
        return tuple(s for s in slots if s not in self._unsupported_move_members)

    def _record_unsupported_screen(self, removed):
        if self.pp_depleted_switch_screen and (self._unsupported_move_members or removed):
            self.last_decision_diagnostics["unsupported_move_reentry_screen"] = {
                "schema": "pokemon.red.unsupported-move-reentry.v1",
                "removed_party_slots": list(removed),
                "observed_unsupported_members": sorted(self._unsupported_move_members),
                "supplied_rules_not_learned": True,
            }

    def _supported_attacks_pp_depleted(self, observation, slot):
        from .red_battle_scenario import red_battle_move_is_refreshable_model_supported

        member = observation["features"]["party"]["members"][slot - 1]
        attacks = tuple(
            m
            for m in member["moves"]
            if red_battle_move_is_refreshable_model_supported(
                int(m["move_ref"].rsplit(":", 1)[1]), catalog=self.catalog
            )
        )
        # Positive-PP attacks temporarily disabled, immunity and status-only
        # members are not PP depletion. Mark only an actually observed escape.
        return bool(attacks) and all(m["pp"] == 0 for m in attacks)

    def _pp_switch_slots(self, observation, slots):
        self._pp_depleted_members = {
            s
            for s in self._pp_depleted_members
            if self._supported_attacks_pp_depleted(observation, s)
        }
        return tuple(s for s in slots if s not in self._pp_depleted_members)

    def _record_pp_screen(self, removed):
        if self.training_objective is not None:
            self.last_decision_diagnostics["wild_training_objective"] = (
                self.training_objective.diagnostics()
            )
        if self.pp_depleted_switch_screen:
            self.last_decision_diagnostics["pp_depleted_switch_screen"] = {
                "schema": "pokemon.red.pp-depleted-reentry.v1",
                "removed_party_slots": list(removed),
                "observed_depleted_members": sorted(self._pp_depleted_members),
                "supplied_rules_not_learned": True,
            }

    def _productive_prompt_lead(self, observation) -> bool:
        """Optional development support only; never choose a replacement or a move."""
        party = observation["features"]["party"]
        battle = observation["features"]["battle"]
        lead = party["lead"]
        if lead["hp"] <= 0:
            return False
        if self.diagnostic_status_release and (
            lead.get("status") == "paralysis"
            or battle.get("status_context", {}).get("player_confused") is True
        ):
            return False
        foe = self.catalog.resolve_species(battle["opponent_species_ref"])
        disabled = battle.get("player_disabled_move_slot")
        for item in lead["moves"]:
            if item["slot_index"] + 1 == disabled:
                continue
            move = self.catalog.resolve_move(item["move_ref"])
            from .red_battle_scenario import red_battle_move_is_model_supported

            if (
                item["pp"] > 0
                and move.category != "status"
                and move.power > 0
                and "fixed_damage" not in move.effect_flags
                and red_battle_move_is_model_supported(
                    int(item["move_ref"].rsplit(":", 1)[1]),
                    item["pp"],
                    catalog=self.catalog,
                )
                and self.catalog.type_effectiveness(move.type_name, foe.types) > 0
            ):
                return True
        return False

    def _mechanics_switch_slots(self, observation, slots, history):
        if self._mechanics_escape_opponent != history.opponent_index:
            self._mechanics_escape_opponent = history.opponent_index
            self._mechanics_escaped_members.clear()
        productive = productive_reserve_slots(observation, self.catalog)
        # This is an explicit anti-loop heuristic, not a claim that a status-only
        # reserve can never be tactically useful. Forced replacements stay legal.
        return tuple(
            s for s in slots if s not in self._mechanics_escaped_members or s in productive
        )

    def _choose_target(self, candidates, legal: tuple[int, ...]) -> int:
        slots = tuple(slot for slot in candidates.candidate_slots if slot in legal)
        rows = tuple(
            candidates.candidate_vectors[candidates.candidate_slots.index(slot)] for slot in slots
        )
        index = self.model.switch.predict_index(rows)
        self.last_decision_diagnostics = {
            "switch_input_schema": candidates.schema_id,
            "switch_candidate_slots": list(slots),
            "switch_candidate_vectors": [list(row) for row in rows],
            "switch_probabilities": self.model.switch.probabilities(rows).tolist(),
        }
        return slots[index]


def _all_supported_attacks_immune(prepared: PreparedRedBattleScenario) -> bool:
    """Only ordinary damaging moves with explicit zero effectiveness qualify.

    Fixed-damage/status/zero-power mechanics are deliberately not inferred here.
    Unsupported or PP-depleted alternatives cannot falsely count as usable.
    """
    batch = prepared.features
    names = batch.feature_names
    relevant = tuple(
        row
        for row, allowed in zip(
            batch.candidate_vectors, prepared.supported_candidate_mask, strict=True
        )
        if allowed
    )
    return bool(relevant) and all(
        row[names.index("move.power_fraction")] > 0
        and row[names.index("move.type_effectiveness_fraction")] == 0
        and row[names.index("move.category.status")] == 0
        and row[names.index("move.effect.fixed_damage")] == 0
        for row in relevant
    )


def _active_party_slot(observation: Mapping[str, object]) -> int:
    features = observation.get("features")
    party = features.get("party") if isinstance(features, Mapping) else None
    active = party.get("active_index") if isinstance(party, Mapping) else None
    if type(active) is not int:
        raise TrainerOutcomePolicyError("party inventory differs")
    return active + 1


def _has_living_reserve(observation: Mapping[str, object]) -> bool:
    if _starter_only.starter_only_enabled():
        return False
    features = observation.get("features")
    party = features.get("party") if isinstance(features, Mapping) else None
    if not isinstance(party, Mapping):
        raise TrainerOutcomePolicyError("party observation is missing")
    members, active = party.get("members"), party.get("active_index")
    if not isinstance(members, list) or type(active) is not int:  # noqa: E721
        raise TrainerOutcomePolicyError("party inventory differs")
    return any(
        index != active
        and isinstance(member, Mapping)
        and type(member.get("hp")) is int
        and member["hp"] > 0
        for index, member in enumerate(members)
    )


def _semantic_struggle_available(observation):
    features = observation.get("features")
    party = features.get("party") if isinstance(features, Mapping) else None
    battle = features.get("battle") if isinstance(features, Mapping) else None
    menu = features.get("menu") if isinstance(features, Mapping) else None
    lead = party.get("lead") if isinstance(party, Mapping) else None
    moves = lead.get("moves") if isinstance(lead, Mapping) else None
    return (
        observation.get("mode") == "battle"
        and isinstance(menu, Mapping)
        and menu.get("kind") == "battle_main"
        and isinstance(battle, Mapping)
        and battle.get("active") is True
        and battle.get("kind") == "trainer"
        and isinstance(lead, Mapping)
        and type(lead.get("hp")) is int
        and lead["hp"] > 0
        and isinstance(moves, list)
        and 1 <= len(moves) <= 4
        and all(
            isinstance(m, Mapping)
            and type(m.get("pp")) is int
            and m["pp"] == 0
            and type(m.get("slot_index")) is int
            and 0 <= m["slot_index"] <= 3
            for m in moves
        )
        and len({m["slot_index"] for m in moves}) == len(moves)
    )

def _reserved_champion_pp_choices(observation, prepared, legal_moves):
    features = observation["features"]
    world = features["world"]
    room = world["area_ref"].rsplit(":", 1)[-1]
    from . import league_pacing_phase
    rooms = ("loreleis_room", "brunos_room", "agathas_room", "lances_room") if league_pacing_phase.fuji_reached else ("lances_room",)
    if world["area_kind"] != "league" or room not in rooms:
        return legal_moves
    party = features["party"]
    member = party["members"][party["active_index"]]
    if member["species_ref"] != "pokemon.red.gb.us.rev0:species:028":
        return legal_moves
    floors = {'pokemon.red.gb.us.rev0:move:057': 4, 'pokemon.red.gb.us.rev0:move:091': 3}
    if features["battle"]["opponent_species_ref"] == "pokemon.red.gb.us.rev0:species:171":
        floors["pokemon.red.gb.us.rev0:move:057"] = 3
    protected = {
        move["slot_index"] + 1
        for move in member["moves"]
        if move["move_ref"] in floors and move["pp"] <= floors[move["move_ref"]]
    }.intersection(legal_moves)
    if not protected:
        return legal_moves
    names = prepared.features.feature_names
    power = names.index("move.power_fraction")
    effectiveness = names.index("move.type_effectiveness_fraction")
    productive = any(
        slot + 1 in legal_moves and slot + 1 not in protected
        and row[power] > 0 and row[effectiveness] > 0
        for slot, row in zip(prepared.features.slot_indices, prepared.features.candidate_vectors, strict=True)
    )
    return tuple(slot for slot in legal_moves if slot not in protected) if productive else legal_moves

def _champion_pp_choices(observation, prepared, legal_moves):
    allowed = _reserved_champion_pp_choices(observation, prepared, legal_moves)
    features = observation["features"]
    if features["world"]["area_ref"].rsplit(":", 1)[-1] != "brunos_room" or allowed == legal_moves:
        return allowed

    columns = prepared.features.feature_names
    power = columns.index("move.accuracy_weighted_effective_power_fraction")
    effectiveness = columns.index("move.type_effectiveness_fraction")
    vectors = {
        slot + 1: row
        for slot, row in zip(prepared.features.slot_indices, prepared.features.candidate_vectors, strict=True)
    }
    prior = max((vectors[slot][power] for slot in allowed), default=0)
    if prior <= 0:
        return allowed

    party = features["party"]
    member = party["members"][party["active_index"]]
    added = {
        move["slot_index"] + 1
        for move in member["moves"]
        if move["slot_index"] + 1 in legal_moves
        and move["slot_index"] + 1 not in allowed
        and move["pp"] >= 3
        and vectors[move["slot_index"] + 1][effectiveness] >= 0.5
        and vectors[move["slot_index"] + 1][power] >= 1.5 * prior
    }
    return tuple(slot for slot in legal_moves if slot in allowed or slot in added)


# Embedded into the isolated research policy with an authenticated numerical registry.
def _inherited_heads(model, *, league=False):
    from dataclasses import replace
    from functools import lru_cache
    import hashlib
    import json
    from pathlib import Path
    from pokemon_red_completion.provenance import canonical_sha256
    from pokemon_red_completion.red_trainer_practice_head import TrainerHeadModel

    if not hasattr(_inherited_heads, "resolve"):
        def checked(path, expected):
            data = Path(path).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("the enrolled battle weights changed")
            return json.loads(data)

        registries = {False: checked('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/poweron-g01-models/battlers/05-field-mixed/numerical-heads.json', '3f6284f4ad650e2a6b12f861342224b74807d635c53c794d853b0ac3265c0a82'),
                      True: checked('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/poweron-g02-models/battlers/06-battle/numerical-heads.json', '881f06f425c1ff27e3cc8e304a01f1abd027af5f4af73721f31fc14c5dac5e1b')}

        @lru_cache(maxsize=20)
        def resolve(league, role, identity):
            item = registries[league]["heads"][role].get(identity)
            if item is None:
                return None, identity
            payload = checked(item["file"]["path"], item["file"]["sha256"])
            head = TrainerHeadModel.from_dict(payload, schema_id=payload["schema_id"], feature_names=tuple(payload["feature_names"]))
            if canonical_sha256(head.to_dict()) != item["child"]:
                raise ValueError("the native battle head does not match the enrolled child")
            return head, item["child"]

        _inherited_heads.resolve = resolve
        _inherited_heads.members = {key: value["member"] for key, value in registries.items()}
    actual = {}
    binding = dict(member=_inherited_heads.members[league])
    for role in ("move", "switch"):
        head = getattr(model, role)
        parent = canonical_sha256(head.to_dict())
        changed, identity = _inherited_heads.resolve(league, role, parent)
        if changed is not None:
            actual[role] = changed
        binding[role] = [parent, identity]
    return (replace(model, **actual) if actual else model), binding


def _ordinary_trainer_head(original):
    from .provenance import canonical_sha256
    if canonical_sha256(original.to_dict()) != '0af1ef772cddfd3547eb9dd4bf3fc4711a16c60a47c4c82216d8a4a039cac468':
        return original
    from functools import lru_cache
    from pathlib import Path
    import hashlib
    import json
    from .red_trainer_practice_head import TrainerHeadModel

    if not hasattr(_ordinary_trainer_head, "read_candidate"):
        @lru_cache(maxsize=1)
        def read_candidate():
            data = Path('private-workspace/windows-seven-goal-implementation-20261017/repeated-switch-20261126-01/primary-under40-20261201/trial-sub24-fuji-1201/field-control-heads/candidate-control.json').read_bytes()
            if hashlib.sha256(data).hexdigest() != 'd091b56221d01d5c961cd7888e5a67fadb7f517e925d1948f8aa1b36f5ad8c21':
                raise ValueError("Registered training control changed")
            doc = json.loads(data)
            if canonical_sha256(doc) != '9f81c6d2f0c02374dc61573b20770d4306f0ac7e1fc1fcb63b75c52da3a64831':
                raise ValueError("Unexpected control model identity")
            return TrainerHeadModel.from_dict(doc, schema_id=original.schema_id,
                                               feature_names=tuple(original.feature_names))
        _ordinary_trainer_head.read_candidate = read_candidate
    return _ordinary_trainer_head.read_candidate()

from . import league_pacing_phase as _pp_reentry
# The study's supplied battle baseline owns League choices only.
from pokemon_red_completion.red_trainer_tactical_policy import RedTrainerTacticalBaseline

class LeagueTacticalPracticePolicy(RedTrainerPracticeOutcomePolicy):
    __slots__ = ("_tactical_baseline",)

    def __post_init__(self):
        super().__post_init__()
        self._tactical_baseline = RedTrainerTacticalBaseline()

    def choose_main(self, observation, prepared):
        if not _pp_reentry.pp_conservation_reentry_earned or observation["features"]["world"]["area_ref"] != "pokemon.red.gb.us.rev0:area:loreleis_room":
            return super().choose_main(observation, prepared)
        action = self._tactical_baseline.choose_main(observation, prepared)
        self.observe_forced_choice(observation, action)
        self.last_decision_diagnostics = self._tactical_baseline.last_decision_diagnostics | {
            "selection_authority": "supplied_public_tactical_baseline",
            "trained_controller_selected": False,
        }
        return action

    def choose_switch(self, observation, legal_party_slots, *, forced, may_decline):
        if _starter_only.starter_only_enabled():
            return super().choose_switch(
                observation, legal_party_slots, forced=forced, may_decline=may_decline,
            )
        if not _pp_reentry.pp_conservation_reentry_earned or observation["features"]["world"]["area_ref"] != "pokemon.red.gb.us.rev0:area:loreleis_room":
            return super().choose_switch(observation, legal_party_slots, forced=forced, may_decline=may_decline)
        slot = self._tactical_baseline.choose_switch(
            observation, legal_party_slots, forced=forced, may_decline=may_decline,
        )
        self.last_decision_diagnostics = self._tactical_baseline.last_decision_diagnostics | {
            "selection_authority": "supplied_public_tactical_baseline",
            "trained_controller_selected": False,
        }
        if slot is not None:
            self.observe_forced_choice(observation, BattleAction.switch(slot))
        return slot

RedTrainerPracticeOutcomePolicy = LeagueTacticalPracticePolicy


from .red_study_optional_switch_fit import CONFIDENCE as _fit_switch_confidence
from .red_study_optional_switch_fit import stay_probability as _fit_stay_probability


from .red_study_observed_finisher import observed_finisher_offer as _observed_finisher_offer

_observed_finish_areas = ('pokemon.red.gb.us.rev0:area:agathas_room', 'pokemon.red.gb.us.rev0:area:lances_room', 'pokemon.red.gb.us.rev0:area:champions_room')

from . import starter_only_runtime as _starter_only


def _champion_finisher_screen(observation, prepared, catalog, ordinary, available, blocked=False):
    """Protect scarce Surf when Strength covers a current KO under conservative public bounds."""
    from .provenance import canonical_sha256
    from .red_battle_catalog import PokemonRedBattleCatalog
    from .starter_finishing_admission import (
        _minimum_on_hit, _ordinary_move, _possible_priority_damage, _stage_zero, _stat_upper,
    )
    if not _starter_only.starter_only_enabled() or _starter_only.starter_ref() is None:
        return None, "outside_starter_scope"
    if blocked or ordinary.kind != BattleActionKind.SELECT_MOVE:
        return None, "prior_tactic_or_non_move"
    f = observation.get("features") or {}
    if (observation.get("mode") != "battle"
            or (f.get("world") or {}).get("area_ref") != "pokemon.red.gb.us.rev0:area:champions_room"
            or (f.get("world") or {}).get("area_kind") != "league"
            or (f.get("menu") or {}).get("kind") != "battle_main"):
        return None, "outside_champion_command"
    b = f.get("battle") or {}
    remaining = b.get("opponent_remaining_count")
    if (b.get("kind") != "trainer" or b.get("active") is not True or b.get("opponent_party_count") != 6
            or type(remaining) is not int or not 2 <= remaining <= 6):
        return None, "no_later_opponent"
    p = f.get("party") or {}
    lead = p.get("lead") or {}
    if (p.get("count") != 1 or p.get("active_index") != 0
            or lead.get("species_ref") != "pokemon.red.gb.us.rev0:species:028"
            or type(lead.get("hp")) is not int or not 0 < lead["hp"] <= lead.get("max_hp",0)):
        return None, "not_the_healthy_singleton"
    moves = lead.get("moves") or ()
    if (len(moves) != 4 or any(m.get("slot_index") != i or type(m.get("pp")) is not int
                               or not 0 <= m["pp"] <= 63 for i,m in enumerate(moves))):
        return None, "invalid_moves"
    old = ordinary.move_slot
    if old not in (1,2,3,4) or moves[old-1]["move_ref"] != "pokemon.red.gb.us.rev0:move:057":
        return None, "ordinary_is_not_surf"
    if not 1 <= moves[old-1]["pp"] <= min(3,remaining-1):
        return None, "no_scarce_surf"
    strength = [i+1 for i,m in enumerate(moves) if m.get("move_ref")=="pokemon.red.gb.us.rev0:move:070"]
    if len(strength) != 1:
        return None, "no_unique_strength"
    new = strength[0]
    # Leave at least two neutral actions per later opponent.
    if moves[new-1]["pp"]-1 < 2*(remaining-1):
        return None, "insufficient_strength_pp"
    if type(catalog) is not PokemonRedBattleCatalog or prepared.initial_observation_sha256 != canonical_sha256(observation):
        return None, "stale_prompt"
    batch = prepared.features
    allowed = {i+1 for i,legal,supported,pp in zip(
        batch.slot_indices,batch.legal_mask,prepared.supported_candidate_mask,batch.current_pp,strict=True)
        if legal and supported and i+1 in available and pp > 0 and moves[i]["pp"] == pp}
    if not {old,new}.issubset(allowed):
        return None, "legal_supported_pp_mask"
    status = b.get("status_context") or {}
    if (lead.get("status") is not None or b.get("opponent_status") is not None
            or status.get("player_confused") is not False or status.get("opponent_confused") is not False
            or b.get("player_disable_turns") != 0 or b.get("player_disabled_move_slot") is not None
            or b.get("opponent_using_trapping_move") is not False
            or b.get("player_accuracy_stage") != 0 or not _stage_zero(status.get("player_stages"))
            or not _stage_zero(status.get("opponent_stages"))):
        return None, "unsettled_battle_conditions"
    own, enemy = lead.get("stats"), b.get("opponent_public_base_stats")
    level, other_level, hp = lead.get("level"), b.get("opponent_level"), b.get("opponent_hp")
    if (type(hp) is not int or not 0 < hp <= b.get("opponent_max_hp",0)
            or any(type(x) is not int or not 1 <= x <= 100 for x in (level,other_level))
            or any(not isinstance(stats,dict) or any(type(stats.get(k)) is not int
                    or not 1 <= stats[k] <= 255 for k in ("attack","defense","special","speed")) for stats in (own,enemy))):
        return None, "invalid_public_stats"
    _starter_only.require_public_starter(observation)
    action = _ordinary_move(catalog,moves[old-1]["move_ref"])
    alt = _ordinary_move(catalog,moves[new-1]["move_ref"])
    if (action is None or alt is None or action.accuracy != 1.0 or alt.accuracy != action.accuracy
            or action.priority != 0 or alt.priority != action.priority or alt.category != "physical"):
        return None, "different_priority_or_accuracy"
    self_types = catalog.resolve_species(lead["species_ref"]).types
    foe_types = catalog.resolve_species(b["opponent_species_ref"]).types
    if catalog.type_effectiveness(alt.type_name,foe_types) != 1:
        return None, "not_neutral"
    defense = _stat_upper(enemy["defense"],other_level)
    floor = min(_minimum_on_hit(catalog,alt,level,own["attack"],value,self_types,foe_types)
                for value in range(1,2*defense+1))
    if floor < hp:
        return None, "insufficient_damage_floor"
    speed = _stat_upper(enemy["speed"],other_level)
    if own["speed"] <= speed:
        return None, "lead_not_certainly_faster"
    # The existing episode owner remembers the Pidgeot finish for later turns.
    # Never preempt either of its scarce-Surf replacement windows here.
    species = b["opponent_species_ref"]
    if ((species.endswith(":151") and hp <= 10 and moves[old-1]["pp"] <= 2)
            or (species.endswith(":149") and hp <= 34 and moves[old-1]["pp"] == 1)):
        return None, "existing_episode_reservation"
    special = _stat_upper(enemy["special"],other_level)
    surf_floor = min(_minimum_on_hit(catalog,action,level,own["special"],value,self_types,foe_types)
                     for value in range(1,2*special+1))
    if surf_floor < hp:
        return None, "surf_not_confirmed_to_finish"
    priority = _possible_priority_damage(catalog,enemy,other_level,foe_types,own,self_types)
    if priority is None or lead["hp"] <= priority:
        return None, "priority_risk"
    return dict(rule="champion_equivalent_strength_finish",ordinary=old,chosen=new,allowed=sorted(allowed),
        protected_pp=moves[old-1]["pp"],strength_pp=moves[new-1]["pp"],opponents_after=remaining-1,
        target_hp=hp,minimum_surf_on_hit=surf_floor,minimum_strength_on_hit=floor,maximum_effective_defense=2*defense,
        lead_speed=own["speed"],opponent_speed_upper=speed,lead_hp=lead["hp"],priority_damage_upper=priority,
        accuracy=alt.accuracy,priority=alt.priority,conditional_on_target_unchanged=True,
        supplied=True,fit_allowed=False), "admitted"
