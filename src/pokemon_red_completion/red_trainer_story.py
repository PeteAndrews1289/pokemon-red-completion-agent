"""Opt-in cartridge-routed story battle, starting with the Lorelei objective.

Only the title adapter names the quest/map/event. The approach, roster, opening
party member and per-turn controls are observed or computed, not a walkthrough.
No availability claim is made outside the explicitly supported entry region.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from .actions import MacroAction, MacroActionKind
from .battle_runtime import (
    BattleIntent,
    BattleRuntimeTiming,
    BattleSwitchCapability,
    battle_policy_override_active,
)
from .domain import GameState
from .executor import CountingExecutor
from .gen1_cartridge import CartridgeReadError
from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_dialogue import TrainerDialogueInitializing, bind_scripted_trainer_dialogue
from .gen1_trainer_parties import TrainerPartyQuote, trainer_party_quote
from .gen1_trainer_sight import (
    Gen1TrainerSightProjector,
    TrainerFacing,
    static_trainer_sight_zones,
    trainer_headers,
    trainer_sight_zones,
)
from .gen1_traversal import map_object_events
from .goal_manager_composition_qualification import HardCompositionActionLimiter
from .objective_skills import ObjectiveSkillAvailability, ObjectiveSkillExecution
from .observation import (
    CurrentMapBlocks,
    EventFlag,
    MapId,
    PokemonRedStateReader,
    RawGameState,
    event_flag_is_set,
)
from .quest import Specialist
from .red_dual_capability_curriculum_runtime import dependency_specimen_ledger
from .red_goal_manager import RedGoalObservation
from .red_lorelei_story import FrozenLoreleiStoryController, story_league_controller
from .red_pc_storage import face_pc_boundary
from .red_routed_recovery import RecoveryRouteInterruptionHandler
from .red_trainer_control import RedTrainerPartyController
from .red_trainer_funding import TrainerFundingCandidate
from .red_trainer_funding_battle import run_prepared_trainer_funding
from .red_trainer_healing import bag_after_full_restores, require_story_recovery_stock
from .red_trainer_party import RedTrainerPartyPlan, plan_trainer_party, prepare_trainer_lead
from .red_trainer_risk import RedTrainerRiskController
from .red_trainer_survival import RedTrainerSurvivalController
from .route_executor import InterruptionHandler, TraversalObserver, execute_route
from .route_plan import RoutePlan, RoutePlanningError

if TYPE_CHECKING:
    from .gen1_scripted_arrival import ScriptedTrainerArrival
    from .red_goal_context import RedGoalContextRuntime
    from .strategic_navigation_scenario_runtime import StrategicScenarioRouteWorld


class RedTrainerStoryError(RuntimeError):
    """The declared story target or its safe execution boundary changed."""


_REMATCH_EVENTS = {
    "defeat_lorelei": (None, (EventFlag.BEAT_LORELEI,)),
    "defeat_bruno": (EventFlag.BEAT_LORELEI, (EventFlag.BEAT_BRUNO,)),
    "defeat_agatha": (EventFlag.BEAT_BRUNO, (EventFlag.BEAT_AGATHA,)),
    "defeat_lance": (
        EventFlag.BEAT_AGATHA,
        (EventFlag.BEAT_LANCES_ROOM_TRAINER, EventFlag.BEAT_LANCE),
    ),
}


def _live_rematch_boundary(raw: RawGameState, objective_id: str) -> bool:
    """Use current cartridge flags rather than the observer's durable history."""
    if raw.event_flags is None:
        return False
    prerequisite, targets = _REMATCH_EVENTS[objective_id]
    return (
        (prerequisite is None or event_flag_is_set(raw.event_flags, prerequisite))
        and not any(event_flag_is_set(raw.event_flags, target) for target in targets)
    )


def _live_rematch_completed(raw: RawGameState, objective_id: str) -> bool:
    if raw.event_flags is None:
        return False
    prerequisite, targets = _REMATCH_EVENTS[objective_id]
    return (
        (prerequisite is None or event_flag_is_set(raw.event_flags, prerequisite))
        and all(event_flag_is_set(raw.event_flags, target) for target in targets)
    )


def _rematch_entry_verified(before, after, objective_id, *, projected_events=None,
                            lobby_reset_verified=False):
    """Use a forecast only after the native route observed the exact lobby reset."""
    if projected_events is not None:
        if (lobby_reset_verified is not True or before.map_id != MapId.INDIGO_PLATEAU
                or type(projected_events) is not bytes):
            return False
        before = replace(before,event_flags=projected_events)
    return (_live_rematch_boundary(before,objective_id)
            and _live_rematch_completed(after,objective_id))


def _before_scripted_interaction(
    plan: RoutePlan, triggers: tuple[tuple[int, int], ...], facing: TrainerFacing,
) -> RoutePlan:
    """Leave the battle-starting last movement to the battle specialist.

    A navigation success must still mean settled traversal, not a silently
    ignored trainer dialogue. No earlier step may cross a script trigger.
    """
    steps = plan.steps
    local = plan.terminal_approach
    if (
        plan.terminal_at not in triggers or not steps or local is None or not local.edges
        or steps[-1].action != facing.value or steps[-1].kind != "walk"
        or not steps[-1].stays_on_map
        or any(step.expected_map == plan.terminal_map and step.expected_at in triggers
               for step in steps[:-1])
    ):
        raise RedTrainerStoryError("scripted interaction requires one final bound trigger step")
    return replace(
        plan, terminal_at=local.coordinates[-2], terminal_mode=local.modes[-2],
        terminal_approach=replace(
            local, coordinates=local.coordinates[:-1], edges=local.edges[:-1],
            modes=local.modes[:-1],
        ),
    )


@dataclass(slots=True)
class RedCartridgeLoreleiSkill:
    runtime: RedGoalContextRuntime
    actions: CountingExecutor
    world: StrategicScenarioRouteWorld | None
    objective_id: str = "defeat_lorelei"
    maximum_full_restores: int = 0
    maximum_critical_exposures: int = 0
    recovery_controller: str = "critical-inclusive"
    rematch: bool = False
    allow_scripted_reentry: bool = False
    maximum_level_deficit: int = 5
    allow_uncovered_later: bool = False
    development_retry_reentry: bool = False
    specialist: Specialist = field(default=Specialist.BATTLE, init=False)
    expected_facts: frozenset[str] = field(
        default=frozenset({"league:lorelei_defeated"}), init=False,
    )
    additional_effect_facts: frozenset[str] = field(default=frozenset(), init=False)
    max_actions: int = field(default=6000, init=False)
    max_frames: int = field(default=3000000, init=False)
    _prepared: (
        tuple[RedGoalObservation, TrainerFundingCandidate, RedTrainerPartyPlan] | None
    ) = field(
        default=None, init=False,
    )
    _claimed: bool = field(default=False, init=False)
    _prepared_budget: int | None = field(default=None, init=False)
    _prepared_risk_budget: int | None = field(default=None, init=False)
    _prepared_controller: str = field(default="critical-inclusive", init=False)
    _prepared_objective_id: str | None = field(default=None, init=False)
    _prepared_rematch: bool = field(default=False, init=False)
    _prepared_world: StrategicScenarioRouteWorld | None = field(default=None, init=False)
    _prepared_blocks: CurrentMapBlocks | None = field(default=None, init=False)
    _arrival_steps: int = field(default=0, init=False)
    _arrival: ScriptedTrainerArrival | None = field(default=None, init=False)
    _prepared_reentry: bool = field(default=False, init=False)
    _prepared_level_deficit: int = field(default=5, init=False)
    _lobby_events: bytes | None = field(default=None, init=False)
    _lobby_reset_latch: bool | None = field(default=None, init=False)
    _scripted_triggers: tuple[tuple[int, int], ...] = field(default=(), init=False)
    _prepared_learned_controller: object | None = field(default=None, init=False)
    _prepared_story_binding: object | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if type(self.rematch) is not bool:  # noqa: E721
            raise RedTrainerStoryError("rematch must be a boolean")
        if self.objective_id not in {
            "defeat_lorelei", "defeat_bruno", "defeat_agatha", "defeat_lance",
        }:
            raise RedTrainerStoryError("unsupported cartridge story objective")
        self._require_controller_contract()
        if self.objective_id == "defeat_bruno":
            self.expected_facts = frozenset({"league:bruno_defeated"})
        elif self.objective_id == "defeat_agatha":
            self.expected_facts = frozenset({"league:agatha_defeated"})
        elif self.objective_id == "defeat_lance":
            self.expected_facts = frozenset({"league:lance_defeated"})

    def _require_controller_contract(self) -> None:
        from .red_lorelei_story import (
            ScopedAssistedLeagueRetryController,
            ScopedAssistedLoreleiController,
        )
        from .scenario_lab import ScenarioPartition

        if (
            type(self.maximum_level_deficit) is not int
            or not 0 <= self.maximum_level_deficit <= 100
        ):
            raise RedTrainerStoryError("invalid explicit preparation level deficit")
        if self.maximum_level_deficit != 5:
            # The five-level filter is a preparation heuristic, not battle
            # legality. Only explicitly admitted DEVELOPMENT diagnostics relax it.
            owner = story_league_controller(self.runtime, self.objective_id, rematch=self.rematch)
            admitted_screen = (
                self.objective_id == "defeat_lorelei"
                and self.recovery_controller == "frozen-damage-lorelei-development"
            ) or (
                self.objective_id == "defeat_lorelei"
                and self.recovery_controller == "scoped-assisted-lorelei-development"
                and type(owner) is ScopedAssistedLoreleiController
                and self.maximum_level_deficit == owner.declared_level_deficit
            ) or (
                self.objective_id == "defeat_agatha"
                and self.recovery_controller == "scoped-assisted-agatha-development"
                and self.maximum_level_deficit == 6
            ) or (
                self.objective_id == "defeat_lance"
                and self.recovery_controller == "scoped-assisted-lance-development"
                and self.maximum_level_deficit == 7
            ) or (
                self.recovery_controller == "scoped-assisted-league-retry-development"
                and self.rematch is True
                and (
                    (self.objective_id, self.maximum_level_deficit)
                    in {("defeat_agatha", 6), ("defeat_lance", 7), ("defeat_lance", 9)}
                    or (
                        type(owner) is ScopedAssistedLeagueRetryController
                        and self.maximum_level_deficit == owner.declared_level_deficit
                    )
                )
            )
            if (
                not admitted_screen
                or owner is None
                or (owner.battler.source_partition is not ScenarioPartition.DEVELOPMENT
                    and not _funding_train_level_screen(owner))
            ):
                raise RedTrainerStoryError(
                    "level-screen override requires admitted development scope"
                )
        if type(self.allow_scripted_reentry) is not bool or (
            self.allow_scripted_reentry and (
                self.objective_id != "defeat_lorelei" or self.rematch
                or self.recovery_controller != "frozen-damage-lorelei-development"
            )
        ):
            raise RedTrainerStoryError(
                "reentry requires explicit first-Lorelei development binding"
            )
        if type(self.development_retry_reentry) is not bool:
            raise RedTrainerStoryError("development retry reentry must be boolean")
        if self.development_retry_reentry:
            owner = story_league_controller(self.runtime, self.objective_id, rematch=self.rematch)
            if (
                self.objective_id != "defeat_lorelei" or self.rematch is not True
                or type(owner) is not ScopedAssistedLeagueRetryController
                or (owner.battler.source_partition is not ScenarioPartition.DEVELOPMENT
                    and not _funding_train_level_screen(owner))
                or self.recovery_controller != owner.controller_name
            ):
                raise RedTrainerStoryError(
                    "retry reentry requires exact scoped DEVELOPMENT Lorelei"
                )
            owner.require_identity()
        risk_contract = (
            self.objective_id == "defeat_lance"
            and self.recovery_controller == "bounded-critical-risk"
            and self.maximum_critical_exposures == 2
            and self.maximum_full_restores == 0
        )
        if (
            type(self.maximum_critical_exposures) is not int
            or (
                self.recovery_controller == "bounded-critical-risk"
                and not risk_contract
            )
            or (
                self.recovery_controller != "bounded-critical-risk"
                and self.maximum_critical_exposures != 0
            )
        ):
            raise RedTrainerStoryError("critical-risk controller budget differs")

    def _quote(self, trainer_class: int, trainer_set: int) -> TrainerPartyQuote:
        assert self.world is not None
        if self.objective_id == "defeat_lance":
            return trainer_party_quote(
                self.world.rom, trainer_class, trainer_set, allow_final_class=True,
            )
        return trainer_party_quote(self.world.rom, trainer_class, trainer_set)

    def _plan(self) -> tuple[RedGoalObservation, TrainerFundingCandidate, RedTrainerPartyPlan]:
        from .red_resource_goal_router import _walking_plan

        if self.world is None or battle_policy_override_active():
            raise RedTrainerStoryError("cartridge world or fixed battle authority unavailable")
        self._require_controller_contract()
        observation = self.runtime.adapter.observe()
        raw = observation.raw
        planning_raw = raw
        if self.development_retry_reentry and raw.map_id == MapId.INDIGO_PLATEAU:
            from .red_league_entry import forecast_league_entry_events

            planning_raw = replace(raw, event_flags=forecast_league_entry_events(
                raw, development_retry_reentry=True,
                challenge_started=self.runtime.reader.read_league_challenge_started(),
            ))
        if self.recovery_controller not in {
            "critical-inclusive", "ordinary-bounded-healing", "damage-bounded-zero-item",
            "bounded-critical-risk", "frozen-k-development", "frozen-damage-lorelei-development",
            "frozen-k-lorelei-train",
            "scoped-assisted-lorelei-development",
            "scoped-assisted-bruno-development",
            "scoped-assisted-agatha-development",
            "scoped-assisted-lance-development",
            "scoped-assisted-league-retry-development",
            "frozen-damage-bruno-copy-development",
            "frozen-damage-bruno-development",
            "frozen-damage-later-league-development",
            "frozen-damage-league-challenge-development",
            "isolated-story-copy-development",
            "frozen-risk-cost-agatha-development",
            "frozen-risk-cost-lance-development",
            "frozen-risk-cost-league-chain-development",
        }:
            raise RedTrainerStoryError("unsupported recovery controller")
        learned = story_league_controller(self.runtime, self.objective_id, rematch=self.rematch)
        learned_mode = self.recovery_controller in {
            "frozen-k-development", "frozen-damage-lorelei-development",
            "frozen-k-lorelei-train",
            "scoped-assisted-lorelei-development",
            "scoped-assisted-bruno-development",
            "scoped-assisted-agatha-development",
            "scoped-assisted-lance-development",
            "scoped-assisted-league-retry-development",
            "frozen-damage-bruno-copy-development",
            "frozen-damage-bruno-development",
            "frozen-damage-later-league-development",
            "frozen-damage-league-challenge-development",
            "isolated-story-copy-development",
            "frozen-risk-cost-agatha-development",
            "frozen-risk-cost-lance-development",
            "frozen-risk-cost-league-chain-development",
        }
        if (learned_mode != (learned is not None)
                or (learned is not None and self.recovery_controller !=
                    getattr(learned, "controller_name", "frozen-k-development"))):
            raise RedTrainerStoryError("explicit learned League binding differs")
        if learned is not None and (self.maximum_full_restores or self.maximum_critical_exposures):
            raise RedTrainerStoryError(
                "learned League qualification is zero-item without teacher risk control"
            )
        require_story_recovery_stock(raw, self.maximum_full_restores)
        is_bruno = self.objective_id == "defeat_bruno"
        is_agatha = self.objective_id == "defeat_agatha"
        is_lance = self.objective_id == "defeat_lance"
        target_map = MapId.BRUNOS_ROOM if is_bruno else MapId.LORELEIS_ROOM
        target_event = EventFlag.BEAT_BRUNO if is_bruno else EventFlag.BEAT_LORELEI
        required_fact = "league:lorelei_defeated" if is_bruno else "story:victory_road_cleared"
        entry_maps = (
            {MapId.LORELEIS_ROOM, MapId.BRUNOS_ROOM} if is_bruno
            else {MapId.INDIGO_PLATEAU, MapId.INDIGO_PLATEAU_LOBBY, MapId.LORELEIS_ROOM}
        )
        if is_agatha:
            target_map, target_event = MapId.AGATHAS_ROOM, EventFlag.BEAT_AGATHA
            required_fact = "league:bruno_defeated"
            entry_maps = {MapId.BRUNOS_ROOM, MapId.AGATHAS_ROOM}
        if is_lance:
            target_map, target_event = MapId.LANCES_ROOM, EventFlag.BEAT_LANCES_ROOM_TRAINER
            required_fact = "league:agatha_defeated"
            entry_maps = {MapId.AGATHAS_ROOM, MapId.LANCES_ROOM}
        historical_boundary = (
            required_fact in observation.game_state.facts
            and not self.expected_facts.intersection(observation.game_state.facts)
        )
        rematch_boundary = (
            _live_rematch_boundary(planning_raw, self.objective_id)
            and (
                self.objective_id != "defeat_lorelei"
                or "story:victory_road_cleared" in observation.game_state.facts
            )
        )
        if (
            not observation.input_ready or raw.battle_state != 0
            or raw.map_id not in entry_maps
            or not (rematch_boundary if self.rematch else historical_boundary)
            or raw.event_flags is None
            or self.runtime.reader.read_bottom_dialogue_box_visible()
        ):
            raise RedTrainerStoryError("requires a settled, undefeated Indigo story boundary")
        world = self.world
        if is_lance:
            from .gen1_scripted_arrival import trainer_room_interaction_coordinates

            self._scripted_triggers = trainer_room_interaction_coordinates(
                world.rom, int(target_map),
            )
        blocks = None
        if is_bruno or is_agatha or is_lance:
            blocks = self.runtime.reader.read_current_map_blocks()
            if blocks.map_id != raw.map_id:
                raise RedTrainerStoryError("story map changed while reading its live terrain")
            world = world.with_current_blocks(blocks)
        if raw.map_id != target_map:
            from .gen1_scripted_arrival import (
                trainer_room_arrival,
                with_scripted_trainer_arrival,
            )

            arrival_events = raw.event_flags
            reentry = self.allow_scripted_reentry or self.development_retry_reentry
            if reentry and raw.map_id == MapId.INDIGO_PLATEAU:
                from .red_league_funding import projected_fresh_league_events

                self._lobby_reset_latch = self.runtime.reader.read_league_challenge_started()
                arrival_events, _ = projected_fresh_league_events(
                    raw.event_flags, challenge_started=self._lobby_reset_latch,
                )
                self._lobby_events = arrival_events
            arrival = (
                trainer_room_arrival(
                    world.rom, int(target_map), arrival_events, allow_reentry=True,
                )
                if reentry
                else trainer_room_arrival(world.rom, int(target_map), raw.event_flags)
            )
            self._arrival = arrival
            self._arrival_steps = arrival.steps
            world = replace(world, macro_graph=with_scripted_trainer_arrival(
                world.macro_graph, arrival,
            ))
        headers = trainer_headers(world.rom, {target_map}, full_event_offsets=True)
        objects = map_object_events(world.rom, {target_map})
        if planning_raw.event_flags is None:
            raise RedTrainerStoryError("planned entry requires observed event flags")
        zones = static_trainer_sight_zones(headers, objects, planning_raw.event_flags)
        matches = tuple(z for z in zones if z.event_flag == target_event)
        if len(matches) != 1 or matches[0].defeated or matches[0].engage_distance != 0:
            raise RedTrainerStoryError("story trainer is not one undefeated interaction target")
        trainer = matches[0]
        quote = self._quote(trainer.trainer_class, trainer.trainer_set)
        if learned is not None and hasattr(learned, "require_cartridge_target"):
            learned.require_cartridge_target(trainer, quote)
        from .red_champion_story import locked_league_without_revival
        from .scenario_lab import ScenarioPartition
        if type(self.allow_uncovered_later) is not bool or (self.allow_uncovered_later and (
            not self.rematch or learned is None
            or self.recovery_controller != "scoped-assisted-league-retry-development"
            or learned.battler.source_partition is not ScenarioPartition.DEVELOPMENT
            or not locked_league_without_revival(raw, include_living_party=True)
        )):
            raise RedTrainerStoryError("partial Elite Four coverage requires the locked development boundary")
        preparation = (
            plan_trainer_party(observation.party, quote, minimum_hp_ratio=0.0,
                               allow_fainted_reserves=True,
                               allow_status=getattr(
                                   getattr(getattr(learned, "battler", None),
                                           "development_story_scope", None),
                                   "diagnostic_status_entry", False),
                               maximum_level_deficit=self.maximum_level_deficit,
                               allow_uncovered_later=self.allow_uncovered_later)
            if learned is not None and learned.recovery_contract == "league-profit-recovery-v1"
            else
            plan_trainer_party(observation.party, quote, minimum_hp_ratio=0.0)
            if self.recovery_controller in {
                "damage-bounded-zero-item", "bounded-critical-risk",
            }
            else plan_trainer_party(observation.party, quote)
        )
        start = Gen1TraversalObserver(self.runtime.reader, Gen1TrainerSightProjector(
            world.rom, self.runtime.reader, full_event_offsets=True,
        )).observe()
        approaches = []
        for facing in TrainerFacing:
            dy, dx = facing.delta
            at = (trainer.at[0] - dy, trainer.at[1] - dx)
            if min(at) < 0:
                continue
            try:
                plan = world.plan_feasible_to_map(start, int(trainer.map_id), goal_at=at)
                if self._lobby_events is not None and plan.macro_path.maps != (
                    int(MapId.INDIGO_PLATEAU), int(MapId.INDIGO_PLATEAU_LOBBY), int(target_map),
                ):
                    raise RedTrainerStoryError("projected entry must cross the bound reset lobby")
                if self._scripted_triggers:
                    _before_scripted_interaction(plan, self._scripted_triggers, facing)
            except (RoutePlanningError, RedTrainerStoryError):
                continue
            if len(plan.steps) <= 128 and _walking_plan(plan):
                approaches.append(TrainerFundingCandidate(trainer, quote, plan, facing))
        if not approaches:
            raise RedTrainerStoryError("no bounded walking approach to the story trainer")
        self._prepared_world, self._prepared_blocks = world, blocks
        return observation, min(approaches, key=lambda item: len(item.approach.steps)), preparation

    def availability(self, state: GameState) -> ObjectiveSkillAvailability:
        self._prepared = None
        self._prepared_budget = None
        self._prepared_risk_budget = None
        self._prepared_objective_id = None
        self._prepared_world, self._prepared_blocks = None, None
        self._arrival_steps = 0
        self._arrival = None
        self._lobby_events, self._lobby_reset_latch = None, None
        self._scripted_triggers = ()
        if self._claimed:
            return ObjectiveSkillAvailability(False, "Story attempt already consumed.")
        try:
            prepared = self._plan()
        except (RedTrainerStoryError, ValueError, RoutePlanningError, CartridgeReadError) as error:
            return ObjectiveSkillAvailability(False, str(error))
        if prepared[0].game_state != state:
            return ObjectiveSkillAvailability(False, "Story observation changed during planning.")
        self._prepared = prepared
        self._prepared_budget = self.maximum_full_restores
        self._prepared_risk_budget = self.maximum_critical_exposures
        self._prepared_controller = self.recovery_controller
        self._prepared_objective_id = self.objective_id
        self._prepared_rematch = self.rematch
        self._prepared_reentry = self.allow_scripted_reentry or self.development_retry_reentry
        self._prepared_level_deficit = self.maximum_level_deficit
        self._prepared_learned_controller = story_league_controller(
            self.runtime, self.objective_id, rematch=self.rematch,
        )
        self._prepared_story_binding = getattr(
            self._prepared_learned_controller, "binding_identity", None,
        )
        return ObjectiveSkillAvailability(
            True, "Bounded cartridge trainer with observed party control.",
        )

    def _battle_controller(
        self, reader: PokemonRedStateReader,
    ) -> RedTrainerSurvivalController | RedTrainerPartyController:
        learned = story_league_controller(self.runtime, self.objective_id, rematch=self.rematch)
        if learned is not None:
            return learned
        if self.recovery_controller == "bounded-critical-risk":
            return RedTrainerRiskController(
                reader,
                self.runtime.emulator,
                (),
                0,
                maximum_critical_exposures=self.maximum_critical_exposures,
            )
        if self.maximum_full_restores and self.recovery_controller == "ordinary-bounded-healing":
            return RedTrainerPartyController(
                reader, self.runtime.emulator, maximum_full_restores=self.maximum_full_restores,
            )
        if (
            self.maximum_full_restores
            or self.recovery_controller == "damage-bounded-zero-item"
        ):
            return RedTrainerSurvivalController(
                reader, self.runtime.emulator, (), self.maximum_full_restores,
            )
        return RedTrainerPartyController(reader, self.runtime.emulator)

    @property
    def prepared_lead_plan(self):
        """Read the already-bound opening swap without planning or input."""
        return None if self._prepared is None else self._prepared[2].lead

    def _run_prepared_battle(self, controller, reader, actions, **kwargs):
        """Keep an exact unfinished League battle as a typed local-bound censor."""
        from .red_lorelei_story import (
            FrozenLoreleiStoryController, LoreleiStoryBattleStopped,
        )

        try:
            return run_prepared_trainer_funding(reader, actions, **kwargs)
        except LoreleiStoryBattleStopped as stopped:
            if (
                not isinstance(controller, FrozenLoreleiStoryController)
                or controller is not self._prepared_learned_controller
                or self._prepared_story_binding != controller.binding_identity
                or controller.contract.objective_id != self.objective_id
                or controller.last_completion is None
            ):
                raise
            from .red_player_story_battle import (
                StoryBattleDecisionBudgetReached, raise_if_story_battle_budget_reached,
            )

            try:
                raise_if_story_battle_budget_reached(
                    controller.last_completion, controller, self.runtime,
                    controller.contract, actions,
                )
            except StoryBattleDecisionBudgetReached as budget:
                raise budget from stopped
            raise

    def execute(self) -> ObjectiveSkillExecution:
        from .red_resource_goal_router import _ROUTE_LIMITS

        if self._claimed or self._prepared is None:
            raise RedTrainerStoryError("story requires a fresh unconsumed availability binding")
        self._require_controller_contract()
        self._claimed = True
        before, target, preparation = self._prepared
        if (self.runtime.adapter.observe() != before or battle_policy_override_active()
                or self._prepared_budget != self.maximum_full_restores
                or self._prepared_risk_budget != self.maximum_critical_exposures
                or self._prepared_controller != self.recovery_controller
                or self._prepared_objective_id != self.objective_id
                or self._prepared_learned_controller is not story_league_controller(
                    self.runtime, self.objective_id, rematch=self.rematch)
                or self._prepared_story_binding != getattr(
                    self._prepared_learned_controller, "binding_identity", None)
                or self._prepared_rematch != self.rematch
                or self._prepared_reentry != (
                    self.allow_scripted_reentry or self.development_retry_reentry)):
            raise RedTrainerStoryError("story origin or battle authority changed before input")
        if (self._prepared_level_deficit != self.maximum_level_deficit
                or self.allow_uncovered_later != preparation.allow_uncovered_later):
            raise RedTrainerStoryError("prepared level-screen declaration changed before input")
        if self._prepared_blocks is not None and (
            self.runtime.reader.read_current_map_blocks() != self._prepared_blocks
        ):
            raise RedTrainerStoryError("story terrain changed before input")
        if (self._lobby_reset_latch is not None and
                self.runtime.reader.read_league_challenge_started() != self._lobby_reset_latch):
            raise RedTrainerStoryError("lobby reset latch changed before input")
        assert self._prepared_world is not None
        world = self._prepared_world
        reader = self.runtime.reader
        start_actions = self.actions.actions_executed
        start_frames = self.runtime.emulator.frame_count
        actions = CountingExecutor(HardCompositionActionLimiter(
            self.actions, maximum_actions_per_decision=self.max_actions,
            maximum_episode_actions=self.max_actions,
        ))
        quote = self._quote(target.trainer.trainer_class, target.trainer.trainer_set)
        prepare_trainer_lead(self.runtime, actions, preparation, current_quote=quote)
        prepared_raw = reader.read()
        recovery = (
            self._prepared_learned_controller is not None
            and self._prepared_learned_controller.recovery_contract == "league-profit-recovery-v1"
        )
        recovery_guard = RecoveryRouteInterruptionHandler(
            actions, reader, tuple(prepared_raw.party_species_ids or ()),
            tuple(i for i, hp in enumerate(prepared_raw.party_hp or ()) if hp > 0)
            if recovery else tuple(range(prepared_raw.party_count or 0)),
            maximum_flees=0, maximum_trainer_battles=0,
        )
        guard: InterruptionHandler = recovery_guard
        traversal: TraversalObserver = Gen1TraversalObserver(reader, Gen1TrainerSightProjector(
            world.rom, reader, full_event_offsets=True,
        ))
        if self._lobby_events is not None:
            from .red_league_entry import LeagueLobbyResetObserver

            traversal = LeagueLobbyResetObserver(traversal, reader, self._lobby_events)
        if self._arrival is not None and self._arrival.reentry_text_id is not None:
            from .gen1_arrival_runtime import ScriptedArrivalInterruptionHandler

            guard = ScriptedArrivalInterruptionHandler(
                world.rom, self._arrival, reader, actions, guard,
            )
        route_plan = target.approach
        if self._scripted_triggers:
            route_plan = _before_scripted_interaction(
                target.approach, self._scripted_triggers, target.interaction_facing,
            )
        route = execute_route(
            route_plan, actions, traversal,
            limits=replace(
                _ROUTE_LIMITS,
                transition_settle_frames=max(
                    _ROUTE_LIMITS.transition_settle_frames, self._arrival_steps * 24 + 120,
                ),
            ) if self._arrival_steps else _ROUTE_LIMITS,
            interruption_handler=guard, replanner=world.replanner(),
        )
        if not route.passed:
            raise RedTrainerStoryError("story approach did not reach its declared interaction")

        scripted_dialogue = None
        pending_dialogue = False
        if self._scripted_triggers:
            current = reader.read()
            if (
                current.map_id != target.trainer.map_id
                or (current.player_y, current.player_x) != route_plan.terminal_at
                or current.battle_state or not reader.read_input_readiness().ready
                or current.bag_items != before.raw.bag_items
                or current.player_money != before.raw.player_money
            ):
                raise RedTrainerStoryError("scripted trainer entry origin changed")
            recovery_guard._require_preserved_living_slots(current)
            qualified_dialogue = bind_scripted_trainer_dialogue(
                world.rom, reader, target, current, final_event_flag=int(EventFlag.BEAT_LANCE),
                allow_fainted_reserves=recovery,
            )
            actions.execute(target.approach.steps[-1].macro_action)
            expected_pending = (target.trainer.trainer_class, target.trainer.trainer_set)
            # Wait only; the cartridge, not another directional input, owns
            # transition into its trainer dialogue. No retry of the entry step.
            for _ in range(24):
                current = reader.read()
                pending = reader.read_pending_trainer_battle_identity()
                if pending is not None and pending != expected_pending:
                    raise RedTrainerStoryError("scripted entry armed another trainer")
                if (
                    current.map_id != target.trainer.map_id or current.battle_state
                    or (current.player_y, current.player_x) not in {
                        route_plan.terminal_at, target.approach.terminal_at,
                    }
                ):
                    raise RedTrainerStoryError("scripted trainer entry left its declared boundary")
                if pending == expected_pending and (
                    current.player_y, current.player_x
                ) == target.approach.terminal_at:
                    pending_dialogue = True
                    break
                if reader.read_bottom_dialogue_box_visible() and (
                    current.player_y, current.player_x
                ) == target.approach.terminal_at:
                    try:
                        qualified_dialogue()
                    except TrainerDialogueInitializing:
                        # The border can precede its identity. Wait only within
                        # this fresh trigger's existing bound, never confirm.
                        pass
                    else:
                        scripted_dialogue = qualified_dialogue
                        break
                actions.execute(MacroAction(MacroActionKind.WAIT, repeat=12))
            else:
                raise RedTrainerStoryError("scripted trainer entry did not arm its declared target")

        def require_target() -> None:
            current = reader.read()
            if (
                current.map_id != target.trainer.map_id
                or (current.player_y, current.player_x) != target.approach.terminal_at
                or current.bag_items != before.raw.bag_items
                or current.player_money != before.raw.player_money
            ):
                raise RedTrainerStoryError("story interaction boundary or resources changed")
            zones = trainer_sight_zones(
                trainer_headers(world.rom, {target.trainer.map_id}, full_event_offsets=True),
                map_object_events(world.rom, {target.trainer.map_id}),
                current, reader.read_current_map_objects(),
            )
            matches = [z for z in zones if z.sprite_index == target.trainer.sprite_index]
            if len(matches) != 1:
                raise RedTrainerStoryError("story trainer disappeared")
            actual = matches[0]
            if (
                not actual.visible or actual.defeated or actual.at != target.trainer.at
                or actual.event_flag != target.trainer.event_flag
                or actual.trainer_class != target.trainer.trainer_class
                or actual.trainer_set != target.trainer.trainer_set
                or self._quote(actual.trainer_class, actual.trainer_set) != target.quote
            ):
                raise RedTrainerStoryError("story trainer identity or roster changed")
            recovery_guard._require_preserved_living_slots(current)

        require_target()
        if not self._scripted_triggers:
            face_pc_boundary(actions, reader, target.interaction_facing.value)
        controller = self._battle_controller(reader)
        battle_start = self.runtime.adapter.observe()
        evolution_guard = None
        if isinstance(controller, FrozenLoreleiStoryController):
            from .red_trainer_evolution import RedTrainerEvolutionGuard

            evolution_guard = RedTrainerEvolutionGuard.from_rom(world.rom, self.runtime.emulator)
        receipt = self._run_prepared_battle(
            controller, reader, actions, target=target, validate_target=require_target,
            move_slot_policy=recovery_guard._safe_trainer_move,
            timing=BattleRuntimeTiming(max_runtime_pulses=1600),
            intent=BattleIntent(
                self.objective_id, battle_plan_id="cartridge-trainer-story",
                switch_capabilities=frozenset({BattleSwitchCapability.TEMPORARY_ROLE_PIVOT}),
                switch_limit=controller.maximum_switches,
                require_move_between_switches=(not self.maximum_full_restores
                    or self.recovery_controller == "ordinary-bounded-healing"),
            ),
            battle_runner_override=controller.run,
            resume_pending_dialogue=pending_dialogue,
            validate_scripted_dialogue=scripted_dialogue,
            maximum_full_restores=self.maximum_full_restores,
            prospective_story_recovery=bool(self.maximum_full_restores),
            **({"league_evolution_rom": world.rom}
               if isinstance(controller, FrozenLoreleiStoryController) else {}),
        )
        spent = (
            controller.heals_claimed if self.maximum_full_restores else 0
        )
        after = self.runtime.adapter.observe()
        from .declared_lorelei_medicine import qualified_bag, qualified_freeze_bag, debit_owned_heal

        declared_spend = qualified_bag(before.raw.bag_items, after.raw.bag_items)
        cure_spent=qualified_freeze_bag(before.raw.bag_items,after.raw.bag_items)
        if declared_spend:
            spent = 1
        expected_bag = (
            debit_owned_heal(before.raw.bag_items) if cure_spent else
            bag_after_full_restores(before.raw.bag_items or (), spent)
            if self.maximum_full_restores or declared_spend else before.raw.bag_items
        )
        event_verified = (
            _rematch_entry_verified(before.raw,after.raw,self.objective_id,
                projected_events=self._lobby_events,
                lobby_reset_verified=getattr(traversal,"verified",False))
        ) if self.rematch else self.expected_facts.issubset(after.game_state.facts)
        from .red_routed_trainer_funding import _funding_evolution_ledger

        ledger = _funding_evolution_ledger(
            evolution_guard, battle_start, after,
            tuple(battle_start.raw.party_species_ids or ()),
            dependency_specimen_ledger(before.collection_observation),
        )
        if (
            not after.input_ready or after.raw.battle_state
            or ledger is None
            or not event_verified
            or after.raw.badge_bits != before.raw.badge_bits
            or after.raw.bag_items != expected_bag
        ):
            raise RedTrainerStoryError("story terminal lost collection, control or quest evidence")
        return ObjectiveSkillExecution(
            self.actions.actions_executed - start_actions,
            self.runtime.emulator.frame_count - start_frames,
            {"authority": (
                getattr(self._prepared_learned_controller, "controller_name",
                        "frozen-k-league-development") if self._prepared_learned_controller
                else "deterministic-trainer-controls"
             ), "story_event_verified": True,
             "rematch": self.rematch,
             "route_steps": len(target.approach.steps), "switches": len(controller.switches),
             "moves_selected": controller.moves_selected, "victory_money": receipt.payout,
             "bag_items_spent": spent,
             "learned_battle_authority": self._prepared_learned_controller is not None,
             "maximum_full_restores": max(self.maximum_full_restores, int(declared_spend and not cure_spent)),
             **({"maximum_full_heals":1} if cure_spent else {}),
             "maximum_critical_exposures": self.maximum_critical_exposures,
             **({"maximum_level_deficit": self.maximum_level_deficit}
                if self.maximum_level_deficit != 5 else {}),
             "critical_exposures_claimed": getattr(
                 controller, "critical_exposures_claimed", 0,
             ),
             "battle_controller": (
                 getattr(self._prepared_learned_controller, "controller_name",
                         "frozen-k-development") if self._prepared_learned_controller else
                 "bounded-critical-risk"
                 if self.recovery_controller == "bounded-critical-risk"
                 else
                 "ordinary-bounded-healing"
                 if self.maximum_full_restores
                 and self.recovery_controller == "ordinary-bounded-healing"
                 else "damage-aware" if self.maximum_full_restores else "ordinary"
             )},
        )


def _funding_train_level_screen(owner):
    """Recognize only the existing exact funding controller's authenticated TRAIN scope."""
    from .red_lorelei_story import ScopedAssistedLeagueRetryController, ScopedAssistedChampionController
    from .red_production_train_admission import LeagueFundingTrainAdmission
    from .scenario_lab import ScenarioPartition
    if type(owner) not in (ScopedAssistedLeagueRetryController, ScopedAssistedChampionController):
        return False
    actor=owner.battler
    scope=getattr(actor,'development_story_scope',None)
    admission=getattr(scope,'train_admission',None)
    if actor.source_partition is not ScenarioPartition.TRAIN or type(admission) is not LeagueFundingTrainAdmission:
        return False
    admission.require_actor(actor,scope,'story')
    owner.require_identity()
    return True
