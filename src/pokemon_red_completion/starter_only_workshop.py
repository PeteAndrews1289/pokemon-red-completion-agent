"""Private adapter for an explicitly requested one-level starter workshop."""

from dataclasses import dataclass, replace
import re

from pokemon_red_completion.goal_manager import GoalAvailability, GoalKind, GoalUnavailableReason
from pokemon_red_completion.goal_manager_runtime import GoalBindingSet
from pokemon_red_completion.post_battle_strategy import BattleAftermath, BattleResult
from pokemon_red_completion.red_player_support import PlayerBudgetStop, RedPlayerSupport


class StarterWorkshopUnavailable(RuntimeError):
    """The pending workshop has no authenticated native executable."""


@dataclass(frozen=True)
class WorkshopTarget:
    specimen_ref: str
    level: int
    source_sha256: str
    trainer_objective: str
    starting_experience: int
    aftermath: BattleAftermath


def _trainer_completion(evidence):
    """Only accept existing verified native trainer-completion shapes."""
    if evidence.get("native_loss_verified") is True:
        return evidence.get("native_prerequisite"), evidence.get("outcome")
    if evidence.get("support") == "already_engaged_native_trainer":
        return evidence.get("progress_objective"), evidence.get("battle")
    phase = evidence.get("phase")
    if isinstance(phase, dict) and phase.get("status") == "lost":
        return evidence.get("objective"), phase.get("battle")
    if evidence.get("support") == "cartridge_rival_gate_and_dialogue":
        return evidence.get("objective"), evidence.get("battle")
    if evidence.get("support") in ("native_trainer_completion", "cartridge_route_and_dialogue"):
        return evidence.get("objective"), evidence.get("battle")
    return None, None


def _same_tile_blackout(episode, before, completion):
    """Confirm the trainer did defeat the whole party at a stationary respawn."""
    decisions = episode.get("decisions") or ()
    if not decisions or before.get("battle_state") != 0:
        return False
    last = decisions[-1].get("state_after") or {}
    fainted = last.get("party_hp")
    opponent_hp = last.get("opponent_hp")
    return (
        last.get("battle_state") == 2
        and last.get("active_hp") == 0
        and isinstance(fainted, (tuple, list))
        and tuple(fainted) == (0,) * len(completion["final_party_hp"])
        and type(opponent_hp) is int
        and opponent_hp > 0
    )


class StarterWorkshop:
    """Retain one earned XP target until the same starter is ready at that level."""

    def __init__(self, starter_ref):
        if not isinstance(starter_ref, str) or not starter_ref:
            raise ValueError("The authenticated fresh starter specimen reference is required.")
        self.starter_ref = starter_ref
        self.target = None
        self._recognized = set()
        self._current_offer = None

    def _starter(self, facts):
        party = (facts.get("player_lesson") or {}).get("party") or ()
        members = [m for m in party if m.get("specimen_ref") == self.starter_ref]
        if len(members) != 1:
            raise StarterWorkshopUnavailable("The original starter is absent or ambiguous.")
        return members[0]

    @staticmethod
    def _field_ready(facts):
        return (facts.get("input_ready") is True and facts.get("buttons_released") is True
                and facts.get("battle_state") == 0)

    def observe_trainer_blackout(self, outcome, aftermath, record):
        """Accept a settled trainer blackout only. Never respond to a wild loss here."""
        if (outcome.get("safe_terminal") is not True or outcome.get("ordinary_setback") is not True
                or outcome.get("verification") != "failed" or outcome.get("error") is not None
                or outcome.get("selected_kind") not in ("advance_story", "unlock_access", "recover_control")):
            return False
        objective, completion = _trainer_completion(outcome.get("evidence") or {})
        if not objective or not isinstance(completion, dict):
            return False
        episode = completion.get("episode") or {}
        before, after = outcome.get("before") or {}, outcome.get("after") or {}
        raw0, raw1 = before.get("diagnostics") or {}, after.get("diagnostics") or {}
        hp = raw1.get("party_hp") or []
        old_cash, cash = raw0.get("player_money"), raw1.get("player_money")
        terminal = outcome.get("terminal_state_sha256")
        final_members = ((episode.get("final_observation") or {}).get("features") or {}).get("party") or {}
        final_members = final_members.get("members") or []
        if not (
            completion.get("schema") == "pokemon.red.learned-trainer-completion.v1"
            and completion.get("outcome") == "lost" and completion.get("field_ready") is True
            and episode.get("battle_won") is False and episode.get("stop_reason") == "party_defeated"
            and isinstance(aftermath, BattleAftermath) and aftermath.result is BattleResult.LOST
            and 1 <= len(hp) == aftermath.party_size == aftermath.terminal_fainted_count <= 6
            and len(final_members) == len(hp) and all(member.get("hp") == 0 for member in final_members)
            and completion.get("fainted_party_slots") == list(range(1, len(hp) + 1))
            and self._field_ready(after) and hp == raw1.get("party_max_hp") == completion.get("final_party_hp")
            and all(type(value) is int and value > 0 for value in hp)
            and raw1.get("party_status") == [0] * len(hp)
            and raw0.get("party_species_ids") == raw1.get("party_species_ids")
            and raw1.get("map_id") == completion.get("final_map")
            and (
                (raw0.get("map_id"), raw0.get("player_y"), raw0.get("player_x"))
                    != (raw1.get("map_id"), raw1.get("player_y"), raw1.get("player_x"))
                or _same_tile_blackout(episode, before, completion)
            )
            and type(old_cash) is type(cash) is int and old_cash >= 0 and cash == old_cash // 2
            and completion.get("money_delta") == cash - old_cash
            and before.get("completed_objectives") == after.get("completed_objectives")
            and isinstance(terminal, str) and re.fullmatch(r"[0-9a-f]{64}", terminal)
        ):
            return False
        if terminal in self._recognized:
            return False
        first, recovered = self._starter(before), self._starter(after)
        if first["specimen_ref"] != recovered["specimen_ref"]:
            raise StarterWorkshopUnavailable("The trainer recovery changed the starter specimen.")
        self._recognized.add(terminal)
        if recovered["level"] == 100:
            record("starter-workshop-level-cap", dict(source=terminal, level=100, trainer=objective))
            return False
        self.target = WorkshopTarget(self.starter_ref, min(100, recovered["level"] + 3), terminal, objective,
                                     recovered["experience"], aftermath)
        self._current_offer = None
        record("starter-workshop-assigned", self.public_dict())
        return True

    def public_dict(self):
        active = self.target
        return None if active is None else dict(specimen_ref=active.specimen_ref,
            target_level=active.level, source_sha256=active.source_sha256,
            trainer_objective=active.trainer_objective, starting_experience=active.starting_experience)

    def observe_boundary(self, facts, record):
        """Release the original objective after native XP and a ready starter field."""
        if self.target is None:
            return
        row = self._starter(facts)
        if (self._field_ready(facts) and row["level"] >= self.target.level
                and row["hp"] == row["max_hp"] > 0 and row.get("status") in (None, "healthy")):
            if row["experience"] <= self.target.starting_experience:
                raise StarterWorkshopUnavailable("The starter level did not have earned XP custody.")
            record("starter-workshop-target-reached", self.public_dict() |
                dict(level=row["level"],experience=row["experience"],hp=row["hp"]))
            self.target = None
            self._current_offer = None

    def preparation_options(self, provider, runtime, actions, *, record, **kwargs):
        """Call the normal learned venue provider and bind only its real starter +1 result."""
        self._current_offer = None
        remaining = 0 if self.target is None else self.target.level - runtime.reader.read().party_levels[0]
        if remaining <= 0:
            return provider(runtime, actions, record=record, **kwargs)
        dose = min(3, remaining)
        offered_level = self.target.level - remaining + dose
        selected = {}

        def capture(event, evidence):
            record(event, evidence)
            if event != "ordinary-preparation-venue-choice":
                return
            targets = tuple(tuple(row) for row in evidence["member_target"])
            if targets != ((self.starter_ref, offered_level),):
                return
            refs = evidence["binding_refs"]
            choice = evidence["selected_index"]
            if type(choice) is not int or not 0 <= choice < len(refs):
                raise StarterWorkshopUnavailable("Native venue model returned an invalid binding.")
            selected[refs[choice]] = evidence

        options = provider(runtime, actions, record=capture, **(kwargs | dict(
            maximum_level_gains=(dose,), observed_defeat=self.target.aftermath,
            allow_above_reference=True, minimum_ready_members=1,
            maximum_recoveries=max(kwargs.get("maximum_recoveries",0),1),
            prepare_transport_escort=False, restore_completed_target=True,
            restore_exhausted_partial=True)))
        result = tuple((binding, facts) for binding, facts in options
                       if binding.binding_ref in selected and facts.target_level == offered_level)
        if len(result) > 1:
            raise StarterWorkshopUnavailable("The same starter target has ambiguous venue bindings.")
        if result:
            self._current_offer = result[0][0].binding_ref
            record("starter-workshop-native-offer", self.public_dict() |
                   dict(binding=self._current_offer, effort_source="frozen_native_venue_model"))
        return result

    @staticmethod
    def _singleton(options, binding, readiness):
        if isinstance(options, RedPlayerSupport):
            base = options.bindings
            readiness = options.readiness
        else:
            base = options.original_bindings
        candidates = tuple(
            replace(o, availability=GoalAvailability.UNAVAILABLE, estimated_effort=None,
                    estimated_risk=None, unavailable_reason=GoalUnavailableReason.TEMPORARILY_BLOCKED,
                    resource_quote=None)
            if o.availability is GoalAvailability.AVAILABLE else o
            for o in base.opportunities if o.binding_ref != binding.binding_ref
        )
        return RedPlayerSupport(GoalBindingSet((binding.opportunity, *candidates), (binding,)), readiness)

    def protect_menu(self, options, facts, *, readiness=None, record, needs_pp=False):
        """Use native recovery or the authenticated workshop while the target remains open."""
        self.observe_boundary(facts, record)
        if self.target is None or isinstance(options, PlayerBudgetStop):
            return options
        if isinstance(options, RedPlayerSupport):
            admitted = (options.binding,)
        else:
            admitted = tuple(options.binding(i) for i in options.menu.available_indices)
        control = next((b for b in admitted if b.kind is GoalKind.RECOVER_CONTROL), None)
        if control is not None:
            return self._singleton(options, control, readiness)
        target = next((b for b in admitted if b.kind is GoalKind.DEVELOP_TEAM
                       and b.binding_ref == self._current_offer), None)
        if target is not None:
            return self._singleton(options, target, readiness)
        starter = self._starter(facts)
        if needs_pp or starter["hp"] < starter["max_hp"] or starter.get("status") not in (None, "healthy"):
            healing = [b for b in admitted if b.kind is GoalKind.RESTORE_TEAM]
            if len(healing) == 1:
                return self._singleton(options, healing[0], readiness)
            if len(healing) > 1:
                raise StarterWorkshopUnavailable("No uniquely authenticated starter recovery was offered.")
        raise StarterWorkshopUnavailable("No executable starter workshop or legitimate recovery was offered.")
