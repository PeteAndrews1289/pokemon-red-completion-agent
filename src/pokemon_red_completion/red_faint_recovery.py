"""Opt-in one-item field recovery, including an owned Revive.

The goal model chooses recovery versus other goals. Item/target selection is a
declared deterministic skill, not learned item selection or free party healing.
Historical field-healing profiles and all-party-blackout handling are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .actions import MacroActionKind
from .executor import CountingExecutor
from .field_recovery import EmulatorState, recovery_item_hp
from .gen1_trainer_parties import TrainerPartyQuote
from .goal_manager import GoalFailureReason, GoalKind, GoalUnavailableReason
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .lavender import (
    DEFAULT_LAVENDER_TIMING,
    LavenderTiming,
    _close_menus,
    _select_bag_item,
    _select_cursor,
)
from .observation import ItemId, MenuCursorState, PokemonRedStateReader, RawGameState
from .red_elixir_plan import _same
from .red_goal_manager import PokemonRedGoalStateAdapter, RedGoalBindingOffer, RedGoalObservation
from .victory_road import _pulse


class RedFaintRecoveryError(ValueError):
    """A recovery boundary or exact item effect could not be verified."""


def field_bag_row(cursor: MenuCursorState) -> int:
    """Both native START layouts, with and without the Pokedex entry."""
    count = cursor.maximum_visible_index  # START stores its count, not last row.
    if (
        type(count) is not int
        or count not in (6, 7)
        or (cursor.top_x, cursor.top_y) != (11, 2)
        or type(cursor.selected_visible_index) is not int
        or not 0 <= cursor.selected_visible_index < count
    ):
        raise RedFaintRecoveryError("expected observed START menu before selecting ITEM")
    return count - 5


def _open_bag(
    actions: CountingExecutor,
    reader: PokemonRedStateReader,
    emulator: EmulatorState,
    timing: LavenderTiming,
) -> None:
    _pulse(actions, MacroActionKind.OPEN_MENU, frames=timing.wait_frames)
    for _ in range(8):
        cursor = reader.read_menu_cursor_state()
        row = field_bag_row(cursor)
        if cursor.selected_visible_index == row:
            _pulse(actions, MacroActionKind.CONFIRM, frames=timing.wait_frames)
            return
        _pulse(
            actions,
            MacroActionKind.MOVE,
            "down" if cursor.selected_visible_index < row else "up",
            frames=timing.wait_frames,
        )
    raise RedFaintRecoveryError("START menu ITEM selection exceeded its bound")


@dataclass(frozen=True, slots=True)
class FieldRecoveryChoice:
    party_index: int
    item: ItemId
    expected_hp: int
    expected_status: int


def plan_faint_aware_recovery(
    raw: RawGameState,
    *,
    allowed_items: frozenset[ItemId] | None = None,
    eligible_party_indices: frozenset[int] | None = None,
    prioritize_status_cure: bool = False,
) -> FieldRecoveryChoice | None:
    """Choose one useful owned item, fainted first then lowest HP fraction.

    Narrow HP items are preferred over Full Restore. A partial HP gain is a
    real one-item outcome; it is never represented as a fully restored party.
    """
    if type(prioritize_status_cure) is not bool:
        raise RedFaintRecoveryError("status-cure priority must be an explicit boolean")
    hp, maximum, status = raw.party_hp, raw.party_max_hp, raw.party_status
    if (
        raw.battle_state != 0
        or type(raw.party_count) is not int
        or not 1 <= raw.party_count <= 6
        or hp is None
        or maximum is None
        or status is None
        or not len(hp) == len(maximum) == len(status) == raw.party_count
        or any(type(v) is not int for values in (hp, maximum, status) for v in values)
        or any(
            not 0 <= h <= m or m < 2 or not 0 <= s <= 255
            for h, m, s in zip(hp, maximum, status, strict=True)
        )
        or not any(hp)
        or raw.bag_items is None
    ):
        raise RedFaintRecoveryError("field recovery requires a coherent living field party")
    if len(dict(raw.bag_items)) != len(raw.bag_items) or any(
        type(i) is not int or type(q) is not int or i <= 0 or not 1 <= q <= 99
        for i, q in raw.bag_items
    ):
        raise RedFaintRecoveryError("field recovery inventory differs")
    bag = dict(raw.bag_items)
    if allowed_items is not None:
        if type(allowed_items) is not frozenset or any(
            type(i) is not ItemId for i in allowed_items
        ):
            raise RedFaintRecoveryError("field recovery item restriction must be typed and frozen")
        bag = {i: q for i, q in bag.items() if i in allowed_items}
    if eligible_party_indices is not None and (
        type(eligible_party_indices) is not frozenset
        or not eligible_party_indices
        or any(type(i) is not int or not 0 <= i < len(hp) for i in eligible_party_indices)
    ):
        raise RedFaintRecoveryError("invalid explicit recovery recipients")
    eligible = range(len(hp)) if eligible_party_indices is None else eligible_party_indices

    def curable(i):
        if not status[i]:
            return False
        narrow = (
            ItemId.ANTIDOTE
            if status[i] == 8
            else ItemId.PARLYZ_HEAL
            if status[i] == 64
            else ItemId.AWAKENING
            if 1 <= status[i] <= 7
            else None
        )
        return bool(
            bag.get(int(ItemId.FULL_RESTORE), 0)
            or bag.get(int(ItemId.FULL_HEAL), 0)
            or (narrow is not None and bag.get(int(narrow), 0))
        )

    order = sorted(
        eligible,
        key=lambda i: (
            (0 if hp[i] == 0 else 1 if curable(i) else 2) if prioritize_status_cure else 0,
            hp[i] / maximum[i],
            i,
        ),
    )
    for i in order:
        if hp[i] == 0:
            if bag.get(int(ItemId.REVIVE), 0):
                # Gen I shifts the unsigned max HP right once; status is unchanged.
                return FieldRecoveryChoice(i, ItemId.REVIVE, maximum[i] // 2, status[i])
            continue
        narrow = (
            ItemId.ANTIDOTE
            if status[i] == 0x08
            else ItemId.PARLYZ_HEAL
            if status[i] == 0x40
            else ItemId.AWAKENING
            if 1 <= status[i] <= 7
            else None
        )
        if narrow is not None and bag.get(int(narrow), 0):
            return FieldRecoveryChoice(i, narrow, hp[i], 0)
        items = (
            (
                ItemId.FULL_RESTORE,
                ItemId.FULL_HEAL,
                ItemId.POTION,
                ItemId.SUPER_POTION,
                ItemId.HYPER_POTION,
                ItemId.MAX_POTION,
            )
            if status[i] and hp[i] < maximum[i]
            else (ItemId.FULL_HEAL, ItemId.FULL_RESTORE)
            if status[i]
            else (
                ItemId.POTION,
                ItemId.SUPER_POTION,
                ItemId.HYPER_POTION,
                ItemId.MAX_POTION,
                ItemId.FULL_RESTORE,
            )
        )
        for item in items:
            if not bag.get(int(item), 0):
                continue
            after_hp = recovery_item_hp(item, hp[i], maximum[i])
            after_status = 0 if item in (ItemId.FULL_RESTORE, ItemId.FULL_HEAL) else status[i]
            if (after_hp, after_status) != (hp[i], status[i]):
                return FieldRecoveryChoice(i, item, after_hp, after_status)
    return None


def verify_field_recovery(
    choice: FieldRecoveryChoice,
    before: RawGameState,
    after: RawGameState,
    *,
    allowed_items: frozenset[ItemId] | None = None,
    eligible_party_indices: frozenset[int] | None = None,
    prioritize_status_cure: bool = False,
) -> None:
    """Exactly one item and one declared HP/status effect; no unrelated mutation."""
    if (
        plan_faint_aware_recovery(
            before,
            allowed_items=allowed_items,
            eligible_party_indices=eligible_party_indices,
            prioritize_status_cure=prioritize_status_cure,
        )
        != choice
    ):
        raise RedFaintRecoveryError("field recovery choice differs from its origin")
    assert before.party_hp is not None and before.party_status is not None
    assert before.bag_items is not None
    hp, status = list(before.party_hp), list(before.party_status)
    hp[choice.party_index], status[choice.party_index] = choice.expected_hp, choice.expected_status
    bag = tuple(
        (item, left)
        for item, qty in before.bag_items
        if (left := qty - int(item == choice.item)) > 0
    )
    stable = (
        "game_started",
        "battle_state",
        "map_id",
        "player_x",
        "player_y",
        "player_money",
        "party_count",
        "badge_bits",
        "event_flags",
        "party_species_ids",
        "party_levels",
        "party_max_hp",
        "party_moves",
        "party_pp",
    )
    if (
        any(not _same(getattr(before, name), getattr(after, name)) for name in stable)
        or not _same(after.bag_items, bag)
        or not _same(after.bag_item_ids, tuple(i for i, _ in bag))
        or not _same(after.party_hp, tuple(hp))
        or not _same(after.party_status, tuple(status))
    ):
        raise RedFaintRecoveryError("field recovery item effect or preservation differs")


def coverage_restoring_revive(
    raw: RawGameState, quote: TrainerPartyQuote
) -> FieldRecoveryChoice | None:
    """Find a unique owned Revive that makes the known whole roster coverable."""
    from .party import StatusCondition
    from .red_party import PartyReadError, party_observation_from_raw
    from .red_trainer_party import RedTrainerPartyError, plan_trainer_party

    revive = frozenset({ItemId.REVIVE})
    if (
        raw.battle_state != 0
        or not any(raw.party_hp or ())
        or not dict(raw.bag_items or ()).get(int(ItemId.REVIVE))
    ):
        return None
    try:
        party = party_observation_from_raw(raw)
    except PartyReadError:
        return None

    def covers(candidate):
        try:
            plan_trainer_party(
                candidate, quote, minimum_hp_ratio=0.0, allow_fainted_reserves=True,
                maximum_level_deficit=5, allow_status=True,
            )
        except RedTrainerPartyError:
            return False
        return True

    if covers(party):
        return None
    qualifying = []
    for index, member in enumerate(party.members):
        if member.hp:
            continue
        choice = plan_faint_aware_recovery(
            raw, eligible_party_indices=frozenset({index}), allowed_items=revive
        )
        if choice is None:
            continue
        revived = replace(member, hp=choice.expected_hp, status=StatusCondition.HEALTHY)
        projected = replace(party, members=party.members[:index] + (revived,) + party.members[index + 1:])
        if covers(projected):
            qualifying.append(choice)
    return qualifying[0] if len(qualifying) == 1 else None


@dataclass(slots=True)
class RedFaintAwareFieldRestoreGoalProvider:
    actions: CountingExecutor
    reader: PokemonRedStateReader
    emulator: EmulatorState
    adapter: PokemonRedGoalStateAdapter
    kind: GoalKind = GoalKind.RESTORE_TEAM
    allowed_items: frozenset[ItemId] | None = None
    eligible_party_indices: frozenset[int] | None = None
    prioritize_status_cure: bool = False
    revive_for_trainer: TrainerPartyQuote | None = None

    def offer(self, observation: RedGoalObservation) -> RedGoalBindingOffer:
        if (
            not observation.input_ready
            or self.emulator.pressed_buttons
            or self.reader.read_bottom_dialogue_box_visible()
        ):
            return RedGoalBindingOffer.unavailable(
                self.kind, GoalUnavailableReason.TEMPORARILY_BLOCKED
            )
        try:
            if (
                self.revive_for_trainer is not None
                and self.eligible_party_indices is None
                and self.allowed_items is None
            ):
                preferred = coverage_restoring_revive(observation.raw, self.revive_for_trainer)
                if preferred is not None:
                    return replace(
                        self, revive_for_trainer=None,
                        eligible_party_indices=frozenset({preferred.party_index}),
                        allowed_items=frozenset({preferred.item}),
                    ).offer(observation)
            choice = plan_faint_aware_recovery(
                observation.raw,
                allowed_items=self.allowed_items,
                eligible_party_indices=self.eligible_party_indices,
                prioritize_status_cure=self.prioritize_status_cure,
            )
        except RedFaintRecoveryError:
            return RedGoalBindingOffer.unavailable(
                self.kind, GoalUnavailableReason.MISSING_CAPABILITY
            )
        if choice is None:
            needy = any(
                h < m or s
                for h, m, s in zip(
                    observation.raw.party_hp or (),
                    observation.raw.party_max_hp or (),
                    observation.raw.party_status or (),
                    strict=True,
                )
            )
            return RedGoalBindingOffer.unavailable(
                self.kind,
                GoalUnavailableReason.MISSING_RESOURCE
                if needy
                else GoalUnavailableReason.NO_LEGAL_TARGET,
            )
        claimed = False
        allowed_items = self.allowed_items
        eligible_party_indices = self.eligible_party_indices
        prioritize_status_cure = self.prioritize_status_cure
        before = observation.raw
        assert before.party_hp is not None
        receipt = {
            "schema": "pokemon.red.faint-aware-field-recovery.v1",
            "bounded": True,
            "owned_items_consumed": 1,
            "party_index": choice.party_index,
            "item_id": int(choice.item),
            "before_hp": before.party_hp[choice.party_index],
            "after_hp": choice.expected_hp,
            "after_status": choice.expected_status,
            "target_selection": (
                "deterministic_fainted_then_curable_status_then_lowest_hp_fraction"
                if prioritize_status_cure
                else "deterministic_fainted_then_lowest_hp_fraction"
            ),
            "prioritize_status_cure": prioritize_status_cure,
            "eligible_party_indices": (
                None if eligible_party_indices is None else sorted(eligible_party_indices)
            ),
            "learned_authority": "goal_choice_only",
            "whole_party_restored": False,
        }

        def execute() -> GoalExecutionReport:
            nonlocal claimed
            if claimed:
                raise RedFaintRecoveryError("field recovery offer already consumed")
            claimed = True
            if (
                self.adapter.observe() != observation
                or self.allowed_items != allowed_items
                or self.eligible_party_indices != eligible_party_indices
                or self.prioritize_status_cure is not prioritize_status_cure
                or self.emulator.pressed_buttons
                or self.reader.read_bottom_dialogue_box_visible()
                or not self.reader.read_input_readiness().ready
            ):
                raise RedFaintRecoveryError("field recovery origin changed before input")
            start_actions, start_frames = self.actions.actions_executed, self.emulator.frame_count
            timing = DEFAULT_LAVENDER_TIMING
            _open_bag(self.actions, self.reader, self.emulator, timing)
            _select_bag_item(self.actions, self.emulator, choice.item, timing)
            _pulse(self.actions, MacroActionKind.CONFIRM)
            _pulse(self.actions, MacroActionKind.CONFIRM, frames=240)
            _select_cursor(self.actions, self.emulator, choice.party_index, timing)
            _pulse(self.actions, MacroActionKind.CONFIRM)
            for _ in range(24):
                current = self.reader.read()
                if current.bag_items != before.bag_items:
                    # Never confirm again after any consumption, even a wrong effect.
                    verify_field_recovery(
                        choice,
                        before,
                        current,
                        allowed_items=allowed_items,
                        eligible_party_indices=eligible_party_indices,
                        prioritize_status_cure=prioritize_status_cure,
                    )
                    _close_menus(self.actions, self.reader, timing)
                    _close_observed_recovery_start(self.actions, self.reader, timing)
                    after = self.adapter.observe()
                    verify_field_recovery(
                        choice,
                        before,
                        after.raw,
                        allowed_items=allowed_items,
                        eligible_party_indices=eligible_party_indices,
                        prioritize_status_cure=prioritize_status_cure,
                    )
                    if not after.input_ready or self.emulator.pressed_buttons:
                        raise RedFaintRecoveryError("field recovery controls did not settle")
                    return GoalExecutionReport(
                        actions_executed=self.actions.actions_executed - start_actions,
                        frames_executed=self.emulator.frame_count - start_frames,
                        evidence=dict(receipt),
                    )
                _pulse(self.actions, MacroActionKind.CONFIRM)
            raise RedFaintRecoveryError("field recovery item was not consumed within bound")

        def verify(report: GoalExecutionReport) -> GoalVerification:
            after = self.adapter.observe()
            try:
                verify_field_recovery(
                    choice,
                    before,
                    after.raw,
                    allowed_items=allowed_items,
                    eligible_party_indices=eligible_party_indices,
                    prioritize_status_cure=prioritize_status_cure,
                )
            except RedFaintRecoveryError:
                return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
            if (
                not claimed
                or report.actions_executed <= 0
                or report.evidence != receipt
                or not after.input_ready
                or self.emulator.pressed_buttons
                or after.collection_observation != observation.collection_observation
                or self.adapter.graph.completed_ids(after.game_state)
                != self.adapter.graph.completed_ids(observation.game_state)
            ):
                return GoalVerification.failed(GoalFailureReason.WORLD_STATE_DIVERGED)
            return GoalVerification.succeeded()

        return RedGoalBindingOffer.available(
            ExecutableGoalBinding(
                binding_ref="pokemon.red:recovery:one-owned-faint-aware-item",
                kind=self.kind,
                estimated_effort=0.08,
                estimated_risk=0.03,
                execute=execute,
                verify=verify,
            )
        )



def _close_observed_recovery_start(actions, reader, timing):
    if not getattr(reader, "read_overworld_start_menu_visible", lambda: False)():
        return False
    cursor = reader.read_menu_cursor_state()
    if cursor.selected_visible_index != field_bag_row(cursor):
        raise RedFaintRecoveryError("recovery START cursor differs from ITEM")
    _pulse(actions, MacroActionKind.CANCEL, frames=timing.wait_frames)
    if reader.read_overworld_start_menu_visible():
        raise RedFaintRecoveryError("recovery START remained open after cancellation")
    return True


def _retained_item_bag_visible(reader) -> bool:
    read_cursor = getattr(reader, "read_menu_cursor_state", None)
    read_rows = getattr(reader, "read_screen_text_rows", None)
    if not callable(read_cursor) or not callable(read_rows):
        return False
    rows = read_rows()
    if len(rows) != 18 or rows[10].strip() != "CANCEL" or rows[14].strip() != "EXIT":
        return False
    cursor = read_cursor()
    if (
        (cursor.top_x, cursor.top_y) != (5, 4)
        or not 0 <= cursor.selected_visible_index <= cursor.maximum_visible_index <= 2
    ):
        return False
    selected_y = cursor.top_y + 2 * cursor.selected_visible_index
    return rows[selected_y][cursor.top_x:cursor.top_x + 1] == ">"


def retained_field_item_menu(runtime, actions, parent):
    from hashlib import sha256
    import json
    from pathlib import Path
    from .goal_manager import GoalOpportunity, GoalAvailability
    from .goal_manager_runtime import GoalBindingSet
    from .red_player_field_goals import _field_ready

    reader = getattr(runtime, "reader", None)
    emulator = runtime.emulator
    if emulator.pressed_buttons:
        return None
    start_visible = getattr(reader, "read_overworld_start_menu_visible", lambda: False)()
    bag_visible = not start_visible and _retained_item_bag_visible(reader)
    if not start_visible and not bag_visible:
        return None
    if start_visible:
        cursor = reader.read_menu_cursor_state()
        if cursor.selected_visible_index != field_bag_row(cursor):
            return None
    parent=Path(parent)
    if not (parent/'RESULT.json').is_file():
        return None
    result=json.loads((parent/'RESULT.json').read_bytes())
    source=emulator.save_state_bytes()
    state=sha256(source).hexdigest()
    ctx=(parent/'CONTEXT.json').read_bytes()
    if (not result.get('released') or not result.get('paired_context_authenticated') or (not bag_visible and result.get('field_ready') is not False)
            or (parent/'terminal.state').read_bytes()!=source or result.get('state_sha256')!=state
            or result.get('context_sha256')!=sha256(ctx).hexdigest() or json.loads(ctx)['state_sha256']!=state):
        return None
    outcomes=result.get('episode',{}).get('outcomes') or ()
    if not outcomes:
        return None
    outcome=outcomes[-1]
    chain = outcome.get("error_chain") or ()
    if outcome.get("terminal_state_sha256") != state or outcome.get("failure_phase") != "execution":
        return None
    if bag_visible:
        if (
            not outcome.get("safe_terminal")
            or outcome.get("selected_kind") != "advance_story"
            or len(chain) != 2
            or chain[0].get("error_type") != "RouteExecutionError"
            or chain[0].get("reason_code") != "planner_no_route"
            or chain[1].get("error") != "the observed party cannot use Cut"
        ):
            return None
    elif (
        len(chain) != 2 or chain[0].get("error_type") != "RedLeagueFundingExecutionError"
        or chain[1].get("error_type") != "RedFaintRecoveryError"
        or chain[1].get("error") != "field recovery controls did not settle"
        or outcome.get("selected_kind") != "resupply"
    ):
        return None
    raw=reader.read()
    baseline=outcome['after']['diagnostics']
    if (raw.battle_state!=0 or raw.battle_state!=baseline['battle_state']
            or raw.player_money!=baseline['player_money'] or tuple(baseline['party_hp'])!=raw.party_hp
            or (raw.map_id,raw.player_y,raw.player_x)!=(baseline['map_id'],baseline['player_y'],baseline['player_x'])):
        return None
    dex=reader.read_pokedex_state().owned_species
    terminal=None
    def execute():
        nonlocal terminal
        if terminal is not None or emulator.save_state_bytes()!=source:
            raise RedFaintRecoveryError('held recovery ITEM cursor changed')
        a,f=actions.actions_executed,emulator.frame_count
        timing = DEFAULT_LAVENDER_TIMING
        if bag_visible:
            from dataclasses import replace

            if not _retained_item_bag_visible(reader):
                raise RedFaintRecoveryError("retained Bag is no longer visible")
            timing = replace(timing, wait_frames=60)
            _pulse(actions, MacroActionKind.CANCEL, frames=timing.wait_frames)
        if not _close_observed_recovery_start(actions, reader, timing):
            raise RedFaintRecoveryError('held recovery START is no longer rendered')
        after=reader.read()
        protected=('map_id','player_y','player_x','party_species_ids','party_hp','party_max_hp','party_levels',
                   'party_status','party_moves','party_pp','bag_items','player_money','badge_bits','event_flags','battle_state')
        if (not _field_ready(runtime) or (bag_visible and _retained_item_bag_visible(reader))
                or any(getattr(after,k)!=getattr(raw,k) for k in protected)
                or reader.read_pokedex_state().owned_species!=dex):
            raise RedFaintRecoveryError('closing recovery START changed protected state')
        terminal=emulator.save_state_bytes()
        return GoalExecutionReport(actions.actions_executed-a,emulator.frame_count-f,
            dict(support='close_observed_field_item_menu',additional_items_consumed=0,model_queries=0))
    def verify_result(report):
        if terminal is not None and emulator.save_state_bytes()==terminal and _field_ready(runtime):
            return GoalVerification.succeeded()
        return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
    binding=ExecutableGoalBinding('pokemon.red:retained-field-item-menu:'+state,GoalKind.RECOVER_CONTROL,
                                  0,0,execute,verify_result)
    unavailable=GoalOpportunity(binding.binding_ref+':settlement-only',GoalKind.ADVANCE_STORY,GoalAvailability.UNAVAILABLE,
                                unavailable_reason=GoalUnavailableReason.TEMPORARILY_BLOCKED)
    return GoalBindingSet((binding.opportunity,unavailable),(binding,))
