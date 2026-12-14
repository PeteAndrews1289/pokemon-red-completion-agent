"""Observable trash-can search; never read the randomly chosen lock indices.

The search is deterministic mechanic support, not a learned puzzle policy.
Only visible attempts and opened-lock events inform its next interaction.
"""

from dataclasses import replace
from hashlib import sha256

from .actions import MacroAction, MacroActionKind
from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_sight import Gen1TrainerSightProjector, TrainerFacing
from .goal_manager import GoalFailureReason, GoalKind
from .goal_manager_runtime import ExecutableGoalBinding, GoalExecutionReport, GoalVerification
from .observation import MapId, event_flag_is_set
from .red_pc_storage import face_pc_boundary
from .red_player_field_goals import _field_ready
from .route_plan import RoutePlanningError

# Visible room geometry, in cartridge text/sign order. No hidden solution state.
CANS = tuple((y, x) for x in (1, 3, 5, 7, 9) for y in (7, 9, 11))


_FIELD_STEP_COUNTER = 0xD13B
_POISON = 0x08
_LOCK_EVENTS = (0x160, 0x161)


def _checked_gym_walk_plan(plan, map_id):
    steps = plan.steps
    if plan.segments or len(steps) >= 256:
        raise RuntimeError("Poisoned gym walk must remain on one observed local route")
    for step in steps:
        distance = sum(abs(a - b) for a, b in zip(step.source_at, step.expected_at, strict=True))
        if (step.source_map != map_id or step.expected_map != map_id
                or step.kind != "walk" or step.action_kind is not MacroActionKind.MOVE
                or distance != 1 or step.via or step.transient_at is not None):
            raise RuntimeError("Poisoned gym walk contains a noncardinal or nonlocal step")
    return len(steps)


def _verified_gym_walk(before, after, *, at, first, last, steps, actions):
    walked = (first - last) % 256
    if (
        before.map_id != int(MapId.VERMILION_GYM)
        or (after.map_id, after.player_y, after.player_x) != (before.map_id, *at)
        or not walked == steps <= actions < 256
        or after.event_flags != before.event_flags
        or before.party_hp is None or before.party_status is None
        or len(before.party_hp) != len(before.party_status)
    ):
        raise RuntimeError("Poisoned gym walk did not verify its planned native steps")
    poison_ticks = (first - 1) // 4 - (first - walked - 1) // 4
    losses = tuple(poison_ticks if hp > 0 and status & _POISON else 0
                   for hp, status in zip(before.party_hp, before.party_status, strict=True))
    if any(loss >= hp for loss, hp in zip(losses, before.party_hp, strict=True) if loss):
        raise RuntimeError("Poisoned gym walk requires a separate native faint settlement")
    expected = tuple(hp - loss for hp, loss in zip(before.party_hp, losses, strict=True))
    if tuple(after.party_hp or ()) != expected:
        raise RuntimeError("Gym search changed protected party_hp beyond verified native poison")
    return dict(steps=walked, step_counter_before=first, step_counter_after=last,
                poison_ticks=poison_ticks, party_hp_debits=losses, stance=at)


def _verified_can_interaction(walked, after, *, step_counter_unchanged):
    if (
        (after.map_id, after.player_y, after.player_x) != (walked.map_id, walked.player_y, walked.player_x)
        or not step_counter_unchanged
        or after.party_hp != walked.party_hp
    ):
        raise RuntimeError("Gym can interaction changed position, native steps or party HP")
    if walked.event_flags is None or after.event_flags is None:
        raise RuntimeError("Gym can interaction lacks visible lock events")
    baseline, terminal = bytearray(walked.event_flags), bytearray(after.event_flags)
    for flag in _LOCK_EVENTS:
        offset, bit = divmod(flag, 8)
        baseline[offset] &= ~(1 << bit)
        terminal[offset] &= ~(1 << bit)
    if baseline != terminal:
        raise RuntimeError("Gym can interaction changed a non-lock event")
    first, second = visible_locks(after)
    if second and (not first or not visible_locks(walked)[0]):
        raise RuntimeError("Gym can interaction opened the second lock without an observed first lock")


def visible_locks(raw):
    if raw.event_flags is None:
        raise ValueError("Gym lock observation is unavailable")
    return (event_flag_is_set(raw.event_flags, 0x161), event_flag_is_set(raw.event_flags, 0x160))


def next_can(history, locks):
    if all(locks):
        return None
    if locks[0]:
        first = next(
            (r["can"] for r in reversed(history) if not r["before"][0] and r["after"][0]), None
        )
        if first is None:
            raise ValueError("open first lock lacks observed interaction history")
        y, x = CANS[first]
        adjacent = [i for i, (yy, xx) in enumerate(CANS) if abs(yy - y) + abs(xx - x) == 2]
        # Red masks the second draw with the row's neighbor count. A mask
        # of 2 or 4 admits only the last neighbor among the positive draws.
        mask = len(adjacent)
        candidates = [can for slot, can in enumerate(adjacent, 1) if slot & mask == slot]
        # The original cartridge may also put the switch in the first can
        # of the room. Keep the legal interaction in the retry rotation.
        if 0 not in candidates:
            candidates.append(0)
        tries = sum(r["before"][0] and r.get("first_can") == first for r in history)
        return candidates[tries % len(candidates)]
    # The cartridge's room-entry and reset scripts can place the first
    # switch only at even indices. Continue the sweep after observed checks.
    searched = [r["can"] for r in history if not r["before"][0]]
    even_cans = range(0, len(CANS), 2)
    return even_cans[(searched[-1] // 2 + 1) % len(even_cans)] if searched else 0


def can_stances(index):
    y, x = CANS[index]
    return tuple(((y - f.delta[0], x - f.delta[1]), f) for f in TrainerFacing)


def gym_switch_binding(runtime, actions, *, route, history, record):
    if not _field_ready(runtime) or runtime.reader.read().map_id != int(MapId.VERMILION_GYM):
        return None
    raw = runtime.reader.read()
    locks = visible_locks(raw)
    index = next_can(history, locks)
    if index is None:
        return None
    start = Gen1TraversalObserver(
        runtime.reader,
        hazard_projector=Gen1TrainerSightProjector(
            route.rom, runtime.reader, full_event_offsets=True
        ),
    ).observe()
    plans = []
    for at, facing in can_stances(index):
        try:
            plan = route.route_world.plan_feasible_to_map(start, raw.map_id, goal_at=at)
        except RoutePlanningError:
            continue
        plans.append((plan, facing))
    if not plans:
        return None
    plan, facing = min(plans, key=lambda r: r[0].cost)
    source = runtime.emulator.save_state_bytes()
    used, terminal = False, None

    def execute():
        nonlocal used, terminal
        if used or runtime.emulator.save_state_bytes() != source or not _field_ready(runtime):
            raise ValueError("Gym switch interaction is stale or consumed")
        used = True
        a, f = actions.actions_executed, runtime.emulator.frame_count
        guarded = any(hp > 0 and status & _POISON
                      for hp, status in zip(raw.party_hp or (), raw.party_status or ()))
        walk_receipt = None
        if guarded:
            planned_steps = _checked_gym_walk_plan(plan, raw.map_id)
            initial_counter = runtime.emulator.read_u8(_FIELD_STEP_COUNTER)
        replace(route, destination_map=raw.map_id, destination_at=plan.terminal_at)(
            actions, runtime.reader, runtime.emulator
        )
        if guarded:
            walked = runtime.reader.read()
            walked_counter = runtime.emulator.read_u8(_FIELD_STEP_COUNTER)
            if not _field_ready(runtime):
                raise RuntimeError("Poisoned gym walk did not settle before can interaction")
            walk_receipt = _verified_gym_walk(
                raw, walked, at=plan.terminal_at, first=initial_counter, last=walked_counter,
                steps=planned_steps, actions=actions.actions_executed - a,
            )
        face_pc_boundary(actions, runtime.reader, facing.value)
        actions.execute(MacroAction(MacroActionKind.INTERACT))
        actions.execute(MacroAction(MacroActionKind.WAIT, repeat=120))
        for _ in range(32):
            if _field_ready(runtime):
                break
            actions.execute(MacroAction(MacroActionKind.CANCEL))
            actions.execute(MacroAction(MacroActionKind.WAIT, repeat=60))
        after = runtime.reader.read()
        protected_before_interaction = (walked, after) if walk_receipt is not None else (after,)
        if walk_receipt is not None:
            _verified_can_interaction(
                walked, after,
                step_counter_unchanged=runtime.emulator.read_u8(_FIELD_STEP_COUNTER) == walked_counter,
            )
            for view in protected_before_interaction:
                for key in ("party_levels", "party_max_hp", "party_count"):
                    if getattr(view, key) != getattr(raw, key):
                        raise RuntimeError("Gym search changed protected " + key)
        for key in (
            "map_id",
            "party_species_ids",
            "party_moves",
            "party_hp",
            "party_pp",
            "party_status",
            "player_money",
            "bag_items",
            "badge_bits",
            "battle_state",
        ):
            expected = getattr(walked, key) if key == "party_hp" and walk_receipt is not None else getattr(raw, key)
            if any(getattr(view, key) != expected for view in protected_before_interaction):
                raise RuntimeError("Gym search changed protected " + key)
        if not _field_ready(runtime):
            raise RuntimeError("Gym search failed to settle")
        row = dict(can=index, before=list(locks), after=list(visible_locks(after)))
        if locks[0]:
            row["first_can"] = next(
                r["can"] for r in reversed(history) if not r["before"][0] and r["after"][0]
            )
        record(row)
        history.append(row)
        terminal = runtime.emulator.save_state_bytes()
        return GoalExecutionReport(
            actions.actions_executed - a,
            runtime.emulator.frame_count - f,
            dict(
                support="visible_trash_can_search",
                attempt=row,
                objective_completed=False,
                hidden_lock_indices_read=False,
                **({"native_poison_walk": walk_receipt} if walk_receipt is not None else {}),
            ),
        )

    def verify(report):
        if (
            terminal is None
            or runtime.emulator.save_state_bytes() != terminal
            or not _field_ready(runtime)
        ):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()

    return ExecutableGoalBinding(
        "pokemon.red:gym-can:" + sha256(source).hexdigest(),
        GoalKind.ADVANCE_STORY,
        min(1.0, 0.02 + plan.cost / 3000),
        0.0,
        execute,
        verify,
        maximum_cash_debit=0,
    )
