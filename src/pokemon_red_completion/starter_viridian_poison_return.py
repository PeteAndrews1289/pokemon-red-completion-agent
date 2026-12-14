"""Private starter-only Viridian return and no-input preparation quote."""
from dataclasses import dataclass
from hashlib import sha256

from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_sight import Gen1TrainerSightProjector
from .goal_manager import GoalDecisionOutcome
from .lavender import GEN1_FIELD_POISON_STEP_PERIOD
from .observation import EventFlag, ItemId, MapId, event_flag_is_set
from .red_faint_recovery import (
    RedFaintAwareFieldRestoreGoalProvider,
    plan_faint_aware_recovery,
    verify_field_recovery,
)
from .red_party_preparation import observe_preparation_members
from .red_player_fly import _noncombat_fly_world
from .red_training_ground_route import ground_route_capability_projector
from .route_plan import RoutePlanningError

_ROM_SHA256 = "5ca7ba01642a3b27b0cc0b5349b52792795b62d3ed977e98a09390659af96b7b"
_VIRIDIAN_MART_AT = (5, 2)
_VIRIDIAN_CENTER_AT = (3, 3)
_POISON = 0x08
_ANTIDOTE_ONLY = frozenset({ItemId.ANTIDOTE})
_LEAD_ONLY = frozenset({0})


class UnsafeViridianPoisonReturn(RuntimeError):
    """No walking inputs authorized at the current poisoned field boundary."""


@dataclass(frozen=True)
class AntidoteUse:
    before_sha256: str
    after_sha256: str
    actions: int
    frames: int
    before_bag: tuple
    after_bag: tuple

    def accept_debit(self, expected_bag):
        """Permit exactly one verified used Antidote from the expected inventory."""
        if (
            self.before_bag != expected_bag
            or self.after_bag != bag_after_one_antidote(expected_bag)
            or self.actions <= 0
            or self.frames <= 0
            or self.before_sha256 == self.after_sha256
        ):
            raise ValueError("Viridian Antidote transaction differs from its expected debit")
        return self.after_bag


def bag_after_one_antidote(bag):
    if not dict(bag).get(int(ItemId.ANTIDOTE), 0):
        raise ValueError("Viridian cure requires an earlier owned Antidote")
    return tuple(
        (item, quantity - (item == ItemId.ANTIDOTE))
        for item, quantity in bag
        if quantity > 1 or item != ItemId.ANTIDOTE
    )


def planned_poison_ticks(steps):
    if type(steps) is not int or steps < 0:
        raise ValueError("Viridian return needs a known non-negative walking bound")
    return (steps + GEN1_FIELD_POISON_STEP_PERIOD - 1) // GEN1_FIELD_POISON_STEP_PERIOD


def _quote_path(route, reader, emulator, raw, destination_map, destination_at):
    observer = Gen1TraversalObserver(
        reader,
        hazard_projector=Gen1TrainerSightProjector(
            route.rom, reader, full_event_offsets=route.full_event_offsets
        ),
        capability_projector=ground_route_capability_projector(route, emulator),
    )
    start = observer.observe()
    if (
        not route.observe_terrain
        or route.excluded_maps
        or not start.ready
        or start.interruption is not None
        or start.mode != "land"
        or raw.battle_state
        or (start.map_id, start.at) != (raw.map_id, (raw.player_y, raw.player_x))
        or emulator.pressed_buttons
        or reader.read_bottom_dialogue_box_visible()
    ):
        raise RoutePlanningError("Viridian quote requires an exact ready land boundary")
    world = _noncombat_fly_world(route.route_world.with_current_observation(reader), raw)
    return world.plan_feasible_to_map(start, int(destination_map), goal_at=destination_at)


def quote_precourse_antidote(route, reader, emulator):
    """Return a priced legal resource quote only. The caller owns offer selection."""
    raw = reader.read()
    if (
        raw.map_id not in {MapId.VIRIDIAN_CITY, MapId.VIRIDIAN_POKECENTER, MapId.VIRIDIAN_FOREST}
        or not raw.party_status
        or raw.party_status[0] != 0
        or not event_flag_is_set(raw.event_flags, EventFlag.OAK_GOT_PARCEL)
        or reader.read_oaks_errand_state(raw).mart_script != 2
        or raw.bag_items is None
        or len(raw.bag_items) >= 20
        or dict(raw.bag_items).get(int(ItemId.ANTIDOTE), 0)
    ):
        return None
    rom = route.rom
    if (
        sha256(rom).hexdigest() != _ROM_SHA256
        or rom[0x1D47D:0x1D48B] != bytes.fromhex("fa4ed7cb47200521e054180321ea")
        or rom[0x1D4EA:0x1D4EC] != bytes.fromhex("4224")
        or rom[0x2442:0x2449] != bytes.fromhex("fe04040b0f0cff")
        or rom[0x4626:0x4629] != bytes.fromhex("000100")
    ):
        raise ValueError("Viridian clerk stock or its native sale price differs")
    price = int(rom[0x4626:0x4629].hex())
    if raw.player_money < price:
        return None
    try:
        path = _quote_path(route, reader, emulator, raw, MapId.VIRIDIAN_MART, _VIRIDIAN_MART_AT)
    except RoutePlanningError:
        return None
    return {
        "map_id": int(MapId.VIRIDIAN_MART),
        "clerk_approach_at": list(_VIRIDIAN_MART_AT),
        "facing": "left",
        "item_id": int(ItemId.ANTIDOTE),
        "listing_index": 1,
        "quantity": 1,
        "price": price,
        "cash_before": raw.player_money,
        "cash_if_selected": raw.player_money - price,
        "walking_steps_to_clerk": len(path.steps),
    }


def guard_viridian_return(
    *, route, reader, emulator, adapter, actions, record, plan, trainee_ref,
    home, destination, transaction_sink, continue_unfunded_native_return=False,
):
    """Allow an ordinary return, use one exact owned cure, or stop before walking."""
    raw = reader.read()
    if (
        (raw.map_id, home, destination)
        != (MapId.VIRIDIAN_FOREST, MapId.VIRIDIAN_POKECENTER, _VIRIDIAN_CENTER_AT)
        or not raw.party_status
        or raw.party_status[0] != _POISON
        or not raw.party_hp
        or not raw.party_hp[0]
    ):
        return
    members = observe_preparation_members(emulator, plan)
    lead = members[0] if members else None
    if lead is None or lead.specimen_ref != trainee_ref or lead.observation.slot != 1:
        raise UnsafeViridianPoisonReturn("observed poisoned starter does not bind lead")
    try:
        path = _quote_path(route, reader, emulator, raw, home, destination)
    except RoutePlanningError as error:
        if continue_unfunded_native_return:
            record("viridian-poison-return-unprotected", {"reason": "no_verified_return_quote"})
            return
        raise UnsafeViridianPoisonReturn("no authenticated ready Viridian return quote") from error
    tick_cap = planned_poison_ticks(len(path.steps))
    if raw.party_hp[0] > tick_cap:
        return
    quote = {
        "at": [raw.player_y, raw.player_x],
        "steps_to_center": len(path.steps),
        "planned_poison_tick_cap": tick_cap,
        "starter_hp": raw.party_hp[0],
        "specimen_ref": trainee_ref,
    }
    choice = plan_faint_aware_recovery(
        raw, allowed_items=_ANTIDOTE_ONLY, eligible_party_indices=_LEAD_ONLY
    )
    if choice is None or transaction_sink:
        reason = "no_owned_antidote" if choice is None else "single_cure_already_used"
        if continue_unfunded_native_return:
            record("viridian-poison-return-unprotected", dict(quote, reason=reason))
            return
        record("viridian-poison-return-withheld", dict(quote, reason=reason))
        raise UnsafeViridianPoisonReturn("planned Viridian return may exhaust HP with no Antidote allowance")
    observation = adapter.observe()
    if observation.raw != raw:
        raise UnsafeViridianPoisonReturn("Viridian cure native origin changed")
    offer = RedFaintAwareFieldRestoreGoalProvider(
        actions, reader, emulator, adapter,
        allowed_items=_ANTIDOTE_ONLY, eligible_party_indices=_LEAD_ONLY,
    ).offer(observation)
    if offer.binding is None:
        if continue_unfunded_native_return:
            record("viridian-poison-return-unprotected", dict(quote, reason="no_legal_antidote_binding"))
            return
        raise UnsafeViridianPoisonReturn("no legal owned Viridian Antidote binding")
    before_sha = sha256(emulator.save_state_bytes()).hexdigest()
    record("viridian-poison-return-cure-intent", dict(
        quote, item_id=int(ItemId.ANTIDOTE), party_index=0, before_sha256=before_sha
    ))
    report = offer.binding.execute()
    if offer.binding.verify(report).status is not GoalDecisionOutcome.SUCCEEDED:
        raise UnsafeViridianPoisonReturn("Viridian Antidote did not verify")
    after = reader.read()
    verify_field_recovery(
        choice, raw, after, allowed_items=_ANTIDOTE_ONLY, eligible_party_indices=_LEAD_ONLY
    )
    before_progress = [(m.specimen_ref, m.observation.experience) for m in members]
    after_progress = [
        (m.specimen_ref, m.observation.experience) for m in observe_preparation_members(emulator, plan)
    ]
    if before_progress != after_progress:
        raise UnsafeViridianPoisonReturn("Viridian cure changed party identity or experience")
    receipt = AntidoteUse(
        before_sha, sha256(emulator.save_state_bytes()).hexdigest(),
        report.actions_executed, report.frames_executed, raw.bag_items, after.bag_items,
    )
    receipt.accept_debit(raw.bag_items)
    transaction_sink.append(receipt)
    record("viridian-poison-return-cure-verified", dict(
        quote, item_id=int(ItemId.ANTIDOTE), party_index=0, before_sha256=receipt.before_sha256,
        after_sha256=receipt.after_sha256, actions=receipt.actions, frames=receipt.frames,
        before_bag=receipt.before_bag, after_bag=receipt.after_bag,
    ))

