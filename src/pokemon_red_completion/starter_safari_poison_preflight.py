"""Private native Safari poison gate. Never spends a recovery action."""
from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_trainer_sight import Gen1TrainerSightProjector
from .lavender import GEN1_FIELD_POISON_STEP_PERIOD
from .observation import ItemId, MapId
from .party import StatusCondition
from .red_faint_recovery import plan_faint_aware_recovery
from .red_party import decode_status
from .red_training_ground_route import ground_route_capability_projector
from .route_plan import RoutePlanningError

_NURSE_AT = (3, 3)
_NATIVE_CURES = frozenset({ItemId.ANTIDOTE, ItemId.FULL_HEAL, ItemId.FULL_RESTORE})


def party_walk_poisoned(raw):
    """Safari protects every party member, so any living poison can break stasis."""
    if not raw.party_hp or not raw.party_status or len(raw.party_hp) != len(raw.party_status):
        return False
    return any(hp and decode_status(status) is StatusCondition.POISON
               for hp, status in zip(raw.party_hp, raw.party_status, strict=True))


def require_safari_party_stasis(raw):
    if party_walk_poisoned(raw):
        raise ValueError("Safari requires curing walking poison before admission or protected travel")


def quote_safari_poison_recovery(runtime, route, raw):
    """Establish a currently legal recovery without selecting it or sending input."""
    reader, emulator = runtime.reader, runtime.emulator
    if (
        not party_walk_poisoned(raw) or raw.battle_state or emulator.pressed_buttons
        or not reader.read_input_readiness().ready or reader.read_bottom_dialogue_box_visible()
        or reader.read() != raw
    ):
        return None
    poisoned = tuple(
        i for i, (hp, status) in enumerate(zip(raw.party_hp, raw.party_status, strict=True))
        if hp and decode_status(status) is StatusCondition.POISON
    )
    observer = Gen1TraversalObserver(
        reader, hazard_projector=Gen1TrainerSightProjector(
            route.rom, reader, full_event_offsets=route.full_event_offsets
        ),
        capability_projector=ground_route_capability_projector(route, emulator),
    )
    native = observer.observe()
    if native.ready and native.interruption is None and native.mode == "land":
        from .red_player_fly import _noncombat_fly_world

        world = _noncombat_fly_world(route.route_world.with_current_observation(reader), raw)
        home = int(MapId.FUCHSIA_POKECENTER)
        try:
            path = world.plan_feasible_to_map(native, home, goal_at=_NURSE_AT)
        except RoutePlanningError:
            pass
        else:
            period = GEN1_FIELD_POISON_STEP_PERIOD
            debit = (len(path.steps) + period - 1) // period
            if all(raw.party_hp[i] > debit for i in poisoned):
                return {
                    "kind": "available_nurse_route",
                    "home": home,
                    "at": list(_NURSE_AT),
                    "steps": len(path.steps),
                    "maximum_planned_poison_ticks": debit,
                }
    if len(poisoned) == 1:
        current_item = plan_faint_aware_recovery(
            raw, allowed_items=_NATIVE_CURES, eligible_party_indices=frozenset(poisoned)
        )
        if current_item is not None:
            return {
                "kind": "available_owned_cure",
                "item": int(current_item.item),
                "party_index": current_item.party_index,
            }
    return None

