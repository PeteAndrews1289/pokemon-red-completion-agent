"""Offer the verified owned recovery sequence once before the first Agatha battle."""
from dataclasses import replace

from .observation import EventFlag, ItemId, MapId, event_flag_is_set
from .red_elixir_plan import RedElixirPlanError, plan_field_elixir
from .red_faint_recovery import RedFaintAwareFieldRestoreGoalProvider
from .red_field_pp_restore import RedFieldPpRestoreGoalProvider


used = set()


def offer_agatha_lead_restore(runtime, actions, observation, origin):
    raw = observation.raw
    if (
        raw.map_id != MapId.BRUNOS_ROOM or raw.battle_state
        or not observation.input_ready or runtime.emulator.pressed_buttons
        or not event_flag_is_set(raw.event_flags, EventFlag.BEAT_BRUNO)
        or event_flag_is_set(raw.event_flags, EventFlag.BEAT_AGATHA)
        or not raw.party_species_ids or raw.party_species_ids[0] != 28
        or not raw.party_levels or max(raw.party_levels[1:], default=0) + 10 > raw.party_levels[0]
        or raw.party_hp[0] <= 0 or raw.party_status[0]
    ):
        return None

    if ItemId.FULL_RESTORE not in used:
        if 3 * raw.party_hp[0] > 2 * raw.party_max_hp[0]:
            return None
        item = ItemId.FULL_RESTORE
        provider = RedFaintAwareFieldRestoreGoalProvider(
            actions, runtime.reader, runtime.emulator, runtime.adapter,
            allowed_items=frozenset({item}), eligible_party_indices=frozenset({0}),
        )
    else:
        item = ItemId.ELIXIR
        if item in used or raw.party_hp[0] != raw.party_max_hp[0]:
            return None
        best_pp = sum(pp & 63 for move, pp in zip(raw.party_moves[0], raw.party_pp[0], strict=True)
                      if move in (57, 91))
        if best_pp > 6:
            return None
        try:
            plan = plan_field_elixir(raw, allow_fainted_reserves=True)
        except RedElixirPlanError:
            return None
        if plan.party_index != 0:
            return None
        provider = RedFieldPpRestoreGoalProvider(
            actions, runtime.reader, runtime.emulator, runtime.adapter, allow_fainted_reserves=True,
        )

    binding = provider.offer(observation).binding
    if binding is None:
        return None

    def execute():
        if item in used:
            raise ValueError("First Agatha restoration was already used")
        report = binding.execute()
        used.add(item)
        return report

    return replace(binding, execute=execute)
