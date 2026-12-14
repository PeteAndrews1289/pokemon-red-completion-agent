"""Publish a real conditional move upgrade alongside the ordinary goal inventory."""
from pokemon_red_completion.living_dex_option_value import (
    LivingDexOptionAvailability, LivingDexOptionCandidate, LivingDexOptionFeatures, LivingDexOptionKind,
)
from pokemon_red_completion.player_option_challenge import OptionChallenge
from pokemon_red_completion.player_option_move_change import OptionMoveChange
from pokemon_red_completion.red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from pokemon_red_completion.red_live_option_menu import supplemental_live_option
from pokemon_red_completion.red_party_pp import decode_red_party_pp
from pokemon_red_completion.red_player_owned_machines import direct_attack_capacity

from ._dec08_observed_moon_coverage import NEW, OLD, strategy_option


def observed_moon_option(runtime, actions, *, rom):
    binding = strategy_option(runtime, actions, rom)
    if binding is None:
        return None
    raw = runtime.reader.read()
    recipient = raw.party_species_ids[0]
    charges = decode_red_party_pp(OLD, raw.party_pp[0]).moves[1]
    existing = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(OLD[1]))
    proposed = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(NEW[1]))
    old_pp = raw.party_pp[0]
    new_pp = (old_pp[0], proposed.max_pp, *old_pp[2:])
    current_capacity = direct_attack_capacity(recipient, OLD, old_pp)
    quoted_capacity = direct_attack_capacity(recipient, NEW, new_pp)
    stats = raw.party_stats[0] if raw.party_stats else None
    move = OptionMoveChange(
        proposed=proposed, removed=existing, proposed_current_pp=proposed.max_pp,
        proposed_maximum_pp=proposed.max_pp, removed_current_pp=charges.current_pp,
        removed_maximum_pp=charges.maximum_pp,
        recipient_attack=stats[0] if stats else None,
        recipient_special_attack=stats[3] if stats else None,
    )
    candidate = LivingDexOptionCandidate(
        binding_ref=binding.binding_ref,
        availability=LivingDexOptionAvailability.AVAILABLE,
        features=LivingDexOptionFeatures(
            LivingDexOptionKind.DEVELOP, 0.0,
            max(0.0, quoted_capacity - current_capacity) / max(1.0, quoted_capacity),
            binding.estimated_effort, binding.estimated_effort, 0.0, 0.0, 0.0, 0.2, 0.5,
        ),
        challenge=OptionChallenge(False, False, 0.0, 0.0, 0.0),
        move_change=move,
    )
    return supplemental_live_option(binding, candidate)
