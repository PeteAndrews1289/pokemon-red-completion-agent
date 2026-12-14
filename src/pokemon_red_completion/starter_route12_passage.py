"""Scope the established Route 12 Flute passage to a protected starter campaign."""

from dataclasses import replace

from .observation import MapId
from .player_option_story_unit import OptionStoryUnit
from .red_party import PokemonRedPartyReader
from .red_snorlax_capture import route12_snorlax_passage_binding
from .starter_only_campaign import _ACTIVE


def quote_starter_route12_passage(runtime, actions, observation, *, rom):
    """Return strict custody and a noncombat story binding for the observed blocker."""
    campaign = _ACTIVE.get()
    if campaign is None or observation.raw.map_id != MapId.ROUTE_12:
        return False, None
    if not any(
        objective.id == "reach_fuchsia"
        for objective in runtime.adapter.graph.available_objectives(observation.game_state)
    ):
        return True, None
    refs = PokemonRedPartyReader(runtime.emulator).preparation_specimen_refs()
    if not refs or refs[0] != campaign.workshop.starter_ref:
        return True, None
    passage = route12_snorlax_passage_binding(runtime, actions, rom=rom)
    if passage is None:
        return True, None
    return True, replace(
        passage,
        estimated_effort=0.021,
        story_unit=OptionStoryUnit("interaction", True),
    )
