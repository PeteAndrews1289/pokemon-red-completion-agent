"""Optional member intents on the existing bounded preparation executor.

Nothing here chooses a member, changes a persistent role, or sends game input.
The outer goal policy selects one returned executor and retains its real costs.
"""

from collections.abc import Mapping
from dataclasses import replace

from .gen1_cartridge import EvolutionMethod, evolution_graph, internal_to_dex
from .party_preparation import (
    PreparationMember,
    PreparationPlan,
    PreparationPurpose,
    build_optional_preview_preparation_plan,
)
from .player_option_preparation import OptionPreparation
from .post_battle_strategy import BattleAftermath, BattleResult
from .provenance import canonical_sha256
from .red_battle_practice_cartridge import RedPracticeCartridge
from .red_party_preparation import observe_preparation_members
from .red_player_field_goals import routed_preparation_binding
from .red_player_preparation_binding import menu_preparation_route_quotes
from .scenario_lab import ScenarioPartition


def preparation_venue_rank(encounter_levels, travel_cost):
    """Disclosed level-band support; not a learned venue choice or XP promise.

    Prefer productive reachable bands to choosing low-level grass solely for
    its short approach. The caller must still prove reachability, nurse access
    and actual training results. Equal bands prefer cheaper travel. This reads
    decoded encounter levels, not species identities or previous outcomes.
    """
    if (
        not isinstance(encounter_levels, tuple)
        or not encounter_levels
        or any(type(level) is not int or not 1 <= level <= 100 for level in encounter_levels)
        or type(travel_cost) not in (int, float)
        or not 0 <= travel_cost < float("inf")
    ):
        raise ValueError("preparation venue requires actual levels and finite travel cost")
    return -sum(encounter_levels) / len(encounter_levels), travel_cost


def preparation_venue_within_party_band(encounter_levels, party_levels):
    """Optional decoded-band screen for a weak fresh party, not a win promise.

    Keep the existing productivity ranking, but exclude average wild bands
    above the actual strongest member. This does not select a trainee, goal or
    route, require grinding, or predict type matchups and critical hits.
    """
    preparation_venue_rank(encounter_levels, 0)
    if (
        not isinstance(party_levels, tuple)
        or not party_levels
        or any(type(level) is not int or not 1 <= level <= 100 for level in party_levels)
    ):
        raise ValueError("venue screening requires actual party levels")
    return sum(encounter_levels) / len(encounter_levels) <= max(party_levels)


def member_preparation_plans(
    plan: PreparationPlan,
    members: tuple[PreparationMember, ...],
    *,
    opponent_levels: tuple[int, ...],
    forecast_ref: str,
    cartridge: RedPracticeCartridge,
    evolutions: Mapping[int, int | None],
    maximum_level_gain: int = 3,
    reference_mode: str = "median",
    allow_above_reference: bool = False,
    observed_defeat: BattleAftermath | None = None,
) -> tuple[tuple[PreparationPlan, OptionPreparation], ...]:
    """One temporary target per eligible observed member; no lowest-slot priority.

    Existing field/collection roles stay excluded. Undecided catches are optional
    candidates, not automatically assigned permanent combat duty. The dose retains
    the existing three-level ceiling. By default it cannot exceed the selected
    opposition reference. A typed observed loss permits explicit short contrasts
    above it; the native port admits only typed TRAIN or DEVELOPMENT scope.
    The caller authenticates the loss and source ancestry. Roles and the actual
    opposition quote are never edited to manufacture a target.
    """
    from .starter_only_campaign import scoped_native_faint_workshop
    if type(allow_above_reference) is not bool or (
        allow_above_reference
        and not scoped_native_faint_workshop()
        and (
            not isinstance(observed_defeat, BattleAftermath)
            or observed_defeat.result is not BattleResult.LOST
        )
    ):
        raise ValueError("above-reference option requires an observed defeat")
    if len(members) != len(plan.roster) or {m.specimen_ref for m in members} != {
        m.specimen_ref for m in plan.roster
    }:
        raise ValueError("member inventory changed; reassess the retained roster")
    choices = []
    for member in members:
        if member.purpose not in (PreparationPurpose.COMBAT, PreparationPurpose.UNDECIDED):
            continue
        mon = member.observation
        if mon.experience is None:
            continue
        temporary = replace(
            member,
            purpose=PreparationPurpose.COMBAT,
            purpose_reason="optional temporary member preparation",
            milestone_level=None,
        )
        roster = tuple(temporary if m.specimen_ref == member.specimen_ref else m for m in members)
        quoted = build_optional_preview_preparation_plan(
            roster,
            opponent_levels,
            forecast_ref=forecast_ref,
            maximum_level_gain=maximum_level_gain,
            budget=plan.budget,
            reference_mode=reference_mode,
            allow_above_reference=allow_above_reference,
        )
        target = dict(quoted.targets).get(member.specimen_ref)
        if target is None:
            continue
        single = replace(quoted, targets=((member.specimen_ref, target),))
        xp = cartridge.species(mon.species_id).experience_at_level(target) - mon.experience
        known_moves = tuple(m for m in mon.moves if m.is_known)
        maxima = tuple(m.max_pp for m in known_moves if m.max_pp is not None)
        pp = (
            sum(m.current_pp for m in known_moves) / max(1, sum(maxima))
            if known_moves and len(maxima) == len(known_moves)
            else None
        )
        descriptor = OptionPreparation(
            mon.level,
            target,
            xp,
            mon.hp_ratio,
            pp,
            member.purpose is PreparationPurpose.COMBAT,
            member.purpose is PreparationPurpose.UNDECIDED,
            evolutions.get(mon.species_id),
        )
        choices.append((single, descriptor))
    return tuple(choices)


def member_preparation_options(
    runtime,
    actions,
    *,
    plan,
    opponent_levels,
    forecast_ref,
    home_map,
    route,
    maximum_level_gain=3,
    reference_mode="median",
    allow_above_reference=False,
    observed_defeat=None,
    **kwargs,
):
    """Produce fresh routed executors with distinct private member/target identity."""
    partition = getattr(kwargs.get("battler"), "source_partition", None)
    if (
        allow_above_reference
        and partition is not ScenarioPartition.TRAIN
        and partition is not ScenarioPartition.DEVELOPMENT
    ):
        raise ValueError(
            "above-reference native preparation requires typed TRAIN or DEVELOPMENT scope"
        )
    members = observe_preparation_members(runtime.emulator, plan)
    dex = internal_to_dex(route.rom)
    codes = {number: code for code, number in dex.items()}
    levels = {
        codes[e.from_species]: e.requirement
        for edges in evolution_graph(route.rom).values()
        for e in edges
        if e.method is EvolutionMethod.LEVEL
    }
    choices = member_preparation_plans(
        plan,
        members,
        opponent_levels=opponent_levels,
        forecast_ref=forecast_ref,
        cartridge=RedPracticeCartridge(route.rom),
        evolutions=levels,
        maximum_level_gain=maximum_level_gain,
        reference_mode=reference_mode,
        allow_above_reference=allow_above_reference,
        observed_defeat=observed_defeat,
    )
    result = []
    for intent, descriptor in choices:
        binding = routed_preparation_binding(
            runtime,
            actions,
            home_map=home_map,
            route=route,
            plan=intent,
            **kwargs,
        )
        if binding is None:
            continue
        # The existing field route ref only identifies the origin/home. Bind
        # member intent as well so sibling executors cannot share an identity.
        binding = replace(
            binding,
            binding_ref="pokemon.red:member-preparation:"
            + canonical_sha256(
                dict(
                    executor=binding.binding_ref,
                    targets=intent.targets,
                    facts=descriptor.public_dict(),
                )
            ),
        )
        result.append((binding, descriptor))
    return tuple(result)


def _useful_plateau_preparation(map_id, descriptor):
    """Keep combat-role training at Indigo for this diagnostic arm."""
    from .observation import MapId

    if map_id not in (MapId.INDIGO_PLATEAU, MapId.INDIGO_PLATEAU_LOBBY):
        return True
    return not descriptor.undecided_intent


def _ordinary_learned_member_preparation_options(
    runtime, actions, *, plan, opponent_levels, forecast_ref, route,
    venues, battler_for_map, venue_policy, maximum_level_gains=(1, 3),
    reference_mode="strongest", allow_above_reference=False, observed_defeat=None,
    record, prefer_highest_encounter_level=False, **kwargs,
):
    """One venue-model choice per unchanged member/target goal option.

    All executable siblings are bound before inference. The outer goal model
    still owns whether to train, the trainee and dose. No rejected venue executes.
    With no explicit policy callers must use the unchanged legacy provider.
    """
    from .party import PartyObservation
    from .observation import MapId
    from .party_development_rank import PARTY_DEVELOPMENT_MATCHUP_FEATURE_SCHEMA_ID
    from .red_ordinary_preparation_venue import (
        OrdinaryPreparationVenue, OrdinaryPreparationVenuePolicy,
        build_ordinary_preparation_venue_menu, ordinary_venue_level_totals,
    )
    if type(prefer_highest_encounter_level) is not bool:
        raise ValueError("highest encounter level preference must be explicit")
    if type(venue_policy) is not OrdinaryPreparationVenuePolicy:
        raise ValueError("ordinary preparation requires its separate typed venue policy")
    if venue_policy.model.feature_schema_id != PARTY_DEVELOPMENT_MATCHUP_FEATURE_SCHEMA_ID:
        raise ValueError("ordinary preparation venue policy requires matchup features")
    fixed_ready = venue_policy.task_contract == "party-development.fixed-level-ready-task-cost.v1"
    if fixed_ready:
        if "restore_completed_target" in kwargs and kwargs["restore_completed_target"] is not True:
            raise ValueError("fixed-level-ready task contract requires completed restoration")
        # Reuse the existing metered return/nursing path after this selected dose.
        # The goal model still chooses whether, whom and how much to train.
        kwargs = dict(kwargs, restore_completed_target=True)
    if type(venues) is not tuple or not venues or any(type(v) is not OrdinaryPreparationVenue for v in venues):
        raise ValueError("ordinary preparation requires the complete typed legal inventory")
    if len({(v.corridor.map_id, v.source_id, v.home_map) for v in venues}) != len(venues):
        raise ValueError("ordinary preparation venue inventory repeats")
    if type(maximum_level_gains) is not tuple or not maximum_level_gains or any(type(n) is not int or not 1 <= n <= 3 for n in maximum_level_gains):
        raise ValueError("ordinary preparation doses require explicit bounded gains")
    source = runtime.emulator.save_state_bytes()
    from .red_native_venue_geometry import quote_ordinary_preparation_venue_geometry
    geometry_quotes = quote_ordinary_preparation_venue_geometry(runtime, route, venues)
    geometry_by_source = {v.source_id: q for v, q in zip(venues, geometry_quotes, strict=True)}
    level_totals = {} if prefer_highest_encounter_level else None
    before_frames = runtime.emulator.frame_count
    before_actions = actions.actions_executed
    members = observe_preparation_members(runtime.emulator, plan)
    observation = runtime.adapter.observe()
    observation = replace(observation, party=PartyObservation(tuple(m.observation for m in members)))
    dex = internal_to_dex(route.rom)
    codes = {number: code for code, number in dex.items()}
    levels = {codes[e.from_species]: e.requirement for edges in evolution_graph(route.rom).values()
              for e in edges if e.method is EvolutionMethod.LEVEL}
    choices = {}
    for gain in maximum_level_gains:
        for intent, descriptor in member_preparation_plans(plan, members,
            opponent_levels=opponent_levels, forecast_ref=forecast_ref,
            cartridge=RedPracticeCartridge(route.rom), evolutions=levels,
            maximum_level_gain=gain, reference_mode=reference_mode,
            allow_above_reference=allow_above_reference, observed_defeat=observed_defeat):
            if _useful_plateau_preparation(observation.raw.map_id, descriptor):
                choices[intent.targets] = (intent, descriptor)
    menu_route_quote = menu_preparation_route_quotes(route)
    result = []
    from .observation import ItemId
    items = dict(observation.raw.bag_items or ())
    before_surf = bool(items.get(ItemId.POKE_FLUTE)) and not items.get(ItemId.HM03_SURF)
    for intent, descriptor in choices.values():
        specimen_ref, target_level = intent.targets[0]
        trainee = next(m.observation for m in members if m.specimen_ref == specimen_ref)
        if descriptor.undecided_intent and before_surf:
            continue
        siblings, available = [], []
        for venue in venues:
            battler = battler_for_map(venue.corridor.map_id)
            partition = getattr(battler, "source_partition", None)
            if allow_above_reference and partition not in (ScenarioPartition.TRAIN, ScenarioPartition.DEVELOPMENT):
                raise ValueError("above-reference native preparation requires typed TRAIN or DEVELOPMENT scope")
            binding = routed_preparation_binding(runtime, actions,
                home_map=venue.home_map, route=route, menu_route_quote=menu_route_quote, plan=intent, battler=battler,
                corridor=venue.corridor, record=record,
                include_indigo_lobby=venue.home_map == int(MapId.INDIGO_PLATEAU_LOBBY), **kwargs)
            if binding is None:
                continue
            # Include the venue itself, even when siblings share origin/home.
            binding = replace(binding, binding_ref="pokemon.red:member-preparation:" + canonical_sha256(dict(
                executor=binding.binding_ref, targets=intent.targets, facts=descriptor.public_dict(),
                venue=dict(source=venue.source_id, map_id=venue.corridor.map_id, home=venue.home_map))))
            siblings.append(binding)
            available.append(venue)
        if not siblings:
            continue
        viridian_safety = {}
        if prefer_highest_encounter_level:
            from .starter_only_campaign import _ACTIVE

            enrolled = _ACTIVE.get()
            if enrolled is not None:
                from .starter_viridian_precourse_safety import (
                    exclude_unfunded_forest, viridian_return_quotes,
                )

                quoted = viridian_return_quotes(
                    runtime, route, available, starter_ref=enrolled.workshop.starter_ref,
                    trainee_ref=specimen_ref,
                )
                if quoted:
                    siblings, available, review = exclude_unfunded_forest(siblings, available, quoted)
                    viridian_safety = {"viridian_poison_preflight": review}
        level_evidence = {}
        if level_totals is not None:
            missing = {venue.corridor.map_id for venue in available} - level_totals.keys()
            if missing:
                level_totals.update(ordinary_venue_level_totals(route.rom, missing))
            legal_levels = [level_totals[venue.corridor.map_id] for venue in available]
            highest = max(legal_levels)
            level_evidence = {"highest_encounter_level": {
                "denominator": 256,
                "legal_venues": [
                    dict(source=venue.source_id, map_id=venue.corridor.map_id,
                         home=venue.home_map, weighted_level=level)
                    for venue, level in zip(available, legal_levels, strict=True)
                ],
                "selected_weighted_level": highest,
            }}
            top = tuple(i for i, level in enumerate(legal_levels) if level == highest)
            siblings = [siblings[i] for i in top]
            available = [available[i] for i in top]
        menu = build_ordinary_preparation_venue_menu(observation, rom=route.rom,
            trainee=trainee, target_level=target_level, venues=tuple(available),
            geometry_quotes=tuple(geometry_by_source[v.source_id] for v in available))
        model_selected = len(siblings) > 1
        selected = venue_policy.model.predict(menu.candidate_set) if model_selected else 0
        if type(selected) is not int or selected not in range(len(siblings)):
            raise ValueError("ordinary preparation model selected an invalid venue binding")
        record("ordinary-preparation-venue-choice", dict(
            actor="learned_venue_model" if model_selected else "rule_based_support",
            model_selected=model_selected, protocol="existing-k-member-preparation-unknown-yield-v1",
            initializer_preference_transfer_disclosed_in_plan=True,
            model_sha256=venue_policy.model_sha256, candidate_set=menu.candidate_set.public_dict(),
            semantic_snapshot_sha256=menu.semantic_snapshot_sha256, selected_index=selected,
            binding_refs=[b.binding_ref for b in siblings],
            venues=[dict(source=v.source_id, map_id=v.corridor.map_id, home=v.home_map) for v in available],
            member_target=intent.targets, target_xp=descriptor.remaining_xp,
            nominal_or_expected_xp_promised=False, evolution_qualification_transferred=False,
            optimizer_admission=False, **level_evidence, **viridian_safety,
            **({"task_contract": venue_policy.task_contract} if fixed_ready else {})))
        result.append((siblings[selected], descriptor))
    if (runtime.emulator.save_state_bytes() != source or runtime.emulator.frame_count != before_frames
        or actions.actions_executed != before_actions or runtime.emulator.pressed_buttons):
        raise ValueError("ordinary venue inventory changed native state or controls")
    return tuple(result)

def learned_member_preparation_options(runtime, actions, *, record, **kwargs):
    from .starter_only_campaign import preparation_options
    return preparation_options(_ordinary_learned_member_preparation_options,
                               runtime, actions, record=record, **kwargs)
