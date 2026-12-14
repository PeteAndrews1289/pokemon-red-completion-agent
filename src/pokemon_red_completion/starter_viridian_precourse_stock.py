"""Opt-in ordinary one-Antidote purchase beside a real Viridian workout."""
from dataclasses import replace
from hashlib import sha256

from .actions import MacroActionKind
from .goal_manager import (
    GoalAvailability, GoalDecisionOutcome, GoalFailureReason, GoalKind,
    GoalOpportunity, GoalUnavailableReason,
)
from .goal_manager_runtime import ExecutableGoalBinding, GoalBindingSet, GoalExecutionReport, GoalVerification
from .living_dex_goal_policy import project_living_dex_goal_candidate
from .observation import ItemId, MapId
from .red_goal_skills import RedMartPurchase, RedMartResupplyGoalProvider, _raw_party_fully_restored
from .red_live_option_menu import RedLiveOptionSet, supplemental_live_option
from .red_party import PokemonRedPartyReader
from .red_player_fly import _noncombat_fly_world
from .starter_viridian_poison_return import _quote_path, quote_precourse_antidote


def stock_binding(runtime, actions, route, active, *, workout_refs):
    if not workout_refs:
        return None
    reader, emulator, adapter = runtime.reader, runtime.emulator, runtime.adapter
    before = adapter.observe()
    raw = before.raw
    party_reader = PokemonRedPartyReader(emulator)
    if (
        not before.input_ready
        or raw.party_count != 1
        or not _raw_party_fully_restored(raw)
        or party_reader.preparation_specimen_refs() != (active.workshop.starter_ref,)
    ):
        return None
    quote = quote_precourse_antidote(route, reader, emulator)
    if quote is None:
        return None
    stance = tuple(quote["clerk_approach_at"])
    mart = MapId(quote["map_id"])
    path = _quote_path(route, reader, emulator, raw, mart, stance)
    if any(step.action_kind is not MacroActionKind.MOVE for step in path.steps):
        return None
    provider = RedMartResupplyGoalProvider(
        map_id=mart,
        player_x=stance[1],
        player_y=stance[0],
        interaction_direction=quote["facing"],
        purchases=(RedMartPurchase(
            quote["listing_index"], ItemId.ANTIDOTE, quote["quantity"], quote["price"],
        ),),
        reserve_targets=((ItemId.ANTIDOTE, 1),),
        actions=actions,
        reader=reader,
        emulator=emulator,
        adapter=adapter,
    )
    if not provider.resource_availability(before).executable:
        return None
    economy = provider.resource_quote(before)
    if (
        economy.purchase_cost != quote["price"]
        or economy.available_funds != quote["cash_before"]
        or economy.funding_proceeds != 0
    ):
        raise ValueError("Viridian stock and native affordability quotes differ")
    route_world = _noncombat_fly_world(route.route_world.with_current_observation(reader), raw)
    approach = replace(
        route, route_world=route_world, destination_map=int(mart), destination_at=stance,
        maximum_flees=0, maximum_scripted_dialogues=0, trainer_binding_factory=None,
        allow_wild_faints=False, allow_field_faint_dialogue=False, allow_complete_cut_search=False,
        allow_surf=False,
    )
    origin = emulator.save_state_bytes()
    origin_hash = sha256(origin).hexdigest()
    opening_party = party_reader.read()
    opening_refs = party_reader.preparation_specimen_refs()
    opening_objectives = adapter.graph.completed_ids(before.game_state)
    used = False
    child = None
    child_report = None
    terminal = None

    def exact_party(observation):
        return (
            observation.input_ready
            and not observation.raw.battle_state
            and not emulator.pressed_buttons
            and not reader.read_bottom_dialogue_box_visible()
            and opening_party == party_reader.read()
            and opening_refs == party_reader.preparation_specimen_refs()
            and observation.collection_observation == before.collection_observation
            and adapter.graph.completed_ids(observation.game_state) == opening_objectives
        )

    def execute():
        nonlocal used, child, child_report, terminal
        if (
            used or emulator.save_state_bytes() != origin or adapter.observe() != before
            or quote_precourse_antidote(route, reader, emulator) != quote
        ):
            raise ValueError("Viridian stock option has been used or its paid origin changed")
        used = True
        a, f = actions.actions_executed, emulator.frame_count
        active.record("viridian-precourse-stock-intent", dict(
            quote=quote, origin_sha256=origin_hash,
            transport_stop="first_unexpected_native_interruption",
        ))
        if path.steps:
            approach(actions, reader, emulator)
        arrived = adapter.observe()
        here = arrived.raw
        if (
            not exact_party(arrived)
            or (here.map_id, here.player_y, here.player_x) != (mart, *stance)
            or here.bag_items != raw.bag_items
            or here.player_money != raw.player_money
            or provider.resource_quote(arrived) != economy
        ):
            raise ValueError("Viridian clerk arrival lost its party, stance or spending authority")
        child = provider.offer(arrived).binding
        if child is None:
            raise ValueError("exact native Viridian Antidote purchase is unavailable on arrival")
        clerk_start = sha256(emulator.save_state_bytes()).hexdigest()
        child_report = child.execute()
        if child.verify(child_report).status is not GoalDecisionOutcome.SUCCEEDED:
            raise ValueError("exact native Viridian Antidote purchase did not verify")
        done = adapter.observe()
        if (
            not exact_party(done)
            or done.raw.player_money != quote["cash_if_selected"]
            or dict(done.raw.bag_items or ()) != dict(raw.bag_items) | {int(ItemId.ANTIDOTE): 1}
        ):
            raise ValueError("Viridian Antidote debit or unrelated resources differ")
        terminal = emulator.save_state_bytes()
        evidence = dict(
            native_purchase=dict(child_report.evidence), quote=quote, opening_sha256=origin_hash,
            clerk_before_sha256=clerk_start, terminal_sha256=sha256(terminal).hexdigest(),
            item_id=int(ItemId.ANTIDOTE), ordinary_frozen_goal_selection=True,
        )
        active.record("viridian-precourse-stock-verified", evidence)
        return GoalExecutionReport(actions.actions_executed-a, emulator.frame_count-f, evidence)

    def verify(report):
        if (
            terminal is None
            or emulator.save_state_bytes() != terminal
            or child is None or child_report is None
            or child.verify(child_report).status is not GoalDecisionOutcome.SUCCEEDED
            or report.evidence.get("terminal_sha256") != sha256(terminal).hexdigest()
        ):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()

    return ExecutableGoalBinding(
        f"pokemon.red:resupply:viridian-one-antidote:{origin_hash}", GoalKind.RESUPPLY,
        min(1.0, 0.06 + path.cost / 3000), 0.08, execute, verify,
        resource_quote=economy,
    )


def stock_inventory(runtime, actions, observation, executors):
    """Offer after actual workout binding, before ordinary menu construction."""
    from .starter_only_campaign import _ACTIVE

    active = _ACTIVE.get()
    if active is None or active.viridian_workout is None:
        return ()
    observed_runtime, observed_actions, route, refs, origin_hash = active.viridian_workout
    if (
        runtime is not observed_runtime or actions is not observed_actions
        or sha256(runtime.emulator.save_state_bytes()).hexdigest() != origin_hash
        or not any(binding.binding_ref in refs for binding in executors)
    ):
        return ()
    purchase = stock_binding(runtime, actions, route, active, workout_refs=refs)
    if purchase is None:
        return ()
    masked = GoalOpportunity(
        "viridian-stock-projection-mask", GoalKind.EXPLORE, GoalAvailability.UNAVAILABLE,
        unavailable_reason=GoalUnavailableReason.NO_LEGAL_TARGET,
    )
    question = GoalBindingSet((purchase.opportunity, masked), (purchase,)).question(
        observation.situation
    )
    candidate = project_living_dex_goal_candidate(
        question, 0, feature_version=5, binding_ref=purchase.binding_ref,
        include_replenishment=True,
    )
    if candidate is None:
        raise ValueError("native Antidote reserve cannot project an ordinary resource offer")
    return (supplemental_live_option(purchase, candidate),)


def stock_peer(options, active, *, protected=None):
    """After the ordinary menu exists, preserve the pending workshop plus stock."""
    if protected is None or active.viridian_workout is None or not isinstance(
        options, RedLiveOptionSet
    ):
        return None
    runtime, _, _, refs, origin_hash = active.viridian_workout
    workout_ref = protected.binding.binding_ref
    if (
        workout_ref not in refs
        or sha256(runtime.emulator.save_state_bytes()).hexdigest() != origin_hash
    ):
        return None
    stock_ref = f"pokemon.red:resupply:viridian-one-antidote:{origin_hash}"
    rows = tuple(
        (candidate, binding) for candidate, binding in zip(
            options.menu.candidates, options.bindings, strict=True
        ) if binding.binding_ref in {workout_ref, stock_ref}
    )
    if len(rows) != 2:
        return None
    bindings = tuple(binding for _, binding in rows)
    workout = protected.binding
    masked = GoalOpportunity(
        "viridian-workshop-projection-mask", GoalKind.EXPLORE, GoalAvailability.UNAVAILABLE,
        unavailable_reason=GoalUnavailableReason.NO_LEGAL_TARGET,
    )
    base = GoalBindingSet((workout.opportunity, masked), (workout,))
    return replace(
        options, original_bindings=base, bindings=bindings,
        menu=replace(options.menu, candidates=tuple(option for option, _ in rows)),
        ordinary_binding_refs=options.ordinary_binding_refs & {b.binding_ref for b in bindings},
    )
