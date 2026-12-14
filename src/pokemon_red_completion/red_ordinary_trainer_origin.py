"""Authenticate the original party of an ordinary trainer capped in the field."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from .party import PartyObservation
from .provenance import canonical_sha256


@dataclass(frozen=True, slots=True)
class RetainedOrdinaryTrainerOrigin:
    """Private evidence for the already engaged trainer and exact capped party."""

    party: PartyObservation
    refs: tuple[str, ...]
    cap_sha256: str
    map_id: int
    identity: tuple[int, int, int]
    defeated_event: int

    def matches(self, contract, reader, refs, state_bytes):
        raw = reader.read()
        return (
            contract.battle_plan_id == "retained-native-engagement"
            and int(contract.defeated_event) == self.defeated_event
            and contract.map_id == raw.map_id == self.map_id
            and raw.battle_state == 2
            and reader.read_active_trainer_identity() == self.identity
            and refs == self.refs
            and sha256(state_bytes).hexdigest() == self.cap_sha256
        )


def _document(path):
    return json.loads(path.read_bytes())


def _matching_battle(path, expected):
    matches = [d.parent for d in path.glob("battle-*/endpoint.json")
               if _document(d).get("final_state_sha256") == expected]
    if len(matches) > 1:
        raise ValueError("ordinary trainer cap has competing battle journals")
    return matches[0] if matches else None


def _original_step(parent, result, expected, configuration, raw):
    from .red_player_configuration import checkpoint_quiescent
    from .red_recorded_selection_authority import _restore_recorded_options

    handoff = result["qualified_native_control_handoff"]
    outcomes = result["episode"]["outcomes"]
    last = outcomes[-1]
    context_bytes = (parent / "CONTEXT.json").read_bytes()
    context = json.loads(context_bytes)
    plan = _document(parent / "PLAN.json")
    step = parent / "native" / "episode" / f"step-{last['ordinal']:03d}"
    before = (step / "before.state").read_bytes()
    digest = sha256(before).hexdigest()
    previous = (
        outcomes[-2]["terminal_state_sha256"] if len(outcomes) > 1 else plan["source_sha256"]
    )
    if len(outcomes) > 1:
        prior_step = parent / "native" / "episode" / f"step-{outcomes[-2]['ordinal']:03d}"
        if (_document(prior_step / "outcome.json") != outcomes[-2]
                or (prior_step / "terminal.state").read_bytes() != before):
            raise ValueError("ordinary trainer original action lacks its previous terminal")

    if (
        not checkpoint_quiescent(result)
        or not result.get("paired_context_authenticated")
        or result.get("field_ready") is not False
        or result["configuration_sha256"] != configuration.sha256
        or plan["configuration_sha256"] != configuration.sha256
        or result["map_id"] != raw.map_id
        or context["state_sha256"] != result["state_sha256"] or result["state_sha256"] != expected
        or sha256(context_bytes).hexdigest() != result["context_sha256"]
        or context["spent"] != result["spent"] or not context["lesson"]["in_battle"]
        or context["lesson"] != last["after"]["player_lesson"]
        or (step / "terminal.state").read_bytes() != (parent / "terminal.state").read_bytes()
        or sha256((step / "terminal.state").read_bytes()).hexdigest() != expected
        or last["terminal_state_sha256"] != expected
        or last["before_state_sha256"] != digest or digest != previous
        or _document(step / "outcome.json") != last
        or any(last[edge]["diagnostics"]["map_id"] != raw.map_id for edge in ("before", "after"))
        or handoff.get("qualified") is not True
        or any(handoff.get(k) != 0 for k in ("inputs", "frames", "model_queries"))
        or handoff.get("strategic_substitution") is not False
        or handoff["state_sha256"] != expected
        or handoff["binding_ref"] != "pokemon.red:retained-engagement:" + expected
    ):
        raise ValueError("ordinary trainer cap lacks its exact original action and handoff")

    intent = _document(step / "intent.json")
    decision = _document(step / "decision.json")
    execution = _document(step / "execution-started.json")
    options = _restore_recorded_options(intent)
    selected = options.binding(decision["selected_candidate_index"])
    if (
        decision != last["choice"] or intent["state_sha256"] != digest
        or execution["state_sha256"] != digest
        or canonical_sha256(intent["menu"]["menu"]) != decision["menu_sha256"]
        or decision["menu_sha256"] != execution["menu_sha256"]
        or decision["selected_candidate_index"] not in options.menu.available_indices
        or selected.kind.value != "advance_story" or execution["selected_kind"] != "advance_story"
        or execution["selected_binding_ref"] != selected.binding_ref
        or not selected.binding_ref.startswith("pokemon.red:story-battle:")
    ):
        raise ValueError("ordinary trainer cap is not the executed recorded story action")
    return before, plan, last


def retained_ordinary_trainer_origin(parent, runtime, configuration, guard, *, rom_path, observe):
    """Read the original earned party only after a bounded ordinary trainer stop."""
    from .red_player_configuration import (
        _battle_level_origin_party,
        retained_censored_story_episode,
    )
    from .red_player_engaged_story import _ordinary_sight_contract
    from .red_player_lesson import lesson_party_rows

    raw = runtime.reader.read()
    if raw.battle_state != 2 or guard.field_carrier is not None:
        return None
    parent = Path(parent)
    if not (parent / "RESULT.json").is_file():
        return None
    result = _document(parent / "RESULT.json")
    handoff = result.get("qualified_native_control_handoff") or {}
    outcomes = (result.get("episode") or {}).get("outcomes") or ()
    if not handoff.get("censored_story_battle") or handoff.get("retained_outcome_censor") or not outcomes:
        return None
    last = outcomes[-1]
    if (
        last.get("error_type") != "StoryBattleDecisionBudgetReached"
        or last.get("selected_kind") != "advance_story"
        or last["before"]["battle_state"] != 0 or last["after"]["battle_state"] != 2
        or last["before"]["diagnostics"]["map_id"] != raw.map_id
    ):
        return None
    # The normal path never needs older ancestry when the journal reports that
    # no one gained a level. The native equality checks below alone give credit.
    prior_levels = {
        member["specimen_ref"]: member["level"] for member in last["before"]["player_lesson"]["party"]
    }
    if not any(
        prior_levels.get(member["specimen_ref"], member["level"]) < member["level"]
        for member in last["after"]["player_lesson"]["party"]
    ):
        return None

    cap = runtime.emulator.save_state_bytes()
    frames = runtime.emulator.frame_count
    expected = sha256(cap).hexdigest()
    archive = parent / "battles"
    battle = _matching_battle(archive, expected)
    if battle is None:
        return None
    before_state, plan, last = _original_step(parent, result, expected, configuration, raw)
    retained_censored_story_episode(archive, expected)
    manifest = _document(battle / "initial.state.json")
    if (
        manifest["source_state_sha256"] != plan["source_sha256"]
        or manifest["expected_map"] != raw.map_id or manifest["expected_battle_state"] != 2
    ):
        raise ValueError("ordinary trainer journal starts at a different retained segment")

    initial, entered = (observe(rom_path, payload) for payload in (
        before_state, (battle / "initial.state").read_bytes(),
    ))
    identity = runtime.reader.read_active_trainer_identity()
    refs = guard.refs
    if (
        initial.map_id != entered.map_id or entered.map_id != raw.map_id
        or initial.battle_state != 0 or entered.battle_state != 2 or entered.identity != identity
        or last["before"]["player_lesson"]["party"] != lesson_party_rows(initial.party, initial.refs)
        or last["after"]["player_lesson"]["party"] != lesson_party_rows(guard.before, refs)
        or runtime.emulator.pressed_buttons
        or runtime.emulator.frame_count != frames
        or runtime.emulator.save_state_bytes() != cap
    ):
        raise ValueError("ordinary trainer level origin disagrees with native party or identity")
    if initial.refs != entered.refs or entered.refs != refs or initial.party != entered.party:
        # A preceding encounter can make the field action's original party too
        # early to give this trainer custody. Let its ordinary verifier decide.
        return None
    _battle_level_origin_party(last["before"]["player_lesson"]["party"], guard.before, refs)
    if not any(now.level > old.level for now, old in zip(guard.before.members, initial.party.members, strict=True)):
        return None
    # The current native sight table gives the event. The recorded objective is
    # an accounting context and does not decide what the next goal will be.
    adapter = runtime.adapter
    contexts = adapter.graph.available_objectives(adapter.observe().game_state)
    if not contexts:
        return None
    contract = _ordinary_sight_contract(Path(rom_path).read_bytes(), raw, identity, contexts[0].id)
    if runtime.emulator.pressed_buttons or runtime.emulator.frame_count != frames or runtime.emulator.save_state_bytes() != cap:
        raise ValueError("ordinary trainer custody inspection advanced the live guest")
    return RetainedOrdinaryTrainerOrigin(
        initial.party, refs, expected, raw.map_id, identity, int(contract.defeated_event)
    )
