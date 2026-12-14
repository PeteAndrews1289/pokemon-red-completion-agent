"""ROM-free behavior tests loaded against the exact development overlays."""

from types import SimpleNamespace

from pokemon_red_completion import red_native_boxed_evolution as venue
from pokemon_red_completion.red_trainer_evolution import retained_level_evolution_matches


def test_live_native_inventory_keeps_every_covered_venue_in_original_order(monkeypatch):
    route, cave, mansion = (SimpleNamespace(map_id=i) for i in (22, 197, 165))
    slots = {
        22: ((12, 3), (14, 3)),
        197: ((22, 59), (31, 118)),
        165: ((34, 82), (37, 163)),
    }
    party, exclusions = object(), frozenset({26})
    called = []

    def coverage(got_party, source, policy, encounters, *, resources, escape_species,
                 excluded_helper_species):
        assert got_party is party and source == 165
        assert resources and excluded_helper_species == exclusions
        called.append(encounters)
        return encounters != slots[197]

    monkeypatch.setattr(venue, 'collection_encounter_coverage', coverage)
    assert venue.live_native_evolution_venues(party, 165, (route, cave, mansion), slots, exclusions) == (route, mansion)
    assert called == list(slots.values())


def mon(species, level, xp):
    return SimpleNamespace(species_id=species, level=level, experience=xp)


def test_previous_chunk_can_earn_the_level_for_a_later_cartridge_evolution():
    assert retained_level_evolution_matches(mon(108, 21, 9427), mon(108, 22, 10867),
                                             mon(45, 22, 10867), {(108, 45, 22)})


def test_previous_chunk_rejects_unearned_level_xp_regression_and_wrong_species():
    edges = {(108, 45, 22)}
    assert not retained_level_evolution_matches(mon(108, 22, 10867), mon(108, 22, 10867),
                                                 mon(45, 22, 10867), edges)
    assert not retained_level_evolution_matches(mon(108, 21, 9427), mon(108, 22, 10867),
                                                 mon(45, 22, 10000), edges)
    assert not retained_level_evolution_matches(mon(24, 21, 9427), mon(108, 22, 10867),
                                                 mon(45, 22, 10867), edges)
    assert not retained_level_evolution_matches(mon(108, 21, 9427), mon(108, 22, 10867),
                                                 mon(99, 22, 10867), edges)


def test_censored_field_entry_retains_earned_level_and_identity(tmp_path):
    import json
    from hashlib import sha256

    import pytest
    from pokemon_red_completion import red_player_configuration as configuration
    from pokemon_red_completion.party import PartyMemberObservation, PartyObservation
    from pokemon_red_completion.provenance import canonical_sha256

    def write(path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        path.write_bytes(body)
        return sha256(body).hexdigest()

    def facts(level, xp, battle):
        party = [dict(specimen_ref="same", species_id=108, level=level, experience=xp,
                      max_hp=50, hp=50, status="healthy", moves=[])]
        return dict(battle_state=battle, diagnostics={"map_id": 245},
                    player_lesson=dict(party=party, in_battle=bool(battle)),
                    retained_party_continuation=dict(native_identity_verified=True,
                        individuals={"same": dict(level=level, experience=xp)}))

    step = tmp_path / "native/episode/step-001"
    battle = tmp_path / "league-defeat_lorelei/battle-0001"
    entry = write(step / "before.state", b"field")
    target = write(step / "terminal.state", b"engaged")
    write(tmp_path / "terminal.state", b"engaged")
    outcome = dict(ordinal=1, error_type="StoryBattleDecisionBudgetReached",
                   before=facts(22, 12069, 0), after=facts(23, 12543, 2),
                   before_state_sha256=entry, terminal_state_sha256=target)
    write(step / "outcome.json", outcome)
    context = dict(lesson=outcome["after"]["player_lesson"], spent={"frames": 7}, state_sha256=target)
    context_id = write(tmp_path / "CONTEXT.json", context)
    write(tmp_path / "PLAN.json", {"source_sha256": "earlier"})
    start = write(battle / "initial.state", b"battle start")
    write(battle / "initial.state.json", dict(expected_map=245, expected_battle_state=2,
          source_state_sha256="earlier", state_sha256=start))
    write(battle / "final.state", b"engaged")
    episode = dict(stop_reason="decision_budget", final_battle_state=2)
    write(battle / "outcome.json", episode)
    write(battle / "endpoint.json", dict(final_state_sha256=target, actor_returned_win=False,
                                        outcome_sha256=canonical_sha256(episode)))
    handoff = dict(censored_story_battle=True, qualified=True, inputs=0, frames=0, model_queries=0,
                   binding_ref="pokemon.red:retained-engagement:" + target, state_sha256=target)
    result = dict(**configuration.player_lifecycle_fields(scope="live_chunk", released=True,
                  guest_backend_closed=False), released=True, paired_context_authenticated=True,
                  field_ready=False, map_id=245, configuration_sha256="config",
                  qualified_native_control_handoff=handoff, state_sha256=target,
                  context_sha256=context_id, spent=context["spent"],
                  episode=dict(outcomes=[{"terminal_state_sha256": entry}, outcome]))
    party = PartyObservation((PartyMemberObservation(1, 108, 23, 50, 50, experience=12543),))
    args = (tmp_path, result, target, 245, SimpleNamespace(sha256="config"), party, ("same",))
    origin = configuration._field_story_level_origin(*args)
    assert (origin.members[0].level, origin.members[0].experience) == (22, 12069)
    with pytest.raises(ValueError, match="roster identity"):
        configuration._field_story_level_origin(*args[:-1], ("different",))
    write(battle / "final.state", b"another engagement")
    with pytest.raises(ValueError, match="native decision endpoint"):
        configuration._field_story_level_origin(*args)
