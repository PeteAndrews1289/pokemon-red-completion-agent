"""ROM-free custody tests for an interrupted ordinary trainer."""

from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace as S

import pytest

from pokemon_red_completion import (
    observation,
    red_party,
    red_player_configuration,
    red_player_engaged_story,
    red_recorded_selection_authority,
)
from pokemon_red_completion.party import PartyMemberObservation, PartyObservation, StatusCondition
from pokemon_red_completion.provenance import canonical_sha256
from pokemon_red_completion.red_ordinary_trainer_origin import retained_ordinary_trainer_origin
from pokemon_red_completion.red_player_lesson import lesson_party_rows


def digest(payload):
    return sha256(payload).hexdigest()


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = payload if type(payload) is bytes else json.dumps(payload, sort_keys=True).encode()
    path.write_bytes(data)
    return digest(data)


@pytest.fixture
def ordinary_cap(tmp_path, monkeypatch):
    before, first_prompt, cap = b"decision before the battle", b"frozen at first prompt", b"decision cap"
    empty = ()
    original = PartyObservation((PartyMemberObservation(
        slot=1, species_id=112, level=8, hp=28, max_hp=28,
        status=StatusCondition.HEALTHY, moves=empty, experience=572,
    ),))
    current = PartyObservation((replace(original.members[0], level=9, experience=732, hp=0),))
    refs = ("fingerprint-A",)
    identity = (206, 6, 5)
    battle = tmp_path / "battles" / "battle-0001"
    step = tmp_path / "native" / "episode" / "step-001"
    preceding = tmp_path / "native" / "episode" / "step-000"
    earlier = dict(ordinal=0, terminal_state_sha256=digest(before))
    write(preceding/"outcome.json", earlier)
    write(preceding/"terminal.state", before)
    write(step/"before.state", before)
    write(step/"terminal.state", cap)
    write(tmp_path/"terminal.state", cap)

    menu = {"enrolled": True}
    binding_ref = "pokemon.red:story-battle:" + "a"*64
    decision = dict(selected_candidate_index=0, menu_sha256=canonical_sha256(menu))
    execution = dict(state_sha256=digest(before), menu_sha256=decision["menu_sha256"],
                     selected_kind="advance_story", selected_binding_ref=binding_ref)
    write(step/"intent.json", dict(state_sha256=digest(before), menu={"menu":menu}))
    write(step/"decision.json", decision)
    write(step/"execution-started.json", execution)

    earlier_lesson = dict(in_battle=False, party=lesson_party_rows(original,refs))
    cap_lesson = dict(in_battle=True, party=lesson_party_rows(current,refs))
    last = dict(
        ordinal=1, choice=decision,
        before=dict(battle_state=0, diagnostics={"map_id":20}, player_lesson=earlier_lesson),
        after=dict(battle_state=2, diagnostics={"map_id":20}, player_lesson=cap_lesson),
        before_state_sha256=digest(before), terminal_state_sha256=digest(cap),
        error_type="StoryBattleDecisionBudgetReached", selected_kind="advance_story",
    )
    write(step/"outcome.json", last)
    context=dict(state_sha256=digest(cap), spent={"frames":19}, lesson=cap_lesson)
    context_sha=write(tmp_path/"CONTEXT.json",context)
    segment_start=digest(b"segment started before the previous field action")
    write(tmp_path/"PLAN.json",dict(configuration_sha256="config",source_sha256=segment_start))
    write(battle/"initial.state",first_prompt)
    write(battle/"initial.state.json",dict(source_state_sha256=segment_start,expected_map=20,expected_battle_state=2))
    write(battle/"endpoint.json",dict(final_state_sha256=digest(cap)))
    result=dict(
        released=True, worker_stopped=True, paired_context_authenticated=True, field_ready=False, map_id=20,
        state_sha256=digest(cap), context_sha256=context_sha, configuration_sha256="config",
        spent={"frames":19}, episode={"outcomes":[earlier,last]},
        qualified_native_control_handoff=dict(
            censored_story_battle=True, qualified=True, inputs=0, frames=0, model_queries=0,
            strategic_substitution=False, state_sha256=digest(cap),
            binding_ref="pokemon.red:retained-engagement:"+digest(cap),
        ),
    )
    write(tmp_path/"RESULT.json",result)
    restored=S(menu=S(available_indices=(0,)),binding=lambda _:S(binding_ref=binding_ref,kind=S(value="advance_story")))
    monkeypatch.setattr(red_recorded_selection_authority,"_restore_recorded_options",lambda _:restored)
    verified=[]
    monkeypatch.setattr(
        red_player_configuration,"retained_censored_story_episode",
        lambda archive, expected:verified.append((archive,expected)),
    )
    contract=S(map_id=20,defeated_event=1089,battle_plan_id="retained-native-engagement")
    monkeypatch.setattr(red_player_engaged_story,"_ordinary_sight_contract",lambda *a:contract)
    rom=tmp_path/"test-cartridge"
    rom.write_bytes(b"stub")
    observation=S(map_id=20,battle_state=2)
    reader=S(read=lambda:observation,read_active_trainer_identity=lambda:identity)
    graph=S(available_objectives=lambda _: [S(id="any_open_story_goal")])
    machine=S(frame_count=0,pressed_buttons=frozenset(),save_state_bytes=lambda:cap)
    runtime=S(reader=reader,emulator=machine,adapter=S(graph=graph,observe=lambda:S(game_state=None)))
    guard=S(field_carrier=None,before=current,refs=refs)

    def inspect(_, payload):
        assert payload in (before, first_prompt)
        in_battle=payload==first_prompt
        return red_party.TrainerSnapshotObservation(
            20, 2 if in_battle else 0, identity if in_battle else None, refs, original
        )

    def call():
        return retained_ordinary_trainer_origin(
            tmp_path,runtime,S(sha256="config"),guard,rom_path=rom,observe=inspect,
        )

    return S(call=call,runtime=runtime,guard=guard,verified=verified,step=step,
             result=result,root=tmp_path,cap=cap,refs=refs,contract=contract)


def test_ordinary_level_origin_binds_physical_party_and_exact_transport(ordinary_cap):
    f=ordinary_cap
    grant=f.call()
    assert grant.party.members[0].experience==572 and f.guard.before.members[0].experience==732
    assert f.verified==[(f.root/"battles",digest(f.cap))]
    assert grant.matches(f.contract,f.runtime.reader,f.refs,f.cap)
    assert not grant.matches(f.contract,f.runtime.reader,("different physical individual",),f.cap)
    assert not grant.matches(f.contract,f.runtime.reader,f.refs,b"stale")
    wrong=S(map_id=20,defeated_event=1090,battle_plan_id=f.contract.battle_plan_id)
    assert not grant.matches(wrong,f.runtime.reader,f.refs,f.cap)


@pytest.mark.parametrize(
    ("tamper", "reason"),
    (
        ("action", "not the executed recorded story action"),
        ("previous_step", "lacks its previous terminal"),
        ("progress", "disagrees with native party or identity"),
        ("journal", "competing battle journals"),
        ("trainer", "disagrees with native party or identity"),
    ),
)
def test_rejects_changed_ordinary_native_custody(ordinary_cap, tamper, reason):
    f=ordinary_cap
    if tamper=="action":
        p=f.step/"execution-started.json"
        doc=json.loads(p.read_bytes())
        doc["selected_binding_ref"]="pokemon.red:story-battle:forged"
        write(p,doc)
    elif tamper=="previous_step":
        write(f.root/"native/episode/step-000/terminal.state",b"other original")
    elif tamper=="progress":
        step=f.result["episode"]["outcomes"][-1]
        step["before"]["player_lesson"]["party"][0]["experience"]=573
        write(f.step/"outcome.json",step)
        write(f.root/"RESULT.json",f.result)
    elif tamper=="journal":
        write(f.root/"battles/battle-0002/endpoint.json",dict(final_state_sha256=digest(f.cap)))
    else:
        f.runtime.reader.read_active_trainer_identity=lambda:(206,6,9)
    with pytest.raises(ValueError, match=reason):
        f.call()


def test_detached_trainer_snapshot_requires_zero_frame_unchanged_readback(monkeypatch):
    class Guest:
        frame_count=0
        pressed_buttons=frozenset()
        def __enter__(self):
            return self
        def __exit__(self,*args):
            self.closed=True
        def load_state_bytes(self,b):
            self.payload=b
        def save_state_bytes(self):
            return self.payload

    fake=Guest()
    read=lambda:S(map_id=20,battle_state=2)
    monkeypatch.setattr(observation,"PokemonRedStateReader",lambda _:S(
        read=read,read_active_trainer_identity=lambda:(206,6,5)))
    monkeypatch.setattr(red_party,"PokemonRedPartyReader",lambda _:S(
        preparation_specimen_refs=lambda:("A",),read=lambda:PartyObservation(())))
    result=red_party.observe_detached_trainer_snapshot("dummy",b"sealed",emulator_factory=lambda _:fake)
    assert fake.closed and result.identity==(206,6,5)
    fake.frame_count=1
    with pytest.raises(ValueError,match="read back exactly"):
        red_party.observe_detached_trainer_snapshot("dummy",b"sealed",emulator_factory=lambda _:fake)



@pytest.mark.parametrize("case", ("no_new_level", "approached_from_another_map"))
def test_ordinary_origin_abstains_outside_qualified_scope(ordinary_cap, case):
    f = ordinary_cap
    last = f.result["episode"]["outcomes"][-1]
    if case == "no_new_level":
        last["before"]["player_lesson"]["party"][0]["level"] = 9
    else:
        last["before"]["diagnostics"]["map_id"] = 21
    write(f.root/"RESULT.json",f.result)
    assert f.call() is None
    assert not f.verified
