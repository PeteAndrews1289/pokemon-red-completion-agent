from types import SimpleNamespace as N
import pytest
from pokemon_red_completion.red_native_player import finish_native_registration_task
from pokemon_red_completion.player_sequence_targets import registration_task_catalog
from pokemon_red_completion.provenance import canonical_sha256

def fixture(owned,safe=True):
 calls=[];reader=N(read_pokedex_state=lambda:N(owned_species=frozenset(owned)))
 session=N(runtime=N(reader=reader),finish_decision=lambda:calls.append('finish')or False,snapshot=lambda:N(safe=safe,sha256='a'*64))
 collector=N(mark_task_terminal=lambda **kwargs:calls.append(kwargs))
 return session,collector,calls

def test_no_new_native_registration_does_not_stop_or_mark():
 s,c,calls=fixture({7});assert finish_native_registration_task(s,c,initial_owned=frozenset({7}),task_sha256='b'*64)is False;assert calls==['finish']

def test_actual_new_native_registration_marks_exact_safe_boundary():
 s,c,calls=fixture({7,16});assert finish_native_registration_task(s,c,initial_owned=frozenset({7}),task_sha256='b'*64)is True;assert calls==['finish',dict(task_sha256='b'*64,boundary_sha256='a'*64)]

def test_unsafe_boundary_never_marks_completion():
 s,c,calls=fixture({7,16},False)
 with pytest.raises(ValueError):finish_native_registration_task(s,c,initial_owned=frozenset({7}),task_sha256='b'*64)
 assert calls==['finish']

def test_task_identity_pins_predicate_without_private_target_species():
 d=registration_task_catalog('c'*64);assert d['task_sha256']==canonical_sha256({k:v for k,v in d.items()if k!='task_sha256'})
 assert set(d)=={'schema','rom_sha256','predicate','task_sha256'}


def test_incidental_registration_stays_with_the_failed_route_and_does_not_label_the_next_move():
    session, collector, calls = fixture({23, 24})
    before = {"owned_species": ["pokemon:national:023"]}
    after = dict(owned_species=["pokemon:national:023", "pokemon:national:024"],
                 buttons_released=True, input_ready=True, battle_state=0)
    state = "a" * 64
    settled = dict(schema="pokemon.red.settled-route-trainer-recovery.v1", verified=True,
                   terminal_sha256=state)
    incident = dict(before=before, after=after, terminal_state_sha256=state, error_type=None,
                    safe_terminal=True, ordinary_setback=True, verification="failed",
                    evidence={"route_setback": settled})
    collector.outcomes = [incident]
    args = dict(initial_owned=frozenset({23}), task_sha256="b" * 64)
    assert finish_native_registration_task(session, collector, **args) is False
    collector.outcomes.append(dict(verification="succeeded", ordinary_setback=False,
                                   before=after, after=after, terminal_state_sha256=state))
    assert finish_native_registration_task(session, collector, **args) is False
    assert calls == ["finish", "finish"]

    session.runtime.reader.read_pokedex_state = lambda: N(owned_species=frozenset({23, 24, 25}))
    fresh = dict(after, owned_species=[*after["owned_species"], "pokemon:national:025"])
    collector.outcomes.append(dict(verification="succeeded", ordinary_setback=False,
                                   before=after, after=fresh, terminal_state_sha256=state))
    assert finish_native_registration_task(session, collector, **args) is True
    assert calls[-1] == dict(task_sha256="b" * 64, boundary_sha256=state)
