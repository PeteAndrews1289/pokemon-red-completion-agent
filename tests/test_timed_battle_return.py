"""ROM-free persistence, exclusion, and exact scored-choice tests."""
from dataclasses import replace
from types import SimpleNamespace
import math
import random
import pytest
from test_stable_sequence_selection import fixture
from test_red_live_option_menu import _binding, _situation
from pokemon_red_completion.goal_manager import GoalKind
from pokemon_red_completion.goal_manager_runtime import GoalBindingSet
from pokemon_red_completion.goal_search_memory import GoalSearchMemory
from pokemon_red_completion.player_readiness import PlayerReadiness, READINESS_NAMES
from pokemon_red_completion.provenance import canonical_sha256
from pokemon_red_completion.red_live_option_menu import (
    build_red_live_option_set, RedLiveOptionChoice, RedLiveOptionSelectionMode as Mode, review_timed_battle_return)
from pokemon_red_completion.resource_economy_observation import EconomySnapshot

KEY='a'*64

def choice_fixture(seed=17):
    model,old,policy,context=fixture(seen=False,mode='stable')
    story=replace(_binding(GoalKind.ADVANCE_STORY,binding_ref='pokemon.red:story-battle:fixture',calls=[]),
                  story_objective_ref='observed-opponent')
    prep=_binding(GoalKind.DEVELOP_TEAM,binding_ref='prep',calls=[])
    options=build_red_live_option_set(situation=_situation(resources=.1,safety=0),binding_set=GoalBindingSet(
        (story.opportunity,prep.opportunity),(story,prep)),supplements=(),model_feature_version=16,
        ordering_seed_sha256=KEY,economy_snapshot=EconomySnapshot(100,()),target_cash=0,
        readiness=PlayerReadiness(tuple(0 for _ in READINESS_NAMES[1:]),history_observed=False))
    ctx=replace(context,menu_sha256=options.menu.policy_sha256)
    idx=next(i for i in options.menu.available_indices if options.binding(i).kind is GoalKind.DEVELOP_TEAM)
    scores=tuple(float(i==idx) for i in range(len(options.bindings)))
    choice=RedLiveOptionChoice(options,idx,Mode.MODEL_GREEDY,scores,scores,seed,policy.model_sha256,policy,ctx)
    before=SimpleNamespace(sha256='b'*64,facts=dict(completed_objectives=[],diagnostics=dict(
        map_id=155,player_x=3,player_y=5,party_hp=[21,30],party_max_hp=[21,30],party_status=[0,0])))
    return choice,before

def test_old_memory_roundtrip_and_continued_reviews():
    memory=GoalSearchMemory()
    old=memory.private_dict();assert 'battle_deferrals' not in old and 'battle_arrival' not in old
    assert GoalSearchMemory.from_private_dict(old).private_dict()==old
    memory.record_battle_arrival('a-battle')
    assert memory.encounter_deferral(KEY)==1
    middle=GoalSearchMemory.from_private_dict(memory.private_dict());assert middle.battle_arrival=='a-battle'
    assert middle.encounter_deferral(KEY)==2
    middle.encounter_deferral(KEY,clear=True)
    assert middle.encounter_deferral(KEY)==1
    middle.require_extension(memory)
    with pytest.raises(ValueError):memory.require_extension(middle)
    middle.record_battle_arrival(None)
    assert 'battle_arrival' not in middle.private_dict()

@pytest.mark.parametrize('pair',([False,0],[0,0],[1,2],[-1,0],[2,-1],['1',0],[1]))
def test_invalid_review_counters(pair):
    doc=GoalSearchMemory().private_dict()
    with pytest.raises(ValueError):GoalSearchMemory.from_private_dict(dict(doc,battle_deferrals={KEY:pair}))

@pytest.mark.parametrize('seed',[0,1,7,12,19,31])
def test_threshold_and_reproduced_draw(seed):
    choice,before=choice_fixture(seed);mem=GoalSearchMemory();mem.record_battle_arrival('observed-opponent')
    assert review_timed_battle_return(choice,before,mem)==(choice,None)
    assert review_timed_battle_return(choice,before,mem)==(choice,None)
    same=GoalSearchMemory.from_private_dict(mem.private_dict())
    result,receipt=review_timed_battle_return(choice,before,same)
    assert receipt['count']==3 and receipt['state']==before.sha256 and receipt['proposal']==choice.selected_candidate_index
    assert result.options==choice.options and result.scores==choice.scores
    dist=[math.exp(s-1) for s in choice.scores];total=sum(dist);mix=choice.sequence_policy.exploration_mix
    expected=[(1-mix)*v/total+mix/2 for v in dist]
    assert result.probabilities==tuple(expected) and all(expected)
    assert result.selected_candidate_index==random.Random(seed).choices(range(2),weights=expected,k=1)[0]
    record=result.public_dict();assert record['timed_return_receipt_sha256']==canonical_sha256(receipt)
    assert record['sequence']['recurrence_escape_triggered'] is False
    assert record['policy_id']=='red-timed-battle-return-v1' and record['teacher_labels']==0
    with pytest.raises(ValueError):replace(result,probabilities=(.8,.2))
    if result.selected_candidate_index in receipt['battle_indices']:
        assert review_timed_battle_return(choice,before,same)==(choice,None)

@pytest.mark.parametrize('case',['no_arrival','different','injured','status','empty'])
def test_no_sample_outside_scope(case):
    choice,before=choice_fixture();mem=GoalSearchMemory()
    mem.record_battle_arrival({'no_arrival':None,'different':'elsewhere'}.get(case,'observed-opponent'))
    d=before.facts['diagnostics']
    if case=='injured':d['party_hp']=[20,30]
    if case=='status':d['party_status']=[8,0]
    if case=='empty':d['party_hp']=d['party_max_hp']=[]
    for _ in range(5):assert review_timed_battle_return(choice,before,mem)==(choice,None)
    assert 'battle_deferrals' not in mem.private_dict()

@pytest.mark.parametrize('change',[None,'missing','count','gate','parent','state'])
def test_recorded_native_review_reconstructs_the_decision(tmp_path,change):
    import json
    from pokemon_red_completion.red_recorded_selection_authority import record_selection_authority
    from pokemon_red_completion.red_sequence_receipts import recorded_timed_battle_return
    choice,before=choice_fixture(12)
    mem=GoalSearchMemory();mem.record_battle_arrival('observed-opponent')
    for _ in range(2):review_timed_battle_return(choice,before,mem)
    saved=dict(state=before.sha256,memory=mem.private_dict())
    result,receipt=review_timed_battle_return(choice,before,mem)
    raw=result.public_dict()
    plan=dict(timed_hall_of_fame_finish=True,sequence_policy=choice.sequence_policy.document(),model_sha256=choice.model_sha256)
    intent=dict(menu=choice.options.public_dict(),model_sha256=choice.model_sha256,
                state_sha256=before.sha256,selection_seed=choice.seed,sequence_context=choice.sequence_context.document(),
                private_story_contexts=[dict(binding_ref=b.binding_ref,objective_ref=b.story_objective_ref) for b in choice.options.bindings],
                private_selection_authority=record_selection_authority(choice.options,allow_earning_exploration=True))
    if change=='count':receipt['count']+=1;raw['timed_return_receipt_sha256']=canonical_sha256(receipt)
    if change=='parent':receipt['parent']['scores']=[3.0]*2;raw['timed_return_receipt_sha256']=canonical_sha256(receipt)
    if change=='gate':plan['timed_hall_of_fame_finish']=False
    if change=='state':saved['state']='0'*64
    if change!='missing':(tmp_path/'timed-battle-return.json').write_text(json.dumps(receipt))
    (tmp_path/'timed-battle-memory-before.json').write_text(json.dumps(saved))
    args=(tmp_path,plan,intent,raw,dict(facts=before.facts,state_sha256=before.sha256))
    if change is None:assert recorded_timed_battle_return(*args)
    else:
        with pytest.raises(ValueError):recorded_timed_battle_return(*args)
