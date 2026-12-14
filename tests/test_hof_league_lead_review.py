from types import SimpleNamespace as NS

import pytest

from pokemon_red_completion.goal_search_memory import GoalSearchMemory
from pokemon_red_completion.party import PartyMemberObservation, PartyObservation, MoveObservation
from pokemon_red_completion.red_capture_lead import RedCaptureLeadPlan
from pokemon_red_completion.red_trainer_party import timed_league_lead_scope, _timed_opening_lead


def example(slots=(1, 2, 2), objective='defeat_lance', forced=False):
    party=PartyObservation(tuple(PartyMemberObservation(i,28,55,160,160,moves=(MoveObservation(57,15),)) for i in (1,2)))
    plan=NS(lead=RedCaptureLeadPlan(slots[0]-1,party),party=party,forced_struggle_entry=forced,
            matchups=(tuple(NS(party_slot=n) for n in slots),))
    owner=NS(contract=NS(objective_id=objective,trainer_identity=(247,47,1)))
    return NS(league_story_battle_controller=owner),plan,NS(opponent_id=247,trainer_set=1)


@pytest.mark.parametrize('slots,expected',[((1,2,2),2),((2,1),1)])
def test_one_qualified_alternative_survives_round_trip(slots,expected):
    runtime,plan,quote=example(slots)
    m=GoalSearchMemory(); original=m.private_dict(); events=[]
    assert _timed_opening_lead(runtime,plan,quote)==plan.lead
    with timed_league_lead_scope(m,events.append):
        assert _timed_opening_lead(runtime,plan,quote).target_index+1==expected
        assert _timed_opening_lead(runtime,plan,quote)==plan.lead
    saved=GoalSearchMemory.from_private_dict(m.private_dict())
    with timed_league_lead_scope(saved,events.append):
        assert _timed_opening_lead(runtime,plan,quote)==plan.lead
    assert len(events)==1 and events[0]['eligible_slots']==list(dict.fromkeys(slots))
    saved.require_extension(GoalSearchMemory.from_private_dict(original))
    with pytest.raises(ValueError,match='lost the League'):
        GoalSearchMemory.from_private_dict(original).require_extension(saved)


@pytest.mark.parametrize('slots,objective,forced,stale',[
    ((1,),'defeat_lance',False,False),((1,2),'defeat_champion',False,False),
    ((1,2),'defeat_agatha',False,False),((1,2),'defeat_lance',True,False),((1,2),'defeat_lance',False,True)])
def test_normal_lead_and_memory_on_ineligible_entry(slots,objective,forced,stale):
    runtime,plan,quote=example(slots,objective,forced)
    if stale:quote.trainer_set=2
    m=GoalSearchMemory()
    with timed_league_lead_scope(m,lambda row:pytest.fail('Unexpected review')):
        assert _timed_opening_lead(runtime,plan,quote)==plan.lead
    assert not m.reviewed_league_lead and 'reviewed_league_lead' not in m.private_dict()


@pytest.mark.parametrize('invalid',[False,1,0,None,'true'])
def test_reject_malformed_persisted_marker(invalid):
    with pytest.raises(ValueError,match='invalid League'):
        GoalSearchMemory.from_private_dict(dict(GoalSearchMemory().private_dict(),reviewed_league_lead=invalid))


def test_unwritten_receipt_preserves_eligibility():
    runtime,plan,quote=example()
    m=GoalSearchMemory()
    def broken(_):raise OSError('receipt')
    with pytest.raises(OSError,match='receipt'),timed_league_lead_scope(m,broken):
        _timed_opening_lead(runtime,plan,quote)
    assert not m.reviewed_league_lead and _timed_opening_lead(runtime,plan,quote)==plan.lead
