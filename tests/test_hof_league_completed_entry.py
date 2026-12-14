from test_hof_league_lead_review import example
from pokemon_red_completion.goal_search_memory import GoalSearchMemory
from pokemon_red_completion.red_trainer_party import _timed_opening_lead, timed_league_lead_scope


def test_earned_penultimate_room_remains_complete_on_legacy_save():
    runtime,plan,quote=example()
    memory=GoalSearchMemory.from_private_dict(GoalSearchMemory().private_dict())
    events=[]
    with timed_league_lead_scope(memory,events.append,completed=('defeat_agatha','defeat_lance')):
        assert _timed_opening_lead(runtime,plan,quote)==plan.lead
    assert events==[] and not memory.reviewed_league_lead


def test_earlier_room_does_not_hide_unfinished_penultimate_fight():
    runtime,plan,quote=example()
    memory=GoalSearchMemory()
    events=[]
    with timed_league_lead_scope(memory,events.append,completed=('defeat_agatha',)):
        assert _timed_opening_lead(runtime,plan,quote).target_index==1
    assert len(events)==1 and memory.reviewed_league_lead
