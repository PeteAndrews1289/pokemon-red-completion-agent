from dataclasses import replace
from types import SimpleNamespace
import pytest
from pokemon_red_completion.red_player_preparation_binding import menu_preparation_route_quotes
from pokemon_red_completion.route_executor import TraversalSnapshot
from pokemon_red_completion.route_plan import RoutePlanningError

def test_venue_quotes_share_exact_snapshots_only_and_expire_between_menus():
    calls=[]
    def plan(start, goal, *,goal_at):
        calls.append((start,goal,goal_at))
        if start.occupied:raise RoutePlanningError('destination unavailable')
        return object()
    route=SimpleNamespace(route_world=SimpleNamespace(plan_feasible_to_map=plan))
    start=TraversalSnapshot(map_id=5,at=(1,2),ready=True)
    quote=menu_preparation_route_quotes(route)
    a=quote(start,6,goal_at=(3,4))
    assert quote(replace(start),6,goal_at=(3,4)) is a
    assert quote(start,6,goal_at=(3,5)) is not a
    assert quote(replace(start,last_outside_map=2),6,goal_at=(3,4)) is not a
    blocked=replace(start,occupied=frozenset({(4,4)}))
    assert quote(blocked,6,goal_at=(3,4)) is None
    assert quote(replace(blocked),6,goal_at=(3,4)) is None
    assert len(calls)==4
    assert menu_preparation_route_quotes(route)(start,6,goal_at=(3,4)) is not a
    assert len(calls)==5

def test_venue_quote_propagates_unexpected_failures():
    def broken(*args,**kwargs):raise RuntimeError('invalid map read')
    route=SimpleNamespace(route_world=SimpleNamespace(plan_feasible_to_map=broken))
    start=TraversalSnapshot(map_id=5,at=(1,2),ready=True)
    with pytest.raises(RuntimeError,match='invalid map read'):
        menu_preparation_route_quotes(route)(start,7,goal_at=(3,4))
