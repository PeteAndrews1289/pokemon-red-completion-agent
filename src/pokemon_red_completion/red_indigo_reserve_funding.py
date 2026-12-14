from dataclasses import replace
from hashlib import sha256

from .actions import MacroActionKind
from .goal_manager import GoalDecisionOutcome, GoalFailureReason
from .goal_manager_runtime import GoalExecutionReport, GoalVerification
from .lavender import (
    DEFAULT_LAVENDER_TIMING, _buy_mart_item, _close_menus, _pulse, _select_cursor, _sell_single_mart_item,
)
from .observation import ItemId, MapId
from .red_electric_reserve_probe import indigo_electric_reserve_binding
from .red_pc_storage import face_pc_boundary
from .red_player_field_goals import _field_ready

def basket(runtime, actions):
    reader, em = runtime.reader, runtime.emulator
    start = reader.read()
    old, expected = dict(start.bag_items), dict(start.bag_items)
    nugget, dose = int(ItemId.NUGGET), int(ItemId.FULL_RESTORE)
    if (
        not _field_ready(runtime) or (start.map_id,start.player_y,start.player_x)!=(MapId.INDIGO_PLATEAU_LOBBY,5,2)
        or old.get(nugget)!=1 or old.get(dose)!=1 or start.player_money+5000<6000
    ):
        raise ValueError("The settled Indigo field does not own this exact basket funding")
    box, dex, pc = reader.read_all_box_states(), reader.read_pokedex_state(), reader.read_pc_items()
    timing=DEFAULT_LAVENDER_TIMING
    face_pc_boundary(actions,reader,"left")
    _sell_single_mart_item(actions,reader,em,timing,ItemId.NUGGET,expected_proceeds=5000)
    for _ in range(5):
        if _field_ready(runtime):
            break
        _pulse(actions,MacroActionKind.CANCEL,frames=60)
    now=reader.read()
    del expected[nugget]
    if (
        not _field_ready(runtime) or dict(now.bag_items)!=expected or now.player_money!=start.player_money+5000
    ):
        raise ValueError("The native Indigo sale did not leave a settled funded purchase")
    face_pc_boundary(actions,reader,"left")
    _pulse(actions,MacroActionKind.INTERACT,frames=240)
    _select_cursor(actions,em,0,timing)
    _pulse(actions,MacroActionKind.CONFIRM,frames=240)
    _buy_mart_item(actions,em,timing,absolute_index=2,item=dose,quantity=2,target_bag_quantity=3)
    _close_menus(actions,reader,timing)
    for _ in range(5):
        if _field_ready(runtime):
            break
        _pulse(actions,MacroActionKind.CANCEL,frames=60)
    final=reader.read()
    expected[dose]+=2
    protected=("map_id","player_y","player_x","badge_bits","event_flags","party_hp","party_moves","party_pp",
               "party_species_ids","party_levels","party_status")
    if (
        not _field_ready(runtime) or dict(final.bag_items)!=expected or final.player_money!=start.player_money-1000
        or any(getattr(start,k)!=getattr(final,k) for k in protected)
        or (box,dex,pc)!=(reader.read_all_box_states(),reader.read_pokedex_state(),reader.read_pc_items())
    ):
        raise ValueError("The Indigo purchase failed its exact native inventory and party reconciliation")
    return dict(proceeds=5000,paid=6000,initial_money=start.player_money,final_money=final.player_money,
                owned_full_restores=expected[dose],single_sale=True)


def funded_indigo_reserve_binding(runtime, actions, **kwargs):
    acquisition = indigo_electric_reserve_binding(runtime, actions, **kwargs)
    if acquisition is None:
        return None
    terminal = result = None

    def execute():
        nonlocal terminal, result
        a, f = actions.actions_executed, runtime.emulator.frame_count
        captured = acquisition.execute()
        if acquisition.verify(captured).status is not GoalDecisionOutcome.SUCCEEDED:
            raise ValueError("Funded Indigo treatment requires a verified native capture")
        funding = basket(runtime, actions)
        terminal = runtime.emulator.save_state_bytes()
        result = GoalExecutionReport(
            actions.actions_executed-a, runtime.emulator.frame_count-f,
            dict(captured.evidence) | dict(
                phase="funded_post_victory_road_indigo_reserve", funding=funding,
                terminal_sha256=sha256(terminal).hexdigest(),
            ),
        )
        return result

    def verify(candidate):
        if result is None or candidate is not result or runtime.emulator.save_state_bytes() != terminal or not _field_ready(runtime):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        runtime.adapter.party_guard.verify_authorized_active_roster()
        return GoalVerification.succeeded()

    return replace(acquisition, binding_ref=acquisition.binding_ref + ":funded",
                   execute=execute, verify=verify, maximum_cash_debit=6500)
