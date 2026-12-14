"""One verified Indigo-to-Celadon Ice Beam opportunity after paid readiness."""

from dataclasses import replace
from hashlib import sha256

from .actions import MacroAction, MacroActionKind
from .gen1_field_moves import Gen1FieldMovePort
from .goal_manager import GoalDecisionOutcome, GoalFailureReason
from .goal_manager_runtime import GoalExecutionReport, GoalVerification
from .observation import EventFlag, ItemId, MapId, event_flag_is_set
from .red_indigo_reserve_funding import funded_indigo_reserve_binding
from .red_machine_teaching import execute_machine_lesson, plan_machine_lesson
from .red_player_field_goals import _field_ready
from .red_training_ground_route import RedVermilionGroundTransition
from .silph import DEFAULT_SILPH_TIMING, FRESH_WATER_PRICE, acquire_ice_beam_on_roof

lobby = (MapId.INDIGO_PLATEAU_LOBBY, 5, 2)
old_moves = (34, 39, 91, 57)
taught_moves = (34, 58, 91, 57)


def funded_ice_beam_reserve_binding(runtime, actions, **kwargs):
    readiness = funded_indigo_reserve_binding(runtime, actions, **kwargs)
    if readiness is None:
        return None

    emulator, reader, cartridge = runtime.emulator, runtime.reader, kwargs["rom"]
    route = replace(RedVermilionGroundTransition.from_rom(cartridge), full_event_offsets=True, observe_terrain=True)
    result = terminal = None

    def travel(to):
        replace(route,destination_map=int(to[0]),destination_at=to[1:])(actions,reader,emulator)
        live=reader.read()
        if (live.map_id,live.player_y,live.player_x)!=to or not _field_ready(runtime):
            raise ValueError("The earned Ice Beam route missed its native stance")

    def execute():
        nonlocal result, terminal
        a,f=actions.actions_executed,emulator.frame_count
        prepared=readiness.execute()
        if readiness.verify(prepared).status is not GoalDecisionOutcome.SUCCEEDED:
            raise ValueError("The Ice Beam comparison requires verified Indigo readiness")
        before=reader.read()
        if (
            (before.map_id,before.player_y,before.player_x)!=lobby or before.party_moves[0]!=old_moves
            or event_flag_is_set(before.event_flags,int(EventFlag.GOT_TM13))
            or before.player_money<FRESH_WATER_PRICE or len(before.bag_items)>=20
        ):
            raise ValueError("The earned Ice Beam opening does not match its native quote")
        pc,box,dex=reader.read_pc_items(),reader.read_all_box_states(),reader.read_pokedex_state()
        movement=Gen1FieldMovePort(actions,reader,emulator)
        travel((MapId.INDIGO_PLATEAU,6,9))
        movement.execute(MacroAction(MacroActionKind.FIELD_MOVE,value="fly:celadon_city"))
        travel((MapId.CELADON_MART_ROOF,3,15))
        acquire_ice_beam_on_roof(actions,reader,emulator,DEFAULT_SILPH_TIMING,money_before=before.player_money)
        lesson=plan_machine_lesson(cartridge,reader,item_id=int(ItemId.TM13_ICE_BEAM),party_slot=1,replace_slot=2)
        execute_machine_lesson(emulator,actions,reader,lesson,rom=cartridge)
        travel((MapId.CELADON_CITY,14,10))
        movement.execute(MacroAction(MacroActionKind.FIELD_MOVE,value="fly:indigo_plateau"))
        travel(lobby)
        after=reader.read()
        if (
            after.party_moves!=(taught_moves,*before.party_moves[1:])
            or after.party_pp!=((before.party_pp[0][0],10,*before.party_pp[0][2:]),*before.party_pp[1:])
            or not event_flag_is_set(after.event_flags,int(EventFlag.GOT_TM13))
            or after.player_money!=before.player_money-FRESH_WATER_PRICE or after.bag_items!=before.bag_items
            or any(getattr(after,k)!=getattr(before,k) for k in
                   ("party_species_ids","party_levels","party_hp","party_status","badge_bits"))
            or (reader.read_pc_items(),reader.read_all_box_states(),reader.read_pokedex_state())!=(pc,box,dex)
        ):
            raise ValueError("The actual Ice Beam lesson changed protected resources")
        runtime.adapter.party_guard.verify_authorized_active_roster()
        terminal=emulator.save_state_bytes()
        result=GoalExecutionReport(
            actions.actions_executed-a,emulator.frame_count-f,
            dict(prepared.evidence)|dict(
                phase="funded_indigo_earned_zapdos_and_ice_beam", ice_beam_native_pp=10,
                ice_beam_purchase=FRESH_WATER_PRICE,terminal_sha256=sha256(terminal).hexdigest(),
            ),
        )
        return result

    def verify(candidate):
        if result is None or result is not candidate or emulator.save_state_bytes()!=terminal or not _field_ready(runtime):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        runtime.adapter.party_guard.verify_authorized_active_roster()
        return GoalVerification.succeeded()

    return replace(readiness,binding_ref=readiness.binding_ref+":ice-beam",execute=execute,verify=verify,
                   maximum_cash_debit=6700)

