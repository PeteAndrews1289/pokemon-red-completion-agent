"""One declared paid round trip and one owned Erika item attempt."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from hashlib import sha256

from .actions import MacroAction, MacroActionKind
from .erika_one_owned_awakening import apply_awakening, quote_awakening
from .gen1_trainer_sight import Gen1TrainerSightProjector
from .gen1_route_runtime import Gen1TraversalObserver
from .gen1_traversal import cut_capabilities
from .lavender import DEFAULT_LAVENDER_TIMING, _buy_mart_item, _close_menus
from .observation import ItemId, MapId
from .red_autonomous_player import _record
from .red_training_ground_route import RedVermilionGroundTransition
from .starter_only_campaign import read_clock

_GYM, _CLERK = (134,17,4), (123,5,5)
from pathlib import Path
from dataclasses import dataclass
from .starter_only_runtime import starter_only_enabled
from .starter_only_campaign import _ACTIVE
_SCOPE = ContextVar("fresh_erika_stocked", default=None)
@dataclass
class Stock:
    root: object
    original_bag: tuple
    consumed: bool = False

def eligible(row):
    return ((row.map_id,row.player_y,row.player_x)==_GYM and row.battle_state==0
        and row.party_levels[0]==37 and row.party_hp[0]==row.party_max_hp[0]==124
        and row.party_species_ids[0]==28 and row.party_moves[0]==(91,34,145,61)
        and row.party_pp[0]==(10,15,30,20) and row.party_status[0]==0
        and row.player_money>=200 and len(row.bag_items)==7
        and not any(item in (14,16,52) for item,n in row.bag_items))

def trip(contract,actions,reader,rom):
    active=_ACTIVE.get()
    if not (contract.objective_id=='defeat_erika' and contract.battle_plan_id=='defeat_erika'
            and starter_only_enabled() and active is not None and active.workshop.target is None
            and eligible(reader.read())):return None
    root=Path(active.log.name).parent
    if (root/'ERIKA-AWAKENING-ROUTE-START.json').exists():return None
    report=obtain_one(actions,reader,active.controller,rom,root)
    active.record('erika-stock-one',report)
    return Stock(root,reader.read().bag_items)

@contextmanager
def own(stock):
    token=_SCOPE.set(stock)
    try:yield
    finally:_SCOPE.reset(token)

def battle_quote(observation, raw):
    stock = _SCOPE.get()
    if stock is None or (stock.root/"ERIKA-AWAKENING-USE-ATTEMPT.json").exists():
        return None
    if raw.map_id != MapId.CELADON_GYM or raw.battle_state != 2 or raw.bag_items!=stock.original_bag:
        return None
    return quote_awakening(observation, raw.battler_status)

def use_once(actions, reader, session, raw, quote):
    stock = _SCOPE.get()
    if stock is None or (stock.root/"ERIKA-AWAKENING-USE-ATTEMPT.json").exists():
        raise ValueError("This paid return may commit at most one saved Awakening")
    _record(stock.root/"ERIKA-AWAKENING-USE-ATTEMPT.json",quote)
    after, details = apply_awakening(actions,reader,session,raw,quote)
    if (details["item_id"],details["party_slot"],details["owned_item_cost"])!=(int(ItemId.AWAKENING),1,1):
        raise ValueError("Native item actuator did not authenticate the declared use")
    _record(stock.root/"ERIKA-AWAKENING-USE-SETTLED.json",details)
    stock.consumed = True
    return after,details

def qualified_inventory(initial, raw, *, rewards_allowed, victory_items):
    """A single proven Awakening may differ, with ordinary rewards still gated."""
    stock = _SCOPE.get()
    if (stock is None or not stock.consumed
            or initial.map_id!=MapId.CELADON_GYM or raw.map_id!=MapId.CELADON_GYM
            or initial.bag_items!=stock.original_bag
            or dict(stock.original_bag).get(ItemId.AWAKENING,0)!=1):
        return False
    consumed=tuple((item,quantity) for item,quantity in stock.original_bag if item!=ItemId.AWAKENING)
    if raw.bag_items==consumed:
        return True
    if not rewards_allowed:
        return False
    expected=dict(consumed)
    for item,quantity in victory_items:
        expected[item]=expected.get(item,0)+quantity
    return dict(raw.bag_items or ())==expected
def _settled_at(reader, controller, position):
    raw=reader.read()
    if ((raw.map_id,raw.player_y,raw.player_x) != position
            or raw.battle_state != 0 or controller.pressed_buttons
            or not reader.read_input_readiness().ready or reader.read_bottom_dialogue_box_visible()
            or reader.read_overworld_start_menu_visible()):
        raise ValueError(f"Erika stock trip did not settle at expected field {position!r}")
    return raw

def _party(raw):
    return (raw.party_species_ids,raw.party_levels,raw.party_hp,raw.party_max_hp,
            raw.party_stats,raw.party_status,raw.party_moves,raw.party_pp,
            raw.badge_bits)

def _confirm_ready_buy_list(actions,reader):
    for _ in range(8):
        observed = reader.read_mart_input()
        if observed is not None and observed[0]=="buy":
            return
        if observed is not None and observed[0] != "offer":
            raise ValueError("Unrelated Mart page has control")
        actions.execute(MacroAction(MacroActionKind.CONFIRM))
        actions.execute(MacroAction(MacroActionKind.WAIT,repeat=DEFAULT_LAVENDER_TIMING.wait_frames))
    raise ValueError("Clerk did not show the native buy inventory")

def obtain_one(actions,reader,controller,rom,root):
    """Walk normally, buy exactly one native Awakening and return to the same gym tile."""
    row=_settled_at(reader,controller,_GYM)
    bag=dict(row.bag_items or ())
    if not eligible(row):raise ValueError("Erika purchase no longer available")
    route=replace(RedVermilionGroundTransition.from_rom(rom),maximum_flees=0,
                  full_event_offsets=True,observe_terrain=True,
                  excluded_maps=frozenset({127}),maximum_scripted_dialogues=0)
    a=replace(route,destination_map=_CLERK[0],destination_at=_CLERK[1:])
    b=replace(route,destination_map=_GYM[0],destination_at=_GYM[1:])
    start=controller.frame_count
    raw_start=read_clock(controller)
    _record(root/"ERIKA-AWAKENING-ROUTE-START.json",
            dict(field=_GYM,native_tick=raw_start,frame=start,budgeted_money_cost=200))
    a(actions,reader,controller)
    reached=_settled_at(reader,controller,_CLERK)
    if reached.player_money!=row.player_money or reached.bag_items!=row.bag_items or _party(reached)!=_party(row):
        raise ValueError("Outbound path changed the matched battle resources")
    clerk=controller.frame_count
    _record(root/"ERIKA-AWAKENING-CLERK-ARRIVAL.json",dict(field=_CLERK,native_tick=read_clock(controller),
           frame=clerk,travel_frames=clerk-start))
    actions.execute(MacroAction(MacroActionKind.MOVE,"up"))
    actions.execute(MacroAction(MacroActionKind.WAIT,repeat=DEFAULT_LAVENDER_TIMING.wait_frames))
    _settled_at(reader,controller,_CLERK)
    _confirm_ready_buy_list(actions,reader)
    _buy_mart_item(actions,controller,DEFAULT_LAVENDER_TIMING,absolute_index=7,item=ItemId.AWAKENING,
                   quantity=1,target_bag_quantity=1)
    _close_menus(actions,reader,DEFAULT_LAVENDER_TIMING)
    stocked=_settled_at(reader,controller,_CLERK)
    expected=bag|{int(ItemId.AWAKENING):1}
    if dict(stocked.bag_items or ())!=expected or stocked.player_money!=row.player_money-200 or _party(stocked)!=_party(row):
        raise ValueError("Native purchase changed an unrelated resource or did not buy exactly one Awakening")
    bought=controller.frame_count
    _record(root/"ERIKA-AWAKENING-PURCHASED.json",dict(field=_CLERK,native_tick=read_clock(controller),
            frame=bought,qty=1,item=int(ItemId.AWAKENING),money_debit=200,buy_menu_frames=bought-clerk))
    b(actions,reader,controller)
    ret=_settled_at(reader,controller,_GYM)
    if ret.bag_items!=stocked.bag_items or ret.player_money!=stocked.player_money or _party(ret)!=_party(row):
        raise ValueError("Return to own Erika tile changed a protected resource")
    out=dict(field=_GYM,native_tick=read_clock(controller),frame=controller.frame_count,
             end_state_sha256=sha256(controller.save_state_bytes()).hexdigest(),
             outbound_frames=clerk-start,buy_menu_frames=bought-clerk,
             return_frames=controller.frame_count-bought,native_total=controller.frame_count-start,
             item=int(ItemId.AWAKENING),qty=1,cash_before=row.player_money,cash_after=ret.player_money,
             starter_identity_preserved=True,zero_emulator_loads=True)
    _record(root/"ERIKA-AWAKENING-STOCKED-RETURN.json",out)
    return out
