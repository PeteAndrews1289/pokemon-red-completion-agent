"""Keep forward progress available before Bill when high health and both attack categories are well funded."""
from .goal_manager import GoalKind
from .observation import MapId
from .red_battle_catalog import RED_BATTLE_CATALOG, pokemon_red_move_ref
from .red_party_pp import decode_red_party_pp
from .red_player_support import RedPlayerSupport
from .starter_only_workshop import StarterWorkshop


def healthy_coverage(raw, completed):
    if (raw.map_id not in (int(MapId.ROUTE_24), int(MapId.ROUTE_25))
            or raw.battle_state != 0 or raw.party_count != 1 or not raw.first_party_hp
            or not raw.first_party_max_hp or raw.first_party_hp*10 < 9*raw.first_party_max_hp
            or raw.first_party_status != 0 or "defeat_misty" not in completed or "help_bill" in completed):
        return None
    moves = decode_red_party_pp(raw.party_moves[0],raw.party_pp[0]).moves
    attacks=[]
    for row in moves:
        if row.move_id==0:
            continue
        move=RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(row.move_id))
        if move.category in ("physical","special") and move.power >= 2 and "self_destruct" not in move.effect_flags:
            attacks.append((move.category,row.current_pp,row.maximum_pp,move.power))
    if len(attacks)<2 or any(pp<8 or pp*10<6*cap for _,pp,cap,_ in attacks):
        return None
    if {kind for kind,pp,cap,power in attacks if power>=40 and pp>=10} != {"physical","special"}:
        return None
    return dict(map=raw.map_id,at=[raw.player_y,raw.player_x],hp=raw.first_party_hp,
                maximum=raw.first_party_max_hp,attacks=attacks)


def prefer_progress(active,options,before):
    if active.workshop.target is not None or isinstance(options,RedPlayerSupport):
        return options
    facts=before.facts
    if not facts.get("input_ready") or not facts.get("buttons_released"):
        return options
    pairs=[(options.menu.candidates[i],options.binding(i)) for i in options.menu.available_indices]
    if len(pairs)!=2 or {b.kind for _,b in pairs}!={GoalKind.RESTORE_TEAM,GoalKind.ADVANCE_STORY}:
        return options
    raw=active.runtime.reader.read()
    quote=healthy_coverage(raw,facts.get("completed_objectives",()))
    if quote is None:
        return options
    ready=next((c.readiness for c,_ in pairs if c.readiness is not None),None)
    if ready is None:
        return options
    story=next(b for _,b in pairs if b.kind is GoalKind.ADVANCE_STORY)
    key=(raw.map_id,raw.player_y,raw.player_x,raw.first_party_hp,tuple(raw.first_party_pp))
    if key in active.bill_progress_quotes:
        return options
    answer=StarterWorkshop._singleton(options,story,ready)
    active.bill_progress_quotes.add(key)
    active.record("starter-high-health-bill-advance",dict(**quote,binding=story.binding_ref,
                  available=["advance_story","restore_team"],optional_nurse_deferred=True))
    return answer

FOCUS_MAP=33

# This development arm quotes an already available native option once.
_base_progress=prefer_progress
def prefer_progress(active, options, before):
    if active.workshop.target is not None or isinstance(options,RedPlayerSupport):
        return options
    raw=active.runtime.reader.read()
    if raw.map_id!=FOCUS_MAP:
        return _base_progress(active,options,before)
    facts=before.facts
    token=("evening",FOCUS_MAP)
    if (token in active.bill_progress_quotes or not facts.get("input_ready") or not facts.get("buttons_released")
            or raw.battle_state!=0 or raw.party_status[0]!=0 or not raw.first_party_hp
            or raw.first_party_max_hp<=0 or raw.party_levels[0]<48
            or facts["combat_specimen_refs"][0]!=active.workshop.starter_ref):
        return options
    pairs=[(options.menu.candidates[i],options.binding(i)) for i in options.menu.available_indices]
    stories=[(row,b) for row,b in pairs if b.kind==GoalKind.ADVANCE_STORY]
    if len(stories)!=1:
        return options
    story,gate=stories[0]
    pp=decode_red_party_pp(raw.party_moves[0],raw.party_pp[0]).moves
    water=[q for q in pp if q.move_id==57]
    if len(water)!=1 or len(pp)<3:return options
    if FOCUS_MAP==int(MapId.VIRIDIAN_GYM):
        if (raw.badge_bits!=127 or "defeat_giovanni" in facts['completed_objectives'] or not gate.binding_ref.startswith("pokemon.red:story-battle:")
            or len(pairs)<2 or any(b.kind not in (GoalKind.ADVANCE_STORY,GoalKind.DEVELOP_TEAM) for _,b in pairs)
            or raw.first_party_hp!=raw.first_party_max_hp or any(m.current_pp!=m.maximum_pp for m in pp)):
            return options
        row,selected=story,gate
    else:
        if (raw.badge_bits!=255 or "defeat_giovanni" not in facts["completed_objectives"]
            or not gate.binding_ref.startswith("pokemon.red:rival-gate:") or water[0].current_pp>5
            or not 0<raw.first_party_hp<raw.first_party_max_hp):
            return options
        nurses=[(r,b) for r,b in pairs if b.kind==GoalKind.RESTORE_TEAM
                and b.binding_ref.startswith("pokemon.red:routed-restoration:") and 0<b.estimated_effort<=0.05]
        if len(nurses)!=1:return options
        row,selected=nurses[0]
    if row.readiness is None:return options
    support=StarterWorkshop._singleton(options,selected,row.readiness)
    active.bill_progress_quotes.add(token)
    active.record("evening-ready-comparison",dict(map=int(raw.map_id),starter_hp=raw.first_party_hp,level=raw.party_levels[0],
       pp=[q.current_pp for q in pp],choice=selected.kind.value,binding=selected.binding_ref,
       original_available=[b.binding_ref for _,b in pairs],supplied=True,learned=False))
    return support


# Disclosed development comparison. No case identity, model scores or recorded outcomes.
_route_original = prefer_progress

def prefer_progress(active, options, before):
    if active.workshop.target is not None or isinstance(options, RedPlayerSupport):
        return options
    raw = active.runtime.reader.read()
    gate = raw.map_id == int(MapId.VIRIDIAN_FOREST_SOUTH_GATE)
    if raw.map_id != int(MapId.ROUTE_2) and not gate:
        return _route_original(active, options, before)
    route_key = ("route2-funded-progress", int(MapId.ROUTE_2))
    if gate and route_key not in active.bill_progress_quotes:
        return options
    key = ("paid-progress-south-gate", int(raw.map_id)) if gate else route_key
    facts = before.facts
    seen = set(facts.get("completed_objectives", ()))
    if (key in active.bill_progress_quotes or raw.badge_bits or raw.battle_state
            or not facts.get("input_ready") or not facts.get("buttons_released")
            or raw.party_count != 1 or raw.first_party_status or raw.first_party_hp <= 0
            or raw.first_party_hp != raw.first_party_max_hp
            or "receive_pokedex" not in seen or "reach_pewter" in seen
            or list(facts.get("combat_specimen_refs", ())) != [active.workshop.starter_ref]):
        return options
    attacks = set()
    for paid in decode_red_party_pp(raw.party_moves[0], raw.party_pp[0]).moves:
        if not paid.move_id:
            continue
        move = RED_BATTLE_CATALOG.resolve_move(pokemon_red_move_ref(paid.move_id))
        if move.power < 2 or "self_destruct" in move.effect_flags:
            continue
        if not paid.current_pp or paid.current_pp != paid.maximum_pp:
            return options
        attacks.add(move.category)
    if not {"physical", "special"}.issubset(attacks):
        return options
    pairs = [(options.menu.candidates[i], options.binding(i)) for i in options.menu.available_indices]
    travel = [(row,b) for row,b in pairs if b.kind == GoalKind.ADVANCE_STORY
              and b.binding_ref.startswith("pokemon.red:story-travel:")]
    train = [b for row,b in pairs if b.kind == GoalKind.DEVELOP_TEAM
             and b.binding_ref.startswith("pokemon.red:member-preparation:")]
    if not train or len(travel) != 1 or len(train) + 1 != len(pairs):
        return options
    row, go = travel[0]
    # Carry only a fully funded movement choice through the adjacent gate.
    # Never take a battle or replace a medical, recovery or shopping option.
    if gate and (row.challenge is None or row.challenge.combat_required
                 or row.story_unit is None or row.story_unit.mode != "movement"
                 or go.binding_ref not in options.ordinary_binding_refs):
        return options
    if row.readiness is None or not all(0 < go.estimated_effort < b.estimated_effort
            and 0 <= go.estimated_risk <= b.estimated_risk for b in train):
        return options
    answer = StarterWorkshop._singleton(options, go, row.readiness)
    active.bill_progress_quotes.add(key)
    active.record("funded-south-gate-travel" if gate else "route2-funded-travel", dict(level=raw.first_party_level,
        choice=go.kind.value, offered=[b.binding_ref for _, b in pairs],
        binding=go.binding_ref, supplied=True, learned=False))
    return answer
