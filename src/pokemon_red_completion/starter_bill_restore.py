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


# Development-only supply filter. Preserve the selector over the remaining ordinary and supplementary offers.
from dataclasses import replace as _reprice
from .red_live_option_menu import RedLiveOptionSet as _LiveChoices
_local_original = prefer_progress

def _local_shortlist(options):
    if not isinstance(options, _LiveChoices) or len(options.menu.available_indices)<3:
        return None
    travels=[]
    for index in options.menu.available_indices:
        row=options.menu.candidates[index]
        binding=options.binding(index)
        if (binding.kind != GoalKind.ADVANCE_STORY or not binding.binding_ref.startswith("pokemon.red:story-travel:")
                or row.movement_revisit is not False or row.story_unit is None
                or row.story_unit.mode != "movement" or not row.story_unit.requires_further_selected_unit
                or binding.estimated_effort != row.features.execution_effort):
            continue
        travels.append((binding.estimated_effort,index))
    if len(travels)!=2:
        return None
    (low,i),(high,j)=sorted(travels)
    if not (0 < low < high and options.binding(i).binding_ref in options.ordinary_binding_refs
            and options.binding(j).binding_ref not in options.ordinary_binding_refs):
        return None
    # Compare canonical public inputs without relying on private destination identifiers.
    public=options.menu.policy_dict()['candidates']
    def apart_from_effort(v):
        f=v['features']
        values=list(f['values'])
        values[f['feature_names'].index('execution_effort')]=0.0
        return {**v,'features':{**f,'values':values}}
    if apart_from_effort(public[i]) != apart_from_effort(public[j]):
        return None
    # Keep the ordinary menu intact and leave the alternative legal action to the model.
    kept=tuple(x for x in range(len(options.bindings)) if x!=j)
    shorter=_reprice(options, bindings=tuple(options.bindings[x]for x in kept),
                    menu=_reprice(options.menu,candidates=tuple(options.menu.candidates[x]for x in kept)))
    if len(shorter.menu.available_indices)<2:
        return None
    return shorter,low,high,j

def prefer_progress(active,options,before):
    answer=_local_original(active,options,before)
    if ("reach_fuchsia" not in before.facts["completed_objectives"] or answer is not options or active.workshop.target is not None or not isinstance(options,_LiveChoices)
            or not before.facts.get('input_ready') or not before.facts.get('buttons_released')):
        return answer
    raw=active.runtime.reader.read()
    key=('healthy-local-travel',int(raw.map_id))
    if (key in active.bill_progress_quotes or raw.battle_state or raw.first_party_status
            or not raw.first_party_hp or raw.first_party_hp!=raw.first_party_max_hp
            or before.facts['combat_specimen_refs'][0]!=active.workshop.starter_ref):
        return answer
    quoted=_local_shortlist(options)
    if quoted is None:
        return answer
    shortlist,local,extra,j=quoted
    active.bill_progress_quotes.add(key)
    active.record('healthy-local-travel',dict(map=int(raw.map_id),short_effort=local,
                   deferred_effort=extra,deferred=options.binding(j).binding_ref,
                   retained=[b.binding_ref for b in shortlist.bindings],supplied=True,learned=False))
    return shortlist
