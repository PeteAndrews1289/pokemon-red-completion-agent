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


# DEVELOPMENT only. Keep both ordinary options in a resource-limited grass gym matchup.
# No selector weights, binding payloads, battle plans or recovery rules are changed.
_prior_celadon_progress = prefer_progress

def _funded_field_options(active, options, before, raw):
    from dataclasses import replace
    from .observation import WARTORTLE_SPECIES_ID, ItemId
    from .red_live_option_menu import RedLiveOptionSet

    if (not isinstance(options, RedLiveOptionSet) or active.workshop.target is not None
            or raw.map_id not in (int(MapId.CELADON_GYM), int(MapId.CELADON_CITY))):
        return options
    city = raw.map_id == int(MapId.CELADON_CITY)
    gym_key = ("defer-grass-matchup", int(MapId.CELADON_GYM))
    key = ("defer-grass-matchup", int(raw.map_id))
    if key in active.bill_progress_quotes or (city and gym_key not in active.bill_progress_quotes):
        return options
    facts = before.facts
    lead = facts.get("combat_specimen_refs", ())
    goals = set(facts.get("completed_objectives", ()))
    if (not facts.get("input_ready") or not facts.get("buttons_released")
            or not lead or lead[0] != active.workshop.starter_ref
            or raw.battle_state != 0 or raw.badge_bits != 7
            or raw.party_species_ids[0] != WARTORTLE_SPECIES_ID or raw.first_party_status
            or raw.first_party_hp <= 0 or 2 * raw.first_party_hp <= raw.first_party_max_hp
            or 4 * raw.first_party_hp > 3 * raw.first_party_max_hp
            or "reach_celadon" not in goals or {"defeat_erika","clear_rocket_hideout"} & goals):
        return options
    if any(item in dict(raw.bag_items) for item in
           (ItemId.AWAKENING, ItemId.FULL_HEAL, ItemId.FULL_RESTORE, ItemId.POKE_FLUTE)):
        return options
    # Keep the ordinary safety choice. Never route a stranded starter onward.
    paid = {q.move_id:q for q in decode_red_party_pp(raw.party_moves[0],raw.party_pp[0]).moves}
    if (91 not in paid or 34 not in paid
            or not 0 < 2 * paid[91].current_pp <= paid[91].maximum_pp
            or 2 * paid[34].current_pp < paid[34].maximum_pp):
        return options
    if len(options.bindings) != 3 or len(options.menu.available_indices) != 3:
        return options
    rows = tuple(zip(options.menu.candidates, options.bindings, strict=True))
    original = frozenset(b.binding_ref for b in options.original_bindings.bindings)
    if len(original) != 2 or original != options.ordinary_binding_refs:
        return options
    kept = tuple((row,b) for row,b in rows if b.binding_ref in original)
    extras = tuple((row,b) for row,b in rows if b.binding_ref not in original)
    if len(kept) != 2 or len(extras) != 1:
        return options
    if not any(b.kind == GoalKind.RESTORE_TEAM
               and b.binding_ref.startswith("pokemon.red:routed-restoration:")
               for _,b in kept):
        return options
    if not any(b.kind == GoalKind.ADVANCE_STORY
               and b.binding_ref.startswith("pokemon.red:story-travel:")
               and b.story_objective_ref == "clear_rocket_hideout"
               and row.challenge is not None and not row.challenge.combat_required
               and row.story_unit is not None and row.story_unit.mode == "movement"
               and not row.movement_revisit for row,b in kept):
        return options
    extra, binding = extras[0]
    if binding.kind != GoalKind.ADVANCE_STORY or binding.story_objective_ref != "defeat_erika":
        return options
    if city:
        if not binding.binding_ref.startswith("pokemon.red:story-travel:"):
            return options
    else:
        c = extra.challenge
        if (not binding.binding_ref.startswith("pokemon.red:story-battle:")
                or c is None or not c.combat_required or not c.opposition_known
                or c.opponent_fraction < 0.5 or not -0.05 <= c.maximum_level_deficit <= 0.05):
            return options
    revised = replace(options, bindings=tuple(b for _,b in kept),
        menu=replace(options.menu, candidates=tuple(row for row,_ in kept)))
    active.bill_progress_quotes.add(key)
    active.record("defer-grass-matchup", dict(map=int(raw.map_id), city_follow_through=city,
        starter_hp=raw.first_party_hp, max_hp=raw.first_party_max_hp, level=raw.first_party_level,
        dig_pp=paid[91].current_pp, deferred=binding.binding_ref,
        retained=[b.binding_ref for b in revised.bindings], supplied=True, learned=False,
        selection="existing-model"))
    return revised


def prefer_progress(active, options, before):
    original = _prior_celadon_progress(active, options, before)
    if (original is not options or isinstance(options, RedPlayerSupport)
            or active.workshop.target is not None):
        return original
    # Scope this additional reader call to the two relevant field maps only.
    if before.facts.get("diagnostics", {}).get("map_id") not in (int(MapId.CELADON_GYM),
                                                                int(MapId.CELADON_CITY)):
        return original
    return _funded_field_options(active, options, before, active.runtime.reader.read())

