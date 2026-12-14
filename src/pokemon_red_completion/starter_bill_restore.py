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
