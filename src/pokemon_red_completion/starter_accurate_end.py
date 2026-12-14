"""Prefer a more accurate supported direct hit only when its public damage floor covers remaining HP."""
from .battle_actions import BattleAction, BattleActionKind
from .starter_finishing_admission import _minimum_on_hit, _stat_upper


def choose(observation, prepared, catalog, ordinary, available):
    if ordinary.kind != BattleActionKind.SELECT_MOVE:
        return ordinary, None
    features = observation["features"]
    battle, party = features["battle"], features["party"]
    status = battle.get("status_context") or {}
    lead = party["lead"]
    foe_hp = battle.get("opponent_hp")
    if (observation.get("mode") != "battle" or battle.get("kind") != "trainer"
            or features["menu"].get("kind") != "battle_main" or party.get("active_index") != 0
            or not lead.get("hp") or lead.get("status") is not None or type(foe_hp) is not int or foe_hp <= 0
            or status.get("player_confused") is not False or status.get("opponent_confused") is not False
            or battle.get("player_disable_turns") != 0 or battle.get("player_disabled_move_slot") is not None
            or battle.get("opponent_using_trapping_move") is not False or battle.get("player_accuracy_stage") != 0
            or tuple(status.get("player_stages") or ()) != (0,)*6
            or len(status.get("opponent_stages") or ()) != 6 or status["opponent_stages"][5] != 0):
        return ordinary, None
    accepted = {index+1 for index, legal, supported in zip(
        prepared.features.slot_indices, prepared.features.legal_mask,
        prepared.supported_candidate_mask, strict=True,
    ) if legal and supported and index+1 in available}
    moves = {m["slot_index"]+1: m for m in lead.get("moves", ()) if m.get("pp",0)>0}
    slot = ordinary.move_slot
    if slot not in accepted or slot not in moves:
        return ordinary, None
    current = catalog.resolve_move(moves[slot]["move_ref"])
    if (current.accuracy >= 1 or current.category not in ("physical","special")
            or current.power < 2 or current.effect_flags):
        return ordinary, None
    own = catalog.resolve_species(lead["species_ref"]).types
    foe = catalog.resolve_species(battle["opponent_species_ref"]).types
    choices = []
    for i in sorted(accepted & moves.keys()):
        candidate = catalog.resolve_move(moves[i]["move_ref"])
        if (candidate.accuracy <= current.accuracy or candidate.priority != current.priority
                or candidate.power < 2 or candidate.category not in ("physical","special")
                or candidate.effect_flags or catalog.move_effect(moves[i]["move_ref"]) != "NO_ADDITIONAL_EFFECT"):
            continue
        off,defence,index = ("attack","defense",1) if candidate.category=="physical" else ("special","special",3)
        base = (battle.get("opponent_public_base_stats") or {}).get(defence)
        attack = (lead.get("stats") or {}).get(off)
        if status["opponent_stages"][index]!=0 or not base or not attack:
            continue
        bound = 2*_stat_upper(base,battle["opponent_level"])
        if bound>255 or attack>255:
            continue
        floor = _minimum_on_hit(catalog,candidate,lead["level"],attack,bound,own,foe)
        if floor>=foe_hp:
            choices.append(dict(slot=i,accuracy=candidate.accuracy,pp=moves[i]["pp"],floor=floor,
                                move=moves[i]["move_ref"],double_defense=bound))
    if not choices:
        return ordinary,None
    chosen=max(choices,key=lambda row:(row["accuracy"],row["pp"],row["floor"]))
    return BattleAction.move(chosen["slot"]),dict(ordinary=slot,ordinary_accuracy=current.accuracy,
             opponent_hp=foe_hp,eligible=choices,selected=chosen,proof="conservative_minimum_on_landed_hit")
