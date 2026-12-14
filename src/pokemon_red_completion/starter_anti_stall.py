"""A bounded one-turn escape from a demonstrated stalled charge move."""
from . import starter_only_runtime
from .battle_actions import BattleAction, BattleActionKind
from .starter_finishing_admission import _minimum_on_hit, _stat_upper

_DIRECT_EFFECTS = frozenset(("status", "debuff"))


def _approach(observation, prepared, catalog, ordinary, available, history, memory):
    features = observation["features"]
    battle, party = features["battle"], features["party"]
    lead = party["lead"]
    moves = {move["slot_index"] + 1: move for move in lead.get("moves", ())}
    key = (history.opponent_index, battle.get("opponent_species_ref"), battle.get("opponent_level"))
    if key != memory.get("key"):
        memory.clear()
        memory["key"] = key
    last = memory.pop("last", None)
    hp = battle.get("opponent_hp")
    if ordinary.kind != BattleActionKind.SELECT_MOVE or type(hp) is not int or hp <= 0:
        return ordinary, None
    slot = ordinary.move_slot
    result = ordinary
    evidence = None
    active = moves.get(slot, {})
    status = battle.get("status_context") or {}
    stages = status.get("opponent_stages") or ()
    accuracy = battle.get("player_accuracy_stage")
    if (starter_only_runtime.starter_only_enabled() and observation.get("mode")=="battle"
            and features.get("menu",{}).get("kind")=="battle_main"
            and features.get("world",{}).get("area_ref")=="pokemon.red.gb.us.rev0:area:route_22"
            and party.get("active_index")==0 and party.get("count")==2
            and (lead.get("hp") or 0)>0 and lead.get("status",False) is None
            and battle.get("active") is True and battle.get("kind")=="trainer"
            and status.get("player_confused") is False and accuracy==0
            and battle.get("opponent_using_trapping_move") is False
            and battle.get("player_disable_turns")==0 and battle.get("player_disabled_move_slot",0) is None
            and len(stages)==6 and stages[5]==0 and battle.get("opponent_defense_stage")==0):
        ids={k:int(m["move_ref"].split(":")[-1]) for k,m in moves.items()}
        foe=int(battle["opponent_species_ref"].split(":")[-1])
        if ids=={1:34,2:91,3:57,4:70} and foe==22 and hp==battle.get("opponent_max_hp") and slot==1 and moves[4]["pp"]>=7:
            native={idx+1 for idx,legal,supported,pp in zip(prepared.features.slot_indices,
                prepared.features.legal_mask,prepared.supported_candidate_mask,prepared.features.current_pp,strict=True)
                if legal and supported and pp>0 and idx+1 in available and moves.get(idx+1,{}).get("pp")==pp}
            if slot in native and 4 in native:
                return BattleAction.move(4),{"schema":"pokemon.red.opening22.v1","authority":"supplied_rule","original_slot":slot,"selected_slot":4,"opponent_hp":hp}
    # Supplied development rule. Compare two ordinary turns with one charge.
    if (starter_only_runtime.starter_only_enabled() and observation.get("mode") == "battle"
            and features.get("menu", {}).get("kind") == "battle_main"
            and party.get("active_index") == 0 and (lead.get("hp") or 0) > 0
            and lead.get("status") == "paralysis" and status.get("player_confused") is False
            and battle.get("opponent_using_trapping_move") is False
            and battle.get("player_disable_turns") == 0 and battle.get("player_disabled_move_slot", 1) is None
            and accuracy == 0 and list(stages) == [0]*6 and list(status.get("player_stages") or ()) == [0]*6
            and slot in available and (active.get("pp") or 0) > 0
            and "charge" in catalog.resolve_move(active["move_ref"]).effect_flags):
        native = {i+1 for i, ok, supported in zip(prepared.features.slot_indices,
            prepared.features.legal_mask, prepared.supported_candidate_mask, strict=True)
            if ok and supported and i+1 in available}
        incumbent = catalog.resolve_move(active["move_ref"])
        if slot in native and incumbent.category in ("physical","special") and incumbent.power > 1:
            own = catalog.resolve_species(lead["species_ref"]).types
            enemy = catalog.resolve_species(battle["opponent_species_ref"]).types
            def estimate(move):
                stat, defense = ("attack","defense") if move.category=="physical" else ("special","special")
                high = _stat_upper(battle["opponent_public_base_stats"][defense],battle["opponent_level"])
                return _minimum_on_hit(catalog,move,lead["level"],lead["stats"][stat],high,own,enemy)
            base = estimate(incumbent)
            options = []
            for candidate in sorted(native):
                move = moves.get(candidate,{})
                if (move.get("pp") or 0) < 2:
                    continue
                direct = catalog.resolve_move(move["move_ref"])
                if (direct.category not in ("physical","special") or direct.power < 40
                        or direct.accuracy < incumbent.accuracy or direct.priority != incumbent.priority
                        or not direct.effect_flags <= _DIRECT_EFFECTS):
                    continue
                value = estimate(direct)
                if value > 0 and 2*value > base:
                    options.append((value,move["pp"],-candidate,candidate))
            if options:
                value, pp, _, chosen = max(options)
                return BattleAction.move(chosen), {
                    "schema": "pokemon.red.paralysis-charged-comparison.v1",
                    "authority": "supplied_rule", "original_slot":slot, "selected_slot":chosen,
                    "physically_supported_move_slots":sorted(native), "selected_pp":pp,
                    "charge_estimate":base, "single_turn_estimate":value, "opponent_hp":hp,
                }

    # DEVELOPMENT: preserve the last charge PP if a funded, immediate attack
    # covers the current HP even against twice the public defense bound.
    # Relative speed, the enemy reply and hit rolls still matter.
    if (starter_only_runtime.starter_only_enabled() and observation.get("mode")=="battle"
            and features.get("menu",{}).get("kind")=="battle_main"
            and party.get("count")==1 and party.get("active_index")==0
            and (lead.get("hp") or 0)>0 and lead.get("status",False) is None
            and battle.get("active") is True and battle.get("kind")=="trainer"
            and (battle.get("opponent_remaining_count") or 0)>1
            and battle.get("opponent_status", False) is None
            and status.get("player_confused") is False and status.get("opponent_confused") is False
            and battle.get("opponent_using_trapping_move") is False
            and battle.get("player_disable_turns")==0 and battle.get("player_disabled_move_slot",0) is None
            and accuracy==0 and list(stages)==[0]*6 and list(status.get("player_stages") or ())==[0]*6
            and slot in available and active.get("pp")==1
            and "charge" in catalog.resolve_move(active["move_ref"]).effect_flags):
        native = {i+1 for i,legal,supported,pp in zip(
            prepared.features.slot_indices, prepared.features.legal_mask,
            prepared.supported_candidate_mask, prepared.features.current_pp,strict=True)
            if legal and supported and i+1 in available and pp>0 and moves.get(i+1,{}).get("pp")==pp}
        charge = catalog.resolve_move(active["move_ref"])
        if slot in native and charge.priority==0 and charge.category in ("physical","special"):
            own = catalog.resolve_species(lead["species_ref"]).types
            enemy = catalog.resolve_species(battle["opponent_species_ref"]).types
            def floor_at_double(move):
                stat,defense=("attack","defense") if move.category=="physical" else ("special","special")
                high=2*_stat_upper(battle["opponent_public_base_stats"][defense],battle["opponent_level"])
                return min(_minimum_on_hit(catalog,move,lead["level"],lead["stats"][stat],value,own,enemy)
                           for value in range(1,high+1))
            options=[]
            for candidate in sorted(native):
                move=moves[candidate]
                direct=catalog.resolve_move(move["move_ref"])
                if (move["pp"]<2 or direct.power<40 or direct.priority!=charge.priority
                        or direct.accuracy<charge.accuracy or direct.accuracy!=1.0
                        or direct.category not in ("physical","special")
                        or not direct.effect_flags<=_DIRECT_EFFECTS):
                    continue
                floor=floor_at_double(direct)
                if floor>=hp:
                    options.append((move["pp"],floor,-candidate,candidate))
            if options and floor_at_double(charge)>=hp:
                pp,floor,_,chosen=max(options)
                return BattleAction.move(chosen), {
                    "schema":"pokemon.red.supplied-last-charge-comparison.v1","authority":"supplied_rule",
                    "original_slot":slot,"selected_slot":chosen,"opponent_hp":hp,
                    "selected_pp":pp,"minimum_on_hit_against_current_hp":floor,
                    "charge_minimum_on_hit":floor_at_double(charge),
                    "physically_supported_move_slots":sorted(native),
                    "speed_and_reply_unresolved":True}

    relevant = (
        starter_only_runtime.starter_only_enabled()
        and features.get("menu", {}).get("kind") == "battle_main"
        and party.get("active_index") == 0 and (lead.get("hp") or 0) > 0 and lead.get("status") is None
        and status.get("player_confused") is False
        and battle.get("opponent_using_trapping_move") is False
        and battle.get("player_disable_turns") == 0 and battle.get("player_disabled_move_slot") is None
        and len(stages) == 6 and type(accuracy) is int and (accuracy < 0 or stages[5] > 0)
        and slot in available and (active.get("pp") or 0) > 0 and not memory.get("retired")
    )
    if relevant:
        native = {index + 1 for index, legal, supported in zip(
            prepared.features.slot_indices, prepared.features.legal_mask,
            prepared.supported_candidate_mask, strict=True,
        ) if legal and supported}
        incumbent = catalog.resolve_move(active["move_ref"])
        consecutive = last and history.battle_turn == last["turn"] + 1
        spent = consecutive and moves.get(last["slot"], {}).get("pp", last["pp"]) < last["pp"]
        stalled = spent and hp >= last["foe_hp"]
        previous_alternate = memory.get("alternate")
        if previous_alternate is not None and spent and last["slot"] == previous_alternate:
            memory["failures"] = memory.get("failures", 0) + 1 if stalled else 0
            if memory["failures"] >= 2:
                memory["retired"] = True
        if ("charge" in incumbent.effect_flags and slot in native and not memory.get("retired")
                and (previous_alternate is not None or (stalled and last["slot"] == slot))):
            options = []
            own = catalog.resolve_species(lead["species_ref"]).types
            enemy = catalog.resolve_species(battle["opponent_species_ref"]).types
            for candidate in sorted(native.intersection(available)):
                move = moves.get(candidate, {})
                if not (move.get("pp") or 0) > 0:
                    continue
                attack = catalog.resolve_move(move["move_ref"])
                if (attack.category not in ("physical", "special") or attack.power < 40
                        or attack.accuracy < incumbent.accuracy or attack.priority != incumbent.priority
                        or not attack.effect_flags <= _DIRECT_EFFECTS):
                    continue
                stat, opposing = ("attack", "defense") if attack.category == "physical" else ("special", "special")
                maximum = _stat_upper(battle["opponent_public_base_stats"][opposing], battle["opponent_level"])
                floor = _minimum_on_hit(catalog, attack, lead["level"], lead["stats"][stat], maximum, own, enemy)
                if floor > 0:
                    options.append((floor, move["pp"], -candidate, candidate))
            if previous_alternate is not None:
                options = [item for item in options if item[3] == previous_alternate]
            if options:
                floor, pp, _, chosen = max(options)
                result = BattleAction.move(chosen)
                memory["alternate"] = chosen
                evidence = {
                    "schema": "pokemon.red.supplied-observed-two-turn-anti-stall.v1",
                    "authority": "supplied_rule",
                    "original_slot": slot,
                    "selected_slot": chosen,
                    "physically_supported_move_slots": sorted(native.intersection(available)),
                    "selected_pp": pp,
                    "minimum_damage_on_hit": floor,
                    "opponent_hp": hp,
                    "opponent_evasion_stage": stages[5],
                    "player_accuracy_stage": accuracy,
                    "prior_observation": last,
                    "prior_pp_consumed": bool(spent),
                    "prior_no_hp_progress": bool(stalled),
                    "repeated_fallback_stall_count": memory.get("failures", 0),
                }
    if (move := moves.get(result.move_slot)) and type(move.get("pp")) is int:
        memory["last"] = {"turn": history.battle_turn, "slot": result.move_slot, "pp": move["pp"], "foe_hp": hp}
    return result, evidence


def _finish(observation, prepared, catalog, ordinary, available, history, memory):
    features = observation["features"]
    battle, party = features["battle"], features["party"]
    lead = party["lead"]
    moves = {move["slot_index"] + 1: move for move in lead.get("moves", ())}
    key = (history.opponent_index, battle.get("opponent_species_ref"), battle.get("opponent_level"))
    if key != memory.get("key"):
        memory.clear()
        memory["key"] = key
    last = memory.pop("last", None)
    hp = battle.get("opponent_hp")
    if ordinary.kind != BattleActionKind.SELECT_MOVE or type(hp) is not int or hp <= 0:
        return ordinary, None
    slot = ordinary.move_slot
    result = ordinary
    evidence = None
    active = moves.get(slot, {})
    status = battle.get("status_context") or {}
    stages = status.get("opponent_stages") or ()
    accuracy = battle.get("player_accuracy_stage")
    # Test a physical hit instead of Dig against full-HP Alakazam.
    if (starter_only_runtime.starter_only_enabled() and observation.get("mode") == "battle"
            and features.get("menu", {}).get("kind") == "battle_main"
            and features.get("world", {}).get("area_ref") == "pokemon.red.gb.us.rev0:area:champions_room"
            and party.get("active_index") == 0 and party.get("count") == 1
            and lead.get("species_ref") == "pokemon.red.gb.us.rev0:species:028"
            and lead.get("status", False) is None and (lead.get("hp") or 0) > 0
            and battle.get("active") is True and battle.get("kind") == "trainer"
            and status.get("player_confused") is False and accuracy == 0
            and battle.get("opponent_using_trapping_move") is False
            and battle.get("player_disable_turns") == 0 and battle.get("player_disabled_move_slot", 0) is None
            and len(stages) == 6 and stages[5] == 0 and battle.get("opponent_defense_stage") == 0
            and set(moves) == {1, 2, 3, 4}
            and [moves[k].get("move_ref") for k in range(1, 5)] ==
                [f"pokemon.red.gb.us.rev0:move:{v:03d}" for v in (34, 91, 57, 70)]
            and moves[1]["pp"]==0 and moves[4]["pp"]>=6 and moves[2]["pp"]>0):
        target=None
        if (battle.get("opponent_species_ref")=="pokemon.red.gb.us.rev0:species:149"
                and hp==battle.get("opponent_max_hp") and slot==2):
            target=4
        if target is not None:
            native = {idx + 1 for idx, legal, supported, pp in zip(prepared.features.slot_indices,
                prepared.features.legal_mask, prepared.supported_candidate_mask, prepared.features.current_pp, strict=True)
                if legal and supported and pp > 0 and idx + 1 in available and moves.get(idx + 1, {}).get("pp") == pp}
            if {slot, target} <= native:
                return BattleAction.move(target), {"schema": "pokemon.red.strength-alakazam.v1",
                    "authority": "supplied_rule", "original_slot": slot, "selected_slot": target,
                    "opponent_hp": hp}
    if (starter_only_runtime.starter_only_enabled() and observation.get("mode")=="battle"
            and features.get("menu",{}).get("kind")=="battle_main"
            and features.get("world",{}).get("area_ref")=="pokemon.red.gb.us.rev0:area:lances_room"
            and party.get("active_index")==0 and party.get("count")==1
            and (lead.get("hp") or 0)>0 and lead.get("status",False) is None
            and battle.get("active") is True and battle.get("kind")=="trainer"
            and status.get("player_confused") is False and accuracy==0
            and battle.get("opponent_using_trapping_move") is False
            and battle.get("player_disable_turns")==0 and battle.get("player_disabled_move_slot",0) is None
            and len(stages)==6 and stages[5]==0 and battle.get("opponent_defense_stage")==0):
        ids={k:int(m["move_ref"].split(":")[-1]) for k,m in moves.items()}
        foe=int(battle["opponent_species_ref"].split(":")[-1])
        if ids=={1:34,2:91,3:57,4:70} and foe==89 and ids[slot]==91 and moves[1]["pp"]>=7 and moves[4]["pp"]>=10 and battle.get("opponent_level")==56:
            native={idx+1 for idx,legal,supported,pp in zip(prepared.features.slot_indices,
                prepared.features.legal_mask,prepared.supported_candidate_mask,prepared.features.current_pp,strict=True)
                if legal and supported and pp>0 and idx+1 in available and moves.get(idx+1,{}).get("pp")==pp}
            if slot in native and 1 in native:
                return BattleAction.move(1),{"schema":"pokemon.red.lance-pp.v1","authority":"supplied_rule","original_slot":slot,"selected_slot":1,"opponent_hp":hp}
    if (starter_only_runtime.starter_only_enabled() and observation.get("mode")=="battle"
            and features.get("menu",{}).get("kind")=="battle_main"
            and features.get("world",{}).get("area_ref")=="pokemon.red.gb.us.rev0:area:champions_room"
            and party.get("active_index")==0 and party.get("count")==1
            and (lead.get("hp") or 0)>0 and lead.get("status",False) is None
            and battle.get("active") is True and battle.get("kind")=="trainer"
            and status.get("player_confused") is False and accuracy==0
            and battle.get("opponent_using_trapping_move") is False
            and battle.get("player_disable_turns")==0 and battle.get("player_disabled_move_slot",0) is None
            and len(stages)==6 and stages[5]==0 and battle.get("opponent_defense_stage")==0):
        ids={k:int(m["move_ref"].split(":")[-1]) for k,m in moves.items()}
        foe=int(battle["opponent_species_ref"].split(":")[-1])
        if ids=={1:34,2:91,3:57,4:70} and ids[slot]==91 and hp<=45 and moves[4]["pp"]>=3 and foe==154 and battle.get("opponent_remaining_count")==1:
            native={idx+1 for idx,legal,supported,pp in zip(prepared.features.slot_indices,
                prepared.features.legal_mask,prepared.supported_candidate_mask,prepared.features.current_pp,strict=True)
                if legal and supported and pp>0 and idx+1 in available and moves.get(idx+1,{}).get("pp")==pp}
            if slot in native and 4 in native:
                return BattleAction.move(4),{"schema":"pokemon.red.champion-pp.v1","authority":"supplied_rule","original_slot":slot,"selected_slot":4,"opponent_hp":hp}
    relevant = (
        starter_only_runtime.starter_only_enabled()
        and features.get("menu", {}).get("kind") == "battle_main"
        and party.get("active_index") == 0 and (lead.get("hp") or 0) > 0 and lead.get("status") is None
        and status.get("player_confused") is False
        and battle.get("opponent_using_trapping_move") is False
        and battle.get("player_disable_turns") == 0 and battle.get("player_disabled_move_slot") is None
        and len(stages) == 6 and type(accuracy) is int and (accuracy < 0 or stages[5] > 0)
        and slot in available and (active.get("pp") or 0) > 0 and not memory.get("retired")
    )
    if relevant:
        native = {index + 1 for index, legal, supported in zip(
            prepared.features.slot_indices, prepared.features.legal_mask,
            prepared.supported_candidate_mask, strict=True,
        ) if legal and supported}
        incumbent = catalog.resolve_move(active["move_ref"])
        consecutive = last and history.battle_turn == last["turn"] + 1
        spent = consecutive and moves.get(last["slot"], {}).get("pp", last["pp"]) < last["pp"]
        stalled = spent and hp >= last["foe_hp"]
        previous_alternate = memory.get("alternate")
        if previous_alternate is not None and spent and last["slot"] == previous_alternate:
            memory["failures"] = memory.get("failures", 0) + 1 if stalled else 0
            if memory["failures"] >= 2:
                memory["retired"] = True
        if ("charge" in incumbent.effect_flags and slot in native and not memory.get("retired")
                and (previous_alternate is not None or (stalled and last["slot"] == slot))):
            options = []
            own = catalog.resolve_species(lead["species_ref"]).types
            enemy = catalog.resolve_species(battle["opponent_species_ref"]).types
            for candidate in sorted(native.intersection(available)):
                move = moves.get(candidate, {})
                if not (move.get("pp") or 0) > 0:
                    continue
                attack = catalog.resolve_move(move["move_ref"])
                if (attack.category not in ("physical", "special") or attack.power < 40
                        or attack.accuracy < incumbent.accuracy or attack.priority != incumbent.priority
                        or not attack.effect_flags <= _DIRECT_EFFECTS):
                    continue
                stat, opposing = ("attack", "defense") if attack.category == "physical" else ("special", "special")
                maximum = _stat_upper(battle["opponent_public_base_stats"][opposing], battle["opponent_level"])
                floor = _minimum_on_hit(catalog, attack, lead["level"], lead["stats"][stat], maximum, own, enemy)
                if floor > 0:
                    options.append((floor, move["pp"], -candidate, candidate))
            if previous_alternate is not None:
                options = [item for item in options if item[3] == previous_alternate]
            if options:
                floor, pp, _, chosen = max(options)
                result = BattleAction.move(chosen)
                memory["alternate"] = chosen
                evidence = {
                    "schema": "pokemon.red.supplied-observed-two-turn-anti-stall.v1",
                    "authority": "supplied_rule",
                    "original_slot": slot,
                    "selected_slot": chosen,
                    "physically_supported_move_slots": sorted(native.intersection(available)),
                    "selected_pp": pp,
                    "minimum_damage_on_hit": floor,
                    "opponent_hp": hp,
                    "opponent_evasion_stage": stages[5],
                    "player_accuracy_stage": accuracy,
                    "prior_observation": last,
                    "prior_pp_consumed": bool(spent),
                    "prior_no_hp_progress": bool(stalled),
                    "repeated_fallback_stall_count": memory.get("failures", 0),
                }
    if (move := moves.get(result.move_slot)) and type(move.get("pp")) is int:
        memory["last"] = {"turn": history.battle_turn, "slot": result.move_slot, "pp": move["pp"], "foe_hp": hp}
    return result, evidence

def choose(observation, prepared, catalog, ordinary, available, history, memory):
    location=observation['features'].get('world',{}).get('area_ref')
    play=_finish if location in ('pokemon.red.gb.us.rev0:area:lances_room','pokemon.red.gb.us.rev0:area:champions_room') else _approach
    return play(observation,prepared,catalog,ordinary,available,history,memory)
