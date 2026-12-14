"""Readiness conditions on observed native lead, roster, and legal restore quotes."""
from itertools import combinations

from pokemon_red_completion.red_battle_catalog import pokemon_red_move_ref, pokemon_red_species_ref


def enough_shared_pp(demands, available):
    """Check every group subset against the union of its physical move slots."""
    groups = tuple(demands)
    return all(
        sum(demands[group] for group in subset)
        <= sum(available[slot] for slot in frozenset().union(*subset))
        for size in range(1,len(groups)+1) for subset in combinations(groups,size)
    )


def readiness(catalog, coverage, lead_species, hp, max_hp, status, restore, battle,
              *, field_ready, lead_verified, roster_known, already_restored=False):
    if not field_ready or not roster_known or not lead_verified:
        return dict(eligible=False, reason="missing_native_boundary_lead_or_roster")
    if type(status) is not int or status < 0 or type(hp) is not int or type(max_hp) is not int or not 0 < hp <= max_hp:
        return dict(eligible=False, reason="unknown_or_fainted_lead")
    lead_types = catalog.resolve_species(pokemon_red_species_ref(lead_species)).types
    current, full, demand, groups = {}, {}, {}, []
    for profile in coverage:
        attacks = [attack for attack in profile.attacks if attack.power > 0]
        if not attacks:
            return dict(eligible=False, reason="unknown_immediate_or_delayed_damage_coverage")
        weights = {a.slot:a.power*a.type_multiplier*(catalog.resolve_move(pokemon_red_move_ref(a.move_id)).accuracy or 1)
                   for a in attacks}
        peak = max(weights.values())
        preferred = [a for a in attacks if weights[a.slot] >= .9*peak]
        slots = frozenset(a.slot for a in preferred)
        demand[slots] = demand.get(slots,0) + 2*profile.opponents
        current.update({a.slot:a.pp_now for a in preferred})
        full.update({a.slot:a.pp_if_nurse_restored for a in preferred})
        available = sum(a.pp_now for a in preferred)
        capacity = sum(a.pp_if_nurse_restored for a in preferred)
        incoming = max(catalog.type_effectiveness(t,lead_types) for t in profile.defending_types)
        critical = available == 0 and capacity >= 2*profile.opponents+1 and (
            incoming > 1 or any(a.type_multiplier>1 for a in preferred)
            or not any(a.pp_now>0 and a.type_multiplier>=1 for a in attacks))
        groups.append(dict(defense_types=list(profile.defending_types),roster_members=profile.opponents,
                           preferred_slots=sorted(slots), pp=available, max_pp=capacity,
                           recoverable_critical=critical, incoming_type_margin=incoming,
                           total_nonimmune_damage_pp=profile.effective_pp_now))
    if not groups:
        return dict(eligible=False,reason="roster_coverage_missing")
    demand = {slots:units+1 for slots,units in demand.items()}
    scarcity = not enough_shared_pp(demand,current) and enough_shared_pp(demand,full)
    stress = 3*hp <= 2*max_hp or bool(status)
    critical = any(row["recoverable_critical"] for row in groups)
    affordable = (restore is not None and battle is not None
                  and 0 < restore.estimated_effort <= battle["estimated_effort"]/2
                  and restore.estimated_risk <= battle["estimated_risk"])
    signal = "critical_recoverable_damage_coverage" if critical else "compound_health_and_PP" if scarcity and stress else None
    return dict(
        eligible=bool(signal and affordable and not already_restored), signal=signal,
        observed_health_or_status_stress=stress, shared_pool_shortfall=scarcity,
        legal_competitive_restore=bool(affordable), groups=groups,
        reason=("already_effectively_restored" if already_restored else "no_competitive_verified_quote" if not affordable
                else "no_qualified_current_shortfall" if not signal else "observed_refillable_shortfall"),
    )

