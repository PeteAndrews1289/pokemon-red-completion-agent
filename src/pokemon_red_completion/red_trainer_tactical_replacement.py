"""Public tactical check on the trained actor's mandatory replacement."""

from collections.abc import Mapping

from .battle_semantics import BattleFeatureProjector, BattleMechanicsCatalog
from .red_trainer_tactics import rank_tactical_choices


def tactical_forced_replacement(
    observation: Mapping[str, object],
    catalog: BattleMechanicsCatalog,
    *,
    legal_party_slots: tuple[int, ...],
    proposed_slot: int,
) -> tuple[int, dict[str, object]] | None:
    """Offer a productive, better-protected substitute for the proposed reserve."""
    if proposed_slot not in legal_party_slots or len(legal_party_slots) < 2:
        return None
    features = observation["features"]
    enemy = features["battle"]
    party = features["party"]
    if party["lead"]["hp"] != 0 or not enemy["opponent_hp"]:
        return None
    # Forecast attacks from the ordinary menu that follows a native replacement.
    projected = {**observation, "features": {**features, "menu": {"kind": "battle_main"}}}
    base = BattleFeatureProjector(catalog).project(projected)
    quotes = rank_tactical_choices(
        projected, base, catalog, move_slots=(), switch_slots=legal_party_slots,
    )
    original = next((quote for quote in quotes if quote.action.party_slot == proposed_slot), None)
    original_member = party["members"][proposed_slot - 1]
    for quote in quotes:
        slot = quote.action.party_slot
        if slot == proposed_slot or quote.estimated_turns is None:
            continue
        member = party["members"][slot - 1]
        if member.get("status") is not None or quote.hp <= original_member["hp"]:
            continue
        if original is not None and (
            quote.type_exposure > original.type_exposure
            or (original.estimated_turns is not None and quote.estimated_turns >= original.estimated_turns)
        ):
            continue
        return slot, {
            "schema": "pokemon.red.experimental-forced-replacement.v1",
            "ordinary_party_slot": proposed_slot,
            "ordinary_quote": original.public_dict() if original is not None else None,
            "executed_quote": quote.public_dict(),
            "supplied_comparison": True,
        }
    return None
