"""Earned phases in one live campaign."""
celadon_reached = False
active = False

fuji_reached = False


def observe_release(boundary, state_sha256):
    global celadon_reached, fuji_reached
    if not boundary.get("released") or boundary.get("state_sha256") != state_sha256:
        return
    completed = boundary.get("completed", ())
    if "reach_celadon" in completed:
        celadon_reached = True
    if "rescue_fuji" in completed:
        fuji_reached = True

pp_conservation_reentry_earned = False
