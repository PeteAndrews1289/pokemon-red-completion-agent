"""Reserve enough bag space for the next Cinnabar story award in a solo Hall run."""
from .observation import Badge, MapId

_CINNABAR_AWARD_CORRIDOR = frozenset((
    MapId.ROUTE_21,
    MapId.CINNABAR_ISLAND,
    MapId.CINNABAR_GYM,
    MapId.CINNABAR_POKECENTER,
    MapId.POKEMON_MANSION_1F,
    MapId.POKEMON_MANSION_2F,
    MapId.POKEMON_MANSION_3F,
    MapId.POKEMON_MANSION_B1F,
))


def story_bag_reserve(raw, *, starter_only):
    if raw.badge_bits == 255:
        return 3
    # The Mansion key and Blaine reward are separate native objectives. A
    # single free stack allows the next award and the full bag remains gated.
    if starter_only and raw.map_id in _CINNABAR_AWARD_CORRIDOR and not raw.badge_bits & Badge.VOLCANO:
        return 1
    return 2
