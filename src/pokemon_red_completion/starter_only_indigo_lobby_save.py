"""Hold an actual lobby-to-League choice until a native lobby SAVE exists."""

from .goal_manager import GoalKind
from .observation import EventFlag, MapId, event_flag_is_set
from .red_player_support import RedPlayerSupport
from .starter_only_native_save import SaveRecoveryError


_LEAGUE_ROUNDS = (
    EventFlag.BEAT_LORELEI, EventFlag.BEAT_BRUNO, EventFlag.BEAT_AGATHA,
    EventFlag.BEAT_LANCE, EventFlag.BEAT_CHAMPION_RIVAL,
)


def is_first_lobby_league_menu(options, before, active):
    if before.facts.get("diagnostics", {}).get("map_id") != MapId.INDIGO_PLATEAU_LOBBY:
        return False
    if isinstance(options, RedPlayerSupport):
        offered = (options.binding,)
    else:
        offered = tuple(options.binding(i) for i in options.menu.available_indices)
    league = [binding for binding in offered if binding.kind is GoalKind.ADVANCE_STORY
              and binding.binding_ref.startswith("league-model-choice:")]
    if not league:
        return False
    if active.runtime is None:
        raise SaveRecoveryError("Indigo's first League menu has no native field owner")
    reader = active.runtime.reader
    raw = reader.read()
    if (
        raw.map_id != MapId.INDIGO_PLATEAU_LOBBY or raw.battle_state != 0
        or before.facts.get("battle_state") != 0 or not before.facts.get("input_ready")
        or not before.facts.get("buttons_released") or not isinstance(raw.event_flags, bytes)
        or reader.read_league_challenge_started()
        or any(event_flag_is_set(raw.event_flags, int(flag)) for flag in _LEAGUE_ROUNDS)
        or active.workshop.target is not None
    ):
        raise SaveRecoveryError("Indigo's first League menu is not on a verified ready opening")
    return True


def lobby_anchor_matches_current_field(active):
    """Only a live commit made by this process can release the League choice."""
    recovery = active.recovery
    if recovery is None or not recovery._field_ready():
        return False
    anchor = recovery.last_save
    if (
        anchor is None or recovery._last_save_digest != anchor.digest
        or anchor.snapshot["field"][0] != MapId.INDIGO_PLATEAU_LOBBY
        or anchor.snapshot["refs"][0] != active.workshop.starter_ref
        or recovery._save_bank() != anchor.save_bank_sha256
    ):
        return False
    return recovery._snapshot() == anchor.snapshot
