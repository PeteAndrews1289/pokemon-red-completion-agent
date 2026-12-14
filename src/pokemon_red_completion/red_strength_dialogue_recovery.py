from hashlib import sha256
import json
from pathlib import Path
from .actions import MacroAction, MacroActionKind
from .goal_manager import GoalAvailability, GoalFailureReason, GoalKind, GoalOpportunity, GoalUnavailableReason
from .goal_manager_runtime import ExecutableGoalBinding, GoalBindingSet, GoalExecutionReport, GoalVerification
from .observation import MapId,RamAddress
from .red_player_field_goals import _field_ready

def _boulder_state(reader):
    # The same visible boulder can redraw with a different image as text closes.
    return tuple(
        (rock.sprite_index, rock.at, rock.movement_status, rock.visible, rock.movement_byte_2)
        for rock in reader.read_current_strength_boulders()
    )


def inventory(runtime, actions, parent):
    if not parent or not runtime.reader.read_bottom_dialogue_box_visible():return None
    raw=runtime.reader.read()
    if raw.map_id!=int(MapId.VICTORY_ROAD_2F) or raw.battle_state!=0 or not runtime.emulator.read_u8(RamAddress.STATUS_FLAGS_1)&1:return None
    text=tuple(v.strip() for v in runtime.reader.read_screen_text_rows() if v.strip())
    if text!=('This requires','STRENGTH to move'):return None
    parent=Path(parent); result_path=parent/'RESULT.json'
    if not result_path.is_file():return None
    result=json.loads(result_path.read_bytes());steps=sorted(parent.glob('native/episode/step-*/outcome.json'))
    if not steps:return None
    last=steps[-1];episode=json.loads(last.read_bytes())
    chosen=json.loads(last.with_name('execution-started.json').read_bytes()).get('selected_binding_ref','')
    if not chosen.startswith('pokemon.red:victory-road:final-switch:') or episode.get('error_type')!='StrengthPlanningError':return None
    physical=runtime.emulator.save_state_bytes()
    fingerprint=sha256(physical).hexdigest()
    if fingerprint!=episode['terminal_state_sha256'] or fingerprint!=result['state_sha256'] or physical!=(parent/'terminal.state').read_bytes():return None
    protected=('map_id','player_y','player_x','badge_bits','event_flags','party_species_ids','party_hp','party_max_hp','party_levels','party_status','party_moves','party_pp','bag_items','player_money','battle_state')
    before=tuple(getattr(raw,key) for key in protected)
    boulders=_boulder_state(runtime.reader)
    terminal=None
    def execute():
        nonlocal terminal
        if runtime.emulator.save_state_bytes()!=physical:raise ValueError('Strength dialogue source changed')
        start=runtime.emulator.frame_count;count=actions.actions_executed
        for _ in range(3):
            if not runtime.reader.read_bottom_dialogue_box_visible():break
            lines=tuple(v.strip() for v in runtime.reader.read_screen_text_rows() if v.strip())
            if lines!=text:raise ValueError('Unrecognized follow-on dialogue')
            actions.execute(MacroAction(MacroActionKind.CANCEL))
            actions.execute(MacroAction(MacroActionKind.WAIT,repeat=120))
        after=runtime.reader.read()
        if not _field_ready(runtime) or before!=tuple(getattr(after,key) for key in protected) or boulders!=_boulder_state(runtime.reader) or not runtime.emulator.read_u8(RamAddress.STATUS_FLAGS_1)&1:
            raise ValueError('Paid Strength dialogue recovery did not restore the same field boundary')
        terminal=runtime.emulator.save_state_bytes()
        return GoalExecutionReport(actions.actions_executed-count,runtime.emulator.frame_count-start,dict(dialogue=list(text),cleared=True,source=fingerprint,model_queries=0))
    def verify(report):
        if terminal is None or terminal!=runtime.emulator.save_state_bytes() or not _field_ready(runtime):
            return GoalVerification.failed(GoalFailureReason.OUTCOME_NOT_VERIFIED)
        return GoalVerification.succeeded()
    binding=ExecutableGoalBinding('pokemon.red:strength-dialogue-recovery:'+fingerprint,GoalKind.RECOVER_CONTROL,0.04,0.02,execute,verify)
    blocked=GoalOpportunity(binding.binding_ref+':settlement-only',GoalKind.ADVANCE_STORY,GoalAvailability.UNAVAILABLE,unavailable_reason=GoalUnavailableReason.TEMPORARILY_BLOCKED)
    return GoalBindingSet((binding.opportunity,blocked),(binding,))
