"""Bound native Hydro Pump lesson in the genuine power-on development recipe."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path

from .actions import MacroAction, MacroActionKind

FRESH = "fresh-dec07-primary-bruno-champion-hp-and-pp"
BEFORE = (34, 39, 91, 57)
AFTER = (34, 56, 91, 57)
FOCUS = ContextVar("fresh_native_hydro_lesson", default=None)
PARTY_FIELDS = ("party_count", "party_species_ids", "party_levels", "party_hp", "party_max_hp",
                "party_status", "bag_items")


def evidence(path):
    return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}


def record(path, document):
    with path.open("x") as output:
        json.dump(document, output, indent=2)
        output.write("\n")


def candidate(raw, action):
    return (
        raw.battle_state == 2 and raw.active_party_index == 0
        and raw.party_levels and raw.party_levels[0] == 51
        and raw.party_moves and tuple(raw.party_moves[0]) == BEFORE
        and action.move_slot in (1, 3, 4)
    )


def turn(capture, decision_index, observation_sha256, decisions, session, reader, action):
    name = os.environ.get("POKEMON_STUDY_CASE")
    if not name or Path(name).name != FRESH:
        return nullcontext()
    raw = reader.read()
    if not candidate(raw, action):
        return nullcontext()
    case = Path(name)
    plan = json.loads((case / "PLAN.json").read_bytes())
    if not (plan["new_campaign"] and plan["seed"] == 202611161702301
            and plan["extra_boot_frames"] == plan["maximum_state_loads"] == 0):
        raise ValueError("Fresh Hydro Pump experiment scope differs")
    return observed_turn(case, decision_index, observation_sha256, session.session, reader, action.move_slot)


@contextmanager
def observed_turn(case, decision_index, observation_sha256, owner, reader, move_slot):
    frame = dict(case=case, owner=owner, move_slot=move_slot, decision_index=decision_index,
                 observation_sha256=observation_sha256, before=None, commit=False, armed=False, inputs=0)
    context = FOCUS.set(frame)
    try:
        yield
        if frame["before"] is not None:
            raw = reader.read()
            if not learned_allocation(raw.party_pp[0], raw, move_slot):
                raise ValueError("The native lesson failed its move and PP readback")
            terminal = case / "HYDRO-PUMP-TURN-END.state"
            with terminal.open("xb") as out:
                out.write(owner.save_state_bytes())
            record(case / "HYDRO-PUMP-TURN-RESULT.json", dict(
                schema="pokemon.red.fresh-native-hydro-pump-lesson.v1", prompt=frame["prompt"],
                terminal=evidence(terminal), acquisition_inputs=frame["inputs"], moves=raw.party_moves[0],
                pp=raw.party_pp[0], source_decision=decision_index, observation_sha256=observation_sha256,
                ordinary_attacking_action=move_slot, party_level=raw.party_levels[0], native_move_injected=False,
            ))
    finally:
        FOCUS.reset(context)


def visible_offer(reader, raw, prompt):
    screen = tuple(reader.read_screen_text_rows())
    text = " ".join(" ".join(screen).replace(">", " ").upper().split())
    if (prompt[0] != "replace_move" or "HYDRO PUMP" not in text or raw.battle_state != 2
            or raw.enemy_hp != 0 or raw.active_party_index != 0 or raw.party_levels[0] != 52
            or tuple(raw.party_moves[0]) != BEFORE):
        return None
    return screen


def cursor_input(kind, selected):
    if kind == "replace_move" and selected in (0, 1):
        return MacroAction(MacroActionKind.CONFIRM) if selected == 0 else MacroAction(MacroActionKind.MOVE, "up")
    if kind == "forget_move" and selected in (0, 1, 2, 3):
        if selected == 1:
            return MacroAction(MacroActionKind.CONFIRM)
        return MacroAction(MacroActionKind.MOVE, "down" if selected == 0 else "up")
    raise ValueError("Unexpected move-learning cursor")


def on_prompt(reader, raw, prompt, executor, timing, pulse):
    frame = FOCUS.get()
    if frame is None or frame["commit"]:
        return False
    if frame["before"] is None:
        screen = visible_offer(reader, raw, prompt)
        if screen is None:
            return False
        frame["before"] = raw
        physical = frame["case"] / "HYDRO-PUMP-PROMPT.state"
        with physical.open("xb") as output:
            output.write(frame["owner"].save_state_bytes())
        witness = frame["case"] / "HYDRO-PUMP-PROMPT.json"
        record(witness, dict(
            schema="pokemon.red.fresh-native-hydro-pump-prompt.v1", physical=evidence(physical),
            screen=screen, menu=prompt, lead_moves=raw.party_moves[0], lead_pp=raw.party_pp[0],
            decision=frame["decision_index"], observation_sha256=frame["observation_sha256"],
            visible_level=raw.party_levels[0], intended_replacement=2,
        ))
        frame["prompt"] = evidence(witness)
    kind, selected = prompt
    if (kind == "forget_move" and not frame["armed"]) or frame["inputs"] >= 6:
        raise ValueError("Unexpected step in native move selection")
    action = cursor_input(kind, selected)
    if action.kind is MacroActionKind.CONFIRM:
        if kind == "replace_move":
            if frame["armed"]:
                raise ValueError("Repeated confirmation of the native offer")
            frame["armed"] = True
        else:
            frame["commit"] = True
    frame["inputs"] += 1
    pulse(executor, action, timing.dialogue_wait_frames)
    return True


def learned_allocation(after, raw, selected_slot):
    """Validate only the new learned slot; the selected attack's debit is separate."""
    frame = FOCUS.get()
    if frame is None or not frame["commit"] or selected_slot != frame["move_slot"] or after[1] != 5:
        return False
    source = frame["before"]
    old_pp = source.party_pp[0]
    expected_pp = (old_pp[0], 5, old_pp[2], old_pp[3])
    if (tuple(raw.party_moves[0]) != AFTER or tuple(raw.party_pp[0]) != expected_pp
            or any(getattr(raw, name) != getattr(source, name) for name in PARTY_FIELDS)
            or raw.party_moves[1:] != source.party_moves[1:]
            or raw.party_pp[1:] != source.party_pp[1:]):
        raise ValueError("The native lesson changed protected party state or unrelated PP")
    return True
