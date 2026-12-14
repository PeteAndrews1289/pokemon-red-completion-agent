"""Boot an authenticated successful native SAVE without emulator state loads."""
from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from .provenance import canonical_sha256


SCHEMA = "pokemon.red.ready-native-battery-origin.v1"
WRAM = 126300
SRAM = 134871
SRAM_LENGTH = 32768
BANK_LENGTH = 8192
# Observed native title sprite work stops before this offset in bank zero.
BOOT_SCRATCH_END = 0x498
STATE_LENGTH = 167677
NAMES = (0xD158, 0xD34A, 0xD2B5)


def verified_bytes(ref):
    data = Path(ref["path"]).read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError("Native SAVE custody changed")
    return data


def _ticks(data):
    hours, capped, minutes, seconds, frames = data
    if capped or max(minutes, seconds, frames) >= 60:
        raise ValueError("Native Red clock observation is outside the known format")
    return ((hours * 60 + minutes) * 60 + seconds) * 60 + frames


def observe_serialized_state(state):
    if type(state) is not bytes or len(state) != STATE_LENGTH or state[0] != 15:
        raise ValueError("Native battery custody requires pinned PyBoy v15 layout")
    battery = state[SRAM:SRAM + SRAM_LENGTH]
    names = tuple(state[WRAM + address - 0xC000:WRAM + address - 0xC000 + 11] for address in NAMES)
    return dict(
        battery=battery,
        battery_sha256=sha256(battery).hexdigest(),
        main_bank_sha256=sha256(battery[8192:16384]).hexdigest(),
        cartridge_ticks=_ticks(state[133021:133026]),
        persisted_ticks=_ticks(battery[0x2CED:0x2CF2]),
        names_sha256=[sha256(name).hexdigest() for name in names],
        player_name_persisted=battery[0x2598:0x25A3] == names[0],
        checksum_valid=battery[0x3523] == ((~sum(battery[0x2598:0x3523])) & 255),
    )


def _witness(origin):
    witness = origin["save_witness"]
    if witness["kind"] == "native_save_event_line":
        record = Path(witness["path"]).read_bytes().splitlines()[witness["line"] - 1]
        if sha256(record).hexdigest() != witness["sha256"]:
            raise ValueError("Recorded native SAVE event changed")
        document = json.loads(record)
        if document["event"] != "native-save-verified":
            raise ValueError("Required native SAVE event did not verify")
        event = document["details"]
        expected = (origin["save_anchor_sha256"], origin["main_bank_sha256"], origin["save_snapshot_sha256"],
                    origin["save_ready_ticks"])
        observed = (event["anchor_sha256"], event["bank_sha256"], event["snapshot_sha256"],
                    event["cartridge_clock"])
        if observed != expected:
            raise ValueError("Native SAVE event does not attest this battery")
        return
    if witness["kind"] == "paired_native_save_closure":
        document = json.loads(verified_bytes(witness["ref"]))
        signed = document.pop("receipt_sha256")
        capture = document["capture"]
        if (canonical_sha256(document) != signed or not document["paired_ready"]
                or not capture["actual_native_save"]
                or (capture["anchor_sha256"], capture["battery_sha256"], capture["state_after_sha256"])
                != (origin["save_anchor_sha256"], origin["battery_sha256"], origin["save_state"]["sha256"])
                or canonical_sha256(capture["anchor"]["snapshot"]) != origin["save_snapshot_sha256"]):
            raise ValueError("Paired native SAVE closure does not attest this ready battery")
        return
    raise ValueError("Unrecognized successful native SAVE witness")


def load_ready_origin(origin_ref):
    signed = json.loads(verified_bytes(origin_ref))
    digest = signed.pop("record_sha256")
    if (signed.get("schema") != SCHEMA or canonical_sha256(signed) != digest
            or any(key in signed for key in ("failed_state", "failed_outcome", "required_level"))):
        raise ValueError("Ready Continue requires a signed successful-SAVE origin")
    source_state = verified_bytes(signed["save_state"])
    obs = observe_serialized_state(source_state)
    outcome = json.loads(verified_bytes(signed["save_outcome"]))
    evidence = outcome["evidence"]
    after = outcome["after"]
    qualified = evidence.get("native_save") is True or evidence.get("actual_native_save") is True
    if (not qualified or outcome["verification"] != "succeeded" or outcome.get("error")
            or outcome["selected_kind"] != "recover_control"
            or outcome["terminal_state_sha256"] != signed["save_state"]["sha256"]
            or evidence.get("checkpoint", evidence.get("anchor_sha256")) != signed["save_anchor_sha256"]
            or not after["buttons_released"] or not after["input_ready"] or after["battle_state"] != 0
            or not obs["checksum_valid"] or not obs["player_name_persisted"]
            or obs["cartridge_ticks"] != signed["save_ready_ticks"]
            or not 0 < obs["persisted_ticks"] <= signed["save_ready_ticks"]):
        raise ValueError("Successful SAVE did not prove a ready original field and valid SRAM commit")
    for key in ("battery_sha256", "main_bank_sha256", "persisted_ticks", "names_sha256"):
        if obs[key] != signed[key]:
            raise ValueError("Saved physical battery evidence changed")
    _witness(signed)
    for ref in signed.get("provenance", ()):
        verified_bytes(ref)
    return signed, obs["battery"]


@contextmanager
def ready_battery_backend(adapter, origin_ref):
    _, battery = load_ready_origin(origin_ref)
    module = import_module(adapter.__module__)
    original = module._load_pyboy_factory

    def load():
        factory = original()

        def init(rom, **options):
            if options.get("ram_file") is not None or options.get("rtc_file") is not None:
                raise ValueError("Ready battery must be the only supplied cartridge persistence")
            options["ram_file"] = BytesIO(battery)
            return factory(rom, **options)

        return init

    module._load_pyboy_factory = load
    try:
        yield
    finally:
        module._load_pyboy_factory = original


def observe_ready_save(controller, reader):
    from .starter_only_native_save import NativeSaveRecovery

    frame = controller.frame_count
    if controller.pressed_buttons:
        raise ValueError("Ready battery observation requires released native inputs")
    runtime = SimpleNamespace(reader=reader, emulator=controller)
    helper = NativeSaveRecovery(runtime, None, controller, lambda: 0, lambda *_: None)
    if not helper._field_ready():
        raise ValueError("Ready battery observation requires an actual settled field")
    snapshot = helper._snapshot()
    saved = observe_serialized_state(controller.save_state_bytes())
    if frame != controller.frame_count or controller.pressed_buttons:
        raise ValueError("Read-only battery observation changed live control")
    return snapshot, saved


def validate_ready_resume(origin, shipped_battery, snapshot, observed, *, header_settle_frames):
    """Require exact persisted data and report the native title's scratch writes."""
    if (len(shipped_battery) != SRAM_LENGTH
            or sha256(shipped_battery).hexdigest() != origin["battery_sha256"]):
        raise ValueError("The complete battery supplied before native boot differs from the signed SAVE")
    resumed_battery = observed["battery"]
    if (len(resumed_battery) != SRAM_LENGTH
            or sha256(resumed_battery).hexdigest() != observed["battery_sha256"]):
        raise ValueError("Native Continue battery observation is invalid")
    if resumed_battery[BANK_LENGTH:] != shipped_battery[BANK_LENGTH:]:
        raise ValueError("Native Continue changed an authenticated persistent SRAM bank")
    if resumed_battery[BOOT_SCRATCH_END:BANK_LENGTH] != shipped_battery[BOOT_SCRATCH_END:BANK_LENGTH]:
        raise ValueError("Native Continue wrote outside the attested bank-zero scratch area")
    digest = canonical_sha256(snapshot)
    resumed = observed["cartridge_ticks"]
    if (digest != origin["save_snapshot_sha256"] or snapshot["refs"] != origin["specimen_refs"]
            or observed["main_bank_sha256"] != origin["main_bank_sha256"]
            or observed["names_sha256"] != origin["names_sha256"]
            or observed["persisted_ticks"] != origin["persisted_ticks"]
            or not observed["checksum_valid"] or not observed["player_name_persisted"]
            or not origin["persisted_ticks"] <= resumed <= origin["save_ready_ticks"] + header_settle_frames):
        raise ValueError("Normal Continue returned to a different signed ready SAVE")
    scratch_offsets = [offset for offset in range(BOOT_SCRATCH_END)
                       if shipped_battery[offset] != resumed_battery[offset]]
    return dict(
        save_snapshot_sha256=digest,
        persistent_banks_byte_identical=[1, 2, 3],
        persistent_banks_sha256=[sha256(resumed_battery[bank * BANK_LENGTH:(bank + 1) * BANK_LENGTH]).hexdigest()
                                 for bank in (1, 2, 3)],
        source_battery_sha256=origin["battery_sha256"],
        resumed_battery_sha256=observed["battery_sha256"],
        bank_zero_scratch=dict(
            allowed_prefix_length=BOOT_SCRATCH_END,
            changed_bytes=len(scratch_offsets),
            first_offset=scratch_offsets[0] if scratch_offsets else None,
            last_offset=scratch_offsets[-1] if scratch_offsets else None,
            before_sha256=sha256(shipped_battery[:BANK_LENGTH]).hexdigest(),
            after_sha256=sha256(resumed_battery[:BANK_LENGTH]).hexdigest(),
        ),
    )


def boot_ready_continue(controller, actions, origin_ref, record):
    from .observation import PokemonRedStateReader
    from .starter_only_native_save import NativeSaveRecovery

    origin, shipped_battery = load_ready_origin(origin_ref)
    reader = PokemonRedStateReader(controller)
    if controller.frame_count or controller.pressed_buttons or reader.read().game_started:
        raise ValueError("Native Continue must begin at untouched power-on")
    runtime = SimpleNamespace(reader=reader, emulator=controller)
    helper = NativeSaveRecovery(runtime, actions, controller,
                                lambda: _ticks(controller.save_state_bytes()[133021:133026]), record)
    helper._continue()
    initial = controller.frame_count
    for _ in range(30):
        tileset = reader.read_current_map_tileset()
        if type(tileset) is int and not tileset & 0x80 and helper._field_ready():
            break
        helper._wait(8)
    else:
        raise ValueError("Native Continue left an unresolved field after map-header settlement")
    snapshot, obs = observe_ready_save(controller, reader)
    extra_settle = controller.frame_count - initial
    validation = validate_ready_resume(origin, shipped_battery, snapshot, obs, header_settle_frames=extra_settle)
    return dict(verified=True,native_battery_continue=True,state_loads=0,
                save_snapshot_sha256=validation["save_snapshot_sha256"],save_anchor_sha256=origin["save_anchor_sha256"],
                battery_sha256=origin["battery_sha256"],resumed_ticks=obs["cartridge_ticks"],
                save_ready_ticks=origin["save_ready_ticks"],power_on_to_resume_frames=controller.frame_count,
                post_continue_header_frames=extra_settle,field=snapshot["field"],specimen_refs=snapshot["refs"],
                battery_readback=validation)
