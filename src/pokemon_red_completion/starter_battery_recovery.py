"""Power up one cartridge with its own authenticated battery SAVE."""

from contextlib import contextmanager
from hashlib import sha256
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace


def verified_bytes(ref):
    payload=Path(ref["path"]).read_bytes()
    if sha256(payload).hexdigest()!=ref["sha256"]:
        raise ValueError("Native battery ancestry changed")
    return payload


def load_origin(ref):
    doc=json.loads(verified_bytes(ref))
    save=verified_bytes(doc["save_state"])
    stop=verified_bytes(doc["failed_state"])
    if len(save)!=167677 or save[0]!=15 or len(stop)!=len(save) or stop[0]!=15:
        raise ValueError("The calibrated native DMG battery format differs")
    battery=save[134871:167639]
    if (len(battery)!=32768 or sha256(battery).hexdigest()!=doc["battery_sha256"]
            or sha256(battery[8192:16384]).hexdigest()!=doc["main_bank_sha256"]
            or stop[134871+8192:167639]!=battery[8192:]
            or battery[0x3523]!=((~sum(battery[0x2598:0x3523])) & 0xff)):
        raise ValueError("The signed native battery and terminal disagree")
    for k in ("source_result","save_outcome","failed_outcome","origin_configuration","prior_ready_context"):
        verified_bytes(doc[k])
    return doc,battery


@contextmanager
def battery_backend(adapter, origin_ref):
    _,battery=load_origin(origin_ref)
    owner=import_module(adapter.__module__)
    original=owner._load_pyboy_factory

    def load():
        factory=original()

        def init(rom, **options):
            if options.get("ram_file") is not None or options.get("rtc_file") is not None:
                raise ValueError("The native battery boot must be the cartridge's sole supplied persistence")
            options["ram_file"]=BytesIO(battery)
            return factory(rom, **options)

        return init

    owner._load_pyboy_factory=load
    try:
        yield
    finally:
        owner._load_pyboy_factory=original


def boot_continue(controller, actions, origin_ref, record):
    from .observation import PokemonRedStateReader
    from .provenance import canonical_sha256
    from .red_party import PokemonRedPartyReader
    from .starter_only_campaign import read_clock
    from .starter_only_native_save import NativeSaveRecovery

    origin,_=load_origin(origin_ref)
    reader=PokemonRedStateReader(controller)
    runtime=SimpleNamespace(reader=reader,emulator=controller)
    step=NativeSaveRecovery(runtime,actions,controller,lambda:read_clock(controller),record)
    if controller.frame_count or controller.pressed_buttons or reader.read().game_started:
        raise ValueError("Native battery boot did not begin at power-on")
    step._continue()
    unsettled_frame=controller.frame_count
    for _ in range(30):
        # The native Continue marks bit 7 pending until LoadMapHeader clears it.
        # Wait for the actual map rather than rewriting the cartridge tile set.
        tileset=reader.read_current_map_tileset()
        if type(tileset) is int and not tileset & 0x80 and step._field_ready():
            break
        step._wait(8)
    else:
        raise ValueError("The restored map header did not settle after native Continue")
    settled_frames=controller.frame_count-unsettled_frame
    key=canonical_sha256(step._snapshot())
    bank=step._save_bank()
    refs=PokemonRedPartyReader(controller).preparation_specimen_refs()
    xp=PokemonRedPartyReader(controller).read().members[0].experience
    resumed=read_clock(controller)
    if (key!=origin["save_snapshot_sha256"] or bank!=origin["main_bank_sha256"]
            or list(refs)!=origin["specimen_refs"] or not step._field_ready()
            or not origin["persisted_ticks"]<=resumed<=origin["save_ready_ticks"]+settled_frames):
        raise ValueError("Native Continue returned to a different physical SAVE")
    return dict(verified=True,native_battery_continue=True,state_loads=0,
        snapshot_sha256=key,battery_sha256=origin["battery_sha256"],starting_experience=xp,
        resumed_ticks=resumed,source_halt_ticks=origin["halt_ticks"],power_on_to_resume_frames=controller.frame_count,
        tileset=tileset,post_continue_header_frames=settled_frames,
        added_play_debit_ticks=origin["halt_ticks"]-resumed+controller.frame_count,
        refs=list(refs),required_level=origin["required_level"])

