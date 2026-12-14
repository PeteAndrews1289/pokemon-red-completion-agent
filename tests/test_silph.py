from dataclasses import fields, replace
from inspect import getsource
from types import SimpleNamespace

import pytest

import pokemon_red_completion.silph as silph_module
from pokemon_red_completion.actions import MacroAction, MacroActionKind
from pokemon_red_completion.battle_plan import RedBattlePlanId
from pokemon_red_completion.battle_runtime import BattleResourcePolicy, BattleRuntimeError
from pokemon_red_completion.observation import Badge, EventFlag, ItemId, MapId, RawGameState
from pokemon_red_completion.silph import (
    BATTLE_ITEM_SETTLE_PULSES,
    CELADON_RETURN_PEDESTRIAN_BLOCK_POSITION,
    CELADON_RETURN_PEDESTRIAN_CLEAR_ATTEMPTS,
    CELADON_RETURN_PEDESTRIAN_CLEAR_POSITION,
    CELADON_RETURN_PEDESTRIAN_YIELD_POSITION,
    DEFAULT_SILPH_TIMING,
    EARLY_PRE_SURF_MOVES_AFTER_ICE_BEAM,
    EARLY_PRE_SURF_MOVES_BEFORE_ICE_BEAM,
    EARLY_PRE_SURF_PP_AFTER_ICE_BEAM,
    MART_2F_ASCENT_CUSTOMER_BLOCK_POSITION,
    MART_2F_ASCENT_CUSTOMER_CLEAR_ATTEMPTS,
    MART_2F_ASCENT_CUSTOMER_CLEAR_POSITION,
    MART_2F_ASCENT_CUSTOMER_YIELD_POSITION,
    MART_2F_GIRL_X,
    MART_2F_GIRL_Y,
    MART_5F_GENTLEMAN_BLOCK_POSITION,
    MART_5F_GENTLEMAN_CLEAR_ATTEMPTS,
    MART_5F_GENTLEMAN_CLEAR_POSITION,
    MART_5F_GENTLEMAN_RETURN_BLOCK_POSITION,
    MART_5F_GENTLEMAN_RETURN_YIELD_POSITION,
    MART_5F_GENTLEMAN_YIELD_POSITION,
    POST_SURF_NO_STRENGTH_MOVES_AFTER_ICE_BEAM,
    POST_SURF_NO_STRENGTH_MOVES_BEFORE_ICE_BEAM,
    POST_SURF_NO_STRENGTH_PP_AFTER_ICE_BEAM,
    POST_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
    POST_SURF_STRENGTH_MOVES_BEFORE_ICE_BEAM,
    POST_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
    PRE_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
    PRE_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
    ROOF_GIRL_X,
    ROOF_GIRL_Y,
    ROOF_NERD_X,
    ROOF_NERD_Y,
    ROUTE_7_CONNECTION_TO_GATE,
    SAFFRON_CENTER_APPROACH,
    SAFFRON_WARP_COORDINATES,
    SILPH_1F_TO_ELEVATOR,
    SILPH_CHECKPOINT_COUNT,
    SILPH_ENTRANCE_APPROACH,
    SILPH_PC_DEPOSIT_ITEMS,
    SILPH_RIVAL_MAX_POTIONS,
    SILPH_X_SPECIAL_SUPPLY_TARGET,
    THIRD_FLOOR_GUARD,
    X_ACCURACY_REPLACEMENT_PRICE,
    X_SPECIAL_PURCHASE_QUANTITY,
    SilphChapterError,
    SilphChapterReport,
    SilphCheckpoint,
    SilphTiming,
    XAccuracyResourceReport,
    _acquire_silph_x_special,
    _battle_healing_item,
    _battle_healing_item_target_fainted_before_consumption,
    _battle_healing_item_target_hp,
    _battle_healing_item_verified_terminal_exit,
    _buy_silph_x_special,
    _celadon_ice_beam_capacity_deposit_items,
    _celadon_ice_beam_x_special_target,
    _enter_silph_elevator,
    _enter_silph_from_city,
    _interact_with_roof_girl,
    _mart_2f_girl_coordinate,
    _mart_top_up_quantity,
    _move_verified,
    _party_needs_healing,
    _plan_saffron_center_approach,
    _plan_saffron_route,
    _return_center_to_seventh,
    _run_battle,
    _run_rival_with_potions,
    _run_until,
    _silph_capacity_deposit_items,
    _silph_capacity_ready,
    _silph_fixed_move_slot,
    _silph_rival_move_slot,
    acquire_and_teach_ice_beam_from_celadon_center,
    run_silph_chapter,
)
from pokemon_red_completion.tower import TOWER_FINAL_PARTY


def _terminal() -> RawGameState:
    return RawGameState(
        game_started=True,
        map_id=MapId.SAFFRON_POKECENTER,
        player_x=3,
        player_y=3,
        party_count=3,
        battle_state=0,
        badge_bits=int(Badge.BOULDER | Badge.CASCADE | Badge.THUNDER | Badge.RAINBOW | Badge.SOUL),
        party_species_ids=TOWER_FINAL_PARTY,
        first_party_level=45,
        first_party_hp=139,
        first_party_max_hp=139,
        first_party_status=0,
        first_party_moves=(0x82, 0x46, 0x3A, 0x39),
        first_party_pp=(15, 15, 10, 15),
    )


def test_x_accuracy_resource_heals_only_a_damaged_or_statused_party() -> None:
    assert not _party_needs_healing((10, 20), (10, 20), (0, 0))
    assert _party_needs_healing((9, 20), (10, 20), (0, 0))
    assert _party_needs_healing((10, 20), (10, 20), (0, 1))


@pytest.mark.parametrize("dialogue_delay", [0, 2])
def test_silph_verified_heal_waits_for_full_party_pp_and_field_control(
    monkeypatch: pytest.MonkeyPatch, dialogue_delay: int,
) -> None:
    timing = replace(DEFAULT_SILPH_TIMING, heal_pulses=1, menu_frames=1)
    expected_pp = (15, 15, 10, 15)

    class Executor:
        confirmations = 0

        def execute(self, action: MacroAction) -> object:
            if action.kind is MacroActionKind.CONFIRM:
                self.confirmations += 1
            return object()

    executor = Executor()

    class Reader:
        def read(self) -> RawGameState:
            healed = executor.confirmations >= 3
            return replace(
                _terminal(),
                first_party_hp=139 if healed else 0,
                first_party_pp=expected_pp if healed else (0, 0, 0, 0),
            )

        def read_input_readiness(self) -> object:
            return SimpleNamespace(ready=executor.confirmations >= 3)

        def read_bottom_dialogue_box_visible(self) -> bool:
            return executor.confirmations < 3 + dialogue_delay

    monkeypatch.setattr(
        silph_module,
        "_party_hp",
        lambda _emulator: (139,) if executor.confirmations >= 3 else (0,),
    )
    monkeypatch.setattr(silph_module, "_party_max_hp", lambda _emulator: (139,))
    monkeypatch.setattr(silph_module, "_party_status", lambda _emulator: (0,))

    state = silph_module._heal_party_to_verified_boundary(
        silph_module.CountingExecutor(executor),  # type: ignore[arg-type]
        Reader(),  # type: ignore[arg-type]
        SimpleNamespace(),  # type: ignore[arg-type]
        timing,
        label="unit post-rival heal",
        expected_first_party_pp=expected_pp,
    )

    assert executor.confirmations == 3 + dialogue_delay
    assert state.first_party_hp == 139
    assert state.first_party_pp == expected_pp


def test_silph_verified_heal_rejects_an_unsettled_party(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timing = replace(DEFAULT_SILPH_TIMING, heal_pulses=1, menu_frames=1)

    class Executor:
        confirmations = 0

        def execute(self, action: MacroAction) -> object:
            if action.kind is MacroActionKind.CONFIRM:
                self.confirmations += 1
            return object()

    executor = Executor()
    reader = SimpleNamespace(
        read=lambda: replace(_terminal(), first_party_hp=0, first_party_pp=(0, 0, 0, 0)),
        read_input_readiness=lambda: SimpleNamespace(ready=True),
    )
    monkeypatch.setattr(silph_module, "_party_hp", lambda _emulator: (0,))
    monkeypatch.setattr(silph_module, "_party_max_hp", lambda _emulator: (139,))
    monkeypatch.setattr(silph_module, "_party_status", lambda _emulator: (0,))

    with pytest.raises(SilphChapterError, match="did not settle"):
        silph_module._heal_party_to_verified_boundary(
            silph_module.CountingExecutor(executor),  # type: ignore[arg-type]
            reader,  # type: ignore[arg-type]
            SimpleNamespace(),  # type: ignore[arg-type]
            timing,
            label="unit failed heal",
            expected_first_party_pp=(15, 15, 10, 15),
        )

    assert executor.confirmations == 1 + silph_module.SILPH_HEAL_SETTLE_PULSES


def test_mart_5f_customer_yield_is_source_pinned_and_bounded() -> None:
    assert MART_5F_GENTLEMAN_BLOCK_POSITION == (15, 2)
    assert MART_5F_GENTLEMAN_YIELD_POSITION == (15, 3)
    assert MART_5F_GENTLEMAN_CLEAR_POSITION == (14, 2)
    assert MART_5F_GENTLEMAN_RETURN_BLOCK_POSITION == (13, 2)
    assert MART_5F_GENTLEMAN_RETURN_YIELD_POSITION == (12, 2)
    assert MART_5F_GENTLEMAN_CLEAR_ATTEMPTS == 16


def test_celadon_return_pedestrian_yield_is_bounded() -> None:
    assert CELADON_RETURN_PEDESTRIAN_BLOCK_POSITION == (13, 14)
    assert CELADON_RETURN_PEDESTRIAN_YIELD_POSITION == (12, 14)
    assert CELADON_RETURN_PEDESTRIAN_CLEAR_POSITION == (14, 14)
    assert CELADON_RETURN_PEDESTRIAN_CLEAR_ATTEMPTS == 16


def test_mart_2f_ascent_customer_yield_is_source_pinned_and_bounded() -> None:
    assert MART_2F_ASCENT_CUSTOMER_BLOCK_POSITION == (14, 5)
    assert MART_2F_ASCENT_CUSTOMER_YIELD_POSITION == (13, 5)
    assert MART_2F_ASCENT_CUSTOMER_CLEAR_POSITION == (14, 4)
    assert MART_2F_ASCENT_CUSTOMER_CLEAR_ATTEMPTS == 32


def _report() -> SilphChapterReport:
    raw = _terminal()
    events = (
        EventFlag.BEAT_SILPH_CO_5F_TRAINER_0,
        EventFlag.BEAT_SILPH_CO_3F_TRAINER_0,
        EventFlag.SILPH_CO_3_UNLOCKED_DOOR_2,
        EventFlag.BEAT_SILPH_CO_RIVAL,
        EventFlag.BEAT_SILPH_CO_11F_TRAINER_0,
        EventFlag.SILPH_CO_11_UNLOCKED_DOOR,
        EventFlag.BEAT_SILPH_CO_GIOVANNI,
        EventFlag.GOT_MASTER_BALL,
    )
    return SilphChapterReport(
        records=tuple(
            SilphCheckpoint(str(index), str(index), raw) for index in range(SILPH_CHECKPOINT_COUNT)
        ),
        final_raw=raw,
        money_before=32_047,
        money_after=28_446,
        tm13_event=True,
        tm13_preinstalled=False,
        tm13_transfer_before_event=True,
        other_roof_rewards_untouched=True,
        fresh_water_after_reward=0,
        tm13_after_teaching=0,
        upgraded_moves=(0x82, 0x46, 0x3A, 0x39),
        upgraded_pp=(15, 15, 10, 15),
        expected_upgraded_moves=(0x82, 0x46, 0x3A, 0x39),
        expected_upgraded_pp=(15, 15, 10, 15),
        x_special_before_supply=0,
        x_accuracy_before_supply=0,
        rival_potions_used=0,
        rival_x_special_used=1,
        giovanni_x_special_used=1,
        hyper_potions_remaining=7,
        max_repel_before=0,
        max_repel_remaining=0,
        route_items_archived=True,
        card_key_quantity=1,
        master_ball_quantity=1,
        required_events=tuple((int(event), True) for event in events),
        lapras_flag_before=0x0E,
        lapras_flag_after=0x0E,
        party_hp=(139, 52, 37),
        party_max_hp=(139, 52, 37),
        party_status=(0, 0, 0),
        controller_released=True,
        frames_executed=1,
        actions_executed=1,
    )


@pytest.mark.parametrize("carried", [0, 3, 7, 12, 99])
def test_silph_stock_aware_receipt_preserves_surplus_and_exact_cash(carried):
    old = _report()
    report = replace(old, hyper_potions_before_supply=carried,
                     hyper_potions_remaining=max(7, carried),
                     money_after=old.money_after + min(7, carried) * 1500)
    assert report.passed
    assert report.public_dict()["supply"]["hyper_potions_bought"] == max(0, 7-carried)
    assert not replace(report, money_after=report.money_after + 1).passed
    assert not replace(report, hyper_potions_remaining=report.hyper_potions_remaining-1).passed


@pytest.mark.parametrize("carried", [0, 3, 7, 12])
def test_silph_shop_buys_only_missing_potions(monkeypatch, carried):
    bag = {ItemId.HYPER_POTION: carried} if carried else {}
    monkeypatch.setattr(silph_module, "_bag", lambda _: bag)
    monkeypatch.setattr(silph_module, "_money", lambda _: 20000)
    pulses, purchases = [], []
    monkeypatch.setattr(silph_module, "_pulse", lambda *a, **k: pulses.append(1))
    monkeypatch.setattr(silph_module, "_close_menus", lambda *a: None)
    monkeypatch.setattr(silph_module, "_buy_mart_item", lambda *a, **k: purchases.append(k))
    addresses = {silph_module.RamAddress.PLAYER_FACING_DIRECTION: 8,
                 silph_module.RamAddress.TOP_MENU_ITEM_X: 5,
                 silph_module.RamAddress.TOP_MENU_ITEM_Y: 4}
    reader = SimpleNamespace(read=lambda: SimpleNamespace(map_id=MapId.SAFFRON_MART,
                                                         player_x=2, player_y=5))
    emulator = SimpleNamespace(read_u8=lambda address: addresses[address])
    silph_module._buy_supplies(None, reader, emulator, DEFAULT_SILPH_TIMING)
    if carried >= 7:
        assert not pulses and not purchases
    else:
        assert len(purchases) == 1
        assert purchases[0]["quantity"] == 7-carried
        assert purchases[0]["target_bag_quantity"] == 7


def test_silph_surplus_boosters_do_not_invent_sale_income():
    old = _report()
    report = replace(old, x_special_before_supply=9, x_accuracy_before_supply=2,
                     money_after=old.money_after+4*350+950)
    assert report.passed
    assert not replace(report, money_after=report.money_after+350).passed


def test_silph_timing_is_positive_and_bounded() -> None:
    assert SILPH_PC_DEPOSIT_ITEMS == (
        ItemId.SS_TICKET,
        ItemId.LIFT_KEY,
        ItemId.HELIX_FOSSIL,
        ItemId.SILPH_SCOPE,
        ItemId.POKE_FLUTE,
        ItemId.RARE_CANDY,
    )
    assert X_SPECIAL_PURCHASE_QUANTITY == 3
    assert SILPH_X_SPECIAL_SUPPLY_TARGET == 4
    assert BATTLE_ITEM_SETTLE_PULSES == 720
    for field in fields(SilphTiming):
        assert getattr(DEFAULT_SILPH_TIMING, field.name) > 0
        with pytest.raises(ValueError, match=field.name):
            replace(DEFAULT_SILPH_TIMING, **{field.name: 0})


def test_silph_mart_top_up_preserves_authenticated_carried_stock() -> None:
    assert _mart_top_up_quantity(0, target=3, label="X Special") == 3
    assert _mart_top_up_quantity(1, target=3, label="X Special") == 2
    assert _mart_top_up_quantity(3, target=3, label="X Special") == 0
    assert _mart_top_up_quantity(1, target=1, label="X Accuracy") == 0

    with pytest.raises(SilphChapterError, match="outside the supported range"):
        _mart_top_up_quantity(4, target=3, label="X Special")

    assert _celadon_ice_beam_x_special_target(True) == X_SPECIAL_PURCHASE_QUANTITY
    assert _celadon_ice_beam_x_special_target(False) == 0
    assert _buy_silph_x_special.__kwdefaults__ == {
        "x_special_target": SILPH_X_SPECIAL_SUPPLY_TARGET,
        "preserve_surplus": False,
    }
    assert _mart_top_up_quantity(2, target=1, label="X Accuracy", preserve_surplus=True) == 0
    assert _mart_top_up_quantity(9, target=4, label="X Special", preserve_surplus=True) == 0


def test_celadon_ice_beam_capacity_reserves_supply_and_roof_slots() -> None:
    full = {item: 1 for item in range(100, 118)}
    full.update({ItemId.SS_TICKET: 1, ItemId.LIFT_KEY: 1})

    assert _celadon_ice_beam_capacity_deposit_items(
        full,
        buy_silph_battle_items=True,
    ) == (ItemId.SS_TICKET, ItemId.LIFT_KEY)
    assert (
        _celadon_ice_beam_capacity_deposit_items(
            {item: 1 for item in range(18)},
            buy_silph_battle_items=True,
        )
        == ()
    )
    assert (
        _celadon_ice_beam_capacity_deposit_items(
            {item: 1 for item in range(20)},
            buy_silph_battle_items=True,
        )
        is None
    )


def test_x_accuracy_resource_report_proves_one_item_and_no_party_change() -> None:
    final = replace(_terminal(), map_id=MapId.CELADON_POKECENTER)
    before = ((int(ItemId.POKE_BALL), 1),)
    report = XAccuracyResourceReport(
        final_raw=final,
        money_before=24_035,
        money_after=24_035 - X_ACCURACY_REPLACEMENT_PRICE,
        bag_before=before,
        bag_after=(*before, (int(ItemId.X_ACCURACY), 1)),
        party_before=TOWER_FINAL_PARTY,
        party_after=TOWER_FINAL_PARTY,
        party_hp_before=(139, 52, 37),
        party_hp_after=(139, 52, 37),
        party_max_hp=(139, 52, 37),
        party_status=(0, 0, 0),
        frames_executed=1,
        actions_executed=1,
        controller_released=True,
    )

    assert report.passed
    assert report.public_dict()["objective_label_created"] is False
    assert not replace(report, money_after=report.money_after + 1).passed
    assert not replace(report, party_after=(*TOWER_FINAL_PARTY, 0x68)).passed


def test_silph_money_contract_accounts_for_carried_x_accuracy() -> None:
    report = replace(
        _report(),
        x_accuracy_before_supply=1,
        money_after=_report().money_after + 950,
    )

    assert report.passed
    assert report.public_dict()["supply"] == {
        "hyper_potions_bought": 7,
        "hyper_potions_carried_in": 0,
        "x_special_carried_in": 0,
        "x_accuracy_carried_in": 1,
        "used_by_rival_policy": 0,
        "x_special_used_by_rival_policy": 1,
        "x_special_used_by_giovanni_policy": 1,
        "remaining": 7,
        "max_repel_carried_in": 0,
        "max_repel_bought": 0,
        "max_repel_remaining": 0,
    }


def test_silph_report_accepts_qualified_pre_surf_strength_lineage() -> None:
    final = replace(
        _terminal(),
        first_party_moves=PRE_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
        first_party_pp=PRE_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
    )
    report = replace(
        _report(),
        final_raw=final,
        upgraded_moves=PRE_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
        upgraded_pp=PRE_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
        expected_upgraded_moves=PRE_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
        expected_upgraded_pp=PRE_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
    )

    assert report.passed


def test_silph_report_accepts_qualified_post_surf_strength_lineage() -> None:
    final = replace(
        _terminal(),
        party_count=4,
        party_species_ids=(*TOWER_FINAL_PARTY, 0x84),
        first_party_moves=POST_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
        first_party_pp=POST_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
    )
    report = replace(
        _report(),
        final_raw=final,
        upgraded_moves=POST_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
        upgraded_pp=POST_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
        expected_upgraded_moves=POST_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
        expected_upgraded_pp=POST_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
        party_hp=(139, 52, 37, 40),
        party_max_hp=(139, 52, 37, 40),
        party_status=(0, 0, 0, 0),
    )

    assert POST_SURF_STRENGTH_MOVES_BEFORE_ICE_BEAM in silph_module.SILPH_ICE_BEAM_LINEAGES
    assert silph_module.SILPH_ICE_BEAM_LINEAGES[POST_SURF_STRENGTH_MOVES_BEFORE_ICE_BEAM] == (
        POST_SURF_STRENGTH_MOVES_AFTER_ICE_BEAM,
        POST_SURF_STRENGTH_PP_AFTER_ICE_BEAM,
    )
    assert report.passed


def test_silph_report_accepts_qualified_early_pre_surf_lineage() -> None:
    final = replace(
        _terminal(),
        first_party_moves=EARLY_PRE_SURF_MOVES_AFTER_ICE_BEAM,
        first_party_pp=EARLY_PRE_SURF_PP_AFTER_ICE_BEAM,
    )
    report = replace(
        _report(),
        final_raw=final,
        upgraded_moves=EARLY_PRE_SURF_MOVES_AFTER_ICE_BEAM,
        upgraded_pp=EARLY_PRE_SURF_PP_AFTER_ICE_BEAM,
        expected_upgraded_moves=EARLY_PRE_SURF_MOVES_AFTER_ICE_BEAM,
        expected_upgraded_pp=EARLY_PRE_SURF_PP_AFTER_ICE_BEAM,
    )

    assert silph_module.SILPH_ICE_BEAM_LINEAGES[EARLY_PRE_SURF_MOVES_BEFORE_ICE_BEAM] == (
        EARLY_PRE_SURF_MOVES_AFTER_ICE_BEAM,
        EARLY_PRE_SURF_PP_AFTER_ICE_BEAM,
    )
    assert report.passed


def test_silph_accepts_the_post_erika_no_strength_lineage() -> None:
    assert silph_module.SILPH_ICE_BEAM_LINEAGES[POST_SURF_NO_STRENGTH_MOVES_BEFORE_ICE_BEAM] == (
        POST_SURF_NO_STRENGTH_MOVES_AFTER_ICE_BEAM,
        POST_SURF_NO_STRENGTH_PP_AFTER_ICE_BEAM,
    )


def test_battle_healing_uses_the_shared_long_settle_bound() -> None:
    source = getsource(_battle_healing_item)
    assert "for _ in range(BATTLE_ITEM_SETTLE_PULSES):" in source
    assert "cursor == party_index" in source
    assert "ItemId.REVIVE" in source
    assert "without reviving its target" in source


def test_battle_healing_accepts_verified_enemy_recoil_knockout() -> None:
    raw = RawGameState(
        game_started=True,
        map_id=MapId.BRUNOS_ROOM,
        player_x=5,
        player_y=3,
        party_count=6,
        battle_state=0,
        enemy_hp=0,
    )

    assert _battle_healing_item_verified_terminal_exit(raw, 7, 6)
    assert not _battle_healing_item_verified_terminal_exit(raw, 7, 7)
    assert not _battle_healing_item_verified_terminal_exit(
        replace(raw, battle_state=2),
        7,
        6,
    )
    assert not _battle_healing_item_verified_terminal_exit(
        replace(raw, enemy_hp=1),
        7,
        6,
    )


def test_battle_healing_recognizes_unspent_active_lead_knockout() -> None:
    raw = RawGameState(
        game_started=True,
        map_id=MapId.SILPH_CO_7F,
        player_x=3,
        player_y=2,
        party_count=5,
        battle_state=2,
        active_party_index=0,
        active_party_hp=0,
        first_party_hp=0,
    )

    assert _battle_healing_item_target_fainted_before_consumption(raw, 7, 7)
    assert not _battle_healing_item_target_fainted_before_consumption(raw, 7, 6)
    assert _battle_healing_item_target_fainted_before_consumption(
        replace(raw, active_party_hp=1),
        7,
        7,
    )
    assert _battle_healing_item_target_fainted_before_consumption(
        replace(raw, active_party_index=1),
        7,
        7,
    )
    assert not _battle_healing_item_target_fainted_before_consumption(
        replace(raw, first_party_hp=1),
        7,
        7,
    )


def test_battle_healing_hands_spent_knockout_back_without_more_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = RawGameState(
        game_started=True,
        map_id=MapId.LANCES_ROOM,
        player_x=6,
        player_y=2,
        party_count=2,
        battle_state=2,
        active_party_index=0,
        active_party_hp=111,
        active_party_max_hp=213,
        party_hp=(111, 32),
    )
    fainted = replace(live, active_party_hp=0, party_hp=(0, 32))
    state = SimpleNamespace(raw=live, stock=2)
    sent = []

    def pulse(_actions, action, _timing, *_args, **_kwargs):
        sent.append(action)
        if sent == [MacroActionKind.CONFIRM] * 3:
            state.raw = fainted
            state.stock -= 1

    def menu(raw):
        return SimpleNamespace(
            selected_main_command=1,
            phase=silph_module.BattleMenuPhase.MAIN if raw is live
            else silph_module.BattleMenuPhase.UNKNOWN,
        )

    reader = SimpleNamespace(read=lambda: state.raw, read_battle_menu_state=menu)
    emulator = SimpleNamespace(read_u8=lambda _address: 0)
    monkeypatch.setattr(silph_module, "_pulse", pulse)
    monkeypatch.setattr(silph_module, "_select_bag_item", lambda *_args: None)
    monkeypatch.setattr(silph_module, "_bag", lambda _emulator: {ItemId.FULL_RESTORE: state.stock})

    with pytest.raises(silph_module._HealingTargetFaintedAfterItem):
        _battle_healing_item(reader, object(), emulator, DEFAULT_SILPH_TIMING, ItemId.FULL_RESTORE)

    assert sent == [MacroActionKind.CONFIRM] * 3
    assert state.stock == 1


def test_battle_healing_can_target_a_nonlead_party_member() -> None:
    raw = RawGameState(
        game_started=True,
        map_id=MapId.LORELEIS_ROOM,
        player_x=5,
        player_y=3,
        party_count=6,
        battle_state=2,
        active_party_index=4,
        active_party_hp=0,
        first_party_hp=202,
        party_hp=(202, 130, 120, 250, 0, 140),
    )

    assert _battle_healing_item_target_hp(raw, 4) == 0
    assert not _battle_healing_item_target_fainted_before_consumption(raw, 7, 7)
    assert _battle_healing_item_target_fainted_before_consumption(
        raw,
        7,
        7,
        party_index=4,
    )


def test_silph_hyper_potion_forwards_the_active_party_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[ItemId, int]] = []

    def heal(
        _reader: object,
        _actions: object,
        _emulator: object,
        _timing: object,
        item: ItemId,
        *,
        party_index: int = 0,
    ) -> bool:
        observed.append((item, party_index))
        return False

    monkeypatch.setattr(silph_module, "_battle_healing_item", heal)

    assert not silph_module._battle_hyper_potion(
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        DEFAULT_SILPH_TIMING,
        party_index=4,
    )
    assert observed == [(ItemId.HYPER_POTION, 4)]


def test_silph_rival_recovery_requires_damage_even_for_a_low_max_hp_reserve() -> None:
    full = RawGameState(
        game_started=True,
        map_id=MapId.SILPH_CO_7F,
        player_x=3,
        player_y=2,
        party_count=5,
        battle_state=2,
        active_party_index=3,
        active_party_hp=57,
        active_party_max_hp=57,
    )

    assert not silph_module._silph_rival_needs_recovery(full)
    assert silph_module._silph_rival_needs_recovery(replace(full, active_party_hp=40))
    assert not silph_module._silph_rival_needs_recovery(replace(full, active_party_hp=0))
    with pytest.raises(SilphChapterError, match="lacks active maximum HP"):
        silph_module._silph_rival_needs_recovery(replace(full, active_party_max_hp=None))


def test_silph_rival_recovery_target_never_guesses_slot_one() -> None:
    raw = RawGameState(
        game_started=True,
        map_id=MapId.SILPH_CO_7F,
        player_x=3,
        player_y=2,
        party_count=2,
        battle_state=2,
        party_hp=(80, 35),
        active_party_index=1,
        active_party_hp=35,
        active_party_max_hp=57,
    )

    assert silph_module._silph_rival_recovery_target(raw, (80, 35)) == 1
    with pytest.raises(SilphChapterError, match="lacks an active party index"):
        silph_module._silph_rival_recovery_target(
            replace(raw, active_party_index=None),
            (80, 35),
        )


def test_silph_rival_keeps_recovery_budget_after_lead_ko(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lead_ko = RawGameState(
        game_started=True,
        map_id=MapId.SILPH_CO_7F,
        player_x=3,
        player_y=2,
        party_count=2,
        battle_state=2,
        party_hp=(0, 35),
        active_party_index=0,
        active_party_hp=0,
        active_party_max_hp=120,
    )
    reserve = replace(
        lead_ko,
        active_party_index=1,
        active_party_hp=35,
        active_party_max_hp=57,
    )

    class Reader:
        state = lead_ko

        def read(self) -> RawGameState:
            return self.state

    reader = Reader()
    bag = {ItemId.HYPER_POTION: 2}
    outcomes: list[object] = [BattleRuntimeError("lead fainted"), False, True]

    def run_until(*_args: object, **_kwargs: object) -> bool:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return bool(outcome)

    def settle(*_args: object, **_kwargs: object) -> bool:
        reader.state = reserve
        return False

    healed_targets: list[int] = []

    def heal(*_args: object, party_index: int = 0, **_kwargs: object) -> bool:
        healed_targets.append(party_index)
        bag[ItemId.HYPER_POTION] -= 1
        return False

    monkeypatch.setattr(silph_module, "_bag", lambda _emulator: bag)
    monkeypatch.setattr(silph_module, "_party_hp", lambda _emulator: reader.state.party_hp)
    monkeypatch.setattr(silph_module, "_battle_x_special", lambda *_args: None)
    monkeypatch.setattr(silph_module, "_run_until", run_until)
    monkeypatch.setattr(silph_module, "_settle_silph_rival_forced_switch", settle)
    monkeypatch.setattr(silph_module, "_battle_hyper_potion", heal)
    monkeypatch.setattr(
        silph_module,
        "_run_battle",
        lambda *_args, **_kwargs: pytest.fail("recovery budget was discarded after the KO"),
    )

    _run_rival_with_potions(
        reader,  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        DEFAULT_SILPH_TIMING,
    )

    assert healed_targets == [1]
    assert bag[ItemId.HYPER_POTION] == 1
    assert outcomes == []


@pytest.mark.parametrize(
    ("spent_before_knockout", "expected"),
    [
        (True, ["knockout", "settle", "continue"]),
        (False, ["knockout", "settle", "spend", "continue"]),
    ],
)
def test_silph_rival_keeps_the_correct_recovery_budget_after_item_turn_knockout(
    monkeypatch: pytest.MonkeyPatch, spent_before_knockout: bool, expected: list[str],
) -> None:
    live = RawGameState(
        game_started=True,
        map_id=MapId.SILPH_CO_7F,
        player_x=3,
        player_y=2,
        party_count=2,
        battle_state=2,
        party_hp=(40, 35),
        active_party_index=0,
        active_party_hp=40,
        active_party_max_hp=120,
    )
    fainted = replace(live, party_hp=(0, 35), active_party_hp=0)
    reader = SimpleNamespace(raw=live)
    reader.read = lambda: reader.raw
    reader.read_battle_menu_state = lambda _raw: SimpleNamespace(
        phase=silph_module.BattleMenuPhase.UNKNOWN
    )
    calls = []

    def heal(*_args, **_kwargs):
        if not calls:
            calls.append("knockout")
            reader.raw = fainted
            if spent_before_knockout:
                raise silph_module._HealingTargetFaintedAfterItem("spent")
            raise silph_module._HealingTargetFaintedBeforeItem("unspent")
        calls.append("spend")
        return False

    def settle(*_args):
        calls.append("settle")
        reader.raw = replace(fainted, active_party_index=1, active_party_hp=35)
        return False

    monkeypatch.setattr(silph_module, "_bag", lambda _emulator: {ItemId.HYPER_POTION: 1})
    monkeypatch.setattr(silph_module, "_battle_x_special", lambda *_args: None)
    monkeypatch.setattr(silph_module, "_run_until", lambda *_args: False)
    monkeypatch.setattr(silph_module, "_battle_hyper_potion", heal)
    monkeypatch.setattr(silph_module, "_settle_silph_rival_forced_switch", settle)
    monkeypatch.setattr(
        silph_module, "_run_battle", lambda *_args, **_kwargs: calls.append("continue")
    )

    _run_rival_with_potions(reader, object(), object(), DEFAULT_SILPH_TIMING)

    assert calls == expected


def test_silph_rival_reentry_preserves_the_exact_bounded_recovery_intent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intents = []

    def fake_runtime(*_args: object, **kwargs: object) -> None:
        intents.append(kwargs["intent"])

    monkeypatch.setattr(silph_module, "run_adaptive_trainer_battle", fake_runtime)
    reader = SimpleNamespace()
    actions = SimpleNamespace()

    assert _run_until(
        reader,  # type: ignore[arg-type]
        actions,  # type: ignore[arg-type]
        lambda _raw: 1,
        lambda _raw: False,
        "bounded recovery",
        RedBattlePlanId.SILPH_7F_RIVAL,
    )
    _run_battle(
        reader,  # type: ignore[arg-type]
        actions,  # type: ignore[arg-type]
        1,
        MapId.SILPH_CO_7F,
        "exhausted recovery",
        RedBattlePlanId.SILPH_7F_RIVAL,
        BattleResourcePolicy.BOUNDED_RECOVERY,
        intent=silph_module._silph_rival_intent(),
    )

    assert intents[0] == intents[1]


def test_silph_report_accepts_full_rival_recovery_budget() -> None:
    assert SILPH_RIVAL_MAX_POTIONS == 7
    report = replace(
        _report(),
        rival_potions_used=SILPH_RIVAL_MAX_POTIONS,
        hyper_potions_remaining=7 - SILPH_RIVAL_MAX_POTIONS,
    )

    assert report.passed


@pytest.mark.parametrize(
    ("moves", "expected_slot"),
    (
        ((0x82, 0x46, 0x3A, 0x39), 4),
        ((0x2C, 0x46, 0x3A, 0x39), 4),
        ((0x2C, 0x46, 0x3A, 0x37), 3),
        ((0x2C, 0x27, 0x3A, 0x37), 3),
    ),
)
def test_silph_giovanni_policy_uses_the_strongest_lineage_move(
    moves: tuple[int, int, int, int],
    expected_slot: int,
) -> None:
    raw = replace(_terminal(), first_party_moves=moves, first_party_pp=(15, 15, 10, 15))

    assert silph_module._silph_giovanni_move_slot(raw) == expected_slot


def test_silph_giovanni_policy_respects_disable_and_pp() -> None:
    raw = replace(
        _terminal(),
        first_party_moves=(0x82, 0x46, 0x3A, 0x39),
        first_party_pp=(15, 15, 10, 15),
        player_disabled_move_slot=4,
        player_disable_turns=2,
    )

    assert silph_module._silph_giovanni_move_slot(raw) == 3


def test_silph_capacity_accepts_a_consumed_recovery_stack() -> None:
    route_items = {item: 1 for item in SILPH_PC_DEPOSIT_ITEMS}

    nineteen_slots = {
        **route_items,
        ItemId.X_ACCURACY: 1,
        **{1000 + index: 1 for index in range(15)},
    }
    assert _silph_capacity_deposit_items(nineteen_slots) == SILPH_PC_DEPOSIT_ITEMS
    assert _silph_capacity_ready(nineteen_slots)
    replacement_pending = {**route_items, **{1000 + index: 1 for index in range(10)}}
    assert len(replacement_pending) == 16
    assert _silph_capacity_deposit_items(replacement_pending) == (ItemId.SS_TICKET,)
    already_safe = {
        ItemId.SS_TICKET: 1,
        ItemId.LIFT_KEY: 1,
        **{1000 + index: 1 for index in range(12)},
    }
    assert len(already_safe) == 14
    assert _silph_capacity_deposit_items(already_safe) == ()
    assert _silph_capacity_ready(already_safe)
    twenty_slots_without_enough_cleanup = {
        ItemId.SS_TICKET: 1,
        ItemId.LIFT_KEY: 1,
        **{1000 + index: 1 for index in range(18)},
    }
    assert _silph_capacity_deposit_items(twenty_slots_without_enough_cleanup) is None
    assert not _silph_capacity_ready(twenty_slots_without_enough_cleanup)


def test_silph_capacity_accepts_the_early_erika_completed_route_items() -> None:
    completed_route_items = {
        ItemId.SILPH_SCOPE: 1,
        ItemId.POKE_FLUTE: 1,
        ItemId.RARE_CANDY: 1,
    }
    nineteen_slots = {
        **completed_route_items,
        ItemId.X_ACCURACY: 1,
        **{1000 + index: 1 for index in range(15)},
    }

    assert len(nineteen_slots) == 19
    assert _silph_capacity_deposit_items(nineteen_slots) == tuple(completed_route_items)
    assert _silph_capacity_ready(nineteen_slots)


def test_mart_2f_customer_coordinate_uses_the_pinned_fourth_object_slot() -> None:
    class Emulator:
        def read_u8(self, address: int) -> int:
            return {MART_2F_GIRL_X: 18, MART_2F_GIRL_Y: 7}[address]

    assert _mart_2f_girl_coordinate(Emulator()) == (14, 3)  # type: ignore[arg-type]


def test_silph_verified_movement_retries_a_swallowed_input() -> None:
    states = iter(
        (
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=2, player_y=5),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=2, player_y=5),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=2, player_y=5),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=2, player_y=5),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=3, player_y=5),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=3, player_y=5),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=3, player_y=6),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=3, player_y=6),
            replace(_terminal(), map_id=MapId.SAFFRON_MART, player_x=3, player_y=7),
        )
    )

    class Reader:
        def read(self) -> RawGameState:
            return next(states)

    class Executor:
        def execute(self, _action: object) -> None:
            return None

    final = _move_verified(
        Executor(),  # type: ignore[arg-type]
        Reader(),  # type: ignore[arg-type]
        ("right", "down", "down"),
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        "test route",
    )

    assert (final.map_id, final.player_x, final.player_y) == (MapId.SAFFRON_MART, 3, 7)


@pytest.mark.parametrize(
    "label",
    (
        "Celadon Ice Beam Mart 3F",
        "X Special Mart 3F",
        "X Accuracy Mart 3F",
    ),
)
def test_silph_verified_movement_yields_on_mart_2f_before_3f_stairs(
    label: str,
) -> None:
    blocked = replace(
        _terminal(),
        map_id=MapId.CELADON_MART_2F,
        player_x=14,
        player_y=5,
    )
    yielded = replace(blocked, player_x=13)
    crossed = replace(blocked, player_y=4)
    states = iter(
        (
            blocked,
            *(blocked for _ in range(DEFAULT_SILPH_TIMING.movement_retries * 2)),
            blocked,
            yielded,
            blocked,
            crossed,
        )
    )

    class Reader:
        def read(self) -> RawGameState:
            return next(states)

    class Executor:
        def execute(self, _action: object) -> None:
            return None

    final = _move_verified(
        Executor(),  # type: ignore[arg-type]
        Reader(),  # type: ignore[arg-type]
        ("up",),
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        label,
    )

    assert (final.map_id, final.player_x, final.player_y) == (
        MapId.CELADON_MART_2F,
        14,
        4,
    )


def test_silph_ice_beam_floor_routes_use_verified_steps() -> None:
    source = getsource(silph_module._acquire_and_teach_ice_beam)

    assert '"Celadon Ice Beam Mart 3F"' in source
    assert "_move_verified(actions, reader, route, timing, label)" in source
    assert "route[-2:]" not in source


def test_silph_verified_movement_yields_to_celadon_mart_entry_customer() -> None:
    blocked = replace(
        _terminal(),
        map_id=MapId.CELADON_CITY,
        player_x=8,
        player_y=14,
    )

    class Reader:
        state = blocked

        def read(self) -> RawGameState:
            return self.state

    class Executor:
        return_attempts = 0

        def __init__(self, reader: Reader) -> None:
            self.reader = reader

        def execute(self, action: object) -> None:
            assert isinstance(action, MacroAction)
            if action.kind is not MacroActionKind.MOVE:
                return
            coordinate = (self.reader.state.player_x, self.reader.state.player_y)
            if action.value == "right" and coordinate == (8, 14):
                self.reader.state = replace(self.reader.state, player_x=9)
            elif action.value == "left" and coordinate == (9, 14):
                self.return_attempts += 1
                if self.return_attempts >= 2:
                    self.reader.state = replace(self.reader.state, player_x=8)
            elif action.value == "up" and coordinate == (8, 14):
                self.reader.state = replace(
                    self.reader.state,
                    map_id=MapId.CELADON_MART_1F,
                    player_x=2,
                    player_y=7,
                )

    reader = Reader()
    final = _move_verified(
        Executor(reader),  # type: ignore[arg-type]
        reader,  # type: ignore[arg-type]
        ("up",),
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        "X Special Mart entry",
    )

    assert (final.map_id, final.player_x, final.player_y) == (
        MapId.CELADON_MART_1F,
        2,
        7,
    )


def test_silph_verified_movement_yields_at_ice_beam_mart_entry() -> None:
    blocked = replace(
        _terminal(),
        map_id=MapId.CELADON_CITY,
        player_x=10,
        player_y=14,
    )

    class Reader:
        state = blocked

        def read(self) -> RawGameState:
            return self.state

    class Executor:
        return_attempts = 0

        def __init__(self, reader: Reader) -> None:
            self.reader = reader

        def execute(self, action: object) -> None:
            assert isinstance(action, MacroAction)
            if action.kind is not MacroActionKind.MOVE:
                return
            coordinate = (self.reader.state.player_x, self.reader.state.player_y)
            if action.value == "right" and coordinate == (10, 14):
                self.reader.state = replace(self.reader.state, player_x=11)
            elif action.value == "left" and coordinate == (11, 14):
                self.return_attempts += 1
                if self.return_attempts >= 2:
                    self.reader.state = replace(self.reader.state, player_x=10)
            elif action.value == "up" and coordinate == (10, 14):
                self.reader.state = replace(
                    self.reader.state,
                    map_id=MapId.CELADON_MART_1F,
                    player_x=16,
                    player_y=7,
                )

    reader = Reader()
    final = _move_verified(
        Executor(reader),  # type: ignore[arg-type]
        reader,  # type: ignore[arg-type]
        ("up",),
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        "Celadon Ice Beam Mart approach",
    )

    assert (final.map_id, final.player_x, final.player_y) == (
        MapId.CELADON_MART_1F,
        16,
        7,
    )


def test_mart_2f_ascent_yield_retries_when_customer_blocks_return() -> None:
    blocked = replace(
        _terminal(),
        map_id=MapId.CELADON_MART_2F,
        player_x=14,
        player_y=5,
    )

    class Reader:
        state = blocked

        def read(self) -> RawGameState:
            return self.state

    class Executor:
        return_attempts = 0

        def __init__(self, reader: Reader) -> None:
            self.reader = reader

        def execute(self, action: object) -> None:
            assert isinstance(action, MacroAction)
            coordinate = (self.reader.state.player_x, self.reader.state.player_y)
            if action.kind is not MacroActionKind.MOVE:
                return
            if action.value == "left" and coordinate == (14, 5):
                self.reader.state = replace(self.reader.state, player_x=13)
            elif action.value == "right" and coordinate == (13, 5):
                self.return_attempts += 1
                if self.return_attempts >= 2:
                    self.reader.state = replace(self.reader.state, player_x=14)
            elif action.value == "up" and coordinate == (14, 5):
                self.reader.state = replace(self.reader.state, player_y=4)

    reader = Reader()
    executor = Executor(reader)
    final = silph_module._yield_to_mart_2f_ascent_customer(
        executor,  # type: ignore[arg-type]
        reader,  # type: ignore[arg-type]
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
    )

    assert (final.player_x, final.player_y) == MART_2F_ASCENT_CUSTOMER_CLEAR_POSITION
    assert executor.return_attempts == 2


def test_ice_beam_roof_approach_yields_to_mart_5f_customer() -> None:
    blocked = replace(
        _terminal(),
        map_id=MapId.CELADON_MART_5F,
        player_x=15,
        player_y=2,
    )

    class Reader:
        state = blocked

        def read(self) -> RawGameState:
            return self.state

    class Executor:
        yielded = False

        def __init__(self, reader: Reader) -> None:
            self.reader = reader

        def execute(self, action: object) -> None:
            assert isinstance(action, MacroAction)
            if action.kind is not MacroActionKind.MOVE:
                return
            coordinate = (self.reader.state.player_x, self.reader.state.player_y)
            if action.value == "down" and coordinate == (15, 2):
                self.reader.state = replace(self.reader.state, player_y=3)
                self.yielded = True
            elif action.value == "up" and coordinate == (15, 3):
                self.reader.state = replace(self.reader.state, player_y=2)
            elif action.value == "left" and coordinate == (15, 2) and self.yielded:
                self.reader.state = replace(self.reader.state, player_x=14)

    reader = Reader()
    final = _move_verified(
        Executor(reader),  # type: ignore[arg-type]
        reader,  # type: ignore[arg-type]
        ("left",),
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        "Celadon Ice Beam roof approach",
    )

    assert (final.map_id, final.player_x, final.player_y) == (
        MapId.CELADON_MART_5F,
        14,
        2,
    )


def test_silph_verified_movement_yields_to_mart_5f_customer_on_return() -> None:
    blocked = replace(
        _terminal(),
        map_id=MapId.CELADON_MART_5F,
        player_x=13,
        player_y=2,
    )

    class Reader:
        state = blocked

        def read(self) -> RawGameState:
            return self.state

    class Executor:
        yield_attempts = 0
        yielded_once = False

        def __init__(self, reader: Reader) -> None:
            self.reader = reader

        def execute(self, action: object) -> None:
            assert isinstance(action, MacroAction)
            if action.kind is not MacroActionKind.MOVE:
                return
            coordinate = (self.reader.state.player_x, self.reader.state.player_y)
            if action.value == "left" and coordinate == (13, 2):
                self.yield_attempts += 1
                if self.yield_attempts >= 2:
                    self.reader.state = replace(self.reader.state, player_x=12)
                    self.yielded_once = True
            elif action.value == "right" and coordinate == (12, 2):
                self.reader.state = replace(self.reader.state, player_x=13)
            elif action.value == "right" and coordinate == (13, 2) and self.yielded_once:
                self.reader.state = replace(self.reader.state, player_x=14)

    reader = Reader()
    executor = Executor(reader)

    final = _move_verified(
        executor,  # type: ignore[arg-type]
        reader,  # type: ignore[arg-type]
        ("right",),
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        "X Special clerk return",
    )

    assert (final.map_id, final.player_x, final.player_y) == (
        MapId.CELADON_MART_5F,
        14,
        2,
    )
    assert executor.yield_attempts == 2


def test_silph_verified_movement_yields_to_celadon_return_pedestrian() -> None:
    blocked = replace(
        _terminal(),
        map_id=MapId.CELADON_CITY,
        player_x=13,
        player_y=14,
    )

    class Reader:
        state = blocked

        def read(self) -> RawGameState:
            return self.state

    class Executor:
        yielded_once = False

        def __init__(self, reader: Reader) -> None:
            self.reader = reader

        def execute(self, action: object) -> None:
            assert isinstance(action, MacroAction)
            if action.kind is not MacroActionKind.MOVE:
                return
            coordinate = (self.reader.state.player_x, self.reader.state.player_y)
            if action.value == "left" and coordinate == (13, 14):
                self.reader.state = replace(self.reader.state, player_x=12)
                self.yielded_once = True
            elif action.value == "right" and coordinate == (12, 14):
                self.reader.state = replace(self.reader.state, player_x=13)
            elif action.value == "right" and coordinate == (13, 14) and self.yielded_once:
                self.reader.state = replace(self.reader.state, player_x=14)

    reader = Reader()
    final = _move_verified(
        Executor(reader),  # type: ignore[arg-type]
        reader,  # type: ignore[arg-type]
        ("right",),
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        "X Special city return staging",
    )

    assert (final.map_id, final.player_x, final.player_y) == (
        MapId.CELADON_CITY,
        14,
        14,
    )


def test_silph_elevator_entry_retries_a_swallowed_doorway_input() -> None:
    hallway = replace(_terminal(), map_id=MapId.SILPH_CO_3F, player_x=20, player_y=1)
    elevator = replace(
        hallway,
        map_id=MapId.SILPH_CO_ELEVATOR,
        player_x=1,
        player_y=3,
    )
    states = iter((hallway, hallway, hallway, hallway, elevator))

    class Reader:
        def read(self) -> RawGameState:
            return next(states)

    class Executor:
        def execute(self, _action: object) -> None:
            return None

    final = _enter_silph_elevator(
        Executor(),  # type: ignore[arg-type]
        Reader(),  # type: ignore[arg-type]
        replace(DEFAULT_SILPH_TIMING, movement_frames=1),
        "test elevator",
    )

    assert final.map_id == MapId.SILPH_CO_ELEVATOR


def test_silph_clerk_approach_uses_verified_steps() -> None:
    source = getsource(run_silph_chapter)

    assert (
        '_move_verified(actions, reader, MART_TO_CLERK, timing, "Saffron clerk approach")' in source
    )


def test_x_special_city_return_uses_verified_steps() -> None:
    source = getsource(_acquire_silph_x_special)

    assert '"X Special Route 7 city return"' in source
    assert '("up",) * 2 + ("right",) * 36' in source


def test_silph_first_floor_routes_delegate_the_doorway_step() -> None:
    assert SILPH_1F_TO_ELEVATOR[-1] == "right"
    navigation = getsource(run_silph_chapter) + getsource(silph_module._approach_first_silph_battle)
    assert navigation.count("_enter_silph_elevator(") >= 3
    assert "_approach_first_silph_battle(" in getsource(run_silph_chapter)
    assert "Silph 1F elevator corridor" in navigation
    assert "return Silph 1F elevator corridor" in getsource(_return_center_to_seventh)


def test_silph_city_entry_uses_collision_aware_navigation() -> None:
    assert SILPH_ENTRANCE_APPROACH == (18, 22)
    source = getsource(_enter_silph_from_city)
    assert "_navigate_saffron_coordinate" in source
    assert "MapId.SILPH_CO_1F" in source


def test_silph_saffron_planner_detours_around_discovered_npc() -> None:
    direct = _plan_saffron_center_approach((25, 12))
    assert len(direct) == 34
    assert direct[0] == "left"

    blocked = frozenset({(20, 12)})
    detour = _plan_saffron_center_approach((25, 12), blocked)
    coordinate = (25, 12)
    deltas = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
    visited = {coordinate}
    for direction in detour:
        dx, dy = deltas[direction]
        coordinate = (coordinate[0] + dx, coordinate[1] + dy)
        visited.add(coordinate)

    assert coordinate == SAFFRON_CENTER_APPROACH
    assert blocked.isdisjoint(visited)


def test_silph_saffron_planner_supports_gym_target() -> None:
    route = _plan_saffron_route((9, 30), (34, 4), frozenset({(18, 30)}))
    coordinate = (9, 30)
    deltas = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
    visited = {coordinate}
    for direction in route:
        dx, dy = deltas[direction]
        coordinate = (coordinate[0] + dx, coordinate[1] + dy)
        visited.add(coordinate)

    assert coordinate == (34, 4)
    assert SAFFRON_WARP_COORDINATES.isdisjoint(visited)


def test_route_7_return_uses_reversible_lower_corridor() -> None:
    coordinate = (0, 3)
    deltas = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}
    visited = {coordinate}
    for direction in ROUTE_7_CONNECTION_TO_GATE:
        dx, dy = deltas[direction]
        coordinate = coordinate[0] + dx, coordinate[1] + dy
        visited.add(coordinate)

    assert coordinate == (11, 10)
    assert (9, 3) not in visited
    assert (4, 8) in visited


def test_silph_rival_policy_uses_live_disable_and_pp() -> None:
    surf_disabled = replace(
        _terminal(),
        enemy_species_id=0x10,
        first_party_pp=(15, 15, 10, 15),
        player_disabled_move_slot=4,
        player_disable_turns=3,
    )
    assert _silph_rival_move_slot(surf_disabled) == 2

    ice_beam_disabled = replace(
        surf_disabled,
        enemy_species_id=154,
        player_disabled_move_slot=3,
    )
    assert _silph_rival_move_slot(ice_beam_disabled) == 4

    surf_empty = replace(
        surf_disabled,
        player_disabled_move_slot=0,
        player_disable_turns=0,
        first_party_pp=(15, 15, 10, 0),
    )
    assert _silph_rival_move_slot(surf_empty) == 2

    transformed_water_flying_matchup = replace(
        surf_disabled,
        enemy_species_id=22,
        player_disabled_move_slot=0,
        player_disable_turns=0,
    )
    assert _silph_rival_move_slot(transformed_water_flying_matchup) == 3

    healthy_reserve = replace(
        surf_disabled,
        active_party_index=3,
        active_party_pp=(0, 12, 8, 5),
    )
    assert _silph_rival_move_slot(healthy_reserve) == 2


def test_silph_fixed_policy_falls_back_from_live_disable() -> None:
    disabled = replace(
        _terminal(),
        battle_state=2,
        first_party_moves=(44, 39, 58, 57),
        first_party_pp=(15, 0, 10, 15),
        player_disabled_move_slot=4,
        player_disable_turns=3,
    )

    assert _silph_fixed_move_slot(disabled, preferred=4) == 1


def test_silph_fixed_policy_preserves_usable_preference() -> None:
    raw = replace(
        _terminal(),
        battle_state=2,
        first_party_moves=(44, 39, 58, 57),
        first_party_pp=(15, 0, 10, 15),
    )

    assert _silph_fixed_move_slot(raw, preferred=4) == 4


def test_roof_girl_interaction_retries_until_dialogue_opens() -> None:
    raw = replace(
        _terminal(),
        map_id=MapId.CELADON_MART_ROOF,
        player_x=4,
        player_y=5,
    )

    class Reader:
        readiness_calls = 0

        def read(self) -> RawGameState:
            return raw

        def read_input_readiness(self) -> object:
            self.readiness_calls += 1
            return SimpleNamespace(ready=self.readiness_calls == 1)

    class Emulator:
        def read_u8(self, address: int) -> int:
            return {
                ROOF_GIRL_X: 9,
                ROOF_GIRL_Y: 9,
                ROOF_NERD_X: 14,
                ROOF_NERD_Y: 8,
            }[address]

    class Executor:
        def __init__(self) -> None:
            self.actions: list[object] = []

        def execute(self, action: object) -> None:
            self.actions.append(action)

    executor = Executor()
    _interact_with_roof_girl(
        executor,  # type: ignore[arg-type]
        Reader(),  # type: ignore[arg-type]
        Emulator(),  # type: ignore[arg-type]
        replace(DEFAULT_SILPH_TIMING, movement_frames=1, menu_frames=1),
        reward_started=lambda: False,
    )

    interactions = sum(
        getattr(action, "kind", None) is MacroActionKind.INTERACT for action in executor.actions
    )
    assert interactions == 2


def test_roof_girl_interaction_accepts_reward_evidence_when_readiness_stays_true() -> None:
    raw = replace(
        _terminal(),
        map_id=MapId.CELADON_MART_ROOF,
        player_x=4,
        player_y=5,
    )

    class Reader:
        def read(self) -> RawGameState:
            return raw

        def read_input_readiness(self) -> object:
            return SimpleNamespace(ready=True)

    class Emulator:
        def read_u8(self, address: int) -> int:
            return {
                ROOF_GIRL_X: 9,
                ROOF_GIRL_Y: 9,
                ROOF_NERD_X: 14,
                ROOF_NERD_Y: 8,
            }[address]

    class Executor:
        def __init__(self) -> None:
            self.actions: list[object] = []

        def execute(self, action: object) -> None:
            self.actions.append(action)

    executor = Executor()

    def reward_started() -> bool:
        return (
            sum(
                getattr(action, "kind", None) is MacroActionKind.INTERACT
                for action in executor.actions
            )
            >= 3
        )

    _interact_with_roof_girl(
        executor,  # type: ignore[arg-type]
        Reader(),  # type: ignore[arg-type]
        Emulator(),  # type: ignore[arg-type]
        replace(DEFAULT_SILPH_TIMING, movement_frames=1, menu_frames=1),
        reward_started=reward_started,
    )

    assert reward_started()


def test_silph_report_proves_required_story_and_terminal() -> None:
    report = _report()
    assert report.passed
    assert report.public_dict()["supply"] == {
        "hyper_potions_bought": 7,
        "hyper_potions_carried_in": 0,
        "x_special_carried_in": 0,
        "x_accuracy_carried_in": 0,
        "used_by_rival_policy": 0,
        "x_special_used_by_rival_policy": 1,
        "x_special_used_by_giovanni_policy": 1,
        "remaining": 7,
        "max_repel_carried_in": 0,
        "max_repel_bought": 0,
        "max_repel_remaining": 0,
    }
    assert THIRD_FLOOR_GUARD == (
        "down",
        "down",
        "down",
        "down",
        "down",
        "left",
        "left",
        "down",
    )


def test_silph_report_accepts_the_pre_erika_ice_beam_upgrade() -> None:
    report = replace(
        _report(),
        money_after=28_646,
        tm13_preinstalled=True,
        tm13_transfer_before_event=False,
    )

    assert report.passed
    assert report.public_dict()["ice_beam_upgrade"]["preinstalled_before_silph"] is True


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("rival_potions_used", 2),
        ("giovanni_x_special_used", 0),
        ("hyper_potions_remaining", 4),
        ("max_repel_remaining", 1),
        ("route_items_archived", False),
        ("tm13_event", False),
        ("tm13_transfer_before_event", False),
        ("other_roof_rewards_untouched", False),
        ("fresh_water_after_reward", 1),
        ("tm13_after_teaching", 1),
        ("card_key_quantity", 0),
        ("master_ball_quantity", 0),
        ("lapras_flag_after", 0x0F),
        ("controller_released", False),
    ),
)
def test_silph_report_rejects_missing_evidence(
    field_name: str,
    value: object,
) -> None:
    assert not replace(_report(), **{field_name: value}).passed


def test_ice_beam_errand_verifies_each_city_step_and_door_transition() -> None:
    source = getsource(acquire_and_teach_ice_beam_from_celadon_center)

    assert '"Celadon Ice Beam Mart approach"' in source
    assert '"Celadon Ice Beam Center return"' in source
    assert source.count("_move_verified(") >= 2


@pytest.mark.parametrize("missed_steps", [0, 1, 3])
def test_third_floor_door_waits_for_an_observed_step(missed_steps: int) -> None:
    timing = replace(silph_module.DEFAULT_SILPH_TIMING, movement_retries=3)
    raw = replace(_terminal(), map_id=MapId.SILPH_CO_3F, player_x=18, player_y=7)
    moves = []
    door_open = False

    def execute(action: MacroAction) -> None:
        nonlocal raw, door_open
        if action.kind is MacroActionKind.MOVE:
            moves.append(action.value)
            if action.value == "down" and len(moves) > missed_steps:
                raw = replace(raw, player_y=8)
        if action.kind is MacroActionKind.INTERACT:
            assert (raw.player_x, raw.player_y, moves[-1]) == (18, 8, "left")
            door_open = True

    def read_event_byte(address: int) -> int:
        flag = int(EventFlag.SILPH_CO_3_UNLOCKED_DOOR_2)
        assert address == int(silph_module.RamAddress.EVENT_FLAGS) + flag // 8
        return (1 << (flag % 8)) if door_open else 0

    reader = SimpleNamespace(read=lambda: raw)
    actions = SimpleNamespace(execute=execute)
    emulator = SimpleNamespace(read_u8=read_event_byte)
    if missed_steps == timing.movement_retries:
        with pytest.raises(SilphChapterError, match="door approach blocked"):
            silph_module._open_third_floor_door(actions, reader, emulator, timing)
        assert moves == ["down"] * timing.movement_retries
        assert not door_open
    else:
        silph_module._open_third_floor_door(actions, reader, emulator, timing)
        assert moves == ["down"] * (missed_steps + 1) + ["left"]
        assert door_open
