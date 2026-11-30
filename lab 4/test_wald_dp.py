# -*- coding: utf-8 -*-
"""
Контрольные тесты для wald_dp.py.

Запуск из папки проекта:  python -m pytest -v test_wald_dp.py

Покрытие:
  * свойство доминируемой (наихудшей) ветви для данных варианта;
  * предельные случаи продажи и минимальных остатков;
  * совпадение аналитической формы V3 с общим перебором (случайные состояния);
  * эквивалентность отсечения покупок на этапе 2 полному перебору;
  * сверка с числами ручного расчета из отчета;
  * независимый перебор минимаксного критерия на малом контрольном примере;
  * реакция валидатора на некорректные данные.
"""

from itertools import product
from math import floor, inf, isfinite

import pytest

from wald_dp import (
    ASSETS, STAGES, START, Asset, Branch, Stage, State, WaldOptimizer,
)


@pytest.fixture()
def opt():
    return WaldOptimizer()


# ---------------------------------------------------------------------------
# Свойства данных и валидатор
# ---------------------------------------------------------------------------

def test_worst_branch_is_negative_for_every_stage(opt):
    """В данных варианта на каждом этапе худшая ветвь - негативная."""
    assert [b.label for b in opt.worst] == ["Негатив."] * 3


def test_worst_branch_absent_when_no_dominance():
    """Если ни одна ветвь не доминирует остальные покомпонентно - None."""
    mixed = Stage((
        Branch("А", 0.5, (1.3, 0.9, 1.0)),
        Branch("Б", 0.5, (0.9, 1.3, 1.0)),
    ))
    assert WaldOptimizer._worst_branch(mixed) is None


def test_validator_accepts_variant_data(opt):
    opt.check_data()  # не должно быть исключения


@pytest.mark.parametrize("field,bad", [
    ("lot", (25.0, 0.0, 100.0)),      # нулевой пакет
    ("fee", (0.04, 1.2, 0.05)),       # комиссия вне [0, 1)
    ("floor", (30.0, -1.0, 100.0)),   # отрицательный минимум
])
def test_validator_rejects_bad_asset(field, bad):
    good = {"lot": (25.0, 200.0, 100.0),
            "fee": (0.04, 0.07, 0.05),
            "floor": (30.0, 150.0, 100.0)}
    good[field] = bad
    assets = tuple(
        Asset(t, good["lot"][i], good["fee"][i], good["floor"][i])
        for i, t in enumerate(("ЦБ1", "ЦБ2", "Депозит"))
    )
    with pytest.raises(ValueError):
        WaldOptimizer(assets=assets)


def test_validator_rejects_negative_start():
    with pytest.raises(ValueError):
        WaldOptimizer(start=State(100.0, 800.0, 400.0, -1.0))


def test_validator_rejects_probabilities_not_summing_to_one():
    stages = list(STAGES)
    stages[0] = Stage((
        Branch("Благопр.", 0.70, (1.20, 1.10, 1.07)),
        Branch("Нейтр.", 0.20, (1.05, 1.02, 1.03)),
        Branch("Негатив.", 0.05, (0.80, 0.95, 1.00)),
    ))
    with pytest.raises(ValueError):
        WaldOptimizer(stages=tuple(stages))


def test_validator_rejects_wrong_stage_count():
    with pytest.raises(ValueError):
        WaldOptimizer(stages=STAGES[:2])


# ---------------------------------------------------------------------------
# Допустимые управления
# ---------------------------------------------------------------------------

def test_empty_portfolio_allows_only_idle(opt):
    """Нулевой портфель: единственное допустимое управление - бездействие."""
    empty = State(0.0, 0.0, 0.0, 0.0)
    assert list(opt.trade_options(empty)) == [((0, 0, 0), empty)]


def test_assets_at_floor_cannot_be_sold(opt):
    """Активы на минимуме продавать нельзя, остальные - можно."""
    state = State(100.0, 150.0, 100.0, 600.0)
    options = list(opt.trade_options(state))
    assert options
    assert all(u[1] >= 0 and u[2] >= 0 for u, _ in options)
    assert any(u[0] < 0 for u, _ in options)


def test_sell_limit_respects_floor(opt):
    """Граница продажи: ровно на минимуме - 0 пакетов."""
    assert opt.sell_limit(State(55.0, 350.0, 100.0, 0.0), 0) == 1
    assert opt.sell_limit(State(54.99, 350.0, 100.0, 0.0), 0) == 0
    assert opt.sell_limit(State(30.0, 349.99, 100.0, 0.0), 1) == 0
    assert opt.sell_limit(State(30.0, 350.0, 100.0, 0.0), 1) == 1


def test_no_borrowing_after_trades(opt):
    """Ни одно допустимое управление не уводит деньги в минус."""
    state = State(100.0, 800.0, 400.0, 600.0)
    assert all(traded.cash >= -1e-9 for _, traded in opt.trade_options(state))


# ---------------------------------------------------------------------------
# Сверка аналитических форм с общим перебором
# ---------------------------------------------------------------------------

def _terminal_by_enumeration(opt, state):
    """V3 полным перебором без аналитического правила."""
    worst = opt.worst[2]
    best, winners = -inf, []
    for u, traded in opt.trade_options(state):
        val = opt.branch(traded, worst.factors).total()
        if val > best + 1e-9:
            best, winners = val, [(u, traded)]
        elif abs(val - best) <= 1e-7:
            winners.append((u, traded))
    return best, winners


def test_terminal_analytic_matches_enumeration(opt):
    """Аналитическая V3 совпадает с перебором на наборе состояний."""
    samples = [
        State(49.0, 253.0, 432.28, 1230.0),
        State(73.5, 234.6, 416.12, 1206.0),
        State(0.0, 150.0, 100.0, 0.0),
        State(675.0, 880.0, 428.0, 2.0),
        State(810.0, 880.0, 428.0, 746.0),
    ]
    for s in samples:
        v_closed, _ = opt.terminal_value(s)
        v_enum, _ = _terminal_by_enumeration(opt, s)
        assert v_closed == pytest.approx(v_enum, abs=1e-7)


def test_stage2_lemma_matches_full_enumeration(opt):
    """Отбрасывание покупок на этапе 2 не меняет оптимум."""
    assert opt._purchases_dominated_stage2()
    samples = [
        State(60.0, 220.0, 428.0, 1206.0),
        State(40.0, 190.0, 400.0, 1206.0),
        State(675.0, 800.0, 400.0, 2.0),
    ]
    for s in samples:
        # с отсечением (как в основном расчете)
        v_cut, w_cut = opt.value(1, s)
        # полный перебор покупок и продаж
        best, winners = -inf, []
        for u, traded in opt.trade_options(s, allow_buy=True):
            nxt = opt.branch(traded, opt.worst[1].factors)
            val, _ = opt.value(2, nxt)
            if val > best + 1e-9:
                best, winners = val, [(u, traded)]
            elif abs(val - best) <= 1e-7:
                winners.append((u, traded))
        assert v_cut == pytest.approx(best, abs=1e-7)
        assert {u for u, _ in w_cut} == {u for u, _ in winners}


# ---------------------------------------------------------------------------
# Сверка с ручным расчетом (числа из отчета)
# ---------------------------------------------------------------------------

def test_optimum_matches_manual_calculation(opt):
    """V1 и оптимальное управление первого этапа - как в ручном решении."""
    value, winners = opt.optimize()
    assert value == pytest.approx(1783.54, abs=1e-7)
    assert len(winners) == 1
    assert winners[0][0] == (-2, -3, 0)
    assert winners[0][1] == State(50.0, 200.0, 400.0, 1206.0)


@pytest.mark.parametrize("state,expected", [
    (State(60.0, 220.0, 428.0, 1206.0), 1858.82),
    (State(52.5, 204.0, 412.0, 1206.0), 1812.634),
    (State(40.0, 190.0, 400.0, 1206.0), 1783.54),
])
def test_stage2_values_match_manual(opt, state, expected):
    value, _ = opt.value(1, state)
    assert value == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("state,expected", [
    (State(49.0, 253.0, 432.28, 1230.0), 1934.4),
    (State(36.75, 220.0, 428.0, 1230.0), 1890.525),
    (State(21.0, 198.0, 428.0, 1230.0), 1858.82),
    (State(73.5, 234.6, 416.12, 1206.0), 1900.594),
    (State(31.5, 183.6, 412.0, 1206.0), 1812.634),
    (State(56.0, 218.5, 404.0, 1206.0), 1861.09),
    (State(42.0, 190.0, 400.0, 1206.0), 1814.0),
    (State(24.0, 171.0, 400.0, 1206.0), 1783.54),
])
def test_stage3_values_match_manual(opt, state, expected):
    value, _ = opt.value(2, state)
    assert value == pytest.approx(expected, abs=1e-7)


def test_worst_track_reaches_bellman_value(opt):
    """Капитал на наихудшей траектории совпадает с V1."""
    track = opt.worst_track()
    final = track[-1]["after"].total()
    value, _ = opt.optimize()
    assert final == pytest.approx(value, abs=1e-7)


# ---------------------------------------------------------------------------
# Вырожденные и граничные случаи (п. 8.3 методички)
# ---------------------------------------------------------------------------

def _flat_optimizer(fee=0.0):
    """Одинаковые нулевые комиссии и вырожденные сценарии (все множители 1)."""
    assets = tuple(Asset(t, l, fee, f) for t, l, f in
                   (("ЦБ1", 25.0, 30.0), ("ЦБ2", 200.0, 150.0), ("Депозит", 100.0, 100.0)))
    one = (Branch("Единств.", 1.0, (1.0, 1.0, 1.0)),)
    stages = (Stage(one), Stage(one), Stage(one))
    return WaldOptimizer(assets=assets, stages=stages,
                         start=State(100.0, 800.0, 400.0, 600.0))


def test_zero_returns_preserve_capital():
    """Нулевая доходность и нулевые комиссии: капитал не меняется."""
    o = _flat_optimizer(fee=0.0)
    value, winners = o.optimize()
    assert value == pytest.approx(1900.0, abs=1e-9)
    assert any(u == (0, 0, 0) for u, _ in winners)  # бездействие среди оптимумов


def test_multiple_optima_are_reported():
    """При нулевых комиссиях и нулевой доходности оптимум не единственный."""
    o = _flat_optimizer(fee=0.0)
    _, winners = o.optimize()
    assert len(winners) > 1


def test_buy_zone_triggers_enumeration_path():
    """Если худший множитель этапа 3 выше цены покупки - покупка выгодна."""
    assets = (Asset("ЦБ1", 4.0, 0.01, 0.0),
              Asset("ЦБ2", 16.0, 0.25, 0.0),
              Asset("Депозит", 16.0, 0.25, 0.0))
    grow = (Branch("Рост", 1.0, (1.5, 1.0, 1.0)),)
    flat = (Branch("Ровно", 1.0, (1.0, 1.0, 1.0)),)
    stages = (Stage(flat), Stage(flat), Stage(grow))
    o = WaldOptimizer(assets=assets, stages=stages, start=State(0.0, 0.0, 0.0, 10.1))
    value, winners = o.terminal_value(o.start)
    assert winners[0][0] == (2, 0, 0)          # купили 2 пакета по 4.04
    assert value == pytest.approx(14.02, abs=1e-9)


def test_bellman_returns_finite_value_and_actions(opt):
    value, winners = opt.optimize()
    assert isfinite(value)
    assert winners and all(len(u) == 3 and len(t) == 4 for u, t in winners)


# ---------------------------------------------------------------------------
# Независимая проверка полным перебором (п. 8.2 методички)
# ---------------------------------------------------------------------------

def minimax_brute(stage, state, lots, fees, floors, stages):
    """Минимаксный оптимум независимым полным перебором (без аналитики)."""
    if stage == len(stages):
        return sum(state), set()
    assets, cash = state[:3], state[3]
    bounds = [int(sum(state) // lot) for lot in lots]
    best, winners = -inf, set()
    for action in product(*(range(-b, b + 1) for b in bounds)):
        holdings = tuple(a + n * lot for a, n, lot in zip(assets, action, lots))
        if any(n < 0 and h < fl for n, h, fl in zip(action, holdings, floors)):
            continue
        balance = cash
        for n, lot, fee in zip(action, lots, fees):
            balance -= n * lot * (1 + fee) if n > 0 else n * lot * (1 - fee)
        if balance < 0:
            continue
        traded = (*holdings, balance)
        val = min(
            minimax_brute(stage + 1,
                          (*(h * f for h, f in zip(holdings, factors)), balance),
                          lots, fees, floors, stages)[0]
            for _, factors in stages[stage]
        )
        if val > best:
            best, winners = val, {action}
        elif val == best:
            winners.add(action)
    return best, winners


def test_matches_independent_minimax_search():
    """Малый контрольный пример: программа == независимый перебор == ручной счет.

    Пакеты (4, 16, 16), комиссии 25%, минимумы нулевые. Худшие цепочки
    множителей ЦБ1: этап 1 - 0.5, этап 2 - 0.5, этап 3 - 1.0.
    Продажа пакета дает 3 д.е. наличными на любом этапе.
    """
    lots, fees, floors = (4, 16, 16), (0.25,) * 3, (0,) * 3
    stages = (
        ((0.5, (2, 1, 1)), (0.5, (0.5, 1, 1))),
        ((1.0, (0.5, 1, 1)),),
        ((1.0, (1.0, 1, 1)),),
    )
    assets = tuple(Asset(t, lots[i], fees[i], floors[i])
                   for i, t in enumerate(("ЦБ1", "ЦБ2", "Депозит")))
    own_stages = tuple(
        Stage(tuple(Branch(f"В{j}", p, f) for j, (p, f) in enumerate(br)))
        for br in stages
    )
    o = WaldOptimizer(assets=assets, stages=own_stages, start=State(4.0, 0.0, 0.0, 0.0))

    # ручные ответы контрольного примера
    checks = [
        (0, State(4.0, 0.0, 0.0, 0.0), 3.0, {(-1, 0, 0)}),   # продать пакет сразу
        (0, State(16.0, 0.0, 0.0, 0.0), 12.0, {(-4, 0, 0)}), # продать все
        (1, State(8.0, 0.0, 0.0, 3.0), 9.0, {(-2, 0, 0)}),   # распродать на этапе 2
        (2, State(0.0, 0.0, 0.0, 7.0), 7.0, {(0, 0, 0)}),    # только деньги
        (2, State(1.0, 0.0, 0.0, 0.0), 1.0, {(0, 0, 0)}),    # продать нельзя
    ]
    for stage, state, expected_v, expected_u in checks:
        ref_v, ref_u = minimax_brute(stage, state, lots, fees, floors, stages)
        got_v, got_w = o.value(stage, state)
        assert (got_v, {u for u, _ in got_w}) == (ref_v, ref_u) == (expected_v, expected_u)
