# -*- coding: utf-8 -*-
"""
Лабораторная работа №4
Пошаговое управление инвестиционным портфелем.

Критерий принятия решений в условиях неопределенности - МАКСИМИН ВАЛЬДА:
максимизируется гарантированный (наихудший по рыночным сценариям) конечный
капитал.

Метод - динамическое программирование (обратная индукция Беллмана).
Для данных варианта на каждом этапе существует сценарий, компонентно
доминируемый остальными (негативный), поэтому худший переход любого
управления известен заранее. Это позволяет:
  * на последнем этапе использовать аналитическое правило оптимальных сделок
    (пороги 1 - c и 1 + c по худшему множителю актива);
  * на втором этапе отбросить покупки (лемма о невыгодности покупок по
    худшей цепочке множителей);
  * на первом этапе выполнить полный перебор допустимых управлений.
Защитные проверки (guard) включают общий перебор, если свойства данных
не выполняются, поэтому программа корректна и для других наборов данных.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from math import floor
from typing import Iterator, NamedTuple, Optional

TOL = 1e-9          # допуск для сравнения дробных величин
TIE_TOL = 1e-7      # допуск для фиксации равенства оптимумов


class State(NamedTuple):
    """Состояние портфеля: стоимости ЦБ1, ЦБ2, депозита и свободные деньги."""
    cb1: float
    cb2: float
    deposit: float
    cash: float

    def total(self) -> float:
        return self.cb1 + self.cb2 + self.deposit + self.cash


@dataclass(frozen=True)
class Asset:
    """Параметры одного актива."""
    title: str       # название
    lot: float       # размер пакета (д.е.)
    fee: float       # комиссия (доля от суммы сделки)
    floor: float     # минимальный допустимый остаток (д.е.)

    def buy_cost(self, packets: int) -> float:
        return packets * self.lot * (1.0 + self.fee)

    def sell_revenue(self, packets: int) -> float:
        return packets * self.lot * (1.0 - self.fee)


@dataclass(frozen=True)
class Branch:
    """Один рыночный сценарий этапа."""
    label: str
    prob: float
    factors: tuple[float, float, float]


@dataclass(frozen=True)
class Stage:
    branches: tuple[Branch, ...]


# ---------------------------------------------------------------------------
# Исходные данные варианта
# ---------------------------------------------------------------------------

ASSETS = (
    Asset("ЦБ1", lot=25.0, fee=0.04, floor=30.0),
    Asset("ЦБ2", lot=200.0, fee=0.07, floor=150.0),
    Asset("Депозит", lot=100.0, fee=0.05, floor=100.0),
)

START = State(cb1=100.0, cb2=800.0, deposit=400.0, cash=600.0)

STAGES = (
    Stage((
        Branch("Благопр.", 0.60, (1.20, 1.10, 1.07)),
        Branch("Нейтр.",   0.30, (1.05, 1.02, 1.03)),
        Branch("Негатив.", 0.10, (0.80, 0.95, 1.00)),
    )),
    Stage((
        Branch("Благопр.", 0.30, (1.40, 1.15, 1.01)),
        Branch("Нейтр.",   0.20, (1.05, 1.00, 1.00)),
        Branch("Негатив.", 0.50, (0.60, 0.90, 1.00)),
    )),
    Stage((
        Branch("Благопр.", 0.40, (1.15, 1.12, 1.05)),
        Branch("Нейтр.",   0.40, (1.05, 1.01, 1.01)),
        Branch("Негатив.", 0.20, (0.70, 0.94, 1.00)),
    )),
)


def fmt_state(s: State) -> str:
    return f"({s.cb1:.2f}; {s.cb2:.2f}; {s.deposit:.2f}; {s.cash:.2f})"


# ---------------------------------------------------------------------------
# Оптимизатор по критерию Вальда
# ---------------------------------------------------------------------------

class WaldOptimizer:
    """Обратная индукция Беллмана для максиминного критерия."""

    def __init__(self, assets=ASSETS, stages=STAGES, start=START, tol=TOL):
        self.assets = assets
        self.stages = stages
        self.start = start
        self.tol = tol
        self.check_data()
        # худший сценарий каждого этапа (None - если доминируемой ветви нет,
        # тогда минимум берется по всем ветвям этапа)
        self.worst: list[Optional[Branch]] = [self._worst_branch(st) for st in stages]
        # статистика вычислений
        self.states_seen = 0
        self.trades_seen = 0

    # ------------------------- проверка данных -------------------------

    def check_data(self) -> None:
        a = self.assets
        if len(a) != 3:
            raise ValueError("Модель предполагает ровно три актива")
        if any(x.lot <= 0 for x in a):
            raise ValueError("Размер пакета каждого актива должен быть > 0")
        if any(not 0.0 <= x.fee < 1.0 for x in a):
            raise ValueError("Комиссия каждого актива должна лежать в [0, 1)")
        if any(x.floor < 0 for x in a):
            raise ValueError("Минимальные остатки не могут быть отрицательными")
        if min(self.start) < 0:
            raise ValueError("Начальные суммы не могут быть отрицательными")
        if len(self.stages) != 3:
            raise ValueError("Горизонт планирования - ровно три этапа")
        for k, st in enumerate(self.stages, start=1):
            if abs(sum(b.prob for b in st.branches) - 1.0) > 1e-9:
                raise ValueError(f"Этап {k}: сумма вероятностей ветвей не равна 1")
            for b in st.branches:
                if b.prob < 0 or len(b.factors) != 3 or any(f <= 0 for f in b.factors):
                    raise ValueError(f"Этап {k}: некорректная ветвь {b.label!r}")

    # ------------------------- служебные методы -------------------------

    @staticmethod
    def _worst_branch(stage: Stage) -> Optional[Branch]:
        """Возвращает ветвь, компонентно не хуже которой нет (все множители
        минимальны одновременно). Если такой ветви нет - None."""
        for cand in stage.branches:
            if all(
                all(cf <= of + TOL for cf, of in zip(cand.factors, other.factors))
                for other in stage.branches
            ):
                return cand
        return None

    def sell_limit(self, state: State, idx: int) -> int:
        """Сколько пакетов актива idx можно продать, не нарушив минимум."""
        amount = state[idx]
        a = self.assets[idx]
        return max(0, floor((amount - a.floor + self.tol) / a.lot))

    def shift(self, state: State, action: tuple[int, int, int]) -> State:
        """Применяет сделку: пересчитывает стоимости активов и деньги."""
        amounts = [state[i] + action[i] * self.assets[i].lot for i in range(3)]
        cash = state.cash
        for i, n in enumerate(action):
            if n > 0:
                cash -= self.assets[i].buy_cost(n)
            elif n < 0:
                cash += self.assets[i].sell_revenue(-n)
        return State(*(round(v, 10) for v in (*amounts, cash)))

    @staticmethod
    def branch(state: State, factors: tuple[float, float, float]) -> State:
        """Применяет рыночный сценарий к состоянию после сделок."""
        return State(
            round(state.cb1 * factors[0], 10),
            round(state.cb2 * factors[1], 10),
            round(state.deposit * factors[2], 10),
            state.cash,
        )

    def trade_options(
        self, state: State, allow_buy: bool = True
    ) -> Iterator[tuple[tuple[int, int, int], State]]:
        """Генерирует все допустимые управления (u, состояние после сделки).

        allow_buy=False используется на этапе 2, когда доказана лемма о
        невыгодности покупок (остаются продажи и бездействие).
        """
        limits = [self.sell_limit(state, i) for i in range(3)]
        # верхняя оценка свободных денег с учетом возможных продаж
        proceeds_cap = sum(
            self.assets[i].sell_revenue(limits[i]) for i in range(3)
        )
        ranges = []
        for i in range(3):
            if allow_buy:
                cap = state.cash + proceeds_cap
                max_buy = max(0, floor((cap + self.tol) / (self.assets[i].lot * (1.0 + self.assets[i].fee))))
            else:
                max_buy = 0
            ranges.append(range(-limits[i], max_buy + 1))

        for u1 in ranges[0]:
            for u2 in ranges[1]:
                for u3 in ranges[2]:
                    action = (u1, u2, u3)
                    traded = self.shift(state, action)
                    if traded.cash < -self.tol:
                        continue  # кредит запрещен
                    if any(
                        action[i] < 0 and traded[i] < self.assets[i].floor - self.tol
                        for i in range(3)
                    ):
                        continue  # минимум проверяется при продаже
                    self.trades_seen += 1
                    yield action, traded

    # ------------------------- функция Беллмана -------------------------

    def terminal_value(self, state: State) -> tuple[float, list[tuple[tuple[int, int, int], State]]]:
        """V3: оптимум последнего этапа.

        Если ни один актив не находится в "зоне покупки" (худший множитель
        не превышает 1 + fee), покупки заведомо невыгодны, решения по активам
        разделяются, и оптимум выписывается аналитически: актив продается до
        минимума, если его худший множитель ниже 1 - fee, иначе сохраняется.
        Иначе выполняется общий перебор допустимых сделок.
        """
        worst3 = self.worst[2]
        buy_zone = any(
            (worst3.factors[i] if worst3 else min(b.factors[i] for b in self.stages[2].branches))
            > 1.0 + self.assets[i].fee + self.tol
            for i in range(3)
        )

        if not buy_zone and worst3 is not None:
            action = tuple(
                -self.sell_limit(state, i)
                if worst3.factors[i] < 1.0 - self.assets[i].fee - self.tol
                else 0
                for i in range(3)
            )
            traded = self.shift(state, action)
            nxt = self.branch(traded, worst3.factors)
            return nxt.total(), [(action, traded)]

        # общий перебор (резервный путь и контрольные проверки)
        best, winners = float("-inf"), []
        for action, traded in self.trade_options(state):
            if worst3 is not None:
                val = self.branch(traded, worst3.factors).total()
            else:
                val = min(
                    self.branch(traded, b.factors).total()
                    for b in self.stages[2].branches
                )
            if val > best + self.tol:
                best, winners = val, [(action, traded)]
            elif abs(val - best) <= TIE_TOL:
                winners.append((action, traded))
        if not winners:
            raise ValueError(f"Нет допустимых управлений на этапе 3: {state}")
        return best, winners

    def _purchases_dominated_stage2(self) -> bool:
        """Лемма: покупка на этапе 2 невыгодна, если для каждого актива
        худшая цепочка "купить -> пережить этап 2 -> лучший исход этапа 3"
        строго дешевле цены покупки с комиссией."""
        w2, w3 = self.worst[1], self.worst[2]
        if w2 is None or w3 is None:
            return False
        for i in range(3):
            keep3 = w3.factors[i]                       # держать на этапе 3
            sell3 = 1.0 - self.assets[i].fee            # продать на этапе 3
            best_after = max(keep3, sell3)              # лучшее на этапе 3 (за единицу)
            chain = w2.factors[i] * best_after          # худшая цепочка за единицу
            if chain >= 1.0 + self.assets[i].fee - self.tol:
                return False
        return True

    def value(self, stage: int, state: State) -> tuple[float, list[tuple[tuple[int, int, int], State]]]:
        """Vk(state): максимальный гарантированный капитал с этапа stage (0..2)."""
        self.states_seen += 1
        if stage == 2:
            return self.terminal_value(state)

        worst = self.worst[stage]
        allow_buy = True
        if stage == 1 and self._purchases_dominated_stage2():
            allow_buy = False  # лемма о невыгодности покупок на этапе 2

        best, winners = float("-inf"), []
        for action, traded in self.trade_options(state, allow_buy=allow_buy):
            if worst is not None:
                nxt = self.branch(traded, worst.factors)
                val, _ = self.value(stage + 1, nxt)
            else:
                val = min(
                    self.value(stage + 1, self.branch(traded, b.factors))[0]
                    for b in self.stages[stage].branches
                )
            if val > best + self.tol:
                best, winners = val, [(action, traded)]
            elif abs(val - best) <= TIE_TOL:
                winners.append((action, traded))
        if not winners:
            raise ValueError(f"Нет допустимых управлений на этапе {stage + 1}: {state}")
        return best, winners

    def optimize(self) -> tuple[float, list[tuple[tuple[int, int, int], State]]]:
        """Полный расчет: V1(s1) и все оптимальные управления первого этапа."""
        return self.value(0, self.start)

    # ------------------------- восстановление стратегии -------------------------

    def best_action(self, stage: int, state: State) -> tuple[tuple[int, int, int], State]:
        """Первое из оптимальных управлений в заданном состоянии."""
        _, winners = self.value(stage, state)
        return winners[0]

    def policy_rows(self) -> list[dict]:
        """Таблица стратегии по всем достижимым ветвям (для печати и отчета)."""
        rows: list[dict] = []

        def walk(stage: int, state: State, path: str) -> None:
            if stage == 3:
                return
            action, traded = self.best_action(stage, state)
            rows.append({
                "stage": stage + 1,
                "path": path or "-",
                "state": state,
                "action": action,
                "traded": traded,
            })
            for br in self.stages[stage].branches:
                walk(stage + 1, self.branch(traded, br.factors), br.label)

        walk(0, self.start, "")
        return rows

    def worst_track(self) -> list[dict]:
        """Детализация наихудшей траектории (проверка гарантии)."""
        track = []
        state = self.start
        for k in range(3):
            action, traded = self.best_action(k, state)
            fee_sum = sum(
                abs(action[i]) * self.assets[i].lot * self.assets[i].fee
                for i in range(3)
            )
            state = self.branch(traded, self.worst[k].factors)
            track.append({
                "stage": k + 1, "action": action, "fee": fee_sum,
                "traded": traded, "after": state,
            })
        return track

    # ------------------------- замер ресурсов -------------------------

    def measure(self) -> tuple[float, float, float]:
        """Повторный прогон с замером времени и пиковой памяти."""
        self.states_seen = 0
        self.trades_seen = 0
        tracemalloc.start()
        t0 = time.perf_counter()
        val, _ = self.optimize()
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return val, elapsed, peak / (1024 * 1024)


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------

def main() -> None:
    opt = WaldOptimizer()

    print("=" * 74)
    print("Лабораторная работа №4. Управление портфелем. Критерий Вальда (максимин)")
    print("=" * 74)

    print("\nПроверка исходных данных: OK")
    for k, br in enumerate(opt.worst, start=1):
        if br is not None:
            print(f"  Этап {k}: доминируемая (худшая) ветвь - {br.label}, "
                  f"множители {br.factors}")
        else:
            print(f"  Этап {k}: доминируемой ветви нет, минимум по всем ветвям")
    lemma = opt._purchases_dominated_stage2()
    print(f"  Лемма о невыгодности покупок на этапе 2: "
          f"{'выполнена (покупки отброшены)' if lemma else 'не выполнена (полный перебор)'}")

    start_capital = opt.start.total()
    value, t_sec, peak_mb = opt.measure()
    best_value, winners = opt.optimize()

    print("\n" + "=" * 74)
    print("Результаты оптимизации")
    print("=" * 74)
    print(f"Начальный капитал:                    {start_capital:.2f} д.е.")
    print(f"Оптимальное управление 1-го этапа:    {winners[0][0]}")
    print(f"Число оптимальных управлений этапа 1: {len(winners)}")
    print(f"Гарантированный конечный капитал:     {best_value:.6f} д.е.")
    print(f"Гарантированный доход:                {best_value - start_capital:.6f} д.е.")

    print("\nТаблица оптимальной стратегии (все достижимые состояния):")
    print(f"{'Этап':<5} | {'Ветвь':<10} | {'Состояние (ЦБ1; ЦБ2; Деп; Деньги)':<38} | "
          f"{'Действие':<12} | {'После сделки':<38}")
    print("-" * 115)
    for row in opt.policy_rows():
        print(f"{row['stage']:<5} | {row['path']:<10} | {fmt_state(row['state']):<38} | "
              f"{str(row['action']):<12} | {fmt_state(row['traded']):<38}")
    print("-" * 115)

    # промежуточные значения для сверки с ручным расчетом
    print("\nПромежуточные значения функции Беллмана в состояниях дерева:")
    seen2, seen3 = set(), set()
    for row in opt.policy_rows():
        if row["stage"] == 2 and row["state"] not in seen2:
            seen2.add(row["state"])
            v2, _ = opt.value(1, row["state"])
            print(f"  V2{fmt_state(row['state'])} = {v2:.6f}")
        if row["stage"] == 3 and row["state"] not in seen3:
            seen3.add(row["state"])
            v3, _ = opt.value(2, row["state"])
            print(f"  V3{fmt_state(row['state'])} = {v3:.6f}")

    print("\nПроверка гарантии: наихудшая траектория стратегии")
    total_fee = 0.0
    for step in opt.worst_track():
        total_fee += step["fee"]
        print(f"  Этап {step['stage']}: u = {step['action']}, комиссия {step['fee']:.2f}, "
              f"после сценария {fmt_state(step['after'])}")
    final_w = opt.worst_track()[-1]["after"].total()
    print(f"  Итого комиссии: {total_fee:.2f} д.е.")
    print(f"  Капитал на наихудшей траектории: {final_w:.6f} д.е. "
          f"(совпадает с V1: {abs(final_w - best_value) < 1e-6})")

    print("\n" + "=" * 74)
    print(f"Время расчета:        {t_sec:.4f} с")
    print(f"Пиковая память:       {peak_mb:.2f} МБ")
    print(f"Состояний рассчитано: {opt.states_seen}")
    print(f"Сделок проверено:     {opt.trades_seen}")
    print("=" * 74)


if __name__ == "__main__":
    main()
