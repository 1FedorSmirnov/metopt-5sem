# -*- coding: utf-8 -*-
"""
Дополнительное задание: полное дерево рыночных исходов найденной стратегии.

Строит дерево всех 27 траекторий (3 этапа x 3 сценария) для стратегии,
найденной по критерию Вальда, записывает его в файл wald_tree.txt и
вычисляет по конечным исходам:
  * ожидаемые конечный капитал, чистый доход и доходность;
  * вероятность убытка, минимальный и максимальный доход.

Для контраста приводятся те же показатели стратегии, оптимальной по
критерию Байеса (максимум ожидаемого капитала).
"""

from itertools import product

from wald_dp import START, WaldOptimizer, State, fmt_state

START_CAPITAL = START.total()
SHORT = {"Благопр.": "Блг", "Нейтр.": "Ней", "Негатив.": "Нег"}


def wald_policy(opt: WaldOptimizer, stage: int, state: State):
    """Действие найденной стратегии в произвольном достижимом состоянии."""
    action, _ = opt.best_action(stage, state)
    return action


def bayes_policy(opt: WaldOptimizer, stage: int, state: State):
    """Стратегия, оптимальная по критерию Байеса (справочно, для сравнения)."""
    if stage == 0:
        return (23, 0, 0)
    if stage == 1:
        return (-opt.sell_limit(state, 0), 0, 0)
    return (0, 0, 0)


def walk_outcomes(opt: WaldOptimizer, policy) -> list[dict]:
    """Прогон стратегии по всем 27 комбинациям сценариев."""
    rows = []
    for path in product(range(3), repeat=3):
        state, prob, fees = START, 1.0, 0.0
        actions, labels = [], []
        for k in range(3):
            branch = opt.stages[k].branches[path[k]]
            prob *= branch.prob
            action = policy(opt, k, state)
            fees += sum(
                abs(action[i]) * opt.assets[i].lot * opt.assets[i].fee
                for i in range(3)
            )
            actions.append(action)
            labels.append(SHORT[branch.label])
            state = opt.branch(opt.shift(state, action), branch.factors)
        capital = state.total()
        rows.append({
            "path": path,
            "labels": tuple(labels),
            "prob": prob,
            "actions": tuple(actions),
            "fees": fees,
            "capital": capital,
            "income": capital - START_CAPITAL,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    """Сводные показатели по конечным исходам."""
    exp_cap = sum(r["capital"] * r["prob"] for r in rows)
    exp_inc = exp_cap - START_CAPITAL
    return {
        "exp_capital": exp_cap,
        "exp_income": exp_inc,
        "exp_yield": 100.0 * exp_inc / START_CAPITAL,
        "loss_prob": sum(r["prob"] for r in rows if r["income"] < 0),
        "min_income": min(r["income"] for r in rows),
        "max_income": max(r["income"] for r in rows),
    }


def print_summary(title: str, stats: dict) -> None:
    print(f"\n{title}")
    print("-" * 56)
    print(f"  Ожидаемый конечный капитал: {stats['exp_capital']:>12.6f} д.е.")
    print(f"  Ожидаемый чистый доход:     {stats['exp_income']:>12.6f} д.е.")
    print(f"  Ожидаемая доходность:       {stats['exp_yield']:>12.4f} %")
    print(f"  Вероятность убытка:         {stats['loss_prob'] * 100:>12.2f} %")
    print(f"  Минимальный доход:          {stats['min_income']:>12.2f} д.е.")
    print(f"  Максимальный доход:         {stats['max_income']:>12.2f} д.е.")


def print_table(rows: list[dict]) -> None:
    """Таблица всех 27 исходов (по убыванию конечного капитала)."""
    print("\nДетализация 27 исходов (сортировка по капиталу):")
    head = (f"{'Э1':<4}{'Э2':<4}{'Э3':<4}| {'P':<6}| "
            f"{'Операции по этапам':<28}| {'Комис.':>7} | {'Капитал':>9} | "
            f"{'Доход':>9} | {'Дох-ть':>7}")
    print(head)
    print("-" * len(head) + "---")
    for r in sorted(rows, key=lambda x: -x["capital"]):
        acts = " -> ".join(str(a) for a in r["actions"])
        yield_pct = 100.0 * r["income"] / START_CAPITAL
        print(f"{r['labels'][0]:<4}{r['labels'][1]:<4}{r['labels'][2]:<4}| "
              f"{r['prob']:<6.3f}| {acts:<28}| {r['fees']:>7.2f} | "
              f"{r['capital']:>9.2f} | {r['income']:>+9.2f} | {yield_pct:>6.2f}%")


def save_tree(opt: WaldOptimizer, filename="wald_tree.txt") -> None:
    """Записывает полное дерево исходов найденной стратегии в текстовый файл."""
    lines = []

    def emit(text=""):
        lines.append(text)

    def recurse(stage: int, state: State, prefix: str, path_prob: float) -> None:
        if stage == 3:
            capital = state.total()
            income = capital - START_CAPITAL
            emit(f"{prefix}ИСХОД: W = {capital:.2f} д.е., доход = {income:+.2f} д.е., "
                 f"доходность = {100.0 * income / START_CAPITAL:+.2f} %, P пути = {path_prob:.3f}")
            return
        action, traded = opt.best_action(stage, state)
        emit(f"{prefix}Этап {stage + 1}: состояние {fmt_state(state)}")
        emit(f"{prefix}  сделка u{stage + 1} = {action} -> {fmt_state(traded)}")
        for idx, branch in enumerate(opt.stages[stage].branches):
            nxt = opt.branch(traded, branch.factors)
            last = idx == len(opt.stages[stage].branches) - 1
            arm = "└─" if last else "├─"
            emit(f"{prefix}  {arm} [{branch.label}, p = {branch.prob:.2f}, "
                 f"P пути = {path_prob * branch.prob:.3f}] -> {fmt_state(nxt)}")
            recurse(stage + 1, nxt, prefix + ("    " if last else "│   "),
                    path_prob * branch.prob)

    emit("ДЕРЕВО РЫНОЧНЫХ ИСХОДОВ СТРАТЕГИИ (критерий Вальда, максимин)")
    emit(f"Корень: s1 = {fmt_state(START)}, капитал {START_CAPITAL:.2f} д.е.")
    emit("")
    recurse(0, START, "", 1.0)
    with open(filename, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Дерево из {len(lines)} строк записано в файл {filename}")


def main() -> None:
    opt = WaldOptimizer()
    print("=" * 56)
    print("Дополнительное задание: дерево исходов стратегии Вальда")
    print("=" * 56)

    save_tree(opt)

    rows = walk_outcomes(opt, wald_policy)
    print_summary("Показатели стратегии Вальда по 27 исходам", summarize(rows))
    print_table(rows)

    rows_b = walk_outcomes(opt, bayes_policy)
    print_summary("Справочно: стратегия критерия Байеса по тем же исходам",
                  summarize(rows_b))


if __name__ == "__main__":
    main()
