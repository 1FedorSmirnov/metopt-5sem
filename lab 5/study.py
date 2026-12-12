"""Отдельные компоненты, чувствительность отжига и выбор шага гибрида."""
from run import ROOT, save_csv, series, summarize
from components import SA_DEFAULTS
from demo import boxplot
from functions import get_function
import matplotlib.pyplot as plt
import numpy as np

GRIDS = {"temperature_scale": [.02, .05, .1, .2, .5],
         "step_start": [.025, .05, .1, .2, .4],
         "temperature_ratio": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}
LABELS = {"temperature_scale":"Коэффициент температуры", "step_start":"Начальный шаг / ширина",
          "temperature_ratio":"Конечная / начальная температура"}


def compare_hybrid_steps():
    """Повторяет выбор начального шага на пилотных, контрольных и основных зёрнах."""
    records = []
    for stage, seeds in (("pilot", range(111, 123)), ("validation", range(201, 231)),
                         ("main", range(1, 31))):
        for step in (0.1, 0.4):
            rows = series("hybrid", "eggholder", seeds, params={"step_start": step})
            records.extend({"stage": stage, "step_start": step, **row} for row in rows)
    save_csv("hybrid_steps_eggholder.csv", records)


def main():
    seeds = range(1, 31)
    img = ROOT / "img"
    img.mkdir(exist_ok=True)
    groups, totals = {}, []
    for name in ("sa", "nm"):
        rows = series(name, "eggholder", seeds)
        groups[name] = rows
        save_csv(f"{name}_runs.csv", rows)
        totals.append({"method": name, **summarize(rows)})
    save_csv("components_summary.csv", totals)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    boxplot(ax, groups, get_function("eggholder").eps)
    ax.set_title("Самостоятельные компоненты на Eggholder")
    fig.savefig(img / "components.png", dpi=170)
    plt.close(fig)

    records, summary = [], []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for axis, (key, grid) in zip(axes, GRIDS.items()):
        rates = []
        for value in grid:
            rows = groups["sa"] if value == SA_DEFAULTS[key] else series(
                "sa", "eggholder", seeds, params={key: value})
            stats = summarize(rows)
            errors = [r["error"] for r in rows if r["status"] == "ok"]
            summary.append(dict(parameter=key, value=value, success_rate=stats["success_rate"],
                                completed=stats["completed"], median_f=stats["median"],
                                median_error=float(np.median(errors)) if errors else None))
            records.extend({"parameter":key, "value":value, **r} for r in rows)
            rates.append(stats["success_rate"])
            print(key, value, rates[-1], flush=True)
        axis.semilogx(grid, rates, "o-")
        axis.set(xlabel=LABELS[key], ylabel="Доля успехов", ylim=(-.05, 1.05))
        axis.grid(alpha=.3)
    fig.savefig(img / "sensitivity.png", dpi=170)
    plt.close(fig)
    save_csv("sensitivity_runs.csv", records)
    save_csv("sensitivity.csv", summary)
    compare_hybrid_steps()


if __name__ == "__main__":
    main()
