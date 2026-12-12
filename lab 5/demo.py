"""Основной эксперимент и иллюстрации для README."""
import argparse

from run import METHODS, ROOT, measure, save_csv, series, summarize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from functions import get_function

LABELS = {"hybrid": "SA + NM", "sa": "SA", "nm": "Многостартовый NM"}


def boxplot(ax, groups, eps):
    """Единый масштаб ошибок для основного и самостоятельного экспериментов."""
    samples = [[np.log10(max(r["error"], 1e-12)) for r in rows if r["status"] == "ok"]
               for rows in groups.values()]
    ax.boxplot(samples)
    ax.set_xticks(range(1, len(groups) + 1), [LABELS[k] for k in groups])
    ax.axhline(np.log10(eps), color="tab:red", ls="--", label="Порог успеха")
    ax.set_ylabel("lg(max(e, 10⁻¹²))")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()


def search_stages(test, res, x, y, z):
    """Карта состояний и сечение через граничный минимум Eggholder."""
    fig, (area, profile) = plt.subplots(1, 2, figsize=(12, 6.5))
    fig.subplots_adjust(left=.07, right=.97, top=.88, bottom=.26, wspace=.28)
    fig.suptitle("Поиск минимума Eggholder при seed = 1", fontsize=16)
    area.set_title("Состояния цепочки и симплекса", loc="left")
    field = area.contourf(x, y, z, levels=24, cmap="cividis")
    colorbar = fig.add_axes([.105, .078, .32, .018])
    fig.colorbar(field, cax=colorbar, orientation="horizontal", label="Значение функции на карте")
    records = np.array([point for _, point in res["trajectory"]])
    area.plot(*records.T, lw=1.1, color="white", ls="--", label="Последовательные рекорды")
    for nfe, name, points in res["snapshots"]:
        if len(points) == 3:
            outline = points[[0, 1, 2, 0]]
            area.plot(*outline.T, color="#ffb05b", lw=1.7)
        px, py = points[0]
        area.scatter(px, py, s=28, c="#ffb05b", edgecolors="#29211a", zorder=4)
        # Подписи направлены внутрь карты, включая точки у левой и правой границ.
        side = 1 if px < 0 else -1
        vertical = -1 if py > .9 * test.bounds[1][1] else 1
        area.annotate(f"{name}\nNFE {nfe}", (px, py), xytext=(7 * side, 7 * vertical),
                      textcoords="offset points", ha="left" if side == 1 else "right",
                      va="bottom" if vertical == 1 else "top", fontsize=8,
                      bbox=dict(boxstyle="round,pad=.25", fc="white", ec="none", alpha=.92))
    area.scatter(*records[-1], marker="*", s=155, c="#cc3311", edgecolors="white",
                 zorder=5, clip_on=False, label="Итоговый рекорд")
    area.set(xlim=test.bounds[0], ylim=test.bounds[1], xlabel="x₁", ylabel="x₂", aspect="equal")
    area.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, fontsize=8,
                facecolor="#334359", labelcolor="white", framealpha=.95)

    edge, centre = test.x_star[0]
    section = np.linspace(centre - .4, centre + .4, 401)
    gap = np.array([test((edge, coord)) - test.f_star for coord in section])
    tolerance = test.eps * max(1.0, abs(test.f_star))
    profile.set_title(f"Сечение при x₁ = {edge:g}", loc="left")
    profile.plot(section, gap, color="#34495e", lw=1.9)
    profile.axhline(tolerance, color="#777777", ls="--", label="Порог успеха")
    profile.scatter(centre, 0, c="white", marker="D", s=55, edgecolors="#202930",
                    zorder=4, label="Эталон")
    # В сечение попадают только фактические рекорды на этой границе и в этом интервале.
    history = np.asarray(res["history"])
    hits = np.flatnonzero(history - test.f_star <= tolerance)
    first_hit = hits[0] + 1 if hits.size else None
    final_record = res["trajectory"][-1][0]
    for nfe, (px, py) in res["trajectory"]:
        if px != edge or not section[0] <= py <= section[-1]:
            continue
        label, marker, color = "Рекорд", "o", "#8172aa"
        if nfe == first_hit:
            label, marker, color = "Первый успех", "^", "#087e72"
        if nfe == final_record:
            label, marker, color = "Итоговый рекорд", "*", "#cc3311"
            if nfe == first_hit:
                label = "Первый успех и итоговый рекорд"
        profile.scatter(py, history[nfe - 1] - test.f_star, marker=marker, c=color,
                        s=105 if marker == "*" else 56, edgecolors="white", lw=.65,
                        zorder=5, label=f"{label}, NFE {nfe}")
    profile.set(xlim=(section[0], section[-1]), xlabel="Координата x₂ вдоль правой границы",
                ylabel="Превышение над эталоном, f − f*")
    profile.ticklabel_format(useOffset=False, axis="x")
    profile.grid(alpha=.18)
    profile.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, fontsize=8)
    return fig


def draw(test, res, groups, folder, sa_result=None):
    folder.mkdir(parents=True, exist_ok=True)
    u, v = (np.linspace(a, b, 401) for a, b in test.bounds)
    x, y = np.meshgrid(u, v)
    z = np.array([test(p) for p in zip(x.flat, y.flat)]).reshape(x.shape)

    def save(fig, name):
        fig.savefig(folder / name, dpi=170)
        plt.close(fig)

    fig = plt.figure(figsize=(9, 6), constrained_layout=True)
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x, y, z, cmap="viridis", rcount=150, ccount=150, linewidth=0)
    ax.set(xlabel="x₁", ylabel="x₂", zlabel="f", title=f"Поверхность {test.title}")
    save(fig, "surface.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, (nfe, name, pts) in zip(axes.flat, res["snapshots"]):
        cont = ax.contourf(x, y, z, levels=25, cmap="viridis")
        path = np.array([p for n, p in res["trajectory"] if n <= nfe])
        ax.plot(*path.T, lw=1.2, c="white", label="Рекорды")
        triangle = len(pts) == 3
        ax.scatter(*pts.T, s=28, c="orange", edgecolors="k", lw=.4, label="Симплекс" if triangle else "Точка")
        ax.scatter(*path[-1], marker="*", c="red", edgecolors="white", s=115, label="Рекорд", zorder=4)
        ax.scatter(*np.array(test.x_star).T, marker="D", s=48, facecolors="none", edgecolors="black",
                   label="Эталон", clip_on=False, zorder=5)
        ax.set(xlim=test.bounds[0], ylim=test.bounds[1], xlabel="x₁", ylabel="x₂", title=f"{name}, NFE={nfe}")
        ax.legend(loc="upper left", fontsize=7)
        if triangle or (name == "Конец поиска" and len(path) >= 2):
            zoom = ax.inset_axes([.06, .08, .39, .31])
            cloud = pts if triangle else path[-min(4, len(path)):]
            # Относительные координаты сохраняют различия близких точек читаемыми.
            offsets = cloud - cloud[-1]
            zoom.plot(*offsets.T, ".-", color="tab:orange" if triangle else "tab:red")
            if triangle:
                zoom.plot(*offsets[[0,-1]].T, color="tab:orange")
            zoom.set_title("Симплекс, смещения" if triangle else "Рекорды, смещения", fontsize=7)
            zoom.tick_params(labelsize=6)
            for coordinate in (zoom.xaxis, zoom.yaxis):
                coordinate.set_major_locator(MaxNLocator(2))
                coordinate.get_offset_text().set_fontsize(6)
            zoom.ticklabel_format(style="sci", scilimits=(-2, 3), useOffset=False)
    for unused in list(axes.flat)[len(res["snapshots"]):]:
        unused.set_visible(False)
    fig.colorbar(cont, ax=list(axes.flat), label="f(x₁, x₂)", shrink=.8)
    save(fig, "contour.png")
    if test.name == "eggholder":
        save(search_stages(test, res, x, y, z), "search_stages.png")

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    scale = max(1.0, abs(test.f_star))
    for result, label, style in ((res, "Гибрид SA + NM", "-"), (sa_result, "Базовый SA", "--")):
        if result is not None:
            error = (np.asarray(result["history"]) - test.f_star) / scale
            ax.semilogy(np.arange(1, len(error) + 1), np.maximum(error, 1e-12), style,
                        label=label, zorder=3)
    if scale != 1.0:
        gap_axis = ax.secondary_yaxis("right", functions=(lambda e: e * scale, lambda gap: gap / scale))
        gap_axis.set_ylabel("Абсолютная ошибка, f − f*")
    ax.axhline(test.eps, color="tab:red", ls="--", label="Порог успеха")
    seen = set()
    for nfe, event in res["switches"]:
        color = {"SA → NM":"tab:orange", "NM → SA":"tab:green", "Перезапуск SA":"gray"}[event]
        ax.axvline(nfe, color=color, alpha=.5, lw=.9, label=None if event in seen else event)
        seen.add(event)
    ax.set(xlabel="Число вычислений функции, NFE", ylabel="Нормированная ошибка",
           title=f"{test.title}, сходимость SA + NM, seed=1")
    ax.legend()
    ax.grid(alpha=.22)
    save(fig, "convergence.png")

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    boxplot(ax, groups, test.eps)
    ax.set_title(f"{test.title}, по {len(groups['hybrid'])} запусков")
    save(fig, "boxplot.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--func", default="eggholder")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--max-nfe", "--nfe", type=int, default=10_000)
    args = parser.parse_args()
    if args.runs < 30:
        parser.error("Для основного сравнения нужно минимум 30 запусков")
    test = get_function(args.func)
    groups, summary = {}, []
    for name in METHODS:
        rows = series(name, args.func, range(1, args.runs + 1), args.max_nfe)
        groups[name] = rows
        save_csv(f"{name}_{args.func}_runs.csv", rows)
        summary.append({"method":name, **summarize(rows)})
        print(name, summary[-1], flush=True)
    save_csv(f"comparison_{args.func}.csv", summary)
    _, res = measure("hybrid", args.func, 1, args.max_nfe)
    _, sa_result = measure("sa", args.func, 1, args.max_nfe)
    folder = ROOT / "img"
    draw(test, res, groups, folder if args.func == "eggholder" else folder / args.func, sa_result)


if __name__ == "__main__":
    main()
