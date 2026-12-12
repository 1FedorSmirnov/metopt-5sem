"""Вариант 6. Отжиг с уточнением Нелдера–Мида при застое и повторным нагревом."""

import numpy as np

from components import (Budget, NM_DEFAULTS, SA_DEFAULTS, annealing_step,
                        initialize_sa, local_search, settings)

DEFAULTS = {**SA_DEFAULTS, **NM_DEFAULTS, "step_start": 0.4, "stagnation": 150, "horizon": 600,
            "local_limit": 100, "local_share": 0.2}


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """Минимизирует переданную функцию на прямоугольнике с общим бюджетом.

    seed управляет всеми случайными решениями. Возвращаются глобальный рекорд,
    история, координаты для рисунков, события переключения и затраты каждого метода.
    """
    if constraints is not None and len(constraints):
        raise ValueError("Вариант 6 поддерживает прямоугольные границы")
    p = settings(DEFAULTS, params)
    b = Budget(f, bounds, max_nfe)
    rng = np.random.default_rng(seed)
    point, value, temperature = initialize_sa(b, rng, p)
    chain_point, chain_value = point.copy(), value
    k = stale = nm_nfe = uphill = restarts = 0
    quota = int(p["local_share"] * b.limit)
    events, switches = [], []
    frames = {"start": (b.nfe, "Начало SA", point[None].copy())}
    fallback = {}

    def first_triangle(vertices):
        if "nm" not in frames:
            frames["nm"] = (b.nfe, "Первый симплекс NM", vertices)

    while b.left:
        progress = min(k / p["horizon"], 1.0)
        point, value, worse = annealing_step(b, rng, point, value, temperature, progress, p)
        k += 1
        uphill += int(worse)
        if value < chain_value:
            chain_point, chain_value, stale = point.copy(), value, 0
        else:
            stale += 1
        for label, fraction in (("nm", 1/3), ("restart", 2/3)):
            if label not in fallback and b.nfe >= fraction * b.limit:
                fallback[label] = (b.nfe, f"Состояние SA, NFE {b.nfe}", point[None].copy())
        if stale < p["stagnation"] or not b.left:
            continue

        allowed = min(p["local_limit"], quota - nm_nfe, b.left)
        if allowed >= 2:
            begin, initial_record = b.nfe, b.best_f
            switches.append((begin, "SA → NM"))
            point, value, reason = local_search(b, chain_point, chain_value, allowed, p, first_triangle)
            nm_nfe += b.nfe - begin
            events.append(dict(start=begin, end=b.nfe, entry=chain_value, local=value,
                               before=initial_record, after=b.best_f, stop=reason))
        if b.left:
            switches.append((b.nfe, "NM → SA" if allowed >= 2 else "Перезапуск SA"))
            point = rng.uniform(b.lower, b.upper)
            value = b.eval(point)
            restarts += 1
            chain_point, chain_value = point.copy(), value
            stale = k = 0
            if allowed >= 2 and "restart" not in frames:
                frames["restart"] = (b.nfe, "После первого нагрева", point[None].copy())

    frames["end"] = (b.nfe, "Конец поиска", point[None].copy())
    middle = [frames.get(key, fallback.get(key)) for key in ("nm", "restart")]
    snapshots = [frames["start"], *sorted((v for v in middle if v is not None), key=lambda v: v[0]), frames["end"]]
    return {**b.result(), "switches": switches, "snapshots": snapshots, "events": events,
            "diagnostics": dict(sa_nfe=b.nfe - nm_nfe, nm_nfe=nm_nfe, nm_calls=len(events),
                                nm_improved=sum(e["local"] < e["entry"] for e in events),
                                nm_records=sum(e["after"] < e["before"] for e in events),
                                restarts=restarts, uphill=uphill)}
