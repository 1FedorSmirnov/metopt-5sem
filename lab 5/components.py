"""Самостоятельные имитация отжига и многостартовый метод Нелдера–Мида."""

from itertools import combinations

import numpy as np


SA_DEFAULTS = dict(probes=8, temperature_scale=0.1, temperature_ratio=0.001,
                   step_start=0.1, step_end=0.001)
NM_DEFAULTS = dict(simplex_step=0.02, x_tol=1e-6, f_tol=1e-10)


def integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} должно быть целым числом от {minimum}")
    return int(value)


def settings(defaults, overrides):
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"Неизвестные параметры: {sorted(unknown)}")
    p = {**defaults, **overrides}
    for key, default in defaults.items():
        if isinstance(default, int):
            p[key] = integer(p[key], key)
        elif key == "local_share":
            if not np.isfinite(p[key]) or not 0 <= p[key] <= 1:
                raise ValueError("Доля бюджета NM должна быть от 0 до 1")
        elif not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} должен быть положительным и конечным")
    if p.get("temperature_ratio", 1) > 1:
        raise ValueError("Отношение температур должно быть не больше 1")
    if "step_start" in p and p["step_end"] > p["step_start"]:
        raise ValueError("Конечный шаг больше начального")
    if p.get("simplex_step", 0) > 0.5:
        raise ValueError("Начальное ребро должно помещаться в половине диапазона")
    return p


class Budget:
    """Общий счётчик SA и NM. Хранит рекорд после каждой оценки функции."""

    def __init__(self, f, bounds, max_nfe):
        box = np.asarray(bounds, dtype=float)
        if box.shape != (2, 2) or not np.isfinite(box).all() or np.any(box[:, 1] <= box[:, 0]):
            raise ValueError("Нужны два конечных интервала положительной ширины")
        self.lower, self.upper = box.T
        self.width = self.upper - self.lower
        self.limit = integer(max_nfe, "max_nfe")
        self.f = f
        self.nfe = 0
        self.best_f, self.best_x = np.inf, None
        self.history, self.trajectory = [], []

    @property
    def left(self):
        return self.limit - self.nfe

    def eval(self, x):
        if not self.left:
            raise RuntimeError("Бюджет исчерпан")
        value = float(self.f(x))
        self.nfe += 1
        if not np.isfinite(value):
            raise ValueError("Целевая функция вернула неконечное число")
        if value < self.best_f:
            self.best_x, self.best_f = x.copy(), value
            self.trajectory.append((self.nfe, self.best_x))
        self.history.append(self.best_f)
        return value

    def result(self):
        return dict(x=self.best_x.copy(), f=self.best_f, nfe=self.nfe,
                    history=self.history, trajectory=self.trajectory)


# ----- имитация отжига -----

def initialize_sa(budget, rng, p):
    """Масштаб температуры определяется по оплаченным бюджетом пробам."""
    values = []
    for _ in range(min(p["probes"], budget.left)):
        values.append(budget.eval(rng.uniform(budget.lower, budget.upper)))
    floor = np.finfo(float).eps * max(1.0, max(abs(v) for v in values))
    temperature = p["temperature_scale"] * max(max(values) - min(values), floor)
    return budget.best_x.copy(), budget.best_f, temperature


def annealing_step(budget, rng, point, value, temperature, progress, p):
    """Один переход Метрополиса, включая оценку отвергнутого предложения."""
    width = p["step_start"] * (p["step_end"] / p["step_start"]) ** progress
    candidate = np.clip(point + rng.normal(size=2) * width * budget.width,
                        budget.lower, budget.upper)
    trial = budget.eval(candidate)
    delta = trial - value
    if delta <= 0 or rng.random() < np.exp(-delta / (temperature * p["temperature_ratio"] ** progress)):
        return candidate, trial, delta > 0
    return point, value, False


def simulated_annealing(f, bounds, max_nfe=10_000, seed=None, **params):
    """Одна цепочка с геометрическим охлаждением на оставшийся бюджет."""
    p = settings(SA_DEFAULTS, params)
    budget = Budget(f, bounds, max_nfe)
    rng = np.random.default_rng(seed)
    point, value, temperature = initialize_sa(budget, rng, p)
    steps = budget.left
    uphill = 0
    for k in range(steps):
        point, value, accepted_uphill = annealing_step(
            budget, rng, point, value, temperature, k / max(1, steps - 1), p)
        uphill += int(accepted_uphill)
    return {**budget.result(), "diagnostics": {"sa_nfe": budget.nfe, "nm_nfe": 0, "uphill": uphill}}


# ----- локальный поиск по треугольнику -----

def local_search(budget, start, start_value, allowance, p, on_simplex=None):
    """Уточняет оценённую точку. Возвращает лучшую локальную пробу и причину останова."""
    stop = min(budget.limit, budget.nfe + allowance)
    best, best_value = start.copy(), start_value

    def evaluate(proposal):
        nonlocal best, best_value
        point = np.clip(proposal, budget.lower, budget.upper)
        value = budget.eval(point)
        if value < best_value:
            best, best_value = point.copy(), value
        return point, value

    def triangle(origin, value, fraction):
        vertices = np.tile(origin, (3, 1))
        values = np.full(3, value, dtype=float)
        for j in range(2):
            # Смещение к более далёкому краю помещается в интервал и на границе.
            sign = 1 if budget.upper[j] - origin[j] >= origin[j] - budget.lower[j] else -1
            vertices[j + 1, j] += sign * fraction * budget.width[j]
            vertices[j + 1], values[j + 1] = evaluate(vertices[j + 1])
        return vertices, values

    if stop - budget.nfe < 2:
        return best, best_value, "недостаточно оценок"
    x, y = triangle(start, start_value, p["simplex_step"])
    if on_simplex is not None:
        on_simplex(x.copy())
    rebuilt = False
    reason = "лимит"
    while budget.nfe < stop:
        order = np.argsort(y, kind="stable")
        x, y = x[order], y[order]
        edges = (x[1:] - x[0]) / budget.width
        diameter = max(np.linalg.norm((x[i] - x[j]) / budget.width)
                       for i, j in combinations(range(3), 2))
        if diameter <= p["x_tol"] and np.ptp(y) <= p["f_tol"] * max(1.0, max(abs(y))):
            reason = "сходимость"
            break
        if np.linalg.matrix_rank(edges) < 2:
            if rebuilt or stop - budget.nfe < 2:
                reason = "вырождение"
                break
            x, y = triangle(x[0], y[0], min(p["simplex_step"], max(diameter, p["x_tol"])) / 2)
            rebuilt = True
            continue

        center = (x[0] + x[1]) / 2
        reflected, fr = evaluate(2 * center - x[2])
        if fr < y[0]:
            chosen, value = reflected, fr
            if budget.nfe < stop:
                expanded, fe = evaluate(center + 2 * (reflected - center))
                if fe < fr:
                    chosen, value = expanded, fe
            x[2], y[2] = chosen, value
        elif fr < y[1]:
            x[2], y[2] = reflected, fr
        elif budget.nfe < stop:
            outside = fr < y[2]
            target = reflected if outside else x[2]
            contracted, fc = evaluate((center + target) / 2)
            if (outside and fc <= fr) or (not outside and fc < y[2]):
                x[2], y[2] = contracted, fc
            else:
                for j in (1, 2):
                    if budget.nfe == stop:
                        break
                    x[j], y[j] = evaluate((x[0] + x[j]) / 2)
    return best, best_value, reason


def nelder_mead(f, bounds, max_nfe=10_000, seed=None, **params):
    """Многостартовый NM, каждый полный симплекс получает весь остаток бюджета."""
    p = settings(NM_DEFAULTS, params)
    budget = Budget(f, bounds, max_nfe)
    rng = np.random.default_rng(seed)
    starts = 0
    while budget.left:
        start = rng.uniform(budget.lower, budget.upper)
        value = budget.eval(start)
        if budget.left >= 2:
            local_search(budget, start, value, budget.left, p)
            starts += 1
    return {**budget.result(), "diagnostics": {"sa_nfe": 0, "nm_nfe": budget.nfe, "nm_calls": starts}}
