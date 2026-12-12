"""Запуск, внешний контроль вычислений и запись результатов серии."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from components import nelder_mead, simulated_annealing
from functions import get_function
from optimizer import optimize

ROOT = Path(__file__).resolve().parent
METHODS = {"hybrid": optimize, "sa": simulated_annealing, "nm": nelder_mead}
COUNTERS = ("sa_nfe", "nm_nfe", "nm_calls", "nm_improved", "nm_records", "restarts", "uphill")
FIELDS = ("seed", "status", "x1", "x2", "f", "error", "nfe", "time_s",
          "success", "first_success_nfe", *COUNTERS, "detail")


def measure(name, spec, seed, max_nfe, params=None):
    """Считает реальные обращения к f и первый успех независимо от метода."""
    test = get_function(spec)
    if test.constraints:
        raise ValueError("Нужна функция без дополнительных ограничений")
    lower, upper = test.lower, test.upper
    calls = first = 0

    def counted(point):
        nonlocal calls, first
        if calls >= max_nfe:
            raise RuntimeError("Превышен бюджет")
        if point.shape != (2,) or not np.isfinite(point).all() or (point < lower).any() or (point > upper).any():
            raise ValueError("Поиск передал недопустимую точку")
        calls += 1
        value = test(point)
        if not first and test.error(value) <= test.eps:
            first = calls
        return value

    started = perf_counter()
    res = METHODS[name](counted, test.bounds, max_nfe=max_nfe, seed=seed, **(params or {}))
    elapsed = perf_counter() - started
    x = np.asarray(res["x"])
    if x.shape != (2,) or not np.isfinite(x).all() or (x < lower).any() or (x > upper).any():
        raise ValueError("Недопустимый результат")
    value = test(x)
    if (calls != res["nfe"] or value != res["f"] or len(res["history"]) != calls
            or res["history"][-1] != value or np.any(np.diff(res["history"]) > 0)):
        raise RuntimeError("Не совпадают рекорд, история или счётчик")
    diagnostics = res["diagnostics"]
    if calls != diagnostics["sa_nfe"] + diagnostics["nm_nfe"]:
        raise RuntimeError("Расход стадий не совпадает с NFE")
    error = test.error(value)
    row = dict(seed=seed, status="ok", x1=x[0], x2=x[1], f=value, error=error,
               nfe=calls, time_s=elapsed, success=int(error <= test.eps), first_success_nfe=first,
               **{key: diagnostics.get(key, 0) for key in COUNTERS}, detail="")
    return row, res


def isolated(name, spec, seed, max_nfe, params, trace=False):
    """У каждого прогона собственный процесс с внешним лимитом времени."""
    cmd = [sys.executable, "-B", "-X", "utf8", str(ROOT / "run.py"), "--worker",
           "--method", name, "--func", spec, "--seed", str(seed), "--max-nfe", str(max_nfe),
           "--params", json.dumps(params)]
    if trace:
        cmd.append("--trace")
    try:
        job = subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=60,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if job.returncode == 0:
            return json.loads(job.stdout)
        status, detail = "error", job.stderr.strip().splitlines()[-1] if job.stderr.strip() else "worker failed"
    except subprocess.TimeoutExpired:
        status, detail = "timeout", "60 с"
    row = dict.fromkeys(FIELDS)
    row.update(seed=seed, status=status, success=0, detail=detail)
    return {"row": row}


def series(name, spec, seeds, max_nfe=10_000, params=None, trace=False):
    """Запускает каждое измерение в отдельном процессе."""
    params = params or {}
    output = []
    for seed in seeds:
        record = isolated(name, spec, seed, max_nfe, params, trace)
        output.append(record["row"])
        if trace and record.get("events") is not None:
            print(json.dumps({"seed": seed, "switches": record["switches"], "events": record["events"]},
                             ensure_ascii=False))
    return output


def summarize(rows):
    valid = [r for r in rows if r["status"] == "ok"]
    first = [r["first_success_nfe"] for r in valid if r["success"]]
    result = dict(runs=len(rows), completed=len(valid), success_rate=sum(r["success"] for r in rows)/len(rows),
                  first_success_median=float(np.median(first)) if first else None)
    if not valid:
        return {**result, **dict.fromkeys(("best", "median", "worst", "mean_time_s", "median_time_s",
                                          "mean_nfe", "median_log_error", "iqr_log_error"))}
    values = [r["f"] for r in valid]
    times = [r["time_s"] for r in valid]
    logs = np.log10(np.maximum([r["error"] for r in valid], 1e-12))
    return dict(**result, best=min(values), median=float(np.median(values)), worst=max(values),
                mean_time_s=float(np.mean(times)), median_time_s=float(np.median(times)),
                mean_nfe=float(np.mean([r["nfe"] for r in valid])), median_log_error=float(np.median(logs)),
                iqr_log_error=float(np.subtract(*np.percentile(logs, [75, 25]))))


def save_csv(name, rows):
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    path = directory / name
    # Формируем временный файл рядом со сводкой и заменяем её только после записи.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=directory, delete=False) as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    os.replace(out.name, path)


def main():
    parser = argparse.ArgumentParser(description="ЛР5. SA и Нелдер–Мид")
    parser.add_argument("--func", default="eggholder")
    parser.add_argument("--method", choices=METHODS, default="hybrid")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-nfe", "--nfe", type=int, default=10_000)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--params", default="{}", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.runs < 1 or args.max_nfe < 1 or args.seed < 0:
        parser.error("Нужны положительные runs и max-nfe, seed ≥ 0")
    params = json.loads(args.params)
    if args.worker:
        # Прогрев и измерение используют один интерпретатор, но отдельные RNG и счётчики.
        measure(args.method, args.func, 0, min(300, args.max_nfe), params)
        row, result = measure(args.method, args.func, args.seed, args.max_nfe, params)
        output = {"row": row}
        if args.trace:
            output.update(events=result.get("events", []), switches=result.get("switches", []))
        print(json.dumps(output, ensure_ascii=False))
        return
    rows = series(args.method, args.func, range(args.seed, args.seed + args.runs), args.max_nfe, params, args.trace)
    for row in rows:
        if row["status"] == "ok":
            print(f"seed={row['seed']}  x*=({row['x1']:.9g}, {row['x2']:.9g})  f={row['f']:.10g}  "
                  f"NFE={row['nfe']}  время={row['time_s']:.4f} с  успех={row['success']}")
        print("JSON:", json.dumps({"method": args.method, "func": args.func, **row}, ensure_ascii=False))
    if args.runs > 1:
        save_csv(f"{args.method}_{args.func}_runs.csv", rows)
        summary = summarize(rows)
        print("| Метод | Лучшее f | Медиана f | Худшее f | Доля успехов | Среднее время, с | Среднее NFE |")
        print("|---|---|---|---|---|---|---|")
        keys = ("best", "median", "worst", "success_rate", "mean_time_s", "mean_nfe")
        print("|", args.method, "|", " | ".join("нет данных" if summary[k] is None else f"{summary[k]:.7g}" for k in keys), "|")


if __name__ == "__main__":
    main()
