"""Chấm điểm cuối cùng: rút gọn và LNS cải tiến giúp được bao nhiêu, trên 20 vùng chưa từng dùng.

    python TV3/cham_diem_cuoi.py            (cần numba; nên chạy trên Kaggle)

Vùng seed 301–320 không được dùng để chọn thuật toán hay tham số (việc đó làm trên 201–210 và các bài ngẫu nhiên).
Mỗi ô được chọn mọi hướng cạnh của vùng bay, đúng tập hướng mà TSP một hướng được chọn; chi phí
gồm cả ước tính công bay vét phần sót.
Mỗi bản chạy 30 seed, 1 giây CPU mỗi lần; thời gian rút gọn tính vào 1 giây đó.
Mốc so sánh là lời giải tốt nhất từng thấy, kể cả các lần chạy 5 giây; vùng ít ô có thêm
lời giải tối ưu của Held–Karp. Kết quả ghi vào TV3/results/cham_diem_cuoi.json sau mỗi vùng.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from mo_hinh import FieldModel
from ordering import (
    GtspProblem,
    HeldKarpSolver,
    LargeNeighborhoodSearch,
    PairedTest,
    ReducedSolver,
    TimeBudget,
    environment,
)
from ordering.compiled import CompiledLns, CompiledReduction, warm_up

SECONDS, LONG_SECONDS, SEEDS, LONG_SEEDS = 1.0, 5.0, 30, 6
EXACT_CELLS = 14
WORKERS = int(os.environ.get("TV3_WORKERS", 4))
MATRICES = Path(os.environ.get("TV3_MATRICES", HERE / "results" / "ma_tran"))  # ma trận chi phí đã dựng
RESULT = HERE / "results" / "cham_diem_cuoi.json"
REGIONS = [(301 + i, 3 + i // 3) for i in range(20)]  # (seed của vùng, số lỗ)
PYTHON = lambda seed: lambda seconds: LargeNeighborhoodSearch(TimeBudget(seconds), seed)
IMPROVED = lambda seed: lambda seconds: CompiledLns(TimeBudget(seconds), seed)
SOLVERS = {
    "python": lambda seed: PYTHON(seed)(SECONDS),
    "python_rut_gon": lambda seed: ReducedSolver(PYTHON(seed), SECONDS, CompiledReduction),
    "cai_tien": lambda seed: IMPROVED(seed)(SECONDS),
    "cai_tien_rut_gon": lambda seed: ReducedSolver(IMPROVED(seed), SECONDS, CompiledReduction),
}


def matrix(region) -> tuple[GtspProblem, float]:
    """Bài GTSP của một vùng và chi phí TSP một hướng tốt nhất; dựng một lần rồi lưu lại."""
    file = MATRICES / f"p{region[0]}.npz"
    if not file.exists():
        field = FieldModel.random(*region)
        MATRICES.mkdir(parents=True, exist_ok=True)
        np.savez(file, C=field.everything.cost, cl=field.everything.cluster, tsp=field.best_direction_tsp().cost)
    data = np.load(file)
    return GtspProblem(data["C"], data["cl"]), float(data["tsp"])


def score(region) -> dict:
    problem, tsp = matrix(region)
    reduced = CompiledReduction(problem).problem
    costs = {name: [make(seed).solve(problem).cost for seed in range(SEEDS)] for name, make in SOLVERS.items()}
    long_runs = [
        ReducedSolver(IMPROVED(1000 + seed), LONG_SECONDS, CompiledReduction).solve(problem).cost
        for seed in range(LONG_SEEDS)
    ]
    exact = HeldKarpSolver().solve(reduced).cost if len(problem.cells) <= EXACT_CELLS else None
    return {
        "map": f"seed {region[0]}",
        "cells": len(problem.cells),
        "nodes": problem.n_nodes,
        "nodes_reduced": reduced.n_nodes,
        "tsp": tsp,
        "costs": costs,
        "long_runs": long_runs,
        "exact": exact,
        "best_known": min([*long_runs, *(c for runs in costs.values() for c in runs)]),
    }


def save(rows: list[dict], started: float) -> None:
    gaps = {name: [100 * (np.median(row["costs"][name]) / row["best_known"] - 1) for row in rows] for name in SOLVERS}
    hits = {
        name: float(np.mean([np.mean(np.array(row["costs"][name]) <= row["best_known"] * (1 + 1e-9)) for row in rows]))
        for name in SOLVERS
    }
    test = PairedTest(gaps)
    RESULT.write_text(
        json.dumps(
            {
                "cpu_seconds": SECONDS,
                "seeds": SEEDS,
                "workers": WORKERS,
                "environment": environment(),
                "total_seconds": time.time() - started,
                "mean_of_median_gaps": {n: float(np.mean(g)) for n, g in gaps.items()},
                "share_of_runs_at_best_known": hits,
                "wilcoxon": {name: test.against(name) for name in SOLVERS},
                "maps": rows,
            },
            indent=1,
        ),
        encoding="utf-8",
    )


def main() -> None:
    started = time.time()
    rows = json.loads(RESULT.read_text(encoding="utf-8"))["maps"] if RESULT.exists() else []
    done = {row["map"] for row in rows}
    warm_up()
    with ProcessPoolExecutor(WORKERS, initializer=warm_up) as pool:
        waiting = [pool.submit(score, region) for region in REGIONS if f"seed {region[0]}" not in done]
        for future in as_completed(waiting):
            rows = sorted([*rows, future.result()], key=lambda row: row["map"])
            save(rows, started)
            print(len(rows), "/", len(REGIONS), "vùng", flush=True)
    print("XONG")


if __name__ == "__main__":
    main()
