"""T35: kiểm chứng độ phức tạp, profiling, bộ nhớ đỉnh và độ nhạy tham số của LNS.

    python TV3/phan_tich.py do_phuc_tap    thời gian theo kích thước (log–log)
    python TV3/phan_tich.py bo_nho         bộ nhớ đỉnh của từng bộ giải
    python TV3/phan_tich.py profile        LNS tốn thời gian ở hàm nào
    python TV3/phan_tich.py do_nhay        độ nhạy tham số và ablation của LNS

Mỗi phần ghi một file JSON vào TV3/results/. Độ nhạy chỉ đo trên các vùng seed
201–210, không trùng vùng 101–112 dùng để báo cáo kết quả so sánh.
"""

import cProfile
import json
import os
import pstats
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from ordering import (
    GreedySolver,
    GtspProblem,
    HeldKarpSolver,
    IterationBudget,
    IteratedLocalSearch,
    LargeNeighborhoodSearch,
    LocalSearch,
    MemeticSearch,
    NoonBeanTransform,
    PatternSelector,
    TimeBudget,
    environment,
)
from ordering.metaheuristics import RandomRemoval, SegmentRemoval
from mo_hinh import FieldModel
from so_sanh_30_seed import WORKERS

SEEDS, SECONDS = 15, 0.5  # chỉ dùng cho độ nhạy
TUNING_REGIONS = [(201 + i, 3 + i // 2) for i in range(10)]
DEFAULT = {"destroy_fraction": 0.4, "temperature": 0.01}


def save(name: str, content: dict) -> None:
    path = HERE / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"environment": environment(), **content}, indent=1), encoding="utf-8")
    print("đã ghi", path)


def synthetic(cells: int, per_cell: int, seed: int = 0) -> GtspProblem:
    """Bài ngẫu nhiên có số ô và số cách quét tùy ý, để thay đổi từng kích thước một."""
    rng = np.random.default_rng(seed)
    cluster = np.repeat(np.arange(cells + 1), [1] + [per_cell] * cells)
    points = rng.random((len(cluster), 2)) * 100
    cost = np.linalg.norm(points[:, None] - points[None], axis=2) + rng.random((len(cluster),) * 2) * 30
    cost[cluster[:, None] == cluster[None, :]] = np.inf
    return GtspProblem(cost, cluster)


# ---------- 1. Độ phức tạp ----------
def seconds_per_call(action, minimum: float = 0.05, repeats: int = 5) -> float:
    """Thời gian CPU nhỏ nhất của một lần gọi: ít bị nhiễu bởi việc khác trên máy."""
    calls = 1
    while True:
        started = time.process_time()
        for _ in range(calls):
            action()
        spent = time.process_time() - started
        if spent >= minimum:
            break
        calls *= 2 if spent < minimum / 4 else max(2, int(minimum / max(spent, 1e-6)))
    samples = [spent / calls]
    for _ in range(repeats - 1):
        started = time.process_time()
        for _ in range(calls):
            action()
        samples.append((time.process_time() - started) / calls)
    return min(samples)


def full_dp(problem):
    selector, order = PatternSelector(problem), list(problem.cells)
    selector.cost(order)
    return lambda: selector.cost(order)


def one_neighborhood_pass(problem):
    """Đánh giá mọi láng giềng 2-opt và dời khối của một thứ tự, có DP tăng dần."""
    selector, order = PatternSelector(problem), list(problem.cells)
    selector.anchor(order)
    moves = [move for hood in LocalSearch.DEFAULT for move in hood.moves(order)]
    return lambda: [selector.cost(move) for move in moves]


def noon_bean(problem):
    return lambda: NoonBeanTransform(problem)


def hundred_lns_steps(problem):
    return lambda: LargeNeighborhoodSearch(IterationBudget(100)).solve(problem)


def held_karp(problem):
    solver = HeldKarpSolver(max_cells=20)
    return lambda: solver.solve(problem)


# tên: (hàm tạo việc cần đo, biến đổi, các bài, bậc lý thuyết). Một vòng LNS tốn
# O(q·k·P + k·P²) với q ≤ 0,4k ô bị bỏ, nên bậc theo k nằm giữa 1 và 2.
STUDIES = {
    "dp_theo_so_o": (full_dp, "k", [(k, 16) for k in (16, 32, 64, 128, 256)], 1),
    "dp_theo_so_cach_quet": (full_dp, "P", [(4, p) for p in (64, 128, 256, 512, 768)], 2),
    "lan_can_theo_so_o": (one_neighborhood_pass, "k", [(k, 16) for k in (6, 9, 13, 19, 28, 41)], 3),
    "noon_bean_theo_so_dinh": (noon_bean, "N", [(k, 16) for k in (16, 32, 64, 128, 192)], 2),
    "lns_100_vong_theo_so_o": (hundred_lns_steps, "k", [(k, 16) for k in (16, 32, 64, 128, 256)], 2),
    "held_karp_theo_so_o": (held_karp, "k", [(k, 8) for k in range(4, 15)], None),
}


def fitted_slope(sizes, times) -> dict:
    """Hệ số góc trên thang log–log, kèm khoảng tin cậy 95%."""
    from scipy.stats import linregress, t

    fit = linregress(np.log(sizes), np.log(times))
    margin = float(t.ppf(0.975, len(sizes) - 2) * fit.stderr)
    return {"slope": float(fit.slope), "margin95": margin, "r2": float(fit.rvalue**2)}


def study(name: str) -> dict:
    make, variable, shapes, theory = STUDIES[name]
    times = [seconds_per_call(make(synthetic(*shape))) for shape in shapes]
    sizes = [{"k": k, "P": p, "N": k * p + 1}[variable] for k, p in shapes]
    result = {
        "variable": variable,
        "sizes": sizes,
        "seconds": times,
        "theory": theory,
        "shapes": shapes,
        **fitted_slope(sizes, times),
    }
    if theory is None:  # hàm mũ: xem mỗi ô thêm vào làm thời gian tăng mấy lần
        result["growth_per_cell"] = [b / a for a, b in zip(times, times[1:])]
    print(f"{name}: hệ số góc {result['slope']:.2f} ± {result['margin95']:.2f} (lý thuyết {theory})", flush=True)
    return result


def do_phuc_tap() -> None:
    save("do_phuc_tap", {"studies": {name: study(name) for name in STUDIES}})


# ---------- 2. Bộ nhớ ----------
def peak_megabytes(action) -> float:
    tracemalloc.start()
    action()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 2**20


def bo_nho() -> None:
    held = []
    for cells in range(6, 15):
        problem = synthetic(cells, 16)
        theory = 2**cells * problem.n_nodes * 12 / 2**20  # 8 byte chi phí + 4 byte truy vết
        peak = peak_megabytes(lambda: HeldKarpSolver().solve(problem))
        held.append({"cells": cells, "peak_mb": peak, "table_mb": theory})
        print(f"Held–Karp {cells} ô: {peak:.1f} MB (bảng: {theory:.1f} MB)", flush=True)
    problem = FieldModel.random(112, 7).problem
    solvers = {
        "greedy": GreedySolver(),
        **{
            cls.name: cls(IterationBudget(300)) for cls in (LargeNeighborhoodSearch, MemeticSearch, IteratedLocalSearch)
        },
    }
    others = {name: peak_megabytes(lambda: solver.solve(problem)) for name, solver in solvers.items()}
    others["noon_bean_transform"] = peak_megabytes(lambda: NoonBeanTransform(problem))
    others["ma_tran_chi_phi"] = problem.cost.nbytes / 2**20
    print({name: round(value, 2) for name, value in others.items()})
    save(
        "bo_nho",
        {"held_karp": held, "region_112": {"cells": len(problem.cells), "nodes": problem.n_nodes, "peak_mb": others}},
    )


# ---------- 3. Profiling ----------
def profile() -> None:
    problem = FieldModel.random(112, 7).problem
    LargeNeighborhoodSearch(IterationBudget(200)).solve(problem)  # làm nóng cache khối chi phí
    solver, profiler = LargeNeighborhoodSearch(IterationBudget(3000)), cProfile.Profile()
    plain = time.process_time()
    solver.solve(problem)
    plain = time.process_time() - plain
    profiler.runcall(solver.solve, problem)
    stats = pstats.Stats(profiler)
    rows = [
        {"function": f"{Path(file).name}:{function}", "calls": calls, "self_s": own, "total_s": total}
        for (file, _, function), (_, calls, own, total, _) in stats.stats.items()
    ]
    rows.sort(key=lambda row: -row["self_s"])
    for row in rows[:12]:
        print(f"{100 * row['self_s'] / stats.total_tt:5.1f}%  {row['calls']:8d}  {row['function']}")
    named = {row["function"]: row["total_s"] for row in rows}
    save(
        "profile",
        {
            "iterations": 3000,
            "seconds_without_profiler": plain,
            "profiled_seconds": stats.total_tt,
            "repair_share": named["metaheuristics.py:_repair"] / stats.total_tt,
            "dp_cost_share": named["selector.py:cost"] / stats.total_tt,
            "top": rows[:20],
        },
    )


# ---------- 4. Độ nhạy ----------
def lns_variants() -> dict[str, dict]:
    """Thay từng tham số một, giữ các tham số khác ở giá trị mặc định."""
    variants = {f"pha={f}": {**DEFAULT, "destroy_fraction": f} for f in (0.1, 0.2, 0.4, 0.6, 0.8)}
    variants |= {f"nhiet={t}": {**DEFAULT, "temperature": t} for t in (0.0, 0.003, 0.03, 0.1)}
    variants["chi_pha_ngau_nhien"] = {**DEFAULT, "destroys": (RandomRemoval(),)}
    variants["chi_pha_doan"] = {**DEFAULT, "destroys": (SegmentRemoval(),)}
    return variants


def sensitivity_of(region) -> dict:
    problem = FieldModel.random(*region).problem
    costs = {
        name: [
            LargeNeighborhoodSearch(TimeBudget(SECONDS), seed, **options).solve(problem).cost for seed in range(SEEDS)
        ]
        for name, options in lns_variants().items()
    }
    exact = len(problem.cells) <= 14
    reference = HeldKarpSolver().solve(problem).cost if exact else min(map(min, costs.values()))
    return {
        "region": region[0],
        "cells": len(problem.cells),
        "reference_is_optimal": exact,
        "gaps": {name: [100 * (c / reference - 1) for c in values] for name, values in costs.items()},
    }


def do_nhay() -> None:
    from ordering import PairedTest

    reports = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for future in as_completed([pool.submit(sensitivity_of, region) for region in TUNING_REGIONS]):
            reports = sorted([*reports, future.result()], key=lambda r: r["region"])
            medians = {name: [float(np.median(r["gaps"][name])) for r in reports] for name in lns_variants()}
            print(len(reports), "vùng", {n: round(float(np.mean(v)), 2) for n, v in medians.items()}, flush=True)
            save(
                "do_nhay",
                {
                    "cpu_seconds": SECONDS,
                    "seeds": SEEDS,
                    "default": DEFAULT,
                    "regions": reports,
                    "mean_of_medians": {n: float(np.mean(v)) for n, v in medians.items()},
                    "wilcoxon_vs_default": PairedTest(medians).against("pha=0.4"),
                },
            )


if __name__ == "__main__":
    {f.__name__: f for f in (do_phuc_tap, bo_nho, profile, do_nhay)}[sys.argv[1]]()
    print("XONG")
