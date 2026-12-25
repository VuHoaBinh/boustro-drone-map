"""T26: Noon–Bean + LKH và LNS của nhóm khi dùng đúng cùng số giây CPU, trên 12 vùng báo cáo, 30 seed.

    python TV3/so_voi_lkh.py            (khoảng 6 phút trên 4 nhân; cần biến môi trường LKH)

Phần chuẩn bị của LKH không ngắt được nên nó luôn vượt ngân sách 0,5 giây. Ở đây mỗi lượt chạy LKH trước,
đo số giây CPU thật (kể cả đọc ghi tệp), rồi cho hai bản LNS đúng chừng ấy giây.
Kết quả ghi vào TV3/results/so_voi_lkh.json.
"""

import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

from chay_song_song import run_all
from mo_hinh import FieldModel
from ordering import HeldKarpSolver, LargeNeighborhoodSearch, LkhAtsp, NoonBeanSolver, TimeBudget
from ordering.compiled import CompiledLns
from so_sanh_30_seed import REGIONS, SEEDS, SPACING

RESULT = Path(__file__).resolve().parent / "results" / "so_voi_lkh.json"
SEARCH_SECONDS = 0.5
RIVALS = {"lns": LargeNeighborhoodSearch, "lns_cai_tien": CompiledLns}


def warm_up() -> None:
    """Biên dịch Numba trước, để không tính thời gian biên dịch vào lượt chạy."""
    CompiledLns(TimeBudget(0.1)).solve(FieldModel.random(201, 3).problem)


def study(region) -> dict:
    problem = FieldModel.random(*region, SPACING).problem
    runs = []
    for seed in range(SEEDS):
        lkh = NoonBeanSolver(SEARCH_SECONDS, seed, atsp=LkhAtsp).solve(problem)
        rivals = {name: make(TimeBudget(lkh.seconds), seed).solve(problem) for name, make in RIVALS.items()}
        found = {"noon_bean_lkh": lkh, **rivals}
        runs.append({name: {"cost": plan.cost, "seconds": plan.seconds} for name, plan in found.items()})
    exact = HeldKarpSolver()
    optimum = exact.solve(problem).cost if len(problem.cells) <= exact.max_cells else None
    size = {"cells": len(problem.cells), "nodes": problem.n_nodes - 1}
    return {"region": region[0], "holes": region[1], **size, "optimum": optimum, "runs": runs}


def show(report: dict) -> dict:
    costs = {name: sorted(run[name]["cost"] for run in report["runs"]) for name in report["runs"][0]}
    return {name: round(values[len(values) // 2], 1) for name, values in costs.items()}


def main() -> None:
    settings = {"search_seconds": SEARCH_SECONDS, "seeds": SEEDS}
    run_all(RESULT, study, REGIONS, lambda report: (report["region"], report["holes"]), settings, warm_up, show)


if __name__ == "__main__":
    main()
