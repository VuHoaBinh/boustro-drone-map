"""Chỉnh tham số cho đàn kiến: thử đủ mọi tổ hợp trên các vùng 201–210, không đụng tới vùng báo cáo 101–112.

    python TV3/chinh_aco.py            (khoảng 15 phút trên 4 nhân)

Quy tắc chọn định trước khi chạy: tổ hợp có trung bình (theo vùng) của khoảng cách trung vị (theo seed) nhỏ nhất.
Kết quả ghi vào TV3/results/chinh_aco.json.
"""

import os
from itertools import product
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

from chay_song_song import run_all
from mo_hinh import FieldModel
from ordering import AntColony, HeldKarpSolver, LocalSearch, TimeBudget
from phan_tich import TUNING_REGIONS

RESULT = Path(__file__).resolve().parent / "results" / "chinh_aco.json"
SECONDS, SEEDS = 0.5, 5
GREEDS = [1.0, 2.0, 4.0, 8.0]
OTHERS = {
    "ants": [5, 10, 20],
    "evaporation": [0.1, 0.3],
    "record_share": [0.0, 0.5, 1.0],
    "local_search": [None, LocalSearch()],
}


def study(task) -> dict:
    """Mọi tổ hợp có cùng greed trên một vùng."""
    (seed, holes), greed = task
    problem = FieldModel.random(seed, holes).problem
    rows = []
    for values in product(*OTHERS.values()):
        options = dict(zip(OTHERS, values), greed=greed)
        costs = [AntColony(TimeBudget(SECONDS), run, **options).solve(problem).cost for run in range(SEEDS)]
        rows.append({**options, "local_search": bool(options["local_search"]), "costs": costs})
    exact = HeldKarpSolver()
    optimum = exact.solve(problem).cost if len(problem.cells) <= exact.max_cells else None
    return {"region": seed, "holes": holes, "greed": greed, "optimum": optimum, "rows": rows}


def ranking(reports: list[dict]) -> list[tuple[float, dict]]:
    """(khoảng cách trung bình tính bằng %, tổ hợp tham số), tốt nhất đứng đầu."""
    gaps, options_of = {}, {}
    for region in {report["region"] for report in reports}:
        same = [report for report in reports if report["region"] == region]
        rows = [row for report in same for row in report["rows"]]
        reference = same[0]["optimum"] or min(min(row["costs"]) for row in rows)
        for row in rows:
            options = {name: value for name, value in row.items() if name != "costs"}
            key = tuple(options.values())
            options_of[key] = options
            gaps.setdefault(key, []).append(100 * (np.median(row["costs"]) / reference - 1))
    return sorted(((float(np.mean(values)), options_of[key]) for key, values in gaps.items()), key=lambda pair: pair[0])


def main() -> None:
    run_all(
        RESULT,
        study,
        [(region, greed) for region in TUNING_REGIONS for greed in GREEDS],
        lambda report: ((report["region"], report["holes"]), report["greed"]),
        {"cpu_seconds": SECONDS, "seeds": SEEDS},
    )


if __name__ == "__main__":
    main()
