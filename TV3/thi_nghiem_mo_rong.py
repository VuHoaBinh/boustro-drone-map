"""Thí nghiệm mở rộng: giới hạn pin, nhiều drone, và ruộng thật.

    python TV3/thi_nghiem_mo_rong.py doi_bay      vùng ngẫu nhiên 101–112, pin và 2–4 drone
    python TV3/thi_nghiem_mo_rong.py ruong_that   49 ruộng thật của Fields2Benchmark

Các cách chia chuyến dùng cùng ngân sách 0,3 giây CPU mỗi lần chạy, 30 seed:
    cat_tham_lam   tối ưu một tour liền, rồi bay tới khi hết pin thì về
    cat_toi_uu     cùng tour đó, nhưng cắt bằng quy hoạch động
    dong_thoi      nửa thời gian tìm tour liền, nửa thời gian tối ưu thẳng mục tiêu nhiều chuyến
    tv2            cùng tour đó, cắt bằng split_by_battery của TV2 (được cắt giữa một ô; chỉ có pin)
Kết quả ghi vào TV3/results/ sau mỗi vùng; chạy lại thì chỉ tính phần còn thiếu.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from mo_hinh import FieldModel, group
from ordering import (
    BatteryObjective,
    ExactFleetSolver,
    FleetLns,
    HeldKarpSolver,
    LargeNeighborhoodSearch,
    MakespanObjective,
    PatternSelector,
    Solution,
    Solver,
    SplitAfterwards,
    TimeBudget,
    environment,
)
from ruong_that import RealField
from so_sanh_30_seed import REGIONS, WORKERS

SECONDS, SEEDS = 0.3, 30


class Fixed(Solver):
    """Trả lại một tour đã có, để hai cách cắt cùng dùng đúng một tour."""

    name = "fixed"

    def __init__(self, solution: Solution) -> None:
        self.solution = solution

    def solve(self, problem) -> Solution:
        return self.solution


def fleet_study(field: FieldModel, objectives: dict) -> dict:
    """Chạy mọi cách chia chuyến cho từng mục tiêu, trên cùng một vùng."""
    problem = field.problem
    tours = [LargeNeighborhoodSearch(TimeBudget(SECONDS), seed).solve(problem) for seed in range(SEEDS)]
    results = {}
    for name, objective in objectives.items():
        split = {
            greedy: [SplitAfterwards(objective, Fixed(tour), greedy).solve(problem) for tour in tours]
            for greedy in (True, False)
        }
        joint = [
            FleetLns(
                objective, TimeBudget(SECONDS), seed, LargeNeighborhoodSearch(TimeBudget(SECONDS / 2), seed)
            ).solve(problem)
            for seed in range(SEEDS)
        ]
        row = {"cat_tham_lam": split[True], "cat_toi_uu": split[False], "dong_thoi": joint}
        assert all(s.details["plan"].within_capacity for runs in row.values() for s in runs)
        results[name] = {
            "capacity": objective.capacity if np.isfinite(objective.capacity) else None,
            "costs": {method: [s.cost for s in runs] for method, runs in row.items()},
            "trips": {method: [len(s.details["plan"].trips) for s in runs] for method, runs in row.items()},
            "exact": ExactFleetSolver(objective).solve(problem).cost if len(problem.cells) <= 12 else None,
        }
        if isinstance(objective, BatteryObjective):
            results[name]["costs"]["tv2"] = mid_cell_split(field, tours, objective.capacity)
    return results


def mid_cell_split(field: FieldModel, tours, capacity: float) -> list[float]:
    """Tổng quãng đường khi cắt bằng hàm của TV2 (không tính năng lượng quay, để cùng mục tiêu)."""
    g, known = group(), {}
    for solution in tours:
        key = tuple(solution.tour)
        if key not in known:
            tour = field.reduction.decode(solution.tour)
            points = field.route(tour).waypoints
            sorties = g.split_by_battery(field.router, points, field.home, capacity, c_turn=0.0)
            flown = sum(g.energy(trip, c_turn=0.0) for trip in sorties)
            known[key] = float(flown + field.touch_up_price[tour].sum())  # cùng phần giá bay vét
    return [known[tuple(solution.tour)] for solution in tours]


def smallest_battery(problem) -> float:
    """Pin nhỏ nhất đủ để quét riêng từng ô rồi về nhà."""
    selector = PatternSelector(problem)
    return max(selector.cost([cell]) for cell in problem.cells)


def random_region(region) -> dict:
    field = FieldModel.random(*region)
    battery = smallest_battery(field.problem)
    objectives = {
        **{f"pin_{f}": BatteryObjective(f * battery) for f in (1.1, 1.5, 2.0)},
        **{f"{m}_drone": MakespanObjective(m) for m in (2, 3, 4)},
    }
    return {"id": region[0], "cells": len(field.cells), "studies": fleet_study(field, objectives)}


def real_field(name: str) -> dict:
    """Chất lượng LNS trên ruộng thật so với lời giải chính xác, và chia cho ba drone."""
    field = RealField(name)
    model = FieldModel.from_polygon(field.region, field.size / 20)
    problem = model.problem
    runs = [LargeNeighborhoodSearch(TimeBudget(SECONDS), seed).solve(problem) for seed in range(SEEDS)]
    return {
        "id": name,
        "holes": len(field.region.interiors),
        "vertices": field.vertices,
        "original_vertices": sum(len(r.coords) - 1 for r in (field.original.exterior, *field.original.interiors)),
        "hectares": field.original.area / 1e4,
        "area_error_percent": field.area_error,
        "spacing": model.spacing,
        "cells": len(model.cells),
        "sweeps": len(model.sweeps.nodes) - 1,
        "reduced": problem.n_nodes - 1,
        "lns": [run.cost for run in runs],
        "exact": HeldKarpSolver().solve(problem).cost if len(problem.cells) <= 14 else None,
        "fleet": fleet_study(model, {"3_drone": MakespanObjective(3)}),
    }


STUDIES = {
    "doi_bay": (random_region, REGIONS, lambda region: region[0]),
    "ruong_that": (real_field, RealField.names(), lambda name: name),
}


def main() -> None:
    study = sys.argv[1]
    work, items, key = STUDIES[study]
    path = HERE / "results" / f"{study}.json"
    reports = json.loads(path.read_text(encoding="utf-8"))["reports"] if path.exists() else []
    done = {report["id"] for report in reports}
    started = time.time()
    with ProcessPoolExecutor(WORKERS) as pool:
        for future in as_completed([pool.submit(work, item) for item in items if key(item) not in done]):
            reports = sorted([*reports, future.result()], key=lambda r: r["id"])
            path.parent.mkdir(exist_ok=True)
            path.write_text(
                json.dumps(
                    {"cpu_seconds": SECONDS, "seeds": SEEDS, "environment": environment(), "reports": reports}, indent=1
                ),
                encoding="utf-8",
            )
            print(f"{len(reports)}/{len(items)} sau {time.time() - started:.0f}s", flush=True)
    print("XONG")


if __name__ == "__main__":
    main()
