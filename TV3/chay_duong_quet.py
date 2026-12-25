"""LNS trên tập đường quét, so với các mốc cùng ngân sách, trên 49 ruộng thật và 20 vùng để dành.

    python TV3/chay_duong_quet.py [chup_anh | vung_de_danh | cuu_nan_3_drone ...]     (cần numba)

    chup_anh         49 ruộng thật, một drone chụp ảnh
    vung_de_danh     vùng ngẫu nhiên 321-340, chưa từng dùng khi phát triển thuật toán
    cuu_nan_3_drone  49 ruộng thật, ba drone; tập đường tìm được rồi mới chia cho ba chuyến
Chỉ dùng cho máy ảnh, vì vệt quét được tính nhô thêm d/2 ở hai đầu đường. Mọi cách phủ ít nhất 99,9%.

Hai cách theo ô, không đổi các lượt quét:
    tsp        một hướng quét chung tốt nhất cho mọi ô (Mission.base)
    theo_o     GTSP theo ô (Mission.solve)
Ba mốc CHỌN tập đường trước, tỉa, rồi dùng SECONDS giây CPU chỉ để xếp thứ tự (FixedLanes). Chúng theo ý tưởng
của các bài đã công bố, KHÔNG phải mã của họ; bước bay vét, bước tỉa và bộ giải thứ tự là của nhóm:
    tsp_tia    các đường của tsp
    it_duong   chia ô, mỗi ô lấy hướng có ít lượt nhất (Bochkarev và Smith 2016; Höffmann 2023)
    mot_huong  cả ruộng một hướng, không chia ô, thử mọi hướng cạnh (Hameed 2011; MRCPP 2026 khi có nhiều drone)
Cách đề xuất:
    de_xuat    LaneSearch, SECONDS giây CPU, xuất phát từ phương án rẻ hơn trong theo_o và mot_huong
"""

import sys
import time

import numpy as np

from chay_song_song import run_all
from duong_quet import LaneSearch
from mo_hinh import Plan, group
from ordering import GtspProblem, MakespanObjective, TimeBudget
from ordering.compiled import CompiledLns, warm_up
from ruong_that import RealField
from ung_dung import APPLICATIONS, HERE, Application, Mission

SECONDS, SEEDS = 20.0, 3
REGIONS = [(321 + i, 3 + i // 3) for i in range(20)]  # (seed của vùng, số lỗ)
RESULT = HERE / "results" / "duong_quet.json"


def prepare() -> None:
    """Biên dịch trước, để thời gian biên dịch không tính vào ngân sách."""
    warm_up()
    mission = Mission(RealField("ee_field_176").region, APPLICATIONS[0])
    LaneSearch(mission.model, TimeBudget(0.01)).solve(mission.base)


def real_mission(application: Application):
    return lambda name: Mission(RealField(name).region, application)


def new_mission(name: str) -> Mission:
    """Vùng ngẫu nhiên: bề rộng quét bằng 1/16 cạnh hình vuông cùng diện tích, một lần quay bằng hai bề rộng."""
    seed, holes = map(int, name.split("_"))
    region = group().random_region(seed, n_holes=holes)
    assert len(region.interiors) == holes, "bộ sinh không đặt đủ vật cản"
    swath = float(np.sqrt(region.area)) / 16
    return Mission(region, Application("vung_de_danh", 1.0, 2 * swath, swath, lambda battery: MakespanObjective(1)))


CAMERA = [a for a in APPLICATIONS if a.name in ("chup_anh", "cuu_nan_3_drone")]
STUDIES = {
    "vung_de_danh": (new_mission, ["_".join(map(str, region)) for region in REGIONS]),
    **{a.name: (real_mission(a), RealField.names()) for a in CAMERA},
}


def share(mission: Mission, plan: Plan, seed: int) -> Plan:
    """Chia lại các đường quét của plan cho các chuyến theo mục tiêu của ứng dụng, vẫn phủ đủ."""
    solve, sweeps = mission.solver(seed), plan.sweeps
    trips = solve(GtspProblem(sweeps.C, sweeps.cluster))
    return plan.field.finish(Plan(plan.field, sweeps, trips), solve)


class FixedLanes(LaneSearch):
    """Tỉa các đường của plan rồi dùng cả ngân sách để xếp thứ tự; không đổi tập đường."""

    def solve(self, plan: Plan) -> Plan:
        lanes, *_ = self._ordered(self.lanes_of(plan))
        problem = GtspProblem(lanes.cost, (np.arange(2 * len(lanes) + 1) + 1) // 2)
        found = CompiledLns(self.budget, int(self.rng.integers(2**31))).solve(problem)
        order = np.array([problem.cluster[v] for v in found.tour if v]) - 1
        return min(self._plan(lanes, order), plan, key=lambda candidate: candidate.total)


def fewest_lines(mission: Mission) -> Plan:
    """Mỗi ô quét theo hướng ít lượt nhất (bằng nhau thì đường ngắn hơn), rồi bay vét cho đủ phủ."""
    field = mission.model
    nodes, price = field.sweeps.nodes, field.touch_up_price
    problem = GtspProblem(field.sweeps.C, field.sweeps.cluster)
    fewest = lambda v: (nodes[v].n_pass, nodes[v].length + price[v])
    chosen = [min(problem.members(cell), key=fewest) for cell in problem.cells]
    return field.finish(Plan(field, field.sweeps, [[0, *map(int, chosen)]]), mission.solver(0))


def best_shared(mission: Mission, plans: list[Plan], seed: int) -> Plan:
    """Phương án tốt nhất trong plans, giữ nguyên cách chia chuyến hoặc chia lại."""
    return min([*plans, *(share(mission, plan, seed) for plan in plans)], key=mission.value)


def proposed(mission: Mission, sources: list[Plan], seed: int) -> tuple[Plan, int]:
    """Phương án của cách đề xuất, xuất phát từ sources, và số vòng LaneSearch đã chạy."""
    search = LaneSearch(mission.model, TimeBudget(SECONDS), seed)
    return best_shared(mission, [search.solve(*sources), *sources], seed), search.budget.steps


def run_seed(mission: Mission, starts: dict[str, Plan], seed: int) -> tuple[dict[str, Plan], int]:
    """Phương án của mọi cách với một seed, và số vòng LaneSearch đã chạy."""
    field, by_cell = mission.model, mission.solve(seed)
    plans = {"theo_o": by_cell}
    for key, start in starts.items():
        fixed = FixedLanes(field, TimeBudget(SECONDS), seed).solve(start)
        plans[key] = best_shared(mission, [fixed, start], seed)
    plans["de_xuat"], steps = proposed(mission, [by_cell, starts["mot_huong"]], seed)
    return plans, steps


def measured(mission: Mission, plan: Plan) -> dict:
    lanes = sum(len(plan.sweeps.nodes[v].passes) for trip in plan.trips for v in trip[1:])
    report = {**mission.measure(plan), "lanes": lanes}
    assert report["coverage"] >= 100 * mission.model.COVERAGE - 1e-6, f"chỉ phủ {report['coverage']:.3f}%"
    return report


def study(task: tuple[str, str]) -> dict:
    kind, name = task
    mission = STUDIES[kind][0](name)
    field, started = mission.model, time.process_time()
    starts = {"mot_huong": LaneSearch(field, TimeBudget(SECONDS)).one_heading()}
    prepared = time.process_time() - started
    starts |= {"tsp_tia": mission.base, "it_duong": fewest_lines(mission)}
    runs, steps = zip(*(run_seed(mission, starts, seed) for seed in range(SEEDS)))
    return {
        "study": kind,
        "field": name,
        "cells": len(field.cells),
        "swath": field.spacing,
        "steps": steps,
        "prepared": prepared,
        "tsp": measured(mission, mission.base),
        **{key: [measured(mission, plans[key]) for plans in runs] for key in runs[0]},
        "routes": {
            key: [route.waypoints for route in plan.routes()] for key, plan in {"tsp": mission.base, **runs[0]}.items()
        },
    }


def show(report: dict) -> str:
    change = lambda key: 100 * (report[key][0]["seconds"] / report["tsp"]["seconds"] - 1)
    return " ".join(f"{key} {change(key):+.1f}%" for key in ("theo_o", "tsp_tia", "it_duong", "mot_huong", "de_xuat"))


def main() -> None:
    tasks = [(kind, name) for kind in sys.argv[1:] or STUDIES for name in STUDIES[kind][1]]
    run_all(
        RESULT,
        study,
        tasks,
        lambda report: (report["study"], report["field"]),
        {"cpu_seconds": SECONDS, "seeds": SEEDS},
        prepare,
        show,
    )


if __name__ == "__main__":
    main()
