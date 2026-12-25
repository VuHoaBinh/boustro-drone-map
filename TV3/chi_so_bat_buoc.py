"""Năm chỉ số bắt buộc của đề (độ phủ, độ dài, số lần quay, chồng lặp, thời gian tính) trên 12 vùng 101-112.

    python TV3/chi_so_bat_buoc.py     (cần numba)

Chi phí ở đây chỉ là độ dài đường bay, bề rộng quét 5, một drone. Ba cách:
    tsp      (a) thứ tự ô bằng láng giềng gần nhất + 2-opt, một hướng quét chung tốt nhất
    gtsp     (b) chọn đồng thời thứ tự ô và hướng quét từng ô, 30 seed
    de_xuat  LaneSearch, đổi cả tập đường quét, 3 seed
Mọi cách đều bay vét tới khi phủ ít nhất 99,9%. Thời gian tính là giây CPU cộng dồn từ lúc nhận đa giác,
vì gtsp xuất phát từ phương án tsp và de_xuat xuất phát từ gtsp.
"""

import time

from chay_duong_quet import SECONDS, prepare
from chay_song_song import run_all
from duong_quet import LaneSearch
from mo_hinh import Plan, group
from ordering import MakespanObjective, TimeBudget
from so_sanh_30_seed import REGIONS, SPACING
from ung_dung import HERE, Application, Mission

RESULT = HERE / "results" / "chi_so.json"
GTSP_SEEDS, LANE_SEEDS = 30, 3
LENGTH_ONLY = Application("do_dai", 1.0, 0.0, SPACING, lambda battery: MakespanObjective(1))


def measured(mission: Mission, plan: Plan, seconds: float) -> dict:
    (route,) = plan.routes()
    metrics = group().metrics(route, mission.model.region, SPACING)
    return {**metrics, "outside": mission.model.outside(route), "seconds": seconds}


def study(task: tuple[int, int]) -> dict:
    seed_of_region, holes = task
    clock, started = time.process_time, time.process_time()
    mission = Mission(group().random_region(seed_of_region, n_holes=holes), LENGTH_ONLY)
    base_seconds = clock() - started
    gtsp, plans = [], []
    for seed in range(GTSP_SEEDS):
        started = clock()
        plans.append(mission.solve(seed))
        gtsp.append(measured(mission, plans[-1], base_seconds + clock() - started))
    lanes = []
    for seed in range(LANE_SEEDS):
        started = clock()
        search = LaneSearch(mission.model, TimeBudget(SECONDS), seed)
        plan = search.solve(plans[seed], search.one_heading())
        lanes.append(measured(mission, plan, gtsp[seed]["seconds"] + clock() - started))
    return {
        "region": seed_of_region,
        "holes": holes,
        "cells": len(mission.model.cells),
        "tsp": measured(mission, mission.base, base_seconds),
        "gtsp": gtsp,
        "de_xuat": lanes,
    }


def show(report: dict) -> str:
    return " ".join(f"{key} {run['length']:.0f}" for key in ("gtsp", "de_xuat") for run in report[key][:1])


def main() -> None:
    run_all(
        RESULT,
        study,
        REGIONS,
        lambda report: (report["region"], report["holes"]),
        {"gtsp_seeds": GTSP_SEEDS, "lane_seeds": LANE_SEEDS, "lane_seconds": SECONDS},
        prepare,
        show,
    )


if __name__ == "__main__":
    main()
