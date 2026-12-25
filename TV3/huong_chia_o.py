"""Chọn cả HƯỚNG CHIA Ô, không chỉ thứ tự bay và hướng quét, trên 49 ruộng thật.

    python TV3/huong_chia_o.py [tên ứng dụng]     (cần numba; mặc định chup_anh)

Mỗi hướng chia ô cho một bài GTSP khác nhau. Hướng ứng viên là các hướng cạnh của ruộng và vật cản
(Bähnemann và cộng sự), xếp theo tổng bề rộng nhỏ nhất của các ô (Huang 2001: tổng càng nhỏ càng ít
lần quay). DIRECTIONS hướng đứng đầu được giải đầy đủ, luôn kèm hướng mặc định của FieldModel.
TSP và cách đề xuất dùng CÙNG các hướng đó, mỗi cách tự giữ hướng tốt nhất của mình.
"""

import sys

import numpy as np
from shapely.geometry import Polygon

from chay_song_song import run_all
from mo_hinh import group
from ordering.compiled import warm_up
from ruong_that import RealField
from ung_dung import BY_NAME, HERE, Mission

DIRECTIONS, APART, SEEDS = 5, 10.0, 3  # số hướng giải đầy đủ; hai hướng cách nhau dưới 10 độ coi như một
RESULT = HERE / "results" / "huong_chia_o.json"


def total_width(region, angle: float) -> float:
    """Tổng bề rộng nhỏ nhất của các ô khi chia theo hướng angle."""
    g = group()
    return sum(g.min_width(np.array(cell.polygon.exterior.coords[:-1]))[0] for cell in g.bcd(region, angle))


def directions(region) -> list[float]:
    """Hướng mặc định, rồi các hướng cạnh theo tổng bề rộng tăng dần."""
    g = group()
    rings = (region, *map(Polygon, region.interiors))
    ranked = sorted(
        {a % 180 for ring in rings for a in g.candidate_angles(ring, extra=())},
        key=lambda angle: total_width(region, angle),
    )
    chosen = [g.min_width(np.array(region.exterior.coords[:-1]))[1] % 180]
    for angle in ranked:
        if all(abs((angle - other + 90) % 180 - 90) > APART for other in chosen):
            chosen.append(angle)
    return chosen[:DIRECTIONS]


def study(task: tuple[str, str]) -> dict:
    name, wanted = task
    region = RealField(name).region
    region = group().make_region(region.exterior.coords, [ring.coords for ring in region.interiors])
    missions = [Mission(RealField(name).region, BY_NAME[wanted], angle) for angle in directions(region)]
    plans = [[mission.solve(seed) for mission in missions] for seed in range(SEEDS)]

    def best(candidates) -> dict:
        index = min(range(len(missions)), key=lambda i: missions[i].value(candidates[i]))
        return {"direction": index, **missions[index].measure(candidates[index])}

    return {
        "field": name,
        "application": wanted,
        "angles": [m.model.angle for m in missions],
        "cells": [len(m.model.cells) for m in missions],
        "tsp_each": [m.value(m.base) for m in missions],
        "ours_each": [[m.value(p) for m, p in zip(missions, row)] for row in plans],
        "tsp": best([m.base for m in missions]),
        "ours": [best(row) for row in plans],
    }


def main() -> None:
    tasks = [(name, wanted) for wanted in sys.argv[1:] or ["chup_anh"] for name in RealField.names()]
    run_all(
        RESULT,
        study,
        tasks,
        lambda report: (report["field"], report["application"]),
        {"directions": DIRECTIONS, "seeds": SEEDS},
        warm_up,
    )


if __name__ == "__main__":
    main()
