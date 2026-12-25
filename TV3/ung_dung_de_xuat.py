"""Cách đề xuất (LaneSearch) cho phun thuốc và robot cắt cỏ trên 49 ruộng thật.

    python TV3/ung_dung_de_xuat.py [ứng dụng] [tên ruộng]     (cần numba; không ghi gì thì chạy cả hai ứng dụng)

chay_duong_quet.py đã làm việc này cho hai ứng dụng dùng máy ảnh. Ở đây mỗi ruộng chạy một seed, với cùng các
mốc (theo ý tưởng của các bài đã công bố) và cùng SECONDS giây CPU cho mỗi cách theo đường quét:
    tsp        một hướng quét chung tốt nhất cho mọi ô
    theo_o     GTSP theo ô (Bähnemann và cộng sự 2019)
    it_duong   mỗi ô lấy hướng ít lượt nhất (Bochkarev và Smith 2016; Höffmann 2023)
    mot_huong  cả ruộng một hướng (Hameed 2011; MRCPP 2026 khi có nhiều drone)
Đường tìm được rồi mới chia thành các chuyến vừa pin (phun thuốc) hoặc cho ba drone (cứu nạn).
Vệt của đầu phun và đĩa cắt là hình tròn, không trùm hai góc ở đầu đường như khung ảnh vuông của máy ảnh.
"""

import sys

from chay_duong_quet import SECONDS, fewest_lines, measured, prepare, run_seed
from chay_song_song import run_all
from duong_quet import LaneSearch
from ordering import TimeBudget
from ruong_that import RealField
from ung_dung import BY_NAME, HERE, Mission

RESULT = HERE / "results" / "ung_dung_de_xuat.json"


def study(task: tuple[str, str], seed: int = 0) -> dict:
    name, field = task
    mission = Mission(RealField(field).region, BY_NAME[name])
    one_heading = LaneSearch(mission.model, TimeBudget(SECONDS)).one_heading()
    plans, steps = run_seed(mission, {"mot_huong": one_heading, "it_duong": fewest_lines(mission)}, seed)
    plans["tsp"] = mission.base
    return {
        "study": name,
        "field": field,
        "cells": len(mission.model.cells),
        "swath": mission.model.spacing,
        "steps": steps,
        **{key: measured(mission, plan) for key, plan in plans.items()},
        "routes": {key: [route.waypoints for route in plan.routes()] for key, plan in plans.items()},
    }


def show(report: dict) -> str:
    keys = ("tsp", "theo_o", "it_duong", "mot_huong", "de_xuat")
    return " ".join(f"{key} {report[key]['seconds']:.0f}s" for key in keys)


def main() -> None:
    wanted, fields = sys.argv[1:2] or ("phun_thuoc", "robot_cat_co"), sys.argv[2:3] or RealField.names()
    run_all(
        RESULT,
        study,
        [(name, field) for name in wanted for field in fields],
        lambda report: (report["study"], report["field"]),
        {"cpu_seconds": SECONDS, "seeds": 1},
        prepare,
        show,
    )


if __name__ == "__main__":
    main()
