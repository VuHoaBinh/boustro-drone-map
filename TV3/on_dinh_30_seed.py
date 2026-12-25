"""LaneSearch ổn định tới đâu giữa các seed: 30 seed trên 10 ruộng thật, thiết lập chụp ảnh.

    python TV3/on_dinh_30_seed.py     (cần numba)

Đề yêu cầu ít nhất 30 lần chạy cho mỗi bài, còn chay_duong_quet.py chỉ đủ giờ máy cho 3 seed trên 49 ruộng.
Mười ruộng ở đây là các ruộng thứ 1, 6, 11, ... theo tên, chọn trước khi chạy. Mốc mot_huong (cả ruộng một
hướng, tỉa, rồi 20 giây CPU chỉ để xếp thứ tự) cũng chạy 30 seed.
"""

from chay_duong_quet import SECONDS, FixedLanes, prepare, real_mission
from chay_song_song import run_all
from duong_quet import LaneSearch
from ordering import TimeBudget
from ruong_that import RealField
from ung_dung import APPLICATIONS, HERE

RESULT, SEEDS = HERE / "results" / "on_dinh.json", 30
FIELDS = RealField.names()[::5]
CAMERA = APPLICATIONS[0]


def study(task: tuple[str, int]) -> dict:
    name, seed = task
    mission = real_mission(CAMERA)(name)
    field, by_cell = mission.model, mission.solve(seed)
    straight = LaneSearch(field, TimeBudget(SECONDS)).one_heading()
    ours = LaneSearch(field, TimeBudget(SECONDS), seed).solve(by_cell, straight)
    fixed = FixedLanes(field, TimeBudget(SECONDS), seed).solve(straight)
    return {"field": name, "seed": seed, "de_xuat": mission.measure(ours), "mot_huong": mission.measure(fixed)}


def show(report: dict) -> str:
    return " ".join(f"{key} {report[key]['seconds']:.1f}s" for key in ("mot_huong", "de_xuat"))


def main() -> None:
    run_all(
        RESULT,
        study,
        [(name, seed) for name in FIELDS for seed in range(SEEDS)],
        lambda report: (report["field"], report["seed"]),
        {"cpu_seconds": SECONDS},
        prepare,
        show,
    )


if __name__ == "__main__":
    main()
