"""So với PUGS (Granadeno và Cleland-Huang, ICRA 2026) trên đúng 13 vùng thử của họ.

    python TV3/so_sanh_pugs.py     (cần numba)

Vùng và đường bay của họ (data/pugs13/, giấy phép MIT) lấy từ github.com/TonyAlarcon/
Coverage-Path-Planning-PUGS; đường bay do chính mã của tác giả sinh ra, không cài lại.
Bề rộng quét bằng 1 (một ô lưới). Hai luật chấm:
    luat_cua_ho    đường mở, bắt đầu và kết thúc ở đâu cũng được. Đường của họ được bay ra ngoài vùng;
                   đường của nhóm thì không, và cũng không được tối ưu cho đường mở
    luat_chung     xuất phát và về cùng một điểm, không ra ngoài vùng; đường của họ giữ nguyên các lượt
                   quét và thứ tự, chỉ đoạn nối đổi thành đường ngắn nhất trong vùng
Giải với hai mức phí quay: 0 (chỉ độ dài, thước đo chính của họ) và 2 bề rộng quét.
"""

import json
import sys

import numpy as np
import shapely
from shapely import wkt
from shapely.geometry import LineString

from chay_duong_quet import SECONDS, SEEDS, prepare
from chay_song_song import run_all
from duong_quet import SHORTEST, LaneSearch, Lanes
from mo_hinh import FieldModel, group
from ordering import TimeBudget
from ung_dung import HERE

DATA, RESULT = HERE / "data" / "pugs13", HERE / "results" / "pugs.json"
TURN_COSTS, FULL = (0.0, 2.0), 0.9999  # họ phủ 100%, nên ở đây đòi 99,99% thay vì 99,9%


def lanes_in(points: np.ndarray) -> np.ndarray:
    """Các lượt quét trong dãy tâm ô lưới: đoạn thẳng dài nhất gồm các bước dài đúng một ô."""
    steps = np.diff(points, axis=0)
    unit = np.isclose(np.abs(steps).sum(axis=1), 1) & np.isclose(np.abs(steps).max(axis=1), 1)
    lanes, start = [], 0
    for i in range(1, len(points)):
        straight = unit[i - 1] and (i - 1 == start or np.allclose(steps[i - 1], steps[i - 2]))
        if not straight:
            lanes.append((points[start], points[i - 1]))
            start = i
    lanes.append((points[start], points[-1]))
    tiny = np.array([SHORTEST / 2, 0.0])  # lượt chỉ có một ô vẫn cần một hướng bay
    return np.array([(a, b) if np.any(a != b) else (a - tiny, b + tiny) for a, b in lanes])


def measured(points, region) -> dict:
    line = LineString(points)
    return {
        "length": line.length,
        "turns": group().count_turns(points),
        "outside": line.difference(region.buffer(1e-6)).length,
    }


def judged(field: FieldModel, plan) -> dict:
    """Đường khép kín của plan, và phần từ đầu lượt quét đầu tới cuối lượt quét cuối."""
    route = plan.routes()[0]
    sweeping = [i for i, kind in enumerate(route.kinds) if kind == "pass"]
    return {
        "closed": measured(route.waypoints, field.region),
        "open": measured(route.waypoints[sweeping[0] : sweeping[-1] + 2], field.region),
        "coverage": group().metrics(route, field.region, field.spacing)["coverage_pct"],
        "lanes": len(sweeping),
    }


def study(task: tuple[str, float]) -> dict:
    name, turn_cost = task
    field = FieldModel.from_polygon(wkt.loads((DATA / f"{name}.wkt").read_text()).simplify(0), 1.0, turn_cost)
    field.COVERAGE = FULL
    published = json.loads((DATA / "duong_bay.json").read_text())[name]
    theirs, plans = {}, {}
    for kind, run in published.items():
        points = np.array(run["cells"], float)[:, ::-1] + 0.5  # họ ghi (hàng, cột)
        theirs[kind] = {"original": measured(points, field.region)}
        lines = lanes_in(points)
        if shapely.covers(field.region, shapely.linestrings(lines)).all():  # Li lấp lỗ rồi quét cả trong vật cản
            plans[kind] = LaneSearch(field, TimeBudget(1))._plan(Lanes.of(field, lines), np.arange(len(lines)))
            theirs[kind] |= judged(field, plans[kind])
    ours = {"tu_dau": [], "tu_pugs": []}
    for seed in range(SEEDS):
        search = lambda: LaneSearch(field, TimeBudget(SECONDS), seed)
        ours["tu_dau"].append(judged(field, search().solve(search().one_heading())))
        ours["tu_pugs"].append(judged(field, search().solve(plans["ours"])))
    return {"region": name, "turn_cost": turn_cost, "theirs": theirs, "ours": ours}


def show(report: dict) -> str:
    theirs, ours = report["theirs"]["ours"], report["ours"]["tu_dau"][0]
    paths = {
        "PUGS gốc": theirs["original"],
        "PUGS luật chung": theirs["closed"],
        "nhóm mở": ours["open"],
        "nhóm kín": ours["closed"],
    }
    return " | ".join(f"{name} {path['length']:.1f} m, {path['turns']} lần quay" for name, path in paths.items())


def main() -> None:
    names = sys.argv[1:] or sorted(path.stem for path in DATA.glob("*.wkt"))
    run_all(
        RESULT,
        study,
        [(name, cost) for name in names for cost in TURN_COSTS],
        lambda report: (report["region"], report["turn_cost"]),
        {"cpu_seconds": SECONDS, "seeds": SEEDS},
        prepare,
        show,
    )


if __name__ == "__main__":
    main()
