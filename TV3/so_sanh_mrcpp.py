"""So với đường bay mà bài MRCPP (Raxit và cộng sự, RA-L 2026) công bố, trên đúng 7 bản đồ của họ, ba drone.

    python TV3/so_sanh_mrcpp.py     (cần numba; chạy tai_mrcpp.py trước để có data/mrcpp/)

Bảng I của họ có bốn phương pháp: MRCPP, EAMCMP (RA-L 2024), DARP+MST và POPCORN+SALT. Nhóm không chạy lại
mã nào, chỉ đo các đường bay họ đã công bố bằng cùng một thước với đường bay của nhóm: năng lượng theo mô hình
của họ (nang_luong.py, phải ra lại đúng số họ ghi), độ dài, số lần quay, và độ phủ. Bài của họ không báo độ phủ.

Càng phủ ít thì bay càng ngắn, nên cách đề xuất chạy ở hai mức phủ (CONDITIONS):
    mrcpp   phủ ít nhất bằng MRCPP. MRCPP giữ đường quét cách biên một bề rộng quét để an toàn, nên bỏ sót một
            dải sát biên; cách đề xuất không bị buộc chừa biên
    du      phủ 99,9%, nhiều hơn hầu hết đường bay của ba phương pháp còn lại
Mục tiêu của nhóm là chuyến dài nhất (như MRCPP), với một góc vuông tính bằng turn_metres() mét bay thẳng. Kết
quả báo cả tổng năng lượng của đội lẫn chuyến tốn nhất.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from chay_duong_quet import SECONDS, SEEDS, prepare, proposed
from chay_song_song import run_all
from duong_quet import LaneSearch
from mo_hinh import FieldModel, group
from nang_luong import energy, turn_metres
from ordering import MakespanObjective, TimeBudget
from tai_mrcpp import FOLDER
from ung_dung import HERE, Application, Mission

RESULT = HERE / "results" / "mrcpp.json"
EARTH = 6378137.0  # m; bán kính họ dùng
FULL = 0.999  # chuẩn phủ của nhóm
SCENARIOS = ("cape", "complex_12", "complex_22", "wetland", "Island", "rect", "simple")
# Bảng I của họ ghi "—" (không có lời giải hợp lệ) cho các trường hợp này
INVALID = {("complex_12", "eamcmp"), *((name, "popcorn") for name in ("complex_12", "complex_22", "wetland", "Island"))}
METHODS = ("mrcpp", "eamcmp", "darp", "popcorn")
CONDITIONS = ("mrcpp", "du")


def read_points(path: Path) -> np.ndarray:
    """Các dòng "vĩ độ, kinh độ"; bỏ qua dòng tiêu đề."""
    pairs = re.findall(r"^\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)", path.read_text(), re.MULTILINE)
    return np.array(pairs, float)


def to_metres(degrees: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Phép chiếu trụ đều quanh origin, giống phép họ dùng khi tính năng lượng."""
    (lat, lon), (lat0, lon0) = np.radians(degrees).T, np.radians(origin)
    return EARTH * np.column_stack([(lon - lon0) * np.cos((lat + lat0) / 2), lat - lat0])


class Scenario:
    """Một bản đồ của họ và các đường bay họ công bố trên đó."""

    def __init__(self, name: str) -> None:
        self.name, folder = name, FOLDER / "Experiments" / "experiments_benchmark" / name
        zone = read_points(folder / "fly_zone.csv")
        self.origin = zone[0]
        self.swath = 2.0 * json.loads((folder / "request.json").read_text())["robot_radius"]
        self.home = to_metres(read_points(folder / "start_point.csv"), self.origin)[0]
        forbidden = [self._polygon(read_points(path)) for path in folder.glob("no_fly_zone_*.csv")]
        self.region = shapely.difference(self._polygon(zone), shapely.union_all(forbidden))

    def _polygon(self, degrees) -> Polygon:
        return Polygon(to_metres(degrees, self.origin))

    def published(self, method: str) -> dict:
        """Đo đường bay công bố: cả chuyến, và riêng phần quét không kể chặng từ nhà và về nhà."""
        whole, open_ = (self._paths(f"planner_paths_{kind}_start_end", method) for kind in ("with", "without"))
        return measured(whole, open_, self.region, self.swath)

    def _paths(self, kind: str, method: str) -> list[np.ndarray]:
        folder = FOLDER / "planner_data" / kind / self.name / method
        degrees = [read_points(path) for path in sorted(folder.glob("*.csv"))]
        degrees = [path for path in degrees if len(path) > 1]
        written = float(re.search(r"\(([\d.]+) Wh\)", next(folder.glob("energy_estimation*")).read_text())[1])
        again = sum(energy(to_metres(path, path[0])) for path in degrees)
        assert abs(again - written) < 1e-3 * written, f"{self.name} {method}: {again:.2f} Wh, họ ghi {written}"
        return [to_metres(path, self.origin) for path in degrees]


def measured(whole: list, open_: list, region, swath: float) -> dict:
    """whole: đường bay từ nhà về nhà; open_: phần quét. Mọi đoạn bay đều được tính là có quét."""
    legs = np.concatenate([np.stack([path[:-1], path[1:]], axis=1) for path in map(np.asarray, whole)])
    swept = shapely.union_all(shapely.buffer(shapely.linestrings(legs), swath / 2, cap_style="square"))
    spent = [energy(path) for path in whole]
    length = lambda paths: sum(LineString(path).length for path in paths)
    return {
        "energy": sum(spent),
        "longest": max(spent),
        "metres": length(whole),
        "turns": sum(map(group().count_turns, whole)),
        "coverage": 100 * swept.intersection(region).area / region.area,
        "open_energy": sum(map(energy, open_)),
        "open_metres": length(open_),
        "outside": sum(LineString(path).difference(region.buffer(1e-3)).length for path in open_),
        "trips": len(whole),
    }


class DepotRouter(group().Router):
    """Nhà ở ngoài vùng bay (chỉ có ở Cape, bản đồ không có vùng cấm): chặng đi và về bay thẳng, như của họ."""

    def __init__(self, region, home) -> None:
        self.home = np.asarray(home, float)
        super().__init__(region)

    def visible(self, A, B) -> np.ndarray:
        at_home = lambda points: (np.asarray(points, float) == self.home).all(axis=1)
        return super().visible(A, B) | at_home(A)[:, None] | at_home(B)


class DepotField(FieldModel):
    def _router(self):
        inside = self.region.covers(Point(self.home))
        return super()._router() if inside else DepotRouter(self.region, self.home)


def mission_for(scenario: Scenario, coverage: float) -> Mission:
    """Bài toán ba drone, phủ ít nhất tỉ lệ coverage của bản đồ."""

    def build(*arguments, **options) -> FieldModel:
        field = DepotField.from_polygon(*arguments, home=scenario.home, **options)
        field.COVERAGE = coverage
        return field

    application = Application("mrcpp", 1.0, turn_metres(), scenario.swath, lambda battery: MakespanObjective(3), 0.1)
    return Mission(scenario.region, application, build=build)


def flown(scenario: Scenario, plan) -> dict:
    routes = plan.routes()
    sweeping = [np.flatnonzero(np.array(route.kinds) == "pass") for route in routes]
    open_ = [route.waypoints[legs[0] : legs[-1] + 2] for route, legs in zip(routes, sweeping)]
    report = measured([route.waypoints for route in routes], open_, scenario.region, scenario.swath)
    assert report["outside"] < 1e-3, f"bay ra ngoài {report['outside']:.3f} m"
    return report


def study(task: tuple[str, str]) -> dict:
    name, condition = task
    scenario = Scenario(name)
    theirs = {m: {**scenario.published(m), "valid": (name, m) not in INVALID} for m in METHODS}
    mission = mission_for(scenario, {"mrcpp": theirs["mrcpp"]["coverage"] / 100, "du": FULL}[condition])
    start = LaneSearch(mission.model, TimeBudget(SECONDS)).one_heading()
    plans, steps = zip(*(proposed(mission, [mission.solve(seed), start], seed) for seed in range(SEEDS)))
    return {
        "scenario": name,
        "condition": condition,
        "swath": scenario.swath,
        "hectares": scenario.region.area / 1e4,
        "steps": steps,
        "theirs": theirs,
        "de_xuat": [flown(scenario, plan) for plan in plans],
        "routes": [route.waypoints for route in plans[0].routes()],
    }


def show(report: dict) -> str:
    rows = {**report["theirs"], "de_xuat": report["de_xuat"][0]}
    line = "{} {energy:.1f} Wh (chuyến tốn nhất {longest:.1f}) {metres:.0f} m {coverage:.1f}%"
    return " | ".join(line.format(key, **run) for key, run in rows.items())


def main() -> None:
    tasks = [(name, condition) for condition in sys.argv[1:] or CONDITIONS for name in SCENARIOS]
    run_all(
        RESULT,
        study,
        tasks,
        lambda report: (report["scenario"], report["condition"]),
        {"cpu_seconds": SECONDS, "seeds": SEEDS, "drones": 3},
        prepare,
        show,
    )


if __name__ == "__main__":
    main()
