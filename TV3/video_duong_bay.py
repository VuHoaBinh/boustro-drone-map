"""Video và ảnh mô phỏng đường bay trên ảnh chụp thật của ruộng, cho cả bốn ứng dụng.

    python TV3/video_duong_bay.py [ứng dụng] [tên ruộng]      (cần ffmpeg; không ghi gì thì làm cả bốn)

Ba cách bay cùng lúc trên cùng một ruộng: hai mốc và cách đề xuất. Hàng trên là cả ruộng, hàng dưới là cận cảnh
đi theo thiết bị. Phần ruộng CHƯA quét bị tối đi, nên chỗ nào sót sẽ còn tối khi bay xong.

Không ghi tên ruộng thì lấy ruộng có mức giảm TRUNG VỊ trong các ruộng có ảnh, để không chọn ruộng đẹp nhất.
Thiết bị bay đúng tốc độ và dừng đúng thời gian quay của ứng dụng; thời gian trên video phải bằng số đo.
Đường bay lấy từ tệp kết quả ghi trong SAVED (seed 0), không tính lại. Hình của vệt quét là hình dùng để đo độ phủ.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
import numpy as np
import shapely

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.markers import MarkerStyle
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from matplotlib.transforms import Affine2D

from mo_hinh import Swath, common, group, heading
from ordering import BatteryObjective
from ung_dung import BY_NAME, Application
from ve_ruong import COLOURS, CREDIT, EDGE, Scene, outline_of, photographed

FRAMES, FPS, HOLD = 600, 25, 75
SCREEN = (19.2, 10.8)  # inch, 100 điểm ảnh mỗi inch: Full HD
STEPS = (0.25, 0.5, 0.75, 1.0)  # các thời điểm của hình từng bước
CLOSE_UP = 4.5  # cạnh dài của khung cận cảnh, tính bằng số vệt quét
TITLES = {
    "chup_anh": "Chụp ảnh, một drone",
    "phun_thuoc": "Phun thuốc, một drone có giới hạn pin",
    "cuu_nan_3_drone": "Tìm kiếm cứu nạn, ba drone",
    "robot_cat_co": "Robot cắt cỏ",
}
SAVED = {
    "chup_anh": "duong_quet",
    "phun_thuoc": "ung_dung_de_xuat",
    "cuu_nan_3_drone": "ung_dung_de_xuat",
    "robot_cat_co": "ung_dung_de_xuat",
}
SHOWN = {
    "tsp": "Mốc 1: TSP theo ô",
    "mot_huong": "Mốc 2: một hướng quét",
    "de_xuat": "Đề xuất: LNS đường quét",
}


def solid(*corners) -> Outline:
    return Outline([*corners, corners[0]], closed=True)


def quadcopter() -> Outline:
    """Thân, hai thanh chéo và bốn cánh quạt; mũi hướng theo trục x."""
    arms = [
        solid((-0.7, -0.62), (0.62, 0.7), (0.7, 0.62), (-0.62, -0.7)),
        solid((-0.62, 0.7), (0.7, -0.62), (0.62, -0.7), (-0.7, 0.62)),
    ]
    rotors = [Outline.circle((x, y), 0.32) for x in (-0.7, 0.7) for y in (-0.7, 0.7)]
    body = solid((-0.35, -0.22), (0.3, -0.22), (0.62, 0.0), (0.3, 0.22), (-0.35, 0.22))
    return Outline.make_compound_path(*arms, *rotors, body)


def mower() -> Outline:
    """Thân máy và bốn bánh; mũi máy hướng theo trục x."""
    body = solid((-0.8, -0.5), (0.5, -0.5), (1.0, 0.0), (0.5, 0.5), (-0.8, 0.5))
    wheels = [
        solid((x, y), (x + 0.5, y), (x + 0.5, y + 0.25), (x, y + 0.25)) for x in (-0.75, 0.05) for y in (-0.8, 0.55)
    ]
    return Outline.make_compound_path(body, *wheels)


DEVICE = {"robot_cat_co": mower()}


class Flight:
    """Vị trí và hướng của thiết bị theo thời gian trên một chuyến, bắt đầu lúc start."""

    def __init__(self, waypoints, application: Application, start: float) -> None:
        points = np.array(waypoints, float)
        moved = np.r_[True, np.hypot(*np.diff(points, axis=0).T) > 1e-9]
        self.points = points[moved]
        legs = np.hypot(*np.diff(self.points, axis=0).T) / application.speed
        turning = np.array([group().count_turns(self.points[i : i + 3]) for i in range(len(legs) - 1)] + [0])
        self.arrivals = start + np.cumsum(legs + np.r_[0, turning[:-1]] * application.turn_seconds)
        leave = self.arrivals + turning * application.turn_seconds
        self.clock = np.r_[start, np.c_[self.arrivals, leave].ravel()]
        self.track = np.vstack([self.points[:1], np.repeat(self.points[1:], 2, axis=0)])
        bearings = np.repeat(np.unwrap(heading(self.points[:-1], self.points[1:]), period=360), 2)
        self.bearings = np.r_[bearings, bearings[-1]]  # quay đầu trong lúc dừng

    @property
    def start(self) -> float:
        return float(self.clock[0])

    @property
    def end(self) -> float:
        return float(self.clock[-1])

    def position(self, now: float) -> np.ndarray:
        return np.array([np.interp(now, self.clock, axis) for axis in self.track.T])

    def bearing(self, now: float) -> float:
        return float(np.interp(now, self.clock, self.bearings))

    def trail(self, now: float) -> np.ndarray:
        return np.vstack([self.track[self.clock <= now], self.position(now)])


def flights_of(routes, application: Application) -> list[Flight]:
    """Có giới hạn pin thì một drone bay lần lượt các chuyến; nếu không, mỗi chuyến một drone, bay cùng lúc."""
    in_turn, flights, start = isinstance(application.objective(1.0), BatteryObjective), [], 0.0
    for route in routes:
        flights.append(Flight(route, application, start))
        start = flights[-1].end if in_turn else 0.0
    return flights


class Swept:
    """Phần đã quét của một chuyến, lớn dần theo thời gian (now không được giảm)."""

    def __init__(self, flight: Flight, swath: Swath, region) -> None:
        self.flight, self.swath, self.region = flight, swath, region
        self.strips = self._strips(np.stack([flight.points[:-1], flight.points[1:]], axis=1))
        self.finished, self.area, self.edges = 0, shapely.Polygon(), [np.full((1, 2), np.nan)]

    def _strips(self, legs) -> np.ndarray:
        return common(self.swath.over(legs), self.region)

    def frame(self, now: float) -> np.ndarray:
        """Viền của vệt ngay dưới thiết bị."""
        angle, middle = np.radians(self.flight.bearing(now)), self.flight.position(now)
        ahead = 1e-3 * np.array([np.cos(angle), np.sin(angle)])
        return shapely.get_coordinates(self.swath.over([(middle - ahead, middle + ahead)])[0])

    def until(self, now: float):
        arrived = int(np.searchsorted(self.flight.arrivals, now, side="right"))
        for strip in self.strips[self.finished : arrived]:
            if strip.difference(self.area).area > 0.6 * strip.area:  # đoạn quay đầu, bay nối qua chỗ đã quét: bỏ
                self.edges += [shapely.get_coordinates(strip), np.full((1, 2), np.nan)]
            self.area = shapely.union(self.area, strip)
        self.finished = arrived
        if arrived == len(self.strips):
            return self.area
        flying = self._strips([(self.flight.points[arrived], self.flight.position(now))])[0]
        return shapely.union(self.area, flying)


class View:
    """Một khung nhìn: ảnh thật, phần chưa quét tối đi, mép từng vệt, đường bay và thiết bị."""

    def __init__(self, axis, scene: Scene, colours: list[str], device: Outline, size: float) -> None:
        self.axis, self.device, self.frame = axis, device, scene.field.frame
        scene.draw(axis)
        style = {"transform": axis.transData, "lw": 0}
        self.dark = axis.add_patch(PathPatch(outline_of(scene.region), facecolor="black", alpha=0.55, **style))
        self.tints = [axis.add_patch(PathPatch(Outline([(0, 0)]), facecolor=c, alpha=0.16, **style)) for c in colours]
        self.edges = [axis.plot([], [], color="white", alpha=0.75)[0] for _ in colours]
        self.trails = [axis.plot([], [], color=c, lw=1.4, path_effects=EDGE)[0] for c in colours]
        self.frames = [axis.plot([], [], color="white", lw=1.6, ls="--")[0] for _ in colours]
        self.devices = [axis.plot([], [], ls="", color=c, mec="black", mew=0.8, ms=size)[0] for c in colours]

    def scale_edges(self, swath: float) -> None:
        """Mép vệt mảnh lại khi vệt chỉ rộng vài điểm ảnh; gọi sau khi đã dàn trang."""
        pixels = np.diff(self.axis.transData.transform([(0, 0), (swath, 0)])[:, 0])[0]
        for line in self.edges:
            line.set_linewidth(min(1.0, 0.05 * pixels))

    def draw(self, now: float, swept: list[Swept], areas: list, left) -> None:
        self.dark.set_path(outline_of(left))
        for i, (part, area) in enumerate(zip(swept, areas)):
            self.tints[i].set_path(outline_of(area))
            self.edges[i].set_data(*np.vstack(part.edges).T)
            self.trails[i].set_data(*part.flight.trail(now).T)
            self.frames[i].set_data(*part.frame(now).T)
            self.devices[i].set_data(*part.flight.position(now)[:, None])
            turned = Affine2D().rotate_deg(part.flight.bearing(now))
            self.devices[i].set_marker(MarkerStyle(self.device, transform=turned))

    def follow(self, middle, side: float, shape: float) -> None:
        """Dời khung theo thiết bị, không ra khỏi ảnh."""
        half = np.array([1.0, shape]) / max(1.0, shape) * side / 2
        low, high = np.reshape(self.frame, (2, 2)).T
        x, y = np.clip(middle, low + half, np.maximum(high - half, low + half))
        self.axis.set(xlim=(x - half[0], x + half[0]), ylim=(y - half[1], y + half[1]))


class Panel:
    """Một cách bay: khung cả ruộng và, nếu có, khung cận cảnh."""

    def __init__(
        self, axes, scene: Scene, application: Application, routes, measured: dict, title: str, shape: float = 1.0
    ) -> None:
        self.title, self.measured, self.region = title, measured, scene.region
        self.close_up = CLOSE_UP * application.swath, shape
        swath = application.shape(application.swath)
        self.swept = [Swept(flight, swath, scene.region) for flight in flights_of(routes, application)]
        colours = [COLOURS[i % len(COLOURS)] for i in range(len(self.swept))]
        device = DEVICE.get(application.name, quadcopter())
        self.views = [View(axis, scene, colours, device, size) for axis, size in zip(axes, (17, 46))]
        for view in self.views:
            view.axis.plot(*routes[0][0], "*", color="white", mec="black", ms=13)
        assert abs(self.seconds - measured["seconds"]) < 1e-6 * self.seconds, "video và số đo phải cùng thời gian"

    @property
    def seconds(self) -> float:
        return max(part.flight.end for part in self.swept)

    def flying(self, now: float) -> Flight:
        """Chuyến mà khung cận cảnh đi theo: chuyến đầu tiên còn đang bay."""
        flights = [part.flight for part in self.swept]
        return next((flight for flight in flights if flight.start <= now < flight.end), flights[-1])

    def draw(self, now: float) -> None:
        areas = [part.until(now) for part in self.swept]
        left = shapely.difference(self.region, shapely.union_all(areas))
        for view in self.views:
            view.draw(now, self.swept, areas, left)
        for close in self.views[1:]:
            close.follow(self.flying(now).position(now), *self.close_up)
        done = "  XONG" if now >= self.seconds else ""
        self.views[0].axis.set_title(
            f"{self.title}\n{min(now, self.seconds):.0f} / {self.seconds:.0f} s{done}   "
            f"đã quét {np.floor(1000 * (1 - left.area / self.region.area)) / 10:.1f}%\n"
            f"cả đường bay: {self.measured['metres']:.0f} m, {self.measured['turns']} lần quay, "
            f"{self.measured['trips']} chuyến",
            fontsize=13,
            loc="left",
        )

    def scale_edges(self, swath: float) -> None:
        for view in self.views:
            view.scale_edges(swath)


def median_report(reports: list[dict]) -> dict:
    """Ruộng có mức giảm thời gian đứng giữa."""
    ratio = lambda r: np.median([run["seconds"] for run in np.atleast_1d(r["de_xuat"])]) / r["tsp"]["seconds"]
    return sorted(reports, key=ratio)[len(reports) // 2]


def saved_scene(name: str, field: str):
    """Ba đường bay đã lưu: TSP theo ô, một hướng cả ruộng và cách đề xuất."""
    reports = json.loads((HERE / "results" / f"{SAVED[name]}.json").read_text(encoding="utf-8"))["reports"]
    wanted = [field] if field else photographed()
    report = median_report([r for r in reports if r["study"] == name and r["field"] in wanted])
    return report["field"], [
        (title, np.atleast_1d(report[key])[0], report["routes"][key]) for key, title in SHOWN.items()
    ]


def caption(figure, application: Application, field: str, note: str = "") -> None:
    figure.suptitle(
        f"{TITLES[application.name]} - ruộng thật {field}   ({application.speed:g} m/s, "
        f"{application.turn_seconds:g} s mỗi lần quay, vệt quét {application.swath:g} m{note})",
        fontsize=15,
    )
    figure.text(
        0.5,
        0.008,
        f"Tối: chưa quét. Viền trắng: mép từng vệt. Nét đứt: vệt dưới thiết bị. Viền đỏ: vật cản thật. {CREDIT}",
        ha="center",
        fontsize=11,
    )


def stage(scene: Scene, count: int):
    """Khung hình Full HD, mỗi cách hai ô (cả ruộng, cận cảnh), xếp theo dáng ruộng; và tỉ lệ cao/ngang cận cảnh."""
    figure = plt.figure(figsize=SCREEN, dpi=100)
    left, right, bottom, top = scene.field.frame
    shape = (right - left) / (top - bottom)
    if shape > 1.6:  # ruộng nằm ngang: mỗi cách một hàng
        return figure, figure.subplots(count, 2, width_ratios=(2.2, 1)), 0.6
    if shape < 0.6:  # ruộng cao: cận cảnh nằm bên phải
        return figure, figure.subplots(1, 2 * count, width_ratios=(1, 1) * count).reshape(count, 2), 2.0
    return figure, figure.subplots(2, count, height_ratios=(1.7, 1)).T, 0.6


def film(application: Application, field: str, shown: list) -> list[float]:
    scene = Scene(field)
    figure, axes, shape = stage(scene, len(shown))
    panels = [
        Panel(pair, scene, application, routes, measured, title, shape)
        for pair, (title, measured, routes) in zip(axes, shown)
    ]
    longest = max(panel.seconds for panel in panels)
    caption(figure, application, field, f", tua nhanh {longest * FPS / FRAMES:.0f} lần")
    for panel in panels:
        panel.draw(0.0)
    figure.tight_layout(rect=(0, 0.03, 1, 0.96))
    for panel in panels:
        panel.scale_edges(application.swath)
    output = HERE / "video" / f"{application.name}_{field}.mp4"
    output.parent.mkdir(exist_ok=True)
    writer = FFMpegWriter(fps=FPS, extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(figure, str(output), dpi=100):
        for now in np.r_[np.linspace(0, longest, FRAMES), np.full(HOLD, longest)]:
            for panel in panels:
                panel.draw(now)
            writer.grab_frame()
    figure.savefig(HERE / "figures" / f"tv3_bay_{application.name}.jpg", dpi=100)
    plt.close(figure)
    return [panel.seconds for panel in panels]


def steps(application: Application, field: str, shown: list) -> None:
    """Hình tĩnh: mỗi cột một cách, mỗi hàng một thời điểm (tỉ lệ của thời gian bay của chính cách đó)."""
    scene = Scene(field)
    left, right, bottom, top = scene.field.frame
    shape = (right - left) / (top - bottom)
    height = min(4.0 / shape, 4.2)  # inch; ô hình rộng ít nhất 2,8 inch để đủ chỗ cho dòng tiêu đề
    size = len(shown) * max(height * shape, 2.8), len(STEPS) * (height + 0.75) + 0.8
    figure, axes = plt.subplots(len(STEPS), len(shown), figsize=size, dpi=130, squeeze=False)
    for row, share in zip(axes, STEPS):
        for axis, (title, measured, routes) in zip(row, shown):
            panel = Panel([axis], scene, application, routes, measured, title)
            panel.draw(share * panel.seconds)
            axis.set_title(axis.get_title(loc="left").rsplit("\n", 1)[0], fontsize=10, loc="left")
            panel.scale_edges(application.swath)
    figure.suptitle(f"{TITLES[application.name]} - ruộng thật {field}, từng bước", fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.99))
    figure.savefig(HERE / "figures" / f"tv3_buoc_{application.name}.jpg")
    plt.close(figure)


def main() -> None:
    for name in sys.argv[1:2] or SAVED:
        field, shown = saved_scene(name, *(sys.argv[2:3] or [""]))
        steps(BY_NAME[name], field, shown)
        print(name, field, [round(seconds, 1) for seconds in film(BY_NAME[name], field, shown)], flush=True)


if __name__ == "__main__":
    main()
