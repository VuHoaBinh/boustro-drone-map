"""Các hình của phần mở rộng trong báo cáo, vẽ từ đường bay đã lưu, không tính lại.

    python TV3/ve_mo_rong.py

    tv3_mr_ban_dau.jpg      năm ruộng thật trước khi bay: biên và vật cản mà thuật toán nhận
    tv3_mr_sau_khi_bay.jpg  ba ruộng đầu sau khi chụp ảnh xong, bốn thuật toán
    tv3_mr_tien_trinh.jpg   ruộng B ở ba thời điểm, bốn thuật toán
    tv3_mr_muc_giam.png     mức giảm thời gian trên từng ruộng trong 49 ruộng
    tv3_mr_vet_rong.jpg     chụp ảnh và cứu nạn sau khi bay xong
    tv3_mr_vet_hep.jpg      phun thuốc và robot cắt cỏ sau khi chạy xong

Trong các hình sau khi bay, màu cho biết chỗ được phủ một lần, chỗ phủ lặp và chỗ chưa phủ; chấm đỏ là chỗ quay đầu;
thanh dưới mỗi ô hình so sánh thời gian với TSP theo ô. Vệt quét lấy đúng hình dùng để đo độ phủ. Ruộng A, B, C là ruộng có mức giảm thời gian (LaneSearch so với TSP) thấp nhất, trung vị và cao
nhất trong các ruộng có ảnh; D và E dùng cho hình của bốn ứng dụng.
"""

import json
from typing import NamedTuple

import matplotlib
import numpy as np
import shapely

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.patheffects import withStroke
from matplotlib.transforms import ScaledTranslation
from mo_hinh import common, group
from ung_dung import BY_NAME, HERE, Application
from ve_ruong import Scene, outline_of, photographed
from video_duong_bay import flights_of

plt.rcParams["hatch.linewidth"] = 0.5

NAMES = {"ee_field_9": "A", "ee_field_141": "B", "ee_field_59": "C", "ee_field_128": "D", "ee_field_82": "E"}
METHODS = {
    "tsp": "TSP theo ô",
    "mot_huong": "Cả ruộng một hướng",
    "theo_o": "LNS cải tiến",
    "de_xuat": "LaneSearch",
}
APPLICATIONS = {  # tên hình -> (ứng dụng, tên hiển thị, ruộng)
    "tv3_mr_vet_rong.jpg": [
        ("chup_anh", "Chụp ảnh", "ee_field_128"),
        ("cuu_nan_3_drone", "Cứu nạn, 3 drone", "ee_field_82"),
    ],
    "tv3_mr_vet_hep.jpg": [
        ("phun_thuoc", "Phun thuốc", "ee_field_141"),
        ("robot_cat_co", "Robot cắt cỏ", "ee_field_128"),
    ],
}
LINE = {"chup_anh": 0.8, "cuu_nan_3_drone": 0.7, "phun_thuoc": 0.35, "robot_cat_co": 0.12}
DOTTED = {"chup_anh", "cuu_nan_3_drone"}  # dải quét hẹp có quá nhiều chỗ quay đầu để chấm
ONCE, AGAIN, MISSED = ("#7cc4ff", 0.62), ("#0b4a9e", 0.62), ("#111111", 0.68)  # màu và độ đậm
TURN, OURS, OTHERS = "#ff2a2a", "#1f6fd0", "#8c8c8c"  # chấm quay đầu; màu của LaneSearch và của các cách khác
DRONES = (("white", "#0a0a0a"), ("#ffe14d", "#0a0a0a"), ("#ff8ad8", "#0a0a0a"))  # màu đường bay và viền của từng drone
MARKS = {
    "theo_o": ("LNS cải tiến", "o", "#7a7a7a"),
    "mot_huong": ("Cả ruộng một hướng", "^", "#ff9f1c"),
    "de_xuat": ("LaneSearch", "s", OURS),
}
TURN_ENERGY = 0.6  # một lần quay tốn bằng bay thẳng 0,6 bề rộng quét (mô hình của TV2)
OUTPUT = {"dpi": 300, "bbox_inches": "tight", "pad_inches": 0.02}
PHOTO = {**OUTPUT, "pil_kwargs": {"quality": 88}}
WIDTH, PANEL, TALLEST = 6.6, 1.58, 3.5  # inch: bề rộng chữ của báo cáo, bề rộng một ô hình, ô cao nhất


class Row(NamedTuple):
    """Một hàng của hình: một ruộng, một ứng dụng, bốn thuật toán, vẽ tới giây thứ now."""

    name: str
    scene: Scene
    report: dict
    application: Application
    now: float = np.inf


def saved(name: str) -> dict:
    """Báo cáo có kèm đường bay, tra theo (ứng dụng, ruộng)."""
    reports = json.loads((HERE / "results" / f"{name}.json").read_text(encoding="utf-8"))["reports"]
    return {(r["study"], r["field"]): r for r in reports if "routes" in r}


def first(value) -> dict:
    """Số đo của seed 0, là seed của đường bay đã lưu."""
    return value[0] if isinstance(value, list) else value


def number(value: float, digits: int = 0) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def faces(shape):
    """Chỉ giữ phần có diện tích; phép giao có thể để lại điểm và đoạn thẳng thừa."""
    return shapely.MultiPolygon([part for part in shapely.get_parts(shape) if part.area > 0])


def joined(shape, other):
    """Hợp hai hình, tọa độ làm tròn tới 1 mm để phép tính ổn định."""
    return faces(shapely.union(faces(shape), faces(other), grid_size=1e-3))


def covered(flights, application: Application, region, now: float):
    """Phần đã phủ tới giây thứ now, và phần trong đó được phủ hơn một lần."""
    scanned = repeated = shapely.Polygon()
    swath = application.shape(application.swath)
    for flight in flights:
        trail = flight.trail(min(now, flight.end))
        legs = np.stack([trail[:-1], trail[1:]], axis=1)
        moved = np.hypot(*(legs[:, 1] - legs[:, 0]).T) > 1e-6
        for strip in common(swath.over(legs[moved]), region):
            repeated = joined(repeated, shapely.intersection(scanned, strip))
            scanned = joined(scanned, strip)
    return scanned, repeated


def paint(axis, shape, tint: tuple[str, float]) -> None:
    solid = faces(shape)
    if not solid.is_empty:
        axis.add_patch(PathPatch(outline_of(solid), fc=tint[0], alpha=tint[1], lw=0))


def turning_points(trail) -> np.ndarray:
    """Những đỉnh mà bộ đếm của nhóm tính là một lần quay."""
    points = trail[np.r_[True, np.hypot(*np.diff(trail, axis=0).T) > 1e-6]]
    sharp = [group().count_turns(points[i : i + 3]) > 0 for i in range(len(points) - 2)]
    return points[1:-1][np.array(sharp, bool)]


def draw_flight(axis, row: Row, routes) -> tuple[float, int]:
    """Tô vùng phủ, vẽ đường bay; trả về tỉ lệ đã phủ và số lần quay đã vẽ."""
    flights, region = flights_of(routes, row.application), row.scene.region
    scanned, repeated = covered(flights, row.application, region, row.now)
    row.scene.draw(axis)
    for patch in axis.patches:
        patch.set_linewidth(0.7)
    paint(axis, shapely.difference(region, scanned), MISSED)
    paint(axis, shapely.difference(scanned, repeated), ONCE)
    paint(axis, repeated, AGAIN)
    width = LINE[row.application.name]
    turns = 0
    for (colour, edge), flight in zip(DRONES * len(flights), flights):
        border = [withStroke(linewidth=2.2 * width, foreground=edge)]
        trail = flight.trail(min(row.now, flight.end))
        axis.plot(*trail.T, color=colour, lw=width, path_effects=border)
        corners = turning_points(trail)
        turns += len(corners)
        if row.application.name in DOTTED:
            axis.plot(*corners.T, "o", color=TURN, mec="white", mew=0.25, ms=2.6)
    axis.plot(*routes[0][0], "*", color="white", mec="black", mew=0.5, ms=6)
    return scanned.area / region.area, turns


def legend(figure, dotted: bool, bar: str) -> None:
    mark = {"color": "none", "mfc": "white", "mec": "black"}
    star = Line2D([], [], marker="*", ms=7, label="điểm xuất phát", **mark)
    dot = Line2D([], [], marker="o", ms=3.6, label="chỗ quay đầu", **{**mark, "mfc": TURN, "mec": TURN})
    names = {"phủ một lần": ONCE, "phủ hơn một lần": AGAIN, "chưa phủ": MISSED}
    boxes = [Patch(fc=colour, alpha=alpha, label=name) for name, (colour, alpha) in names.items()]
    length = Line2D([], [], color=OTHERS, lw=3, label=bar)
    handles = [*boxes, *([dot] if dotted else []), star, length]
    style = {"fontsize": 6.4, "frameon": False, "handlelength": 1.3, "columnspacing": 1.1}
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles), **style)


def flight_facts(row: Row, measure: dict, share: float) -> tuple[str, str, float]:
    ratio = measure["seconds"] / first(row.report["tsp"])["seconds"]
    return versus(row, measure, ratio), f"{measure['turns']} lần quay, {coverage_label(measure)}", ratio


def energy_facts(row: Row, measure: dict, share: float) -> tuple[str, str, float]:
    ratio = measure["seconds"] / first(row.report["tsp"])["seconds"]
    energy = (measure["metres"] + TURN_ENERGY * row.application.swath * measure["turns"]) / 1000
    return versus(row, measure, ratio), f"{number(energy, 2)} km, {coverage_label(measure)}", ratio


def progress_facts(row: Row, measure: dict, share: float) -> tuple[str, str, float]:
    return f"đã phủ {number(np.floor(100 * share + 0.01))}%", "", share


def coverage_label(measure: dict) -> str:
    """Làm tròn xuống, để không ghi 100% khi còn sót."""
    return f"phủ {number(np.floor(10 * measure['coverage'] + 1e-6) / 10, 1)}%"


def versus(row: Row, measure: dict, ratio: float) -> str:
    change = "" if measure is first(row.report["tsp"]) else f" (−{number(100 * (1 - ratio))}%)".replace("−0%", "0%")
    return clock(row, measure) + change


def clock(row: Row, measure: dict) -> str:
    """Cả hàng dùng chung một đơn vị, theo đường bay lâu nhất."""
    longest = max(first(row.report[key])["seconds"] for key in METHODS)
    seconds = measure["seconds"]
    return f"{number(seconds)} giây" if longest < 600 else f"{number(seconds / 60, 1)} phút"


def headline(axis, big: str, small: str, fraction: float, colour: str) -> None:
    """Số chính in đậm trên ô hình, số phụ ngay dưới nó, thanh so sánh dưới ô hình."""
    axis.set_title(small, fontsize=6.4, pad=2)
    lift = 11 if small else 3
    style = {"textcoords": "offset points", "ha": "center", "fontsize": 8, "fontweight": "bold", "color": colour}
    axis.annotate(big, (0.5, 1), (0, lift), xycoords="axes fraction", **style)
    below = axis.transAxes + ScaledTranslation(0, -4 / 72, axis.figure.dpi_scale_trans)
    for end, tone in ((1.0, "#e3e3e3"), (fraction, colour)):
        axis.plot([0, end], [0, 0], color=tone, lw=3, transform=below, clip_on=False, solid_capstyle="butt")


def grid(rows: list[Row], facts, target: str) -> None:
    """Mỗi hàng một ruộng hoặc một thời điểm, mỗi cột một thuật toán."""
    ratio = lambda left, right, bottom, top: (top - bottom) / (right - left)
    heights = [min(PANEL * ratio(*row.scene.field.frame), TALLEST) + 0.4 for row in rows]
    figure, axes = plt.subplots(
        len(rows), len(METHODS), figsize=(WIDTH, sum(heights) + 0.4), height_ratios=heights, layout="constrained"
    )
    figure.get_layout_engine().set(w_pad=0.03, h_pad=0.05, wspace=0.01, hspace=0.0)
    for line, row in zip(axes, rows):
        for axis, key in zip(line, METHODS):
            measure = first(row.report[key])
            share, turns = draw_flight(axis, row, row.report["routes"][key])
            complete = 100 * share > measure["coverage"] - 0.02 and turns == measure["turns"]
            assert row.now < np.inf or complete, (row.name, key, share, turns, measure)
            headline(axis, *facts(row, measure, share), OURS if key == "de_xuat" else "#4a4a4a")
        line[0].text(
            -0.04, 0.5, row.name, transform=line[0].transAxes, rotation=90, va="center", ha="right", fontsize=8
        )
    style = {"textcoords": "offset points", "ha": "center", "fontsize": 8.5, "fontweight": "bold"}
    for axis, title in zip(axes[0], METHODS.values()):
        lift = 25 if axis.get_title() else 17
        axis.annotate(title, (0.5, 1), (0, lift), xycoords="axes fraction", **style)
    bar = "tỉ lệ đã phủ" if rows[0].now < np.inf else "thời gian so với TSP"
    legend(figure, any(row.application.name in DOTTED for row in rows), bar)
    figure.savefig(HERE / "figures" / target, **PHOTO)
    plt.close(figure)


def before(fields: list[tuple[Scene, dict]]) -> None:
    figure, axes = plt.subplots(1, len(fields), figsize=(WIDTH, 2.0), layout="constrained")
    for axis, (scene, report) in zip(axes, fields):
        scene.draw(axis)
        for patch in axis.patches:
            patch.set_linewidth(1.0)
        axis.plot(*report["routes"]["tsp"][0][0], "*", color="white", mec="black", mew=0.5, ms=7)
        facts = f"{number(scene.field.original.area / 1e4, 1)} ha, {report['cells']} ô"
        axis.set_title(f"Ruộng {NAMES[scene.field.name]}\n{facts}", fontsize=7.5, pad=3)
    figure.savefig(HERE / "figures" / "tv3_mr_ban_dau.jpg", **PHOTO)
    plt.close(figure)


def savings() -> None:
    """Mức giảm thời gian so với TSP theo ô trên cả 49 ruộng, trung vị các seed."""
    reports = json.loads((HERE / "results" / "duong_quet.json").read_text(encoding="utf-8"))["reports"]
    middle = lambda report, key: np.median([run["seconds"] for run in np.atleast_1d(report[key])])
    saving = {
        key: np.array([100 * (1 - middle(r, key) / middle(r, "tsp")) for r in reports if r["study"] == "chup_anh"])
        for key in MARKS
    }
    order = np.argsort(saving["de_xuat"])
    figure, axis = plt.subplots(figsize=(WIDTH, 2.5), layout="constrained")
    for key, (label, marker, colour) in MARKS.items():
        axis.plot(np.arange(1, len(order) + 1), saving[key][order], marker, color=colour, ms=4, label=label)
    axis.set_xlabel("49 ruộng, xếp theo mức giảm của LaneSearch", fontsize=8)
    axis.set_ylabel("Giảm thời gian\nso với TSP theo ô (%)", fontsize=8)
    axis.tick_params(labelsize=7.5)
    axis.grid(axis="y", color="#dddddd", lw=0.6)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=7.5, frameon=False, loc="upper left")
    figure.savefig(HERE / "figures" / "tv3_mr_muc_giam.png", **OUTPUT)
    plt.close(figure)


def main() -> None:
    flights = {**saved("duong_quet"), **saved("ung_dung_de_xuat")}
    photo = {field: flights["chup_anh", field] for field in photographed()}
    saving = lambda field: 1 - first(photo[field]["de_xuat"])["seconds"] / first(photo[field]["tsp"])["seconds"]
    ranked = sorted(photo, key=saving)
    chosen = [ranked[0], ranked[len(ranked) // 2 - 1], ranked[-1]]
    assert chosen == list(NAMES)[:3], chosen
    scenes, camera = {field: Scene(field) for field in NAMES}, BY_NAME["chup_anh"]
    before([(scene, photo[field]) for field, scene in scenes.items()])
    savings()
    rows = [Row(f"Ruộng {NAMES[field]}", scenes[field], photo[field], camera) for field in chosen]
    grid(rows, flight_facts, "tv3_mr_sau_khi_bay.jpg")
    finish = first(rows[1].report["de_xuat"])["seconds"]
    moments = [rows[1]._replace(name=f"Sau {number(now)} giây", now=now) for now in (40.0, 80.0, finish)]
    grid(moments, progress_facts, "tv3_mr_tien_trinh.jpg")
    for target, cases in APPLICATIONS.items():
        shown = [
            Row(f"{title} (ruộng {NAMES[field]})", scenes[field], flights[name, field], BY_NAME[name])
            for name, title, field in cases
        ]
        grid(shown, energy_facts, target)


if __name__ == "__main__":
    main()
