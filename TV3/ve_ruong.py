"""Vẽ một ruộng thật trên ảnh chụp từ trên cao, cùng đường bay; dùng chung cho hình trong báo cáo và video."""

import matplotlib.pyplot as plt
import numpy as np
import shapely
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline
from matplotlib.patheffects import withStroke

from mo_hinh import group
from ruong_that import RealField

COLOURS = ("#ffe100", "#00e5ff", "#ff5df2", "#ff9d2e", "#9dff57", "#ffffff")
EDGE = [withStroke(linewidth=2.6, foreground="black")]  # viền đen để đường bay nổi trên ảnh
CREDIT = "Ảnh nền: Maa- ja Ruumiamet (Estonia). Ruộng: Fields2Benchmark, CC BY 4.0."


def photographed() -> set[str]:
    """Các ruộng có ảnh chụp từ trên cao."""
    return {name for name in RealField.names() if RealField(name).photo.exists()}


def outline_of(shape) -> Outline:
    """Đường bao (kể cả lỗ) của một hoặc nhiều đa giác; normalize cho biên ngoài và lỗ ngược chiều để lỗ không bị tô."""
    rings = shapely.get_rings(shapely.get_parts(shapely.normalize(shape)))
    return Outline.make_compound_path(*(Outline(shapely.get_coordinates(ring), closed=True) for ring in rings))


class Scene:
    """Vùng bay mà thuật toán nhận, đặt đúng chỗ trên ảnh thật của ruộng."""

    def __init__(self, name: str) -> None:
        self.field = RealField(name)
        rings = self.field.region
        self.region = group().make_region(rings.exterior.coords, [ring.coords for ring in rings.interiors])

    def grid(self, count: int) -> tuple[int, int]:
        """Ruộng nằm ngang thì xếp các ô hình theo cột, ngược lại theo hàng."""
        left, right, bottom, top = self.field.frame
        return (count, 1) if right - left > 1.6 * (top - bottom) else (1, count)

    def size(self, count: int, width: float = 12.8, titles: float = 1.9) -> tuple[float, float]:
        """Khổ hình (inch) vừa khít count ô hình; số điểm ảnh là số chẵn để nén được thành video."""
        left, right, bottom, top = self.field.frame
        rows, columns = self.grid(count)
        height = rows * (width / columns * (top - bottom) / (right - left) + 0.6) + titles
        return width, round(min(max(height, 5.0), 9.6) * 50) / 50

    def outline(self, axis, rings, **style):
        path = Outline.make_compound_path(*(Outline(np.array(ring.coords)) for ring in rings))
        return axis.add_patch(PathPatch(path, transform=axis.transData, **style))

    def draw(self, axis):
        """Vẽ ảnh, biên ruộng và vật cản; trả về hình bao của phần được bay."""
        axis.imshow(plt.imread(self.field.photo), extent=self.field.frame)
        inside = self.outline(
            axis, [self.region.exterior, *self.region.interiors], facecolor="none", edgecolor="white", lw=1.2
        )
        self.outline(axis, self.region.interiors, facecolor="#ff000022", edgecolor="red", lw=1.6, hatch="/")
        axis.set_aspect("equal")
        axis.axis("off")
        return inside


def draw_routes(axis, routes, width: float = 1.2) -> None:
    for index, route in enumerate(routes):
        axis.plot(*np.array(route).T, color=COLOURS[index % len(COLOURS)], lw=width, path_effects=EDGE)
    axis.plot(*routes[0][0], "*", color="white", mec="black", ms=11)
