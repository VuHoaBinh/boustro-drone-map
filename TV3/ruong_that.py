"""Ruộng thật từ bộ Fields2Benchmark (Mier và cộng sự, 2024, CC BY 4.0).

Nguồn: https://zenodo.org/records/14524735 (trích từ EuroCrops: Hà Lan, Estonia, Litva).
TV3/data/fields2benchmark/ chứa 49 trong 350 ruộng: tất cả các ruộng có lỗ (vật cản).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from shapely import wkt
from shapely.geometry import Polygon

FOLDER = Path(__file__).resolve().parent / "data" / "fields2benchmark"
PHOTOS = FOLDER.with_name("anh_ruong")  # do tai_anh_ruong.py tải về
PHOTO_MARGIN = 0.06  # phần lề của ảnh quanh ruộng, theo cạnh dài
METRES_PER_DEGREE = np.radians(1.0) * 6371008.8  # bán kính trung bình Trái Đất


class RealField:
    """Một ruộng thật, đổi từ kinh/vĩ độ sang mét và giảm số đỉnh thừa.

    simplify_share: sai lệch cho phép khi giảm đỉnh, tính theo cạnh dài của ruộng. Biên
    ruộng gốc có tới hàng trăm đỉnh do số hóa; giữ hết thì phân rã ra hàng trăm ô vụn.
    Vật cản nhỏ hơn min_hole_share diện tích ruộng cũng bị bỏ qua.
    """

    def __init__(self, name: str, simplify_share: float = 0.01, min_hole_share: float = 0.001) -> None:
        self.name = name
        degrees = wkt.loads((FOLDER / f"{name}.wkt").read_text(encoding="utf-8"))
        self.centre = degrees.centroid
        self.original = self._to_metres(degrees)
        x0, y0, x1, y1 = self.original.bounds
        self.size = max(x1 - x0, y1 - y0)
        self.region = self._simplify(simplify_share * self.size, min_hole_share * self.original.area)

    @staticmethod
    def names() -> list[str]:
        return sorted(path.stem for path in FOLDER.glob("*.wkt"))

    def _to_metres(self, field: Polygon) -> Polygon:
        """Phép chiếu trụ đều quanh tâm ruộng; đủ chính xác cho ruộng vài km."""
        centre, shrink = self.centre, math.cos(math.radians(self.centre.y))
        project = lambda ring: [
            ((x - centre.x) * METRES_PER_DEGREE * shrink, (y - centre.y) * METRES_PER_DEGREE) for x, y in ring.coords
        ]
        return Polygon(project(field.exterior), [project(ring) for ring in field.interiors])

    def to_degrees(self, x, y):
        """Đổi ngược từ mét sang kinh độ, vĩ độ."""
        shrink = math.cos(math.radians(self.centre.y))
        return self.centre.x + x / (METRES_PER_DEGREE * shrink), self.centre.y + y / METRES_PER_DEGREE

    def _simplify(self, tolerance: float, min_hole_area: float) -> Polygon:
        kept = [ring for ring in self.original.interiors if Polygon(ring).area >= min_hole_area]
        return Polygon(self.original.exterior, kept).simplify(tolerance)

    @property
    def photo(self) -> Path:
        return PHOTOS / f"{self.name}.jpg"

    @property
    def frame(self) -> tuple[float, float, float, float]:
        """Khung của ảnh (trái, phải, dưới, trên) tính bằng mét trong hệ tọa độ của ruộng."""
        x0, y0, x1, y1 = self.original.bounds
        margin = PHOTO_MARGIN * self.size
        return x0 - margin, x1 + margin, y0 - margin, y1 + margin

    @property
    def area_error(self) -> float:
        """Diện tích sai khác (%) giữa ruộng gốc và ruộng đã giảm đỉnh."""
        return 100.0 * self.original.symmetric_difference(self.region).area / self.original.area

    @property
    def vertices(self) -> int:
        return sum(len(ring.coords) - 1 for ring in (self.region.exterior, *self.region.interiors))
