"""Từ một vùng bay tới bài toán GTSP, dùng nguyên phần hình học của TV1, TV2, TV4."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import shapely
from shapely.geometry import LineString

from ordering import DominanceReduction, GtspProblem, SingleDirectionTsp, Solution

GRID = 1e-6  # m; làm tròn tọa độ khi giao/hợp/hiệu, nếu không các cạnh gần trùng nhau gây lỗi hình học
POLYGON, MULTIPOLYGON = shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON
NOTEBOOK = Path(__file__).resolve().parent / "TV3_thu_tu_o.ipynb"


@lru_cache(maxsize=1)
def group() -> SimpleNamespace:
    """Các hàm của TV1, TV2, TV4 chép trong mục 0 của notebook TV3."""
    space = {"__name__": "__main__"}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        source = "".join(cell["source"])
        if source.startswith(("# ===== TV1", "# ===== TV2", "# ===== TV4")):
            exec(source, space)
    return SimpleNamespace(**space)


@dataclass(frozen=True)
class SafeSweep:
    """Một cách quét mà bước chuyển giữa hai lượt cũng đi theo đường ngắn nhất trong vùng bay.

    SweepPattern của TV2 nối thẳng cuối lượt này với đầu lượt sau. Nếu biên ô lõm vào giữa
    hai lượt thì đoạn thẳng đó cắt vật cản hoặc ra ngoài vùng.
    """

    cell_id: int
    theta: float
    waypoints: list
    kinds: list  # "pass" (lượt quét) hoặc "step" (chuyển lượt) của từng đoạn
    n_pass: int

    entry = property(lambda self: self.waypoints[0])
    exit = property(lambda self: self.waypoints[-1])
    length = property(lambda self: float(np.linalg.norm(np.diff(self.waypoints, axis=0), axis=1).sum()))

    @cached_property
    def passes(self) -> tuple:
        """Các lượt quét, không kể chiều bay và thứ tự bay."""
        legs = zip(self.waypoints, self.waypoints[1:], self.kinds)
        return tuple(sorted(tuple(sorted((tuple(a), tuple(b)))) for a, b, kind in legs if kind == "pass"))

    @property
    def key(self) -> tuple:
        return self.cell_id, self.passes

    @classmethod
    def routed(cls, pattern, path) -> "SafeSweep":
        """path(a, b): đường gấp khúc ngắn nhất từ a tới b trong vùng bay."""
        passes = list(zip(pattern.waypoints[::2], pattern.waypoints[1::2]))
        points, kinds = list(passes[0]), ["pass"]
        for start, end in passes[1:]:
            step = path(points[-1], start)[1:]
            points += [*step, end]
            kinds += ["step"] * len(step) + ["pass"]
        return cls(pattern.cell_id, pattern.theta, points, kinds, pattern.n_pass)


def overlay(operation, *shapes):
    """Phép giao/hợp/hiệu, chỉ giữ phần có diện tích.

    Cạnh gần trùng nhau có thể làm phép tính nhanh báo lỗi, hoặc lặng lẽ trả về hình không hợp lệ (có khi
    diện tích âm). Cả hai trường hợp đều tính lại với tọa độ làm tròn, chậm hơn nhưng chắc chắn.
    """
    try:
        found = operation(*shapes)
        sound = shapely.is_valid(found).all()
    except shapely.GEOSException:
        sound = False
    if not sound:
        found = operation(*shapes, grid_size=GRID)
    kind = shapely.get_type_id(found)
    return found if ((kind == POLYGON) | (kind == MULTIPOLYGON)).all() else shapely.buffer(found, 0.0)


def common(first, second):
    return overlay(shapely.intersection, first, second)


def remainder(area, others):
    """Phần của area nằm ngoài mọi hình trong others."""
    return overlay(shapely.difference, area, overlay(shapely.union_all, others))


def bounding_box(piece):
    """Hình chữ nhật nhỏ nhất bao mảnh; nới 1 mm để mảnh rất hẹp không suy biến thành đoạn thẳng."""
    return shapely.oriented_envelope(piece.buffer(1e-3))


def long_side(piece) -> float:
    corners = np.array(bounding_box(piece).exterior.coords)
    return float(np.linalg.norm(np.diff(corners[:3], axis=0), axis=1).max())


def heading(start, end) -> np.ndarray:
    """Hướng (độ) từ start tới end; NaN khi hai điểm trùng nhau."""
    step = np.asarray(end, float) - np.asarray(start, float)
    angle = np.degrees(np.arctan2(step[..., 1], step[..., 0]))
    return np.where(np.hypot(step[..., 0], step[..., 1]) > 1e-9, angle, np.nan)


def count_bends(headings) -> np.ndarray:
    """Số lần đổi hướng dọc trục 0; đoạn dài 0 (NaN) được bỏ qua như count_turns của TV2."""
    current, bends = headings[0], np.zeros(headings.shape[1:], dtype=int)
    for following in headings[1:]:
        bends += np.abs((following - current + 180) % 360 - 180) > 10.0  # NaN -> False
        current = np.where(np.isnan(following), current, following)
    return bends


@dataclass(frozen=True)
class Swath:
    """Vệt quét quanh một đường, rộng width. Mặc định là khung ảnh vuông: nhô thêm nửa bề rộng ở hai đầu."""

    width: float
    cap = "square"

    def over(self, lines) -> np.ndarray:
        return shapely.buffer(shapely.linestrings(np.asarray(lines, float)), self.width / 2, cap_style=self.cap)

    def overhang(self, aside) -> np.ndarray:
        """Đường được dừng trước một điểm bao xa mà vẫn phủ điểm đó, khi điểm lệch ngang aside so với đường."""
        return np.full_like(aside, self.width / 2)


class DiscSwath(Swath):
    """Vệt của đầu phun hay đĩa cắt: hình tròn, nên hai góc ở mỗi đầu đường không được phủ."""

    cap = "round"

    def overhang(self, aside) -> np.ndarray:
        inner = self.width / 2 * np.cos(np.pi / 32)  # shapely vẽ hình tròn bằng đa giác 32 cạnh nằm bên trong
        return np.sqrt(np.maximum(inner**2 - aside**2, 0.0))


class TurnCounter:
    """Số lần quay trên đường nối ngắn nhất giữa hai cách quét, kể cả lúc rời ô và vào ô.

    Con số này chỉ phụ thuộc cặp (cách quét trước, cách quét sau) nên cộng được vào
    C[u, v], và mọi thuật toán GTSP dùng lại nguyên vẹn.

    Đường nối đi qua các góc a -> ... -> b của vùng bay. Hướng bay lần lượt là: lượt quét
    cuối, tới a, đoạn đầu và đoạn cuối của a -> b, rời b, lượt quét mới.
    """

    def __init__(self, router) -> None:
        self.router, corners = router, range(len(router.V))
        chains = [[self._chain(a, b) for b in corners] for a in corners]
        self.first, self.last = (
            np.array([[heading(*chain[leg][[0, -1]]) for chain in row] for row in chains])
            for leg in (slice(2), slice(-2, None))
        )
        inside = np.array([[group().count_turns(chain) for chain in row] for row in chains])
        self.hidden = inside - count_bends(np.stack([self.first, self.last]))

    def _chain(self, a: int, b: int) -> np.ndarray:
        chain = [a]
        while chain[-1] != b:
            chain.append(self.router.nxt[chain[-1], b])
        return self.router.V[chain]

    def _reach(self, points) -> np.ndarray:
        """Khoảng cách nhìn thẳng từ các điểm tới mọi góc; vô cực nếu bị che."""
        return np.where(
            self.router.visible(points, self.router.V),
            np.linalg.norm(points[:, None] - self.router.V[None], axis=2),
            np.inf,
        )

    def between(self, exits, leaving, entries, arriving) -> np.ndarray:
        """Ma trận số lần quay từ mỗi điểm ra (hướng leaving) tới mỗi điểm vào (hướng arriving).

        Tính theo từng hàng: kiểm tầm nhìn cho mọi cặp một lúc tốn hàng chục GB khi có vài nghìn cách quét.
        """
        exits, entries = np.asarray(exits, float), np.asarray(entries, float)
        corners, to_entry = self.router.V, self._reach(entries)
        rows = []
        for start, angle, reach in zip(exits, leaving, self._reach(exits)):
            straight = self.router.visible([start], entries)[0]
            via = reach[:, None] + self.router.D
            b = (via.min(axis=0) + to_entry).argmin(axis=1)
            a = via.argmin(axis=0)[b]
            detour = np.stack(
                [heading(start, corners[a]), self.first[a, b], self.last[a, b], heading(corners[b], entries)]
            )
            line = np.full_like(detour, np.nan)
            line[0] = heading(start, entries)
            links = np.where(straight, line, detour)
            path = np.vstack([np.full(len(entries), angle), links, arriving])
            rows.append(count_bends(path) + np.where(straight, 0, self.hidden[a, b]))
        return np.array(rows)


class FieldModel:
    """Bài toán GTSP của một vùng bay, dùng nguyên phần hình học của nhóm.

    - Mỗi ô được chọn mọi hướng cạnh của cả vùng (cộng hướng cạnh của ô và hướng phân rã).
    - Bước chuyển giữa hai lượt quét đi theo đường ngắn nhất trong vùng (SafeSweep).
    - Bỏ các cách quét bị trội (DominanceReduction), không làm mất tối ưu.
    - finish() bay vét các mảnh còn sót: mỗi mảnh là một ô mới của cùng bài GTSP.

    Chi phí = độ dài đường bay + turn_cost × số lần quay (turn_cost tính bằng mét).
    """

    COVERAGE = 0.999  # finish() dừng khi phần sót dưới 0,1% diện tích

    def __init__(
        self,
        region,
        spacing: float,
        turn_cost: float = 0.0,
        angle: float | None = None,
        home=None,
        shape: type[Swath] = Swath,
    ) -> None:
        g = group()
        self.region, self.spacing, self.turn_cost, self.swath = region, spacing, turn_cost, shape(spacing)
        self.home = region.exterior.coords[0] if home is None else tuple(map(float, home))
        self.angle = g.min_width(np.array(region.exterior.coords[:-1]))[1] if angle is None else angle
        self.cells = g.bcd(region, self.angle)
        self.router = self._router()
        self.path = lru_cache(maxsize=None)(self.router.path)
        rings = (region, *map(type(region), region.interiors))
        self.angles = {self.angle, *(a for ring in rings for a in g.candidate_angles(ring, extra=()))}
        self.variants = {}  # (ô, các lượt quét) -> những cách bay đúng các lượt quét đó
        self.touch_up_ids = count(1)  # ô bay vét mang số âm
        self.extended = lru_cache(maxsize=None)(self._extended)
        self.sweeps = self.assemble([self._sweeps_of(cell, self.angles) for cell in self.cells])

    @classmethod
    def random(cls, seed: int, holes: int, spacing: float = 5.0) -> "FieldModel":
        return cls(group().random_region(seed, n_holes=holes), spacing)

    @classmethod
    def from_polygon(cls, polygon, *arguments, **options) -> "FieldModel":
        region = group().make_region(polygon.exterior.coords, [ring.coords for ring in polygon.interiors])
        return cls(region, *arguments, **options)

    def _router(self):
        return group().Router(self.region)

    def _sweeps_of(self, cell, angles=()) -> list[SafeSweep]:
        g = group()
        return [
            SafeSweep.routed(pattern, self.path)
            for pattern in g.patterns(cell, self.spacing, g.candidate_angles(cell.polygon, extra=angles))
        ]

    def assemble(self, sweeps_per_cell):
        """Bài GTSP từ danh sách cách quét của từng ô: C, cluster, nodes."""
        for sweep in (s for sweeps in sweeps_per_cell for s in sweeps):
            same = self.variants.setdefault(sweep.key, [])
            same += [sweep] * (sweep not in same)
        sweeps = group().build_gtsp(self.router, sweeps_per_cell, self.home)
        sweeps.C += self.turn_cost * self._turns(sweeps) if self.turn_cost else 0.0
        return sweeps

    def _turns(self, sweeps) -> np.ndarray:
        """turns[u, v]: số lần quay từ lúc rời cách quét u tới lúc quét xong v."""
        home = SimpleNamespace(waypoints=[self.home] * 2, entry=self.home, exit=self.home)
        nodes = [home, *sweeps.nodes[1:]]
        ways = [np.array(node.waypoints, float) for node in nodes]
        inside = np.array([group().count_turns(way) for way in ways])
        return inside + self.turn_counter.between(
            [node.exit for node in nodes],
            [heading(way[-2], way[-1]) for way in ways],
            [node.entry for node in nodes],
            [heading(way[0], way[1]) for way in ways],
        )

    @cached_property
    def turn_counter(self) -> TurnCounter:
        return TurnCounter(self.router)

    @cached_property
    def everything(self) -> GtspProblem:
        """Chi phí để tối ưu: đường bay cộng ước tính công bay vét phần mỗi cách quét bỏ sót."""
        return GtspProblem(self.sweeps.C + self.touch_up_price, self.sweeps.cluster)

    @cached_property
    def touch_up_price(self) -> np.ndarray:
        """Mỗi mảnh sót cần thêm một lượt dọc theo nó và hai lần quay; bốn cách cùng hướng như nhau."""
        cells = {cell.id: cell.polygon for cell in self.cells}

        @lru_cache(maxsize=None)
        def price(cell_id: int, passes: tuple) -> float:
            return sum(long_side(piece) + 2 * self.turn_cost for piece in self._left_over(cells[cell_id], passes))

        return np.array([0.0] + [price(sweep.cell_id, sweep.passes) for sweep in self.sweeps.nodes[1:]])

    @cached_property
    def reduction(self) -> DominanceReduction:
        return DominanceReduction(self.everything)

    @property
    def problem(self) -> GtspProblem:
        """Bài đã rút gọn; reduction.decode() đổi tour về chỉ số của sweeps."""
        return self.reduction.problem

    # ---------- Bay vét ----------
    def _left_over(self, area, passes) -> list:
        """Các mảnh của area mà passes chưa quét, bỏ những mảnh nhỏ nhất có tổng dưới 1 − COVERAGE."""
        return self.worth_flying(remainder(area, self.swath.over(passes)), area)

    def worth_flying(self, left, area) -> list:
        """Các mảnh của left, bỏ những mảnh nhỏ nhất có tổng không quá 1 − COVERAGE diện tích area."""
        pieces = sorted(getattr(left, "geoms", [left]), key=lambda piece: piece.area)
        ignored = np.cumsum([piece.area for piece in pieces]) <= (1 - self.COVERAGE) * area.area
        return [piece for piece, ignore in zip(pieces, ignored) if not ignore]

    def _extended(self, chosen: frozenset):
        """Bài GTSP gồm các lượt quét đã chọn và một ô cho mỗi mảnh còn sót; None nếu đã phủ đủ.

        Chỉ phụ thuộc tập lượt quét, nên được lưu lại (extended) cho các vòng và các seed sau.
        """
        pieces = self._left_over(self.region, [leg for _, passes in chosen for leg in passes])
        kept = [self.variants[key] for key in sorted(chosen)]
        return self.assemble([*kept, *(self._touch_up(piece) for piece in pieces)]) if pieces else None

    def finish(self, plan: "Plan", solve) -> "Plan":
        """Giữ nguyên các lượt quét đã chọn, thêm ô cho từng mảnh sót rồi giải lại tới khi phủ đủ.

        Ô cũ chỉ còn được đổi chiều bay và đầu vào ra. solve(problem) -> các chuyến.
        """
        while sweeps := self.extended(plan.chosen):
            plan = Plan(self, sweeps, solve(GtspProblem(sweeps.C, sweeps.cluster)))
        return plan

    def optimise(self, solve, value, start: "Plan", rounds: int = 4) -> "Plan":
        """Đường bay phủ đủ tốt nhất tìm được, xuất phát từ phương án start.

        Giá bay vét chỉ là ước tính, nên sau mỗi vòng nó được nhân lại theo tỉ số
        (công vét thật) / (công vét ước tính) của phương án vừa bay thử.
        value(plan) là mục tiêu cần nhỏ nhất, tính trên đường bay đã vét.
        """
        plans, weight = [self.finish(start, solve)], 1.0
        for _ in range(rounds):
            reduction = DominanceReduction(
                GtspProblem(self.sweeps.C + weight * self.touch_up_price, self.sweeps.cluster)
            )
            draft = Plan(self, self.sweeps, [reduction.decode(trip) for trip in solve(reduction.problem)])
            plans.append(self.finish(draft, solve))
            expected = sum(self.touch_up_price[trip].sum() for trip in draft.trips)
            weight = (plans[-1].total - draft.total) / expected if expected else weight
            weight = max(weight, 0.0)
        return min(plans, key=value)

    def _touch_up(self, piece) -> list[SafeSweep]:
        """Một lượt bay dọc trục dài của mảnh sót, theo cả hai chiều.

        Thử trục giữa của hình chữ nhật bao và đường song song qua một điểm trong của mảnh, lấy
        lượt phủ được nhiều hơn. Đường thứ hai luôn phủ thêm một phần có diện tích dương, nên
        mỗi vòng vét đều tiến lên kể cả khi mảnh lõm và trục giữa nằm ngoài vùng bay.
        """
        box = bounding_box(piece)
        corners = np.array(box.exterior.coords)
        sides = np.diff(corners[:3], axis=0)
        axis = sides[np.linalg.norm(sides, axis=1).argmax()]
        lines = [
            LineString([point - axis, point + axis]).intersection(box).intersection(self.region)
            for point in (corners[:4].mean(axis=0), np.array(piece.representative_point().coords[0]))
        ]
        parts = [part for line in lines for part in getattr(line, "geoms", [line]) if part.length > 0]
        ends = [(part.coords[0], part.coords[-1]) for part in parts]
        a, b = max(ends, key=lambda line: common(self.swath.over(line), piece).area)
        name = -next(self.touch_up_ids)
        return [SafeSweep(name, float(heading(p, q)), [p, q], ["pass"], 1) for p, q in ((a, b), (b, a))]

    # ---------- Cách cơ sở ----------
    def single_direction(self) -> SingleDirectionTsp:
        """TSP một hướng quét. Nó không bị buộc phủ hết, vì có thể không hướng chung nào làm được."""
        centres = np.array([self.home] + [c.polygon.representative_point().coords[0] for c in self.cells])
        direction = [0.0] + [sweep.theta for sweep in self.sweeps.nodes[1:]]
        return SingleDirectionTsp(self.router.lengths(centres, centres), direction)

    def best_direction_tsp(self) -> Solution:
        return self.single_direction().solve(self.everything)

    # ---------- Đường bay (tour theo chỉ số của sweeps) ----------
    def route(self, tour, sweeps=None):
        """Đường bay hoàn chỉnh: nhà -> cách quét 1 -> ... -> nhà."""
        points, kinds, nodes = [self.home], [], (sweeps or self.sweeps).nodes
        for sweep in [nodes[v] for v in tour[1:]]:
            link = self.router.path(points[-1], sweep.entry)[1:]
            points += [*link, *sweep.waypoints[1:]]
            kinds += ["link"] * len(link) + sweep.kinds
        link = self.router.path(points[-1], self.home)[1:]
        return group().FlightPath(points + link, kinds + ["link"] * len(link))

    def outside(self, route) -> float:
        """Số mét đường bay nằm ngoài vùng hoặc trong vật cản; phải bằng 0."""
        return LineString(route.waypoints).difference(self.region.buffer(1e-6)).length

    def coverage(self, routes) -> float:
        """Phần diện tích (%) nằm trong vệt của các lượt quét; đoạn bay nối không được tính là có quét."""
        legs = [zip(route.waypoints, route.waypoints[1:], route.kinds) for route in routes]
        swept = self.swath.over([(a, b) for route in legs for a, b, kind in route if kind == "pass"])
        return 100 * common(shapely.union_all(swept), self.region).area / self.region.area

    def metrics(self, tour) -> dict:
        route = self.route(tour)
        return {**group().metrics(route, self.region, self.spacing), "outside": self.outside(route)}


@dataclass(frozen=True)
class Plan:
    """Các chuyến bay cùng tập cách quét mà chúng chọn từ đó."""

    field: FieldModel
    sweeps: object
    trips: list

    @cached_property
    def costs(self) -> list[float]:
        """Chi phí từng chuyến, bằng đúng độ dài + turn_cost × số lần quay của đường bay."""
        return [float(self.sweeps.C[trip, [*trip[1:], trip[0]]].sum()) for trip in self.trips]

    @property
    def chosen(self) -> frozenset:
        """Các lượt quét được bay, không kể chiều bay và thứ tự."""
        return frozenset(self.sweeps.nodes[v].key for trip in self.trips for v in trip[1:])

    @property
    def total(self) -> float:
        return sum(self.costs)

    def routes(self) -> list:
        return [self.field.route(trip, self.sweeps) for trip in self.trips]
