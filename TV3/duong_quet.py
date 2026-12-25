"""LNS trên TẬP ĐƯỜNG QUÉT: không giữ nguyên các ô, mà đổi cả những đường phải bay.

GTSP theo ô chỉ được chọn trong các cách quét zig-zag có sẵn của từng ô. Ở đây mỗi đường quét là
một cụm hai đỉnh (hai chiều bay), và chính tập đường quét cũng là biến. Mỗi vòng:
    phá   bỏ một nhóm đường gần nhau, số đường theo luật đuôi nặng P(m) ~ 1/m
    phủ   lấp chỗ hở bằng các đường song song theo một hướng cạnh ngẫu nhiên
    tỉa   rút ngắn hoặc bỏ phần đường mà vệt quét của nó đã được các đường khác phủ hết
    xếp   chèn chính xác các đường mới vào tour rồi chạy LNS ngắn
    nhận  nếu chi phí giảm và cả vùng, tính lại từ đầu, vẫn được phủ đủ
Phép tỉa giữ nguyên hợp các vệt quét, nên mọi phương án đều phủ đủ như lúc đầu (FieldModel.COVERAGE).
Vệt quét lấy từ FieldModel.swath: khung ảnh vuông (quy ước của nhóm) hoặc hình tròn (đầu phun, đĩa cắt).
"""

from __future__ import annotations

from functools import cached_property

import numpy as np
import shapely
from numba import njit
from shapely.geometry import LineString

from mo_hinh import GRID, FieldModel, Plan, SafeSweep, bounding_box, common, count_bends, heading, overlay, remainder
from ordering import GtspProblem, PatternSelector
from ordering.compiled import extend, extend_back, insert_best, search, seed_generator
from ordering.solver import Budget

SHORTEST = 0.05  # m; đường ngắn nhất, để vẫn có hướng bay


def reverse(nodes):
    """Đỉnh bay ngược chiều của cùng đường quét; nhà (0) là chính nó."""
    nodes = np.asarray(nodes)
    return np.where(nodes == 0, 0, ((nodes - 1) ^ 1) + 1)


@njit(cache=True)
def reorder(cost, first, order, added, rounds) -> float:
    """Chèn chính xác các cụm added vào order (chỗ trống ở cuối), rồi rounds vòng LNS. Sửa order tại chỗ."""
    left = len(order) - len(added)
    forward, backward = np.empty(len(cost)), np.empty(len(cost))
    extend(cost, first, order, left, forward, 0)
    extend_back(cost, first, order, left, backward, left - 1)
    value = np.inf
    for cell in added:
        value = insert_best(cost, first, order, left, cell, forward, backward)
        left += 1
    record = order.copy()
    value, best = search(cost, first, order.copy(), value, record, value, rounds, 0.0)
    order[:] = record
    return best


class Lanes:
    """Tập đường quét, vệt quét của chúng và ma trận chi phí giữa mọi cặp (chỉ tính phần mới)."""

    def __init__(self, field: FieldModel, lines, covers, links, sight) -> None:
        self.field, self.lines, self.covers, self.links = field, lines, covers, links
        self.sight = sight  # khoảng cách nhìn thẳng từ điểm vào của mỗi đỉnh tới mọi góc vùng bay

    @classmethod
    def of(cls, field: FieldModel, lines) -> "Lanes":
        empty = cls(
            field,
            np.empty((0, 2, 2)),
            np.empty(0, object),
            np.full((1, 1), np.inf),
            field.turn_counter._reach(np.array([field.home], float)),
        )
        return empty.replace(np.empty(0, bool), lines)

    def __len__(self) -> int:
        return len(self.lines)

    @staticmethod
    def strips(field: FieldModel, lines) -> np.ndarray:
        return common(field.swath.over(lines), field.region)

    def replace(self, keep, lines, covers=None) -> "Lanes":
        """Giữ các đường keep, thêm lines (vệt quét covers) vào cuối; chỉ tính chi phí liên quan tới đường mới."""
        old, new = np.flatnonzero(keep), np.asarray(lines, float).reshape(-1, 2, 2)
        covers = self.strips(self.field, new) if covers is None else covers
        every = np.concatenate([self.lines[old], new])
        nodes = np.concatenate([[0], *([2 * i + 1, 2 * i + 2] for i in old)]).astype(int)
        size, start = 2 * len(every) + 1, len(nodes)
        points = new.reshape(-1, 2)
        sight = (
            np.concatenate([self.sight[nodes], self.field.turn_counter._reach(points)])
            if len(new)
            else self.sight[nodes]
        )
        links = np.empty((size, size))
        links[:start, :start] = self.links[np.ix_(nodes, nodes)]
        if len(new):
            block = self._links(every, sight, np.arange(start, size))
            back = reverse(np.arange(size))
            links[start:] = block
            links[:, start:] = block[back[start:] - start][:, back].T  # bay ngược cả chặng: cùng chi phí
        cluster = (np.arange(size) + 1) // 2
        links[cluster[:, None] == cluster] = np.inf
        return Lanes(self.field, every, np.concatenate([self.covers[old], covers]), links, sight)

    def _links(self, lines, sight, rows) -> np.ndarray:
        """Đường nối ngắn nhất + phí quay, từ lúc rời các đỉnh rows tới lúc vào mọi đỉnh.

        Cùng công thức với Router.lengths và TurnCounter.between, tính một lần cho cả hai.
        """
        counter = self.field.turn_counter
        router, corners = counter.router, counter.router.V
        entry = np.concatenate([[self.field.home], lines.reshape(-1, 2)])  # đỉnh 2i+1 vào ở a, đỉnh 2i+2 vào ở b
        leaving = np.concatenate([[np.nan], heading(lines, lines[:, ::-1]).ravel()])
        back = reverse(rows)
        exits, straight = entry[back][:, None], router.visible(entry[back], entry)
        via = sight[back][:, :, None] + router.D
        total = via.min(axis=1)[:, None] + sight[None]
        b = total.argmin(axis=2)
        a = np.take_along_axis(via.argmin(axis=1), b, axis=1)
        length = np.where(straight, np.linalg.norm(exits - entry, axis=2), total.min(axis=2))
        detour = np.stack(
            [heading(exits, corners[a]), counter.first[a, b], counter.last[a, b], heading(corners[b], entry)]
        )
        line = np.full_like(detour, np.nan)
        line[0] = heading(exits, entry)
        shape = straight.shape
        path = np.concatenate(
            [
                np.broadcast_to(leaving[rows][:, None], shape)[None],
                np.where(straight, line, detour),
                np.broadcast_to(leaving, shape)[None],
            ]
        )
        return length + self.field.turn_cost * (count_bends(path) + np.where(straight, 0, counter.hidden[a, b]))

    @property
    def cost(self) -> np.ndarray:
        length = np.linalg.norm(self.lines[:, 1] - self.lines[:, 0], axis=1)
        return self.links + np.concatenate([[0.0], np.repeat(length, 2)])

    @cached_property
    def gap(self):
        """Phần vùng bay chưa được phủ."""
        return remainder(self.field.region, self.covers)

    def holes(self) -> list:
        return self.field.worth_flying(self.gap, self.field.region)

    def complete(self) -> bool:
        """Phủ đủ hay không, tính lại trên cả vùng với tọa độ làm tròn, không dựa vào các phép tính nhanh."""
        swept = shapely.union_all(self.covers, grid_size=GRID)
        left = shapely.difference(self.field.region, swept, grid_size=GRID)
        return left.area <= (1 - self.field.COVERAGE) * self.field.region.area

    @staticmethod
    def trimmed(field: FieldModel, lines, covers, order) -> tuple[np.ndarray, np.ndarray]:
        """Đường và vệt quét sau khi tỉa lần lượt theo order; đường NaN là bỏ hẳn.

        Một lượt là đủ: tỉa đường này chỉ làm phần riêng của đường khác lớn lên.
        """
        half, lines, covers = field.spacing / 2, lines.copy(), covers.copy()
        for i in order:
            near = shapely.intersects(covers[i], covers)
            near[i] = False
            own = remainder(covers[i], covers[near])
            if own.area < 1e-6 * half**2:
                lines[i], covers[i] = np.nan, shapely.Polygon()
                continue
            (a, b), length = lines[i], np.linalg.norm(lines[i, 1] - lines[i, 0])
            along = (b - a) / length
            corners = shapely.get_coordinates(own) - a
            reach, overhang = corners @ along, field.swath.overhang(corners @ np.array([-along[1], along[0]]))
            low, high = (reach + overhang).min(), (reach - overhang).max()
            if high - low < SHORTEST:
                low = np.clip((low + high - SHORTEST) / 2, 0, max(length - SHORTEST, 0))
                high = low + SHORTEST
            low, high = max(low, 0.0), min(high, length)
            if high - low < length - 1e-6 * half:
                lines[i] = a + low * along, a + high * along
                covers[i] = Lanes.strips(field, lines[[i]])[0]
        return lines, covers

    def changed(self, keep, added, strips, order) -> tuple["Lanes", np.ndarray]:
        """Bỏ các đường ngoài keep, thêm added (vệt quét strips), rồi tỉa theo order.

        Chỉ số trong order: các đường giữ lại, rồi tới added.

        Trả về tập đường mới và vị trí trong đó của từng đường cũ còn nguyên (−1: đã bỏ hoặc đã đổi).
        """
        old = np.flatnonzero(keep)
        lines = np.concatenate([self.lines[old], added])
        after, covers = self.trimmed(self.field, lines, np.concatenate([self.covers[old], strips]), order)
        same = (after == lines).all(axis=(1, 2)) & (np.arange(len(lines)) < len(old))
        gone = np.isnan(after).any(axis=(1, 2))
        untouched, place = np.zeros(len(self), bool), np.full(len(self), -1)
        untouched[old[same[: len(old)]]] = True
        place[untouched] = np.arange(untouched.sum())
        return self.replace(untouched, after[~same & ~gone], covers[~same & ~gone]), place

    def trim(self, order) -> tuple["Lanes", np.ndarray]:
        return self.changed(np.ones(len(self), bool), self.lines[:0], self.covers[:0], order)


def value_of(state) -> float:
    """Chi phí của một trạng thái (tập đường, thứ tự, chi phí)."""
    return state[2]


class LaneSearch:
    """Tìm kiếm phá – phủ – tỉa – xếp trên tập đường quét."""

    ROUNDS, ATTEMPTS = 60, 6  # số vòng LNS thứ tự sau mỗi lần phá; số lần phủ thêm trước khi bỏ cuộc

    def __init__(self, field: FieldModel, budget: Budget, seed: int = 0) -> None:
        self.field, self.budget, self.rng = field, budget, np.random.default_rng(seed)
        self.angles = sorted(field.angles)

    def solve(self, *plans: Plan) -> Plan:
        """Phương án một tour tốt nhất tìm được, xuất phát từ plan rẻ nhất sau khi tỉa; không kém plan nào."""
        self.budget.start()
        best = min((self._ordered(self.lanes_of(plan)) for plan in plans), key=value_of)
        while self.budget.step():
            found = self._neighbour(*best[:2])
            if found and value_of(found) < value_of(best) - 1e-9 and found[0].complete():
                best = found
        return min(self._plan(*best[:2]), *plans, key=lambda plan: plan.total)

    def lanes_of(self, plan: Plan) -> Lanes:
        return Lanes.of(
            self.field, [leg for trip in plan.trips for v in trip[1:] for leg in plan.sweeps.nodes[v].passes]
        )

    def _ordered(self, lanes: Lanes):
        """Tỉa rồi xếp từ đầu."""
        seed_generator(int(self.rng.integers(2**31)))
        lanes, _ = lanes.trim(self.rng.permutation(len(lanes)))
        return lanes, *self._reorder(lanes, np.empty(0, int), np.arange(len(lanes)), 20 * self.ROUNDS)

    def one_heading(self) -> Plan:
        """Cả vùng quét song song theo một hướng, không chia ô; thử mọi hướng cạnh, giữ hướng rẻ nhất."""
        found = [
            self._ordered(self._filled(Lanes.of(self.field, self._parallel(self.field.region, angle)), angle))
            for angle in self.angles
        ]
        lanes, order, _ = min(found, key=value_of)
        return self._plan(lanes, order)

    def _filled(self, lanes: Lanes, angle: float) -> Lanes:
        """Bay thêm theo hướng angle cho các mảnh sót; mảnh hẹp mà hướng đó không phủ nổi thì theo hướng khác."""
        ways = [lambda hole: self._parallel(hole, angle)] * self.ATTEMPTS + [self._cover] * 5 * self.ATTEMPTS
        for way in ways:
            lanes = lanes.replace(np.ones(len(lanes), bool), [line for hole in lanes.holes() for line in way(hole)])
        assert not lanes.holes(), "bay thêm chưa phủ đủ"
        return lanes

    def _reorder(self, lanes: Lanes, kept, added, rounds: int):
        """Thứ tự đường quét (đánh số từ 0) và chi phí."""
        order = np.concatenate([kept, self.rng.permutation(added)]).astype(np.int64) + 1
        first = np.concatenate([[0], np.arange(1, 2 * len(lanes) + 2, 2)]).astype(np.int64)
        value = reorder(lanes.cost, first, order, order[len(kept) :].copy(), rounds)
        return order - 1, value

    def _neighbour(self, lanes: Lanes, order):
        """Một vòng phá – phủ – tỉa – xếp; None nếu không lấp kín được chỗ vừa phá."""
        keep = self._destroy(lanes)
        refill = self._refill(lanes, keep)
        if refill is None:
            return None
        added, strips = refill
        touched = shapely.intersects(np.concatenate([lanes.covers[keep], strips]), overlay(shapely.union_all, strips))
        result, place = lanes.changed(keep, added, strips, self.rng.permutation(np.flatnonzero(touched)))
        kept = place[order][place[order] >= 0]
        fresh = np.setdiff1d(np.arange(len(result)), kept)
        return result, *self._reorder(result, kept, fresh, self.ROUNDS)

    def _destroy(self, lanes: Lanes) -> np.ndarray:
        """Mặt nạ các đường giữ lại: bỏ một nhóm đường gần nhau, số đường theo luật đuôi nặng P(m) ~ 1/m."""
        count, middle = len(lanes), lanes.lines.mean(axis=1)
        amount = min(count, int((count + 1.0) ** self.rng.random()))
        distance = np.linalg.norm(middle - middle[self.rng.integers(count)], axis=1)
        keep = np.ones(count, bool)
        keep[np.argsort(distance)[:amount]] = False
        return keep

    def _refill(self, lanes: Lanes, keep):
        """Các đường mới (và vệt quét) lấp kín chỗ hở do bỏ các đường ngoài keep; None nếu ATTEMPTS lần vẫn hở.

        Chỗ hở chỉ có thể nằm trong vệt quét của các đường vừa bỏ, nên không phải tính lại cả vùng.
        """
        removed = lanes.covers[~keep]
        near = keep & shapely.intersects(lanes.covers, overlay(shapely.union_all, removed))
        gap = remainder(overlay(shapely.union_all, [lanes.gap, *removed]), lanes.covers[near])
        added, strips = lanes.lines[:0], lanes.covers[:0]
        for _ in range(self.ATTEMPTS):
            holes = self.field.worth_flying(gap, self.field.region)
            if not holes:
                return added, strips
            lines = np.reshape([line for hole in holes for line in self._cover(hole)], (-1, 2, 2))
            fresh = Lanes.strips(self.field, lines)
            gap = remainder(gap, fresh)
            added, strips = np.concatenate([added, lines]), np.concatenate([strips, fresh])
        return None

    def _cover(self, hole) -> list:
        """Các đường song song phủ kín mảnh, theo một hướng cạnh ngẫu nhiên hoặc theo trục dài của mảnh."""
        corners = np.array(bounding_box(hole).exterior.coords)
        sides = np.diff(corners[:3], axis=0)
        own = float(heading((0.0, 0.0), sides[np.linalg.norm(sides, axis=1).argmax()]))
        return self._parallel(hole, self.rng.choice([own, self.rng.choice(self.angles)]))

    def _parallel(self, hole, degrees: float) -> list:
        """Các đường song song theo hướng degrees, cách nhau không quá bề rộng quét, trải hết mảnh."""
        angle = np.radians(degrees)
        along = np.array([np.cos(angle), np.sin(angle)])
        across, points, width = np.array([-along[1], along[0]]), shapely.get_coordinates(hole), self.field.spacing
        low, high = (points @ across).min(), (points @ across).max()
        far = np.abs(points @ along).max() + 1
        count = max(1, int(np.ceil((high - low) / width - 1e-6)))
        lines = []
        for offset in low + (high - low) * (np.arange(count) + 0.5) / count:
            frame = [
                s * far * along + (offset + t * width / 2) * across for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            band = common(hole, shapely.Polygon(frame))
            for piece in getattr(band, "geoms", [band]):
                if piece.area > 1e-6 * width**2:
                    reach = shapely.get_coordinates(piece) @ along
                    chord = LineString([r * along + offset * across for r in (reach.min(), reach.max())])
                    inside = chord.intersection(self.field.region)
                    lines += [
                        np.array(part.coords)[[0, -1]]
                        for part in getattr(inside, "geoms", [inside])
                        if part.length > SHORTEST
                    ]
        return lines

    def _plan(self, lanes: Lanes, order) -> Plan:
        """Đổi sang Plan của FieldModel; chi phí được tính lại bằng mô hình gốc."""
        sweeps = []
        for a, b in lanes.lines[order]:
            name = -next(self.field.touch_up_ids)
            sweeps.append(
                [SafeSweep(name, float(heading(p, q)), [tuple(p), tuple(q)], ["pass"], 1) for p, q in ((a, b), (b, a))]
            )
        problem = self.field.assemble(sweeps)
        tour, _ = PatternSelector(GtspProblem(problem.C, problem.cluster)).best_tour(range(1, len(order) + 1))
        return Plan(self.field, problem, [tour])
