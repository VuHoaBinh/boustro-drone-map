"""LNS trên tập đường quét: chi phí đúng, tỉa không mất độ phủ, đường bay an toàn, không kém xuất phát."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

pytest.importorskip("numba")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duong_quet import Lanes, LaneSearch, reverse
from mo_hinh import DiscSwath, FieldModel, Plan, SafeSweep, Swath, group, overlay, remainder
from ordering import GreedySolver, IterationBudget

REGIONS = [(201, 2), (204, 3), (207, 4)]


@pytest.fixture(
    scope="module", params=[(*region, shape) for region in REGIONS for shape in (Swath, DiscSwath)], ids=str
)
def case(request):
    seed, holes, shape = request.param
    field = FieldModel(group().random_region(seed, n_holes=holes), 6.0, 12.0, shape=shape)
    tour = field.reduction.decode(GreedySolver().solve(field.problem).tour)
    solve = lambda problem: [GreedySolver().solve(problem).tour]
    return field, field.finish(Plan(field, field.sweeps, [tour]), solve)


def lanes_of(field, plan) -> Lanes:
    return Lanes.of(field, [leg for v in plan.trips[0][1:] for leg in plan.sweeps.nodes[v].passes])


def reference(field, lines) -> np.ndarray:
    """Ma trận chi phí theo đúng mô hình gốc."""
    sweeps = [
        [SafeSweep(-(10**6) - i, 0.0, [tuple(p), tuple(q)], ["pass"], 1) for p, q in ((a, b), (b, a))]
        for i, (a, b) in enumerate(lines)
    ]
    return field.assemble(sweeps).C


def test_reverse_is_an_involution():
    nodes = np.arange(9)
    assert reverse(nodes).tolist() == [0, 2, 1, 4, 3, 6, 5, 8, 7]
    assert (reverse(reverse(nodes)) == nodes).all()


def test_incremental_costs_equal_the_original_model(case):
    field, plan = case
    lanes, rng = lanes_of(field, plan), np.random.default_rng(0)
    lanes, _ = lanes.trim(rng.permutation(len(lanes)))
    for _ in range(3):  # thay nhiều lần liên tiếp để sai số tích lũy, nếu có, lộ ra
        keep = rng.random(len(lanes)) < 0.6
        lanes = lanes.replace(keep, lanes.lines[~keep] + 0.0)
    np.testing.assert_allclose(lanes.cost, reference(field, lanes.lines), atol=1e-6)


def test_trimming_keeps_the_covered_area(case):
    field, plan = case
    lanes = lanes_of(field, plan)
    trimmed, place = lanes.trim(np.random.default_rng(1).permutation(len(lanes)))
    before, after = shapely.union_all(lanes.covers), shapely.union_all(trimmed.covers)
    assert before.difference(after).area < 1e-4 * field.region.area
    length = lambda some: np.linalg.norm(some.lines[:, 1] - some.lines[:, 0], axis=1).sum()
    assert length(trimmed) < length(lanes)
    kept = place >= 0
    np.testing.assert_array_equal(trimmed.lines[place[kept]], lanes.lines[kept])


@pytest.fixture(scope="module")
def result(case):
    field, plan = case
    return field, plan, LaneSearch(field, IterationBudget(25), seed=3).solve(plan)


def test_search_never_returns_a_worse_plan(result):
    _, start, found = result
    assert found.total <= start.total


def test_route_covers_the_region_and_avoids_obstacles(result):
    field, _, found = result
    route = found.routes()[0]
    assert field.coverage([route]) >= 100 * field.COVERAGE - 1e-6
    assert field.outside(route) < 1e-6


def passes_of(route) -> np.ndarray:
    legs = zip(route.waypoints, route.waypoints[1:], route.kinds)
    return np.array([(a, b) for a, b, kind in legs if kind == "pass"])


def seen(field, route, points) -> np.ndarray:
    """Điểm nào được quét, tính thẳng từ khoảng cách tới từng lượt quét, không dùng đa giác."""
    half, found = field.spacing / 2, np.zeros(len(points), bool)
    for a, b in passes_of(route):
        length = np.linalg.norm(b - a)
        along = (b - a) / length
        forward, aside = (points - a) @ along, (points - a) @ np.array([-along[1], along[0]])
        beyond = np.maximum(np.maximum(-forward, forward - length), 0)
        reach = {"square": np.maximum(beyond, np.abs(aside)), "round": np.hypot(beyond, aside)}
        found |= reach[field.swath.cap] <= half
    return found


def test_scattered_points_are_really_swept(result):
    """Độ phủ báo cáo phải khớp với phép đếm điểm độc lập."""
    field, start, found = result
    x0, y0, x1, y1 = field.region.bounds
    points = np.random.default_rng(0).uniform((x0, y0), (x1, y1), (60000, 2))
    points = points[shapely.contains_xy(field.region, *points.T)]
    for plan in (start, found):
        route = plan.routes()[0]
        counted = 100 * seen(field, route, points).mean()
        assert counted >= 99.8
        assert counted == pytest.approx(field.coverage([route]), abs=0.1)


def test_square_coverage_is_the_metric_of_the_group(result):
    field, _, found = result
    route = found.routes()[0]
    square = FieldModel.coverage(SimpleNamespace(region=field.region, swath=Swath(field.spacing)), [route])
    assert square == pytest.approx(group().metrics(route, field.region, field.spacing)["coverage_pct"], abs=1e-6)


@pytest.mark.parametrize("shape, seen_at_corner", [(Swath, True), (DiscSwath, False)])
def test_only_the_square_frame_reaches_the_corners(shape, seen_at_corner):
    band = shape(2.0).over([[(0, 0), (10, 0)]])[0]
    assert band.covers(shapely.Point(10.99, 0))
    assert band.covers(shapely.Point(10.95, 0.95)) == seen_at_corner


def test_cost_is_the_measured_route(result):
    field, _, found = result
    route = found.routes()[0]
    assert found.total == pytest.approx(route.length + field.turn_cost * group().count_turns(route.waypoints))


def test_same_seed_gives_the_same_plan(case):
    field, plan = case
    runs = [LaneSearch(field, IterationBudget(5), seed=7).solve(plan).total for _ in range(2)]
    assert runs[0] == pytest.approx(runs[1])


def test_every_neighbour_covers_the_region(case):
    """Chỗ hở chỉ được tính quanh phần vừa phá; phải khớp với tính lại trên cả vùng."""
    field, plan = case
    search = LaneSearch(field, IterationBudget(1), seed=5)
    lanes, order, _ = search._ordered(lanes_of(field, plan))
    for _ in range(15):
        found = search._neighbour(lanes, order)
        if found:
            assert not field._left_over(field.region, found[0].lines)
            assert sorted(found[1]) == list(range(len(found[0])))
            np.testing.assert_allclose(found[0].cost, reference(field, found[0].lines), atol=1e-6)


def test_several_starts_are_never_worse_than_any(case):
    field, plan = case
    straight = LaneSearch(field, IterationBudget(1), seed=2).one_heading()
    assert field.coverage(straight.routes()) >= 100 * field.COVERAGE - 1e-6
    found = LaneSearch(field, IterationBudget(3), seed=2).solve(plan, straight)
    assert found.total <= min(plan.total, straight.total)


def test_difference_that_geos_gets_wrong_is_computed_again():
    """Hai hình thật (ruộng lt_field_5) mà phép hiệu nhanh của GEOS 3.14 cho diện tích âm, không báo lỗi."""
    shapes = json.loads((Path(__file__).parent / "du_lieu" / "hieu_sai.json").read_text())
    area, swept = shapely.from_wkb(shapes["area"]), shapely.from_wkb(shapes["swept"])
    assert remainder(area, [swept]).area == pytest.approx(106.52637, abs=1e-4)


def test_invalid_overlay_is_computed_again():
    crossed, square = shapely.Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]), shapely.box(0, 0, 1, 1)
    assert overlay(lambda shape, grid_size=None: shape if grid_size else crossed, square).equals(square)


def test_cheaper_neighbour_with_a_hole_is_refused(case, monkeypatch):
    field, plan = case

    def without_longest_lane(self, lanes, order):
        keep = np.ones(len(lanes), bool)
        keep[np.linalg.norm(lanes.lines[:, 1] - lanes.lines[:, 0], axis=1).argmax()] = False
        return lanes.replace(keep, []), np.arange(len(lanes) - 1), 0.0

    monkeypatch.setattr(LaneSearch, "_neighbour", without_longest_lane)
    route = LaneSearch(field, IterationBudget(2), seed=1).solve(plan).routes()[0]
    assert field.coverage([route]) >= 100 * field.COVERAGE - 1e-6
