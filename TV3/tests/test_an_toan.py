"""Đường bay không cắt vật cản, không ra khỏi vùng, và phủ đủ ruộng, kể cả lúc quay đầu."""

from functools import lru_cache

import numpy as np
import pytest
from shapely.geometry import LineString, Polygon

from mo_hinh import FieldModel, Plan, SafeSweep, group
from ordering import DominanceReduction, IterationBudget, LargeNeighborhoodSearch


def outside(region, points) -> float:
    return LineString(points).difference(region.buffer(1e-6)).length


@lru_cache(maxsize=None)
def field(seed: int, turn_cost: float = 0.0) -> FieldModel:
    return FieldModel(group().random_region(seed, n_holes=2), 8.0, turn_cost)


def solve(problem) -> list[list[int]]:
    reduction = DominanceReduction(problem)
    return [reduction.decode(LargeNeighborhoodSearch(IterationBudget(150), 0).solve(reduction.problem).tour)]


def start(model) -> Plan:
    return Plan(model, model.sweeps, [model.best_direction_tsp().tour])


def test_straight_step_crosses_the_notch_and_routed_step_does_not():
    """Khe hẹp nằm giữa hai lượt quét ngang: nối thẳng hai đầu lượt sẽ cắt qua khe."""
    region, g = Polygon([(0, 0), (40, 0), (40, 9), (30, 10), (40, 11), (40, 20), (0, 20)]), group()
    router, crossing = g.Router(region), 0
    for pattern in g.patterns(g.Cell(0, region), 10.0, [0.0]):
        crossing += outside(region, pattern.waypoints) > 1
        safe = SafeSweep.routed(pattern, router.path)
        assert outside(region, safe.waypoints) < 1e-6
        assert (safe.entry, safe.exit) == (pattern.entry, pattern.exit)
        assert safe.length >= pattern.length - 1e-9
        assert len(safe.kinds) == len(safe.waypoints) - 1 and safe.kinds.count("pass") == safe.n_pass
    assert crossing > 0  # ca kiểm thử này thật sự tái hiện lỗi


@pytest.mark.parametrize("seed", (101, 102, 103))
def test_every_sweep_stays_inside_and_keeps_its_passes(seed):
    model, g = field(seed), group()
    original = [
        p for cell in model.cells for p in g.patterns(cell, 8.0, g.candidate_angles(cell.polygon, extra=model.angles))
    ]
    assert len(original) == len(model.sweeps.nodes) - 1
    for old, new in zip(original, model.sweeps.nodes[1:]):
        assert outside(model.region, new.waypoints) < 1e-4
        flown = [ends for *ends, kind in zip(new.waypoints, new.waypoints[1:], new.kinds) if kind == "pass"]
        assert np.allclose(np.reshape(flown, (-1, 2)), old.waypoints)


@pytest.mark.parametrize("seed, turn_cost", [(101, 0.0), (102, 30.0), (103, 30.0)])
def test_finished_route_covers_the_field_and_cost_is_measured(seed, turn_cost):
    model = field(seed, turn_cost)
    base = model.finish(start(model), solve)
    best = model.optimise(solve, lambda plan: plan.total, base, rounds=2)
    assert best.total <= base.total + 1e-9
    for plan in (base, best):
        (route,) = plan.routes()
        measured = group().metrics(route, model.region, model.spacing)
        assert plan.total == pytest.approx(measured["length"] + turn_cost * measured["turns"])
        assert measured["coverage_pct"] >= 100 * model.COVERAGE - 1e-6
        assert model.outside(route) < 1e-4


def test_finish_only_adds_touch_ups():
    """Các lượt quét đã chọn vẫn còn nguyên sau khi bay vét."""
    model = field(102)
    draft = start(model)
    done = model.finish(draft, solve)
    passes = lambda plan: [plan.sweeps.nodes[v].passes for trip in plan.trips for v in trip[1:]]
    assert set(passes(draft)) <= set(passes(done))


def test_touch_up_price_is_zero_exactly_when_nothing_is_missed():
    model = field(101)
    price = model.touch_up_price
    assert price[0] == 0 and (price >= 0).all()
    cells = {cell.id: cell.polygon for cell in model.cells}
    for v in range(1, len(price), 7):
        sweep = model.sweeps.nodes[v]
        assert (price[v] == 0) == (not model._left_over(cells[sweep.cell_id], sweep.passes))
