"""Mở rộng: chia chuyến theo pin và nhiều drone. Mọi thuật toán đối chiếu với vét cạn."""

from itertools import combinations, permutations

import numpy as np
import pytest
from ordering_helpers import random_problem

from ordering import (
    BatteryObjective,
    ExactFleetSolver,
    FleetLns,
    GreedySolver,
    GtspProblem,
    HeldKarpSolver,
    IterationBudget,
    LargeNeighborhoodSearch,
    MakespanObjective,
    PatternSelector,
    SplitAfterwards,
    TripSelector,
)


def smallest_battery(problem):
    """Pin nhỏ nhất đủ để quét riêng từng ô."""
    selector = PatternSelector(problem)
    return max(selector.cost([cell]) for cell in problem.cells)


def all_objectives(problem):
    battery = smallest_battery(problem)
    return [
        BatteryObjective(1.05 * battery),
        BatteryObjective(1.6 * battery),
        BatteryObjective(),
        MakespanObjective(1),
        MakespanObjective(2),
        MakespanObjective(3),
    ]


def brute_split(problem, order, objective):
    """Thử mọi cách cắt một thứ tự thành các chuyến."""
    selector, k, best = PatternSelector(problem), len(order), np.inf
    for parts in range(1, objective.trip_limit(k) + 1):
        for cuts in combinations(range(1, k), parts - 1):
            ends = [0, *cuts, k]
            costs = [selector.cost(order[a:b]) for a, b in zip(ends, ends[1:])]
            if max(costs) <= objective.capacity:
                value = 0.0
                for cost in costs:
                    value = objective.join(value, cost)
                best = min(best, value)
    return best


def check_plan(problem, solution, objective):
    plan = solution.details["plan"]
    visited = sorted(problem.cluster[node] for trip in plan.trips for node in trip[1:])
    assert visited == list(problem.cells)  # mỗi ô đúng một lần
    assert all(trip[0] == 0 for trip in plan.trips)
    assert [problem.tour_cost(trip) for trip in plan.trips] == pytest.approx(plan.costs)
    assert plan.within_capacity and plan.longest <= objective.capacity * (1 + 1e-9)
    assert len(plan.trips) <= objective.trip_limit(len(problem.cells))
    value = 0.0
    for cost in plan.costs:
        value = objective.join(value, cost)
    assert solution.cost == pytest.approx(value)


@pytest.mark.parametrize("seed", range(4))
def test_trip_table_matches_the_pattern_dp_of_every_segment(seed):
    problem = random_problem(seed, cells=6)
    order = np.random.default_rng(seed).permutation(problem.cells).tolist()
    trips = TripSelector(problem, BatteryObjective()).trip_costs(order)
    selector = PatternSelector(problem)
    for i in range(7):
        for j in range(7):
            expected = selector.cost(order[i:j]) if j > i else np.inf
            assert trips[i, j] == pytest.approx(expected)


@pytest.mark.parametrize("seed", range(5))
def test_split_is_optimal_for_a_fixed_order(seed):
    problem = random_problem(seed, cells=6)
    order = np.random.default_rng(seed).permutation(problem.cells).tolist()
    for objective in all_objectives(problem):
        assert TripSelector(problem, objective).cost(order) == pytest.approx(brute_split(problem, order, objective))


@pytest.mark.parametrize("seed", range(4))
def test_exact_solver_equals_brute_force_over_all_orders(seed):
    problem = random_problem(seed, cells=5, per_cell=2)
    for objective in all_objectives(problem):
        found = ExactFleetSolver(objective).solve(problem)
        brute = min(brute_split(problem, list(order), objective) for order in permutations(problem.cells))
        assert found.cost == pytest.approx(brute)
        check_plan(problem, found, objective)


@pytest.mark.parametrize("seed", range(3))
def test_fleet_lns_reaches_the_optimum_on_small_problems(seed):
    problem = random_problem(seed, cells=6)
    for objective in all_objectives(problem):
        found = FleetLns(objective, IterationBudget(600), seed=seed).solve(problem)
        check_plan(problem, found, objective)
        assert found.cost == pytest.approx(ExactFleetSolver(objective).solve(problem).cost)


@pytest.mark.parametrize("seed", range(4))
def test_optimal_split_is_never_worse_than_greedy_split(seed):
    problem = random_problem(seed, cells=8)
    for objective in all_objectives(problem):
        tour = LargeNeighborhoodSearch(IterationBudget(50), seed=seed)
        greedy = SplitAfterwards(objective, tour, greedy=True).solve(problem)
        optimal = SplitAfterwards(objective, tour).solve(problem)
        check_plan(problem, greedy, objective)
        check_plan(problem, optimal, objective)
        assert optimal.cost <= greedy.cost + 1e-9
        assert optimal.cost >= ExactFleetSolver(objective).solve(problem).cost - 1e-9


def test_one_drone_without_battery_limit_is_the_ordinary_tour():
    problem = random_problem(2, cells=7)
    assert ExactFleetSolver(MakespanObjective(1)).solve(problem).cost == pytest.approx(
        HeldKarpSolver().solve(problem).cost
    )


def test_more_battery_or_more_drones_never_hurts():
    problem = random_problem(5, cells=7)
    battery = smallest_battery(problem)
    totals = [ExactFleetSolver(BatteryObjective(s * battery)).solve(problem).cost for s in (1, 1.3, 2, 4)]
    longest = [ExactFleetSolver(MakespanObjective(m)).solve(problem).cost for m in (1, 2, 3, 4)]
    assert totals == sorted(totals, reverse=True)
    assert longest == sorted(longest, reverse=True)
    assert longest[-1] >= battery - 1e-9  # chuyến dài nhất không thể ngắn hơn ô xa nhất


def test_battery_too_small_for_one_cell_is_reported():
    problem = random_problem(0)
    with pytest.raises(ValueError, match="pin"):
        FleetLns(BatteryObjective(0.9 * smallest_battery(problem)), IterationBudget(5)).solve(problem)


def test_same_seed_repeats_and_no_cells_is_fine():
    problem, objective = random_problem(3, cells=9), MakespanObjective(3)
    first, again = (FleetLns(objective, IterationBudget(80), seed=4).solve(problem) for _ in range(2))
    assert first.details["plan"] == again.details["plan"]
    empty = FleetLns(objective, IterationBudget(5)).solve(GtspProblem([[np.inf]], [0]))
    assert empty.cost == 0.0 and empty.details["plan"].trips == []


def test_starter_only_changes_the_starting_order():
    problem, objective = random_problem(6, cells=8), MakespanObjective(2)
    start = TripSelector(problem, objective).cost(problem.order_of(GreedySolver().solve(problem).tour))
    assert FleetLns(objective, IterationBudget(30)).solve(problem).cost <= start + 1e-9
