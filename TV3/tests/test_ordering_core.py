"""T17, T19, T20: mô hình GTSP, chọn cách quét, Held–Karp, lân cận."""

import itertools

import numpy as np
import pytest
from ordering_helpers import random_problem

from ordering import (
    BruteForceSolver,
    GreedySolver,
    GtspProblem,
    HeldKarpSolver,
    IterationBudget,
    LocalSearch,
    MoveBlock,
    PatternSelector,
    ReverseSegment,
)


@pytest.mark.parametrize("seed", range(8))
def test_held_karp_equals_brute_force(seed):
    problem = random_problem(seed)
    exact, brute = HeldKarpSolver().solve(problem), BruteForceSolver().solve(problem)
    assert exact.cost == pytest.approx(brute.cost)
    assert problem.is_feasible(exact.tour)
    assert problem.tour_cost(exact.tour) == pytest.approx(exact.cost)


@pytest.mark.parametrize("cells", [1, 2, 8])
def test_held_karp_equals_brute_force_up_to_eight_cells(cells):
    problem = random_problem(3, cells=cells, per_cell=1 if cells == 8 else 3)
    assert HeldKarpSolver().solve(problem).cost == pytest.approx(BruteForceSolver().solve(problem).cost)


def test_held_karp_handles_no_cells_and_refuses_too_many():
    assert HeldKarpSolver().solve(GtspProblem([[np.inf]], [0])).tour == [0]
    with pytest.raises(ValueError, match="giới hạn"):
        HeldKarpSolver(max_cells=3).solve(random_problem(0))


@pytest.mark.parametrize("seed", range(5))
def test_pattern_selector_is_optimal_for_a_fixed_order(seed):
    problem, order = random_problem(seed), [3, 1, 4, 2]
    tour, cost = PatternSelector(problem).best_tour(order)
    brute = min(problem.tour_cost([0, *nodes]) for nodes in itertools.product(*(problem.members(c) for c in order)))
    assert cost == pytest.approx(brute)
    assert PatternSelector(problem).cost(order) == pytest.approx(brute)
    assert problem.tour_cost(tour) == pytest.approx(cost)
    assert problem.order_of(tour) == order


def test_neighborhoods_have_expected_size_and_keep_all_cells():
    order = [1, 2, 3, 4, 5]
    assert len(list(ReverseSegment().moves(order))) == 10  # C(5, 2)
    for hood in (ReverseSegment(), MoveBlock(1), MoveBlock(2), MoveBlock(3)):
        moves = list(hood.moves(order))
        assert moves and all(sorted(move) == order for move in moves)
    assert [2, 3, 1, 4, 5] in MoveBlock(1).moves(order)
    assert [3, 2, 1, 4, 5] in MoveBlock(2).moves(order)  # khối đảo ngược


def test_local_search_never_worsens_and_ends_in_a_local_optimum():
    problem = random_problem(5, cells=7)
    selector, start = PatternSelector(problem), list(problem.cells)
    first = selector.cost(start)
    order, cost = LocalSearch().improve(start, first, selector, IterationBudget(10**6).start())
    assert cost <= first
    neighbours = [selector.cost(m) for hood in LocalSearch.DEFAULT for m in hood.moves(order)]
    assert min(neighbours) >= cost - 1e-9


def test_greedy_is_feasible_and_not_better_than_optimal():
    problem = random_problem(1)
    greedy = GreedySolver().solve(problem)
    assert problem.is_feasible(greedy.tour)
    assert greedy.cost >= HeldKarpSolver().solve(problem).cost - 1e-9


@pytest.mark.parametrize(
    "cost, cluster, message",
    [
        ([[np.inf, 1.0]], [0, 1], "vuông"),
        ([[np.inf, np.inf], [np.inf, np.inf]], [0, 0], "nhà"),
        ([[np.inf, 1.0], [1.0, np.inf]], [0, 2], "liên tiếp"),
        ([[np.inf, -1.0], [1.0, np.inf]], [0, 1], "không âm"),
        ([[np.inf, np.nan], [1.0, np.inf]], [0, 1], "hữu hạn"),
    ],
)
def test_invalid_problems_are_rejected(cost, cluster, message):
    with pytest.raises(ValueError, match=message):
        GtspProblem(cost, cluster)


def test_feasibility_check_detects_bad_tours():
    problem = random_problem(0)
    a, b, c, d = (int(problem.members(k)[0]) for k in problem.cells)
    assert problem.is_feasible([0, a, b, c, d])
    assert not problem.is_feasible([0, a, b, c])  # thiếu ô
    assert not problem.is_feasible([0, a, a + 1, b, c, d])  # ghé một ô hai lần
    assert not problem.is_feasible([a, 0, b, c, d])  # không bắt đầu ở nhà


@pytest.mark.parametrize("seed", range(5))
def test_incremental_dp_equals_full_dp_for_any_candidate(seed):
    """Neo ở một thứ tự rồi tính thứ tự khác phải bằng tính lại từ đầu."""
    problem, rng = random_problem(seed, cells=8), np.random.default_rng(seed)
    anchored = PatternSelector(problem)
    for _ in range(12):
        order = rng.permutation(problem.cells).tolist()
        anchored.anchor(order)
        candidates = [m for hood in LocalSearch.DEFAULT for m in hood.moves(order)]
        candidates += [order, order[:5], order[3:], order[:1], []]  # cả khi thiếu ô
        for candidate in candidates:
            assert anchored.cost(candidate) == pytest.approx(PatternSelector(problem).cost(candidate))
