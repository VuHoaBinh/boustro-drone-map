"""LNS cải tiến và rút gọn biên dịch: từng phép tính phải khớp với bản Python hoặc với cách thử hết."""

import numpy as np
import pytest

pytest.importorskip("numba")
from ordering_helpers import random_problem

from ordering import (
    DominanceReduction,
    GreedySolver,
    GtspProblem,
    HeldKarpSolver,
    IterationBudget,
    PatternSelector,
    ReducedSolver,
    TimeBudget,
)
from ordering.compiled import (
    CompiledLns,
    CompiledReduction,
    destroy,
    extend,
    extend_back,
    insert_best,
    seed_generator,
    warm_up,
)


@pytest.fixture(scope="module", autouse=True)
def compiled():
    warm_up()


def offsets(problem):
    return np.searchsorted(problem.cluster, np.arange(problem.n_clusters + 1))


@pytest.mark.parametrize("seed", range(10))
def test_insertions_are_the_best_of_all_places(seed):
    """Dựng cả thứ tự từ rỗng; mỗi lần chèn phải bằng cách tốt nhất khi thử hết mọi chỗ."""
    problem = random_problem(seed, cells=7, per_cell=5)
    selector, first = PatternSelector(problem), offsets(problem)
    order, forward, backward = np.empty(7, np.int64), np.empty(problem.n_nodes), np.empty(problem.n_nodes)
    for count, cell in enumerate(np.random.default_rng(seed).permutation(problem.cells)):
        before = order[:count].tolist()
        value = insert_best(problem.cost, first, order, count, cell, forward, backward)
        everywhere = [selector.cost(before[:i] + [int(cell)] + before[i:]) for i in range(count + 1)]
        assert value == pytest.approx(min(everywhere))
        assert selector.cost(order[: count + 1].tolist()) == pytest.approx(value)


@pytest.mark.parametrize("seed", range(5))
def test_partial_tables_equal_full_tables(seed):
    """Sau khi chèn, bảng chỉ tính lại một phần phải bằng bảng tính lại từ đầu."""
    problem = random_problem(seed, cells=8, per_cell=4)
    cost, first = problem.cost, offsets(problem)
    order = np.random.default_rng(seed).permutation(problem.cells)
    forward, backward = np.empty(problem.n_nodes), np.empty(problem.n_nodes)
    extend(cost, first, order, 5, forward, 0)
    extend_back(cost, first, order, 5, backward, 4)
    insert_best(cost, first, order, 5, order[5], forward, backward)
    full, full_back = np.empty(problem.n_nodes), np.empty(problem.n_nodes)
    extend(cost, first, order, 6, full, 0)
    extend_back(cost, first, order, 6, full_back, 5)
    used = np.isin(problem.cluster, order[:6])
    assert np.allclose(forward[used], full[used]) and np.allclose(backward[used], full_back[used])


@pytest.mark.parametrize("segment", [True, False])
def test_destroy_splits_the_order(segment):
    seed_generator(0)
    order = np.arange(1, 10)
    for amount in range(1, 10):
        kept, removed = np.empty(9, np.int64), np.empty(9, np.int64)
        destroy(order, amount, segment, kept, removed)
        gone = removed[:amount]
        assert sorted([*kept[: 9 - amount], *gone]) == order.tolist()
        assert not segment or np.all(np.diff(gone) == 1)


@pytest.mark.parametrize("seed", range(8))
def test_compiled_reduction_keeps_the_same_nodes(seed):
    points = np.random.default_rng(seed).random((61, 2))
    cost = np.linalg.norm(points[:, None] - points[None], axis=2)
    cluster = np.r_[0, np.repeat(np.arange(1, 7), 10)]
    cost[:, 1:] += np.random.default_rng(seed + 100).random(60)  # chi phí riêng của đỉnh: có đỉnh bị trội
    cost[cluster[:, None] == cluster[None]] = np.inf
    problem = GtspProblem(cost, cluster)
    fast, slow = CompiledReduction(problem), DominanceReduction(problem)
    assert len(slow.nodes) < problem.n_nodes and np.array_equal(fast.nodes, slow.nodes)


@pytest.mark.parametrize("seed", range(8))
def test_finds_the_optimum_of_small_problems(seed):
    problem = random_problem(seed, cells=8, per_cell=4)
    found = CompiledLns(IterationBudget(100), seed).solve(problem)  # 5000 vòng
    assert problem.is_feasible(found.tour) and problem.tour_cost(found.tour) == pytest.approx(found.cost)
    assert found.cost == pytest.approx(HeldKarpSolver().solve(problem).cost)


def test_never_worse_than_its_start_and_history_decreases():
    problem = random_problem(5, cells=15, per_cell=6)
    found = CompiledLns(IterationBudget(3), 0).solve(problem)
    costs = [cost for _, cost in found.history]
    assert found.cost <= GreedySolver().solve(problem).cost + 1e-9
    assert costs == sorted(costs, reverse=True)


def test_same_seed_gives_the_same_result():
    problem = random_problem(2, cells=12, per_cell=5)
    first, second = (CompiledLns(IterationBudget(2), 7).solve(problem) for _ in range(2))
    assert first.tour == second.tour


def test_clusters_need_not_be_contiguous():
    base = random_problem(4, cells=6, per_cell=4)
    shuffled = np.r_[0, np.random.default_rng(0).permutation(np.arange(1, base.n_nodes))]
    problem = GtspProblem(base.cost[np.ix_(shuffled, shuffled)], base.cluster[shuffled])
    found = CompiledLns(IterationBudget(40), 0).solve(problem)
    assert found.cost == pytest.approx(HeldKarpSolver().solve(base).cost)


def test_one_cell_and_reduction_and_time_budget():
    tiny = random_problem(0, cells=1, per_cell=3)
    assert CompiledLns(IterationBudget(2)).solve(tiny).cost == pytest.approx(HeldKarpSolver().solve(tiny).cost)
    problem = random_problem(1, cells=9, per_cell=8)
    found = ReducedSolver(lambda seconds: CompiledLns(TimeBudget(seconds), 0), 0.3, CompiledReduction).solve(problem)
    assert found.cost == pytest.approx(HeldKarpSolver().solve(problem).cost) and found.seconds < 0.6
