"""Rút gọn cách quét: không được làm mất giá trị tối ưu của bất kỳ bài toán nào."""

import numpy as np
import pytest
from ordering_helpers import random_problem

from ordering import (
    BatteryObjective,
    DominanceReduction,
    ExactFleetSolver,
    GtspProblem,
    HeldKarpSolver,
    LargeNeighborhoodSearch,
    MakespanObjective,
    ReducedSolver,
    TimeBudget,
)


def sweep_like_problem(seed, cells=5, per_cell=10):
    """c(u, v) = khoảng cách điểm ra của u tới điểm vào của v + độ dài quét v, như bài thật."""
    rng = np.random.default_rng(seed)
    cluster = np.repeat(np.arange(cells + 1), [1] + [per_cell] * cells)
    centre = rng.random((cells + 1, 2))[cluster] * 10
    entry, exit_ = (centre + rng.normal(size=centre.shape) * 0.7 for _ in range(2))
    length = rng.random(len(cluster)) * 6
    cost = np.linalg.norm(exit_[:, None] - entry[None], axis=2) + length
    cost[cluster[:, None] == cluster[None, :]] = np.inf
    return GtspProblem(cost, cluster)


def replaceable(problem, v, s, kept):
    """Chỉ xét các đỉnh còn lại: mỗi ô được rút gọn trên bài đã rút gọn ở những ô trước."""
    outside = np.array([u for u in kept if problem.cluster[u] != problem.cluster[v]])
    cost = problem.cost
    return (cost[outside, s] - cost[outside, v]).max() + (cost[s, outside] - cost[v, outside]).max() <= 1e-9


@pytest.mark.parametrize("seed", range(20))
def test_optimum_is_preserved(seed):
    problem = sweep_like_problem(seed)
    reduction = DominanceReduction(problem)
    found = HeldKarpSolver().solve(reduction.problem)
    assert reduction.problem.n_nodes < problem.n_nodes  # thật sự có rút gọn
    assert found.cost == pytest.approx(HeldKarpSolver().solve(problem).cost)
    tour = reduction.decode(found.tour)
    assert problem.is_feasible(tour) and problem.tour_cost(tour) == pytest.approx(found.cost)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(
    "make", [lambda: MakespanObjective(2), lambda: MakespanObjective(3), lambda: BatteryObjective(60.0)]
)
def test_fleet_optimum_is_preserved_too(seed, make):
    problem = sweep_like_problem(seed)
    exact = lambda p: ExactFleetSolver(make()).solve(p).cost
    assert exact(DominanceReduction(problem).problem) == pytest.approx(exact(problem))


@pytest.mark.parametrize("seed", range(5))
def test_every_removed_node_has_a_kept_replacement(seed):
    problem = sweep_like_problem(seed)
    kept = set(DominanceReduction(problem).nodes.tolist())
    for v in set(range(1, problem.n_nodes)) - kept:
        partners = kept & set(problem.members(problem.cluster[v]).tolist())
        assert any(replaceable(problem, v, s, sorted(kept)) for s in partners)


@pytest.mark.parametrize("sample", [1, 3, 1000])
def test_the_sample_only_changes_speed(sample):
    problem = sweep_like_problem(3)
    assert np.array_equal(DominanceReduction(problem, sample).nodes, DominanceReduction(problem).nodes)


def test_every_cell_keeps_a_node_and_identical_nodes_keep_one():
    cluster = np.array([0, 1, 1, 1, 2, 2])
    cost = np.ones((6, 6))
    cost[cluster[:, None] == cluster[None, :]] = np.inf
    assert DominanceReduction(GtspProblem(cost, cluster)).problem.cluster.tolist() == [0, 1, 2]


def test_costs_without_structure_still_keep_the_optimum():
    problem = random_problem(1, cells=5, per_cell=4)
    assert HeldKarpSolver().solve(DominanceReduction(problem).problem).cost == pytest.approx(
        HeldKarpSolver().solve(problem).cost
    )


def test_reduced_solver_counts_reduction_time_and_returns_original_nodes():
    problem = sweep_like_problem(0, cells=8, per_cell=30)
    found = ReducedSolver(lambda seconds: LargeNeighborhoodSearch(TimeBudget(seconds), 0), 0.3).solve(problem)
    assert problem.is_feasible(found.tour) and problem.tour_cost(found.tour) == pytest.approx(found.cost)
    assert found.seconds < 0.5 and found.details["nodes"] <= problem.n_nodes
