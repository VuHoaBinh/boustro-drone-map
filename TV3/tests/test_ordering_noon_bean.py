"""T18, T26: phép biến đổi Noon–Bean, ánh xạ ngược, lời giải bằng OR-Tools và bằng LKH."""

from itertools import permutations

import numpy as np
import pytest
from ordering_helpers import random_problem

from ordering import (
    BruteForceSolver,
    GreedySolver,
    GtspProblem,
    HeldKarpSolver,
    LkhAtsp,
    NoonBeanSolver,
    NoonBeanTransform,
)

needs_lkh = pytest.mark.skipif(not LkhAtsp.program(), reason="chưa cài LKH")


def random_tour(problem, rng):
    order = rng.permutation(problem.cells)
    return [0, *(int(rng.choice(problem.members(c))) for c in order)]


@pytest.mark.parametrize("seed", range(6))
def test_encode_then_decode_returns_the_same_tour(seed):
    problem, rng = random_problem(seed), np.random.default_rng(seed)
    transform = NoonBeanTransform(problem, rng)
    tour = random_tour(problem, rng)
    sequence = transform.encode(tour)
    assert sorted(sequence) == list(range(problem.n_nodes))
    assert transform.cluster_exits(sequence) == problem.n_clusters
    assert transform.decode(sequence) == tour
    # Điểm bắt đầu của chu trình ATSP không ảnh hưởng tới kết quả giải mã.
    assert transform.decode(sequence[4:] + sequence[:4]) == tour


@pytest.mark.parametrize("seed", range(6))
def test_atsp_cost_is_gtsp_cost_plus_one_m_per_cluster(seed):
    problem, rng = random_problem(seed), np.random.default_rng(seed)
    transform = NoonBeanTransform(problem, rng)
    tour = random_tour(problem, rng)
    assert transform.atsp_cost(transform.encode(tour)) == pytest.approx(
        problem.tour_cost(tour) + problem.n_clusters * transform.big_m
    )


@pytest.mark.parametrize("seed", range(4))
def test_optimal_atsp_decodes_to_optimal_gtsp(seed):
    problem = random_problem(seed, cells=3, per_cell=2)
    transform = NoonBeanTransform(problem)
    best = min(([0, *p] for p in permutations(range(1, problem.n_nodes))), key=transform.atsp_cost)
    optimum = BruteForceSolver().solve(problem).cost
    assert transform.atsp_cost(best) == pytest.approx(optimum + problem.n_clusters * transform.big_m)
    assert problem.tour_cost(transform.decode(best)) == pytest.approx(optimum)


def test_leaving_a_cluster_twice_costs_more_than_any_valid_tour():
    problem = random_problem(2, cells=3, per_cell=2)
    transform = NoonBeanTransform(problem)
    tours = [[0, *p] for p in permutations(range(1, problem.n_nodes))]
    finite = [t for t in tours if np.isfinite(transform.atsp_cost(t))]
    valid = [transform.atsp_cost(t) for t in finite if transform.cluster_exits(t) == problem.n_clusters]
    broken = [transform.atsp_cost(t) for t in finite if transform.cluster_exits(t) > problem.n_clusters]
    assert valid and broken and max(valid) < min(broken)


@pytest.mark.parametrize("seed", range(4))
def test_or_tools_solution_is_valid_and_never_beats_the_optimum(seed):
    """OR-Tools là heuristic: phải hợp lệ, nhưng không bảo đảm luôn đạt tối ưu."""
    pytest.importorskip("ortools")
    problem = random_problem(seed, cells=5)
    found = NoonBeanSolver(seconds=0.4, seed=seed).solve(problem)
    assert problem.is_feasible(found.tour)
    assert problem.tour_cost(found.tour) == pytest.approx(found.cost)
    assert found.details["cluster_exits"] == problem.n_clusters
    assert found.cost <= found.details["decoded_cost"] + 1e-9
    assert found.cost >= HeldKarpSolver().solve(problem).cost - 1e-9


def test_or_tools_finds_the_optimum_of_a_tiny_problem():
    pytest.importorskip("ortools")
    problem = random_problem(0, cells=2, per_cell=2)
    assert NoonBeanSolver(seconds=0.5).solve(problem).cost == pytest.approx(HeldKarpSolver().solve(problem).cost)


@pytest.mark.parametrize("starter", [None, GreedySolver()])
def test_or_tools_returns_its_first_tour_even_when_no_time_is_left(starter):
    problem = random_problem(5, cells=12, per_cell=8)
    found = NoonBeanSolver(0.0, starter=starter).solve(problem)
    assert problem.is_feasible(found.tour)


def test_warm_start_is_never_worse_than_its_starter():
    pytest.importorskip("ortools")
    problem = random_problem(9, cells=8)
    warm = NoonBeanSolver(seconds=0.3, starter=GreedySolver()).solve(problem)
    assert warm.cost <= GreedySolver().solve(problem).cost + 2e-2  # OR-Tools làm tròn 1/1000


def test_single_cell_problem():
    pytest.importorskip("ortools")
    problem = GtspProblem([[np.inf, 5, 2], [1, np.inf, np.inf], [9, np.inf, np.inf]], [0, 1, 1])
    assert NoonBeanSolver(seconds=0.1).solve(problem).tour == [0, 1]


@needs_lkh
@pytest.mark.parametrize("seed", range(4))
def test_lkh_finds_the_optimum_of_small_problems(seed):
    problem = random_problem(seed, cells=5)
    found = NoonBeanSolver(0.3, seed, atsp=LkhAtsp).solve(problem)
    assert problem.is_feasible(found.tour)
    assert found.details["cluster_exits"] == problem.n_clusters
    assert found.cost == pytest.approx(HeldKarpSolver().solve(problem).cost)
    assert found.seconds >= 0.25  # đã tính cả thời gian CPU của chương trình LKH


@needs_lkh
def test_lkh_solves_the_smallest_problem():
    problem = GtspProblem([[np.inf, 5, 2], [1, np.inf, np.inf], [9, np.inf, np.inf]], [0, 1, 1])
    assert NoonBeanSolver(0.1, atsp=LkhAtsp).solve(problem).tour == [0, 1]


@pytest.mark.parametrize("seed", range(4))
def test_weights_given_to_lkh_keep_the_optimal_tour(seed):
    """Sau khi làm tròn và thay cung bị cấm, tour rẻ nhất vẫn giải mã ra lời giải GTSP tối ưu."""
    problem = random_problem(seed, cells=3, per_cell=2)
    transform = NoonBeanTransform(problem)
    text = LkhAtsp._as_tsplib(transform.matrix).split("EDGE_WEIGHT_SECTION\n")[1]
    weights = np.array([row.split() for row in text.splitlines()[:-1]], dtype=np.int64)
    assert weights.shape == transform.matrix.shape and 0 <= weights.min() and weights.max() <= LkhAtsp.LARGEST
    tours = [[0, *rest] for rest in permutations(range(1, problem.n_nodes))]
    best = min(tours, key=lambda tour: weights[tour, [*tour[1:], tour[0]]].sum())
    assert problem.tour_cost(transform.decode(best)) == pytest.approx(BruteForceSolver().solve(problem).cost)


def test_lkh_refuses_a_warm_start():
    with pytest.raises(ValueError, match="khởi đầu ấm"):
        LkhAtsp(0.1).solve(np.ones((3, 3)), [0, 1, 2])
