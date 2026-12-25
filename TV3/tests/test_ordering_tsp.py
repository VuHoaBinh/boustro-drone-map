"""T16: láng giềng gần nhất, 2-opt và hướng quét chung tốt nhất."""

from itertools import permutations

import numpy as np
import pytest
from ordering_helpers import random_problem

from ordering import CellTour, HeldKarpSolver, SingleDirectionTsp


def distances(points):
    points = np.asarray(points, dtype=float)
    return np.linalg.norm(points[:, None] - points[None], axis=2)


@pytest.mark.parametrize("seed", range(6))
def test_two_opt_improves_nearest_neighbour_but_not_past_the_optimum(seed):
    tours = CellTour(distances(np.random.default_rng(seed).random((8, 2))))
    first = tours.nearest_neighbour()
    second = tours.two_opt(first)
    optimum = min(tours.length([0, *p]) for p in permutations(range(1, 8)))
    assert sorted(first) == sorted(second) == list(range(8)) and second[0] == 0
    assert optimum - 1e-9 <= tours.length(second) <= tours.length(first) + 1e-9


def test_two_opt_removes_a_crossing():
    tours = CellTour(distances([[0, 0], [1, 1], [1, 0], [0, 1]]))
    assert tours.length(tours.two_opt([0, 1, 2, 3])) == pytest.approx(4.0)


@pytest.mark.parametrize("seed", range(4))
def test_best_direction_beats_every_fixed_direction_but_not_the_gtsp_optimum(seed):
    problem = random_problem(seed, cells=5, per_cell=3)
    centres = distances(np.random.default_rng(seed).random((6, 2)))
    direction = np.array([0.0] + [0.0, 45.0, 90.0] * 5)  # mỗi ô có đủ ba hướng
    best = SingleDirectionTsp(centres, direction).solve(problem)
    fixed = [SingleDirectionTsp(centres, direction, [a]).solve(problem).cost for a in (0, 45, 90)]
    assert problem.is_feasible(best.tour)
    assert best.cost == pytest.approx(min(fixed))
    assert set(direction[best.tour[1:]]) == {best.details["angle"]}
    assert best.cost >= HeldKarpSolver().solve(problem).cost - 1e-9
