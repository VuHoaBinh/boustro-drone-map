"""Baseline TSP (T16): láng giềng gần nhất + 2-opt, một hướng quét cho cả vùng."""

from __future__ import annotations

from time import process_time

import numpy as np

from .problem import GtspProblem, Solution
from .selector import PatternSelector
from .solver import Solver


class CellTour:
    """TSP đối xứng trên điểm đại diện của các ô; điểm 0 là nhà."""

    def __init__(self, distance) -> None:
        distance = np.asarray(distance, dtype=float)
        self.distance = (distance + distance.T) / 2.0

    def length(self, tour) -> float:
        return float(self.distance[list(tour), [*tour[1:], tour[0]]].sum())

    def nearest_neighbour(self) -> list[int]:
        tour, waiting = [0], set(range(1, len(self.distance)))
        while waiting:
            tour.append(min(waiting, key=lambda j: (self.distance[tour[-1], j], j)))
            waiting.remove(tour[-1])
        return tour

    def two_opt(self, tour) -> list[int]:
        """Đảo đoạn i..j khi tổng hai cạnh nối mới ngắn hơn; lặp tới khi hết cải thiện."""
        tour, n, d = list(tour), len(tour), self.distance
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    before, first, last, after = tour[i - 1], tour[i], tour[j], tour[(j + 1) % n]
                    gain = d[before, first] + d[last, after] - d[before, last] - d[first, after]
                    if gain > 1e-9:
                        tour[i : j + 1] = tour[i : j + 1][::-1]
                        improved = True
        return tour


class SingleDirectionTsp(Solver):
    """Thứ tự ô lấy từ TSP; mọi ô quét cùng một hướng.

    direction[v] là hướng quét (độ) của đỉnh v. Ô nào không quét được theo hướng
    chung thì dùng hướng gần nhất nó có. angles=None: thử mọi hướng và giữ hướng tốt
    nhất, tức "một hướng quét tốt nhất"; đây là đối thủ công bằng của GTSP.
    """

    name = "tsp"

    def __init__(self, distance, direction, angles=None) -> None:
        self.cells = CellTour(distance)
        self.direction = np.asarray(direction, dtype=float)
        self.angles = np.unique(self.direction[1:]) if angles is None else angles

    def solve(self, problem: GtspProblem) -> Solution:
        started = process_time()
        order = self.order()
        options = [(*self._sweep_all(problem, order, angle), float(angle)) for angle in self.angles]
        tour, cost, angle = min(options, key=lambda option: option[1])
        return Solution(tour, cost, process_time() - started, details={"angle": angle})

    def order(self) -> list[int]:
        return self.cells.two_opt(self.cells.nearest_neighbour())[1:]

    def nodes_of(self, problem: GtspProblem, angle: float) -> np.ndarray:
        """Nhà và mọi cách quét theo hướng chung."""
        return np.concatenate([[GtspProblem.DEPOT], *(self._closest(problem.members(c), angle) for c in problem.cells)])

    def _sweep_all(self, problem: GtspProblem, order, angle) -> tuple[list[int], float]:
        nodes = self.nodes_of(problem, angle)
        tour, cost = PatternSelector(problem.restrict(nodes)).best_tour(order)
        return nodes[tour].tolist(), cost

    def _closest(self, nodes: np.ndarray, angle: float) -> np.ndarray:
        gap = np.abs((self.direction[nodes] - angle + 90.0) % 180.0 - 90.0)
        return nodes[gap <= gap.min() + 1e-6]
