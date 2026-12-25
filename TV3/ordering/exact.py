"""Lời giải chính xác: Held–Karp cho GTSP (T19) và vét cạn để kiểm thử (T20)."""

from __future__ import annotations

from time import process_time
from itertools import permutations, product

import numpy as np

from .problem import GtspProblem, Solution
from .solver import Solver


class HeldKarpSolver(Solver):
    """D[S, v]: chi phí nhỏ nhất đi từ nhà, qua đúng các ô trong tập S, kết thúc ở v.

    O(2^k·N²) thời gian và O(2^k·N) bộ nhớ, với k ô và N đỉnh.
    """

    name = "held_karp"

    def __init__(self, max_cells: int = 14) -> None:
        self.max_cells = max_cells

    def solve(self, problem: GtspProblem) -> Solution:
        k = len(problem.cells)
        if k > self.max_cells:
            raise ValueError(f"{k} ô vượt quá giới hạn {self.max_cells} của Held–Karp")
        if k == 0:
            return Solution([GtspProblem.DEPOT], 0.0)
        started = process_time()
        table, parent = self.fill_table(problem)
        full = (1 << k) - 1
        closing = table[full] + problem.cost[:, GtspProblem.DEPOT]
        last = int(closing[1:].argmin()) + 1
        tour = self.trace_back(problem, parent, full, last)
        return Solution(tour, float(closing[last]), process_time() - started)

    @staticmethod
    def fill_table(problem: GtspProblem):
        size = 1 << len(problem.cells)
        table = np.full((size, problem.n_nodes), np.inf)
        parent = np.zeros((size, problem.n_nodes), dtype=np.int32)
        for cell in problem.cells:
            nodes = problem.members(cell)
            table[1 << (cell - 1), nodes] = problem.cost[GtspProblem.DEPOT, nodes]
        for visited in range(1, size):
            ends = np.flatnonzero(np.isfinite(table[visited]))
            for cell in problem.cells:
                bit = 1 << (cell - 1)
                if visited & bit:
                    continue
                nodes = problem.members(cell)
                total = table[visited, ends][:, None] + problem.cost[np.ix_(ends, nodes)]
                best = total.argmin(axis=0)
                value = total[best, np.arange(len(nodes))]
                improved = value < table[visited | bit, nodes]
                table[visited | bit, nodes[improved]] = value[improved]
                parent[visited | bit, nodes[improved]] = ends[best[improved]]
        return table, parent

    @staticmethod
    def trace_back(problem: GtspProblem, parent, visited: int, node: int) -> list[int]:
        reverse = []
        while visited:
            reverse.append(node)
            node, visited = int(parent[visited, node]), visited ^ (1 << (problem.cluster[node] - 1))
        return [GtspProblem.DEPOT, *reversed(reverse)]


class BruteForceSolver(Solver):
    """Thử mọi thứ tự ô và mọi lựa chọn cách quét. Chỉ dùng để kiểm thử."""

    name = "brute_force"

    def solve(self, problem: GtspProblem) -> Solution:
        tours = (
            [GtspProblem.DEPOT, *map(int, nodes)]
            for order in permutations(problem.cells)
            for nodes in product(*(problem.members(c) for c in order))
        )
        best = min(tours, key=problem.tour_cost)
        return Solution(best, problem.tour_cost(best) if len(best) > 1 else 0.0)
