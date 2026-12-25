"""Khung chung của mọi bộ giải: điều kiện dừng, nhật ký, lớp cơ sở Solver."""

from __future__ import annotations

from abc import ABC, abstractmethod
from time import process_time

import numpy as np

from .problem import GtspProblem, Solution
from .selector import PatternSelector


class Budget(ABC):
    """Điều kiện dừng. progress() đi từ 0 (bắt đầu) tới 1 (hết ngân sách).

    Thời gian tính bằng giây CPU của tiến trình, không phải đồng hồ treo tường, nên
    so sánh vẫn công bằng khi máy đang chạy việc khác.
    """

    def start(self) -> "Budget":
        self.started = process_time()
        self.steps = 0
        return self

    def elapsed(self) -> float:
        return process_time() - self.started

    def step(self) -> bool:
        """Ghi nhận thêm một vòng lặp; trả về False khi phải dừng."""
        self.steps += 1
        return self.progress() < 1.0

    @abstractmethod
    def progress(self) -> float: ...


class TimeBudget(Budget):
    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def progress(self) -> float:
        return self.elapsed() / self.seconds


class IterationBudget(Budget):
    """Dừng theo số vòng lặp: kết quả lặp lại y hệt với cùng seed."""

    def __init__(self, iterations: int) -> None:
        self.iterations = iterations

    def progress(self) -> float:
        return (self.steps - 1) / self.iterations


class SearchLog:
    """Giữ thứ tự ô tốt nhất đã gặp và lịch sử hội tụ."""

    def __init__(self, budget: Budget, order: list[int], cost: float) -> None:
        self.budget = budget
        self.order, self.cost = list(order), cost
        self.history = [(budget.elapsed(), cost)]

    def offer(self, order: list[int], cost: float) -> None:
        if cost < self.cost - 1e-9:
            self.order, self.cost = list(order), cost
            self.history.append((self.budget.elapsed(), cost))


class Solver(ABC):
    """Mọi bộ giải nhận một GtspProblem và trả về một Solution."""

    name: str

    @abstractmethod
    def solve(self, problem: GtspProblem) -> Solution: ...


class GreedySolver(Solver):
    """Luôn đi tới cách quét rẻ nhất trong các ô chưa ghé, rồi chọn lại cách quét bằng DP."""

    name = "greedy"

    def solve(self, problem: GtspProblem) -> Solution:
        started = process_time()
        order, current, waiting = [], GtspProblem.DEPOT, set(problem.cells)
        while waiting:
            nodes = np.concatenate([problem.members(c) for c in sorted(waiting)])
            current = int(nodes[problem.cost[current, nodes].argmin()])
            order.append(int(problem.cluster[current]))
            waiting.remove(order[-1])
        tour, cost = PatternSelector(problem).best_tour(order)
        return Solution(tour, cost, process_time() - started)


class OrderSearch(Solver):
    """Khung cho các thuật toán tìm THỨ TỰ Ô; cách quét luôn do PatternSelector chọn.

    Lớp con chỉ cần viết _search(). Tất cả cùng xuất phát từ lời giải của starter,
    nên khi so sánh, khác biệt chỉ đến từ thuật toán.
    """

    def __init__(self, budget: Budget, seed: int = 0, starter: Solver | None = None) -> None:
        self.budget = budget
        self.seed = seed
        self.starter = starter or GreedySolver()

    def solve(self, problem: GtspProblem) -> Solution:
        self.budget.start()
        self.problem = problem
        self.selector = self._make_selector(problem)
        self.rng = np.random.default_rng(self.seed)
        order = problem.order_of(self.starter.solve(problem).tour)
        self.log = SearchLog(self.budget, order, self.selector.cost(order))
        if len(problem.cells) > 1:
            self._search(list(self.log.order), self.log.cost)
        tour, cost = self.selector.best_tour(self.log.order)
        return Solution(tour, cost, self.budget.elapsed(), self.log.history, {"evaluations": self.selector.evaluations})

    def _make_selector(self, problem: GtspProblem) -> PatternSelector:
        """Cách chấm điểm một thứ tự ô; lớp con thay để đổi mục tiêu."""
        return PatternSelector(problem)

    @abstractmethod
    def _search(self, order: list[int], cost: float) -> None:
        """Cải thiện lời giải ban đầu, báo mọi lời giải tốt cho self.log."""
