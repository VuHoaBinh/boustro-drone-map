"""So sánh các bộ giải ngẫu nhiên đúng quy chuẩn mục 3.3 của đề (T26).

Mỗi bộ giải chạy nhiều seed trên từng bài với cùng ngân sách thời gian; báo cáo
median + IQR và kiểm định Wilcoxon ghép cặp theo bài, hiệu chỉnh Holm.
"""

from __future__ import annotations

import os
import platform
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Callable, Mapping, Sequence

import numpy as np

from .exact import HeldKarpSolver
from .learning import LearningLns, UniformChooser
from .metaheuristics import AntColony, IteratedLocalSearch, LargeNeighborhoodSearch, MemeticSearch
from .noon_bean import LkhAtsp, NoonBeanSolver
from .problem import GtspProblem
from .solver import GreedySolver, Solver, TimeBudget

SolverFactory = Callable[[float, int], Solver]  # (giây CPU, seed) -> bộ giải

STANDARD_SOLVERS: dict[str, SolverFactory] = {
    "noon_bean_cold": lambda seconds, seed: NoonBeanSolver(seconds, seed),
    "noon_bean_warm": lambda seconds, seed: NoonBeanSolver(seconds, seed, GreedySolver()),
    "noon_bean_lkh": lambda seconds, seed: NoonBeanSolver(seconds, seed, atsp=LkhAtsp),
    "lns": lambda seconds, seed: LargeNeighborhoodSearch(TimeBudget(seconds), seed),
    "memetic": lambda seconds, seed: MemeticSearch(TimeBudget(seconds), seed),
    "aco": lambda seconds, seed: AntColony(TimeBudget(seconds), seed),
    "ils": lambda seconds, seed: IteratedLocalSearch(TimeBudget(seconds), seed),
    "lns_random": lambda seconds, seed: LearningLns(TimeBudget(seconds), seed, chooser=UniformChooser),
    "lns_qlearning": lambda seconds, seed: LearningLns(TimeBudget(seconds), seed),
}


@dataclass(frozen=True)
class Summary:
    """Thống kê khoảng cách (%) tới lời giải tham chiếu của một bộ giải trên một bài."""

    solver: str
    runs: int
    median_gap: float
    q1_gap: float
    q3_gap: float
    worst_gap: float
    hit_percent: float
    median_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


def environment() -> dict:
    """Cấu hình máy và phiên bản thư viện, để ghi kèm kết quả."""
    return {
        "python": platform.python_version(),
        "system": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        **{name: version(name) for name in ("numpy", "scipy", "shapely", "ortools")},
    }


class SolverComparison:
    def __init__(
        self,
        solvers: Mapping[str, SolverFactory] = STANDARD_SOLVERS,
        *,
        seconds: float = 1.0,
        seeds: Sequence[int] = range(30),
        exact: HeldKarpSolver | None = None,
    ) -> None:
        self.solvers = dict(solvers)
        self.seconds = seconds
        self.seeds = tuple(seeds)
        self.exact = exact or HeldKarpSolver()

    def run(self, problem: GtspProblem) -> dict:
        """Với mỗi seed chạy lần lượt mọi bộ giải: tốc độ máy đổi theo thời gian nên các bộ giải phải chạy xen kẽ,
        nếu không thì cùng một ngân sách giây CPU không còn là cùng một lượng tính toán."""
        runs = [
            {name: make(self.seconds, seed).solve(problem) for name, make in self.solvers.items()}
            for seed in self.seeds
        ]
        costs = {name: np.array([run[name].cost for run in runs]) for name in self.solvers}
        seconds = {name: float(np.median([run[name].seconds for run in runs])) for name in self.solvers}
        is_exact = len(problem.cells) <= self.exact.max_cells
        reference = (
            self.exact.solve(problem).cost if is_exact else min(float(values.min()) for values in costs.values())
        )
        greedy = GreedySolver().solve(problem).cost
        return {
            "cells": len(problem.cells),
            "nodes": problem.n_nodes - 1,
            "reference": reference,
            "reference_is_optimal": is_exact,
            "greedy_gap": 100.0 * (greedy / reference - 1.0),
            "summaries": [
                self._summary(name, costs[name], seconds[name], reference).to_dict() for name in self.solvers
            ],
            "costs": {name: costs[name].tolist() for name in self.solvers},
        }

    @staticmethod
    def _summary(name, costs, seconds, reference) -> Summary:
        gaps = 100.0 * (costs / reference - 1.0)
        q1, median, q3 = np.percentile(gaps, [25, 50, 75])
        return Summary(
            name,
            len(gaps),
            float(median),
            float(q1),
            float(q3),
            float(gaps.max()),
            float(100.0 * np.mean(gaps < 1e-6)),
            seconds,
        )


class PairedTest:
    """Wilcoxon ghép cặp hai phía: mỗi bài đóng góp một cặp median, vì các seed trên
    cùng một bài không phải là các bài độc lập."""

    def __init__(self, medians: Mapping[str, Sequence[float]]) -> None:
        self.medians = {name: np.asarray(values, dtype=float) for name, values in medians.items()}

    def p_value(self, first: str, second: str) -> float:
        from scipy.stats import wilcoxon

        difference = np.round(self.medians[first] - self.medians[second], 9)
        return float(wilcoxon(difference).pvalue) if np.any(difference) else 1.0

    def against(self, reference: str) -> list[dict]:
        """So reference với mọi bộ giải khác, p hiệu chỉnh Holm."""
        others = [name for name in self.medians if name != reference]
        ranked = sorted((self.p_value(reference, name), name) for name in others)
        rows, running = [], 0.0
        for rank, (p, name) in enumerate(ranked):
            running = max(running, min(1.0, p * (len(ranked) - rank)))
            difference = self.medians[reference] - self.medians[name]
            rows.append(
                {
                    "other": name,
                    "p": p,
                    "p_holm": running,
                    "better": int(np.sum(difference < -1e-9)),
                    "tied": int(np.sum(np.abs(difference) <= 1e-9)),
                    "worse": int(np.sum(difference > 1e-9)),
                }
            )
        return rows
