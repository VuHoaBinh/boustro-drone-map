"""Rút gọn GTSP: bỏ những cách quét chắc chắn không cần cho một tour tối ưu.

Cùng hướng với Gutin và Karapetyan (2008, arXiv:0804.0735), nhưng dùng một điều kiện
đơn giản hơn, kiểm tra được cho ma trận bất đối xứng.
"""

from __future__ import annotations

from time import process_time
from typing import Callable

import numpy as np

from .problem import GtspProblem, Solution
from .solver import Solver


class DominanceReduction:
    """Trong một cụm, s thay được v nếu với MỌI đỉnh u, w ngoài cụm:

        max_u [c(u,s) − c(u,v)] + max_w [c(s,w) − c(v,w)] ≤ 0.

    Khi đó đổi v thành s trong bất kỳ tour nào cũng không làm tour dài hơn, nên bỏ v
    không làm mất giá trị tối ưu. Quan hệ này bắc cầu nên bỏ lần lượt vẫn đúng.

    Nếu s thay được v thì chi phí trung bình của s không lớn hơn của v. Vì vậy chỉ cần
    duyệt từ rẻ tới đắt và so v với các đỉnh ĐÃ GIỮ, thường rất ít. Lọc trước trên một
    mẫu: max trên mẫu không lớn hơn max trên mọi đỉnh, nên cặp nào trượt trên mẫu thì
    chắc chắn trượt. O(N·ΣPR) với R là số đỉnh giữ lại của mỗi cụm.
    """

    TOLERANCE = 1e-9

    def __init__(self, problem: GtspProblem, sample: int = 48) -> None:
        self.original = problem
        self.sample = sample
        self.alive = np.ones(problem.n_nodes, dtype=bool)
        for cell in problem.cells:
            self._reduce(cell)
        self.nodes = np.flatnonzero(self.alive)
        self.problem = problem.restrict(self.nodes)

    def _reduce(self, cell: int) -> None:
        members = self.original.members(cell)
        outside = np.flatnonzero(self.alive & (self.original.cluster != cell))
        arrive = self.original.cost[np.ix_(outside, members)].T
        leave = self.original.cost[np.ix_(members, outside)]
        views = [
            (arrive[:, columns], leave[:, columns])
            for columns in (slice(None, None, max(1, len(outside) // self.sample)), slice(None))
        ]
        kept = np.empty(0, dtype=int)
        for v in np.argsort(arrive.mean(axis=1) + leave.mean(axis=1), kind="stable"):
            rivals = kept
            for view in views:  # mẫu trước, mọi đỉnh sau
                rivals = rivals[self._excess(*view, rivals, v) <= self.TOLERANCE]
            kept = np.append(kept, np.full(int(len(rivals) == 0), v))
        self.alive[members] = np.isin(np.arange(len(members)), kept)

    @staticmethod
    def _excess(arrive: np.ndarray, leave: np.ndarray, rivals: np.ndarray, v: int) -> np.ndarray:
        """Tour dài thêm nhiều nhất bao nhiêu khi đổi v thành từng đỉnh trong rivals."""
        return sum((side[rivals] - side[v]).max(axis=1) for side in (arrive, leave))

    def decode(self, tour) -> list[int]:
        """Tour của bài đã rút gọn -> tour của bài gốc."""
        return self.nodes[list(tour)].tolist()


class ReducedSolver(Solver):
    """Rút gọn trước, rồi giao cho bộ giải bất kỳ; thời gian rút gọn trừ vào ngân sách."""

    name = "reduced"

    def __init__(
        self,
        make_solver: Callable[[float], Solver],
        seconds: float,
        reduction: type[DominanceReduction] = DominanceReduction,
    ) -> None:
        self.make_solver = make_solver  # số giây còn lại -> bộ giải
        self.seconds = seconds
        self.reduction = reduction

    def solve(self, problem: GtspProblem) -> Solution:
        started = process_time()
        reduction = self.reduction(problem)
        spent = process_time() - started
        inner = self.make_solver(max(self.seconds - spent, 1e-3)).solve(reduction.problem)
        return Solution(
            reduction.decode(inner.tour),
            inner.cost,
            process_time() - started,
            [(seconds + spent, cost) for seconds, cost in inner.history],
            {**inner.details, "nodes": len(reduction.nodes), "reduction_seconds": spent},
        )
