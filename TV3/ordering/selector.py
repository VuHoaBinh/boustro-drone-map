"""Chọn cách quét tối ưu khi thứ tự ô đã cố định (quy hoạch động kiểu Viterbi)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .problem import GtspProblem


class PatternSelector:
    """f(v) = min_u f(u) + c(u, v), đi lần lượt qua các ô theo thứ tự cho trước.

    Chính xác cho thứ tự đó; O(k·P²) thời gian với k ô và P cách quét mỗi ô.

    DP tăng dần: anchor(order) lưu bảng đi xuôi f và bảng đi ngược g của một thứ tự.
    Sau đó cost() của thứ tự khác chỉ phải tính lại đoạn giữa phần đầu chung và phần
    cuối chung của hai thứ tự. Kết quả vẫn chính xác, chỉ bớt phép tính lặp.
    """

    def __init__(self, problem: GtspProblem) -> None:
        self.problem = problem
        self.evaluations = 0
        self._path: tuple[int, ...] = (0, 0)  # nhà -> nhà: chưa neo vào thứ tự nào
        self._forward = [np.zeros(1), np.zeros(1)]
        self._backward = [np.zeros(1), np.zeros(1)]

    def anchor(self, order: Sequence[int]) -> None:
        if not order:
            return
        block, path = self.problem.block, (0, *order, 0)
        forward, backward = [np.zeros(1)], [np.zeros(1)]
        for a, b in zip(path, path[1:]):
            forward.append((forward[-1][:, None] + block(a, b)).min(axis=0))
        for a, b in zip(path[-2::-1], path[:0:-1]):
            backward.append((block(a, b) + backward[-1]).min(axis=1))
        self._path, self._forward, self._backward = path, forward, backward[::-1]

    def cost(self, order: Sequence[int]) -> float:
        """Chi phí tốt nhất của thứ tự, không lần ngược (dùng trong tìm kiếm)."""
        self.evaluations += 1
        if not order:
            return 0.0
        path, block = (0, *order, 0), self.problem.block
        head = self._common_length(path[:-1], self._path[:-1])
        tail = self._common_length(path[: head - 1 : -1], self._path[:0:-1])
        value = self._forward[head - 1]
        join = len(path) - tail
        for a, b in zip(path[head - 1 : join], path[head : join + 1]):
            value = (value[:, None] + block(a, b)).min(axis=0)
        return float((value + self._backward[len(self._path) - tail]).min())

    @staticmethod
    def _common_length(first, second) -> int:
        length = 0
        for a, b in zip(first, second):
            if a != b:
                break
            length += 1
        return length

    def best_tour(self, order: Sequence[int]) -> tuple[list[int], float]:
        if not order:
            return [GtspProblem.DEPOT], 0.0
        block = self.problem.block
        value, previous = block(0, order[0])[0], []
        for a, b in zip(order, order[1:]):
            total = value[:, None] + block(a, b)
            previous.append(total.argmin(axis=0))
            value = total.min(axis=0)
        value = value + block(order[-1], 0)[:, 0]
        picks = [int(value.argmin())]
        for link in reversed(previous):
            picks.append(int(link[picks[-1]]))
        nodes = [int(self.problem.members(c)[p]) for c, p in zip(order, reversed(picks))]
        return [GtspProblem.DEPOT, *nodes], float(value.min())
