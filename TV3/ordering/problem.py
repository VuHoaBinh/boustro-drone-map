"""Bài toán GTSP và lời giải (T17).

Đỉnh 0 là nhà, một mình tạo thành cụm 0. Mỗi cụm còn lại là một ô; mỗi đỉnh của
cụm là một cách quét ô đó (hướng quét, điểm vào, điểm ra). Một tour bắt đầu ở
đỉnh 0, ghé đúng một đỉnh của mỗi cụm rồi quay về đỉnh 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class GtspProblem:
    """Ma trận chi phí bất đối xứng cùng cách chia cụm."""

    DEPOT = 0

    def __init__(self, cost, cluster) -> None:
        self.cost = np.asarray(cost, dtype=float)
        self.cluster = np.asarray(cluster, dtype=int)
        self._check()
        self.n_nodes = len(self.cluster)
        self.n_clusters = int(self.cluster.max()) + 1
        self.cells = tuple(range(1, self.n_clusters))
        self._members = [np.flatnonzero(self.cluster == c) for c in range(self.n_clusters)]
        self._blocks: dict[tuple[int, int], np.ndarray] = {}

    def _check(self) -> None:
        n = len(self.cluster)
        if self.cost.shape != (n, n):
            raise ValueError("ma trận chi phí phải vuông và khớp số đỉnh")
        if self.cluster[0] != 0 or np.count_nonzero(self.cluster == 0) != 1:
            raise ValueError("cụm 0 phải chỉ gồm đỉnh 0 (nhà)")
        if set(self.cluster.tolist()) != set(range(self.cluster.max() + 1)):
            raise ValueError("các cụm phải đánh số liên tiếp từ 0")
        between = self.cost[self.cluster[:, None] != self.cluster[None, :]]
        if not np.all(np.isfinite(between)) or np.any(between < 0):
            raise ValueError("chi phí giữa hai cụm phải hữu hạn và không âm")

    def members(self, cluster: int) -> np.ndarray:
        return self._members[cluster]

    def block(self, source: int, target: int) -> np.ndarray:
        """Chi phí từ mọi đỉnh của cụm source tới mọi đỉnh của cụm target."""
        key = source, target
        if key not in self._blocks:
            self._blocks[key] = self.cost[np.ix_(self.members(source), self.members(target))]
        return self._blocks[key]

    def tour_cost(self, tour) -> float:
        return float(self.cost[list(tour), [*tour[1:], tour[0]]].sum())

    def order_of(self, tour) -> list[int]:
        """Thứ tự các ô mà tour ghé qua."""
        return self.cluster[list(tour[1:])].tolist()

    def is_feasible(self, tour) -> bool:
        return tour[0] == self.DEPOT and sorted(self.cluster[list(tour)]) == list(range(self.n_clusters))

    def restrict(self, nodes) -> "GtspProblem":
        """Bài toán con chỉ giữ lại các đỉnh đã cho (phải có đỉnh 0)."""
        nodes = np.asarray(nodes, dtype=int)
        return GtspProblem(self.cost[np.ix_(nodes, nodes)], self.cluster[nodes])


@dataclass(frozen=True)
class Solution:
    """Kết quả của một bộ giải; history là các cặp (giây, chi phí tốt nhất)."""

    tour: list[int]
    cost: float
    seconds: float = 0.0
    history: list[tuple[float, float]] = field(default_factory=list)
    details: dict = field(default_factory=dict)
