"""LNS cải tiến, vòng lặp lõi được biên dịch bằng Numba.

Khác LargeNeighborhoodSearch ở ba điểm:
- chèn chính xác: khi thử một chỗ chèn, MỌI ô khác được chọn lại cách quét (DP xuôi và ngược);
- số ô bị phá theo luật đuôi nặng P(m) ~ 1/m trên 1..k, nên không còn tham số tỉ lệ phá;
- lõi là vòng lặp thuần trên mảng, dịch được ra mã máy.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .metaheuristics import LargeNeighborhoodSearch
from .problem import GtspProblem
from .reduction import DominanceReduction
from .solver import Budget, IterationBudget, Solver


@njit(cache=True)
def seed_generator(seed: int) -> None:
    np.random.seed(seed)


@njit(cache=True)
def select_patterns(cost, first, order, picks) -> float:
    """Quy hoạch động O(kP²): cách quét tốt nhất cho thứ tự ô, ghi vào picks."""
    count, widest = len(order), np.max(first[1:] - first[:-1])
    if count == 0:
        return 0.0
    value, parent = np.empty((count, widest)), np.empty((count, widest), np.int64)
    for v in range(first[order[0]], first[order[0] + 1]):
        value[0, v - first[order[0]]] = cost[0, v]
    for i in range(1, count):
        before, cell = first[order[i - 1]], first[order[i]]
        for v in range(cell, first[order[i] + 1]):
            best, origin = np.inf, 0
            for u in range(before, first[order[i - 1] + 1]):
                total = value[i - 1, u - before] + cost[u, v]
                if total < best:
                    best, origin = total, u - before
            value[i, v - cell], parent[i, v - cell] = best, origin
    best, pick = np.inf, 0
    for u in range(first[order[-1]], first[order[-1] + 1]):
        total = value[count - 1, u - first[order[-1]]] + cost[u, 0]
        if total < best:
            best, pick = total, u - first[order[-1]]
    for i in range(count - 1, -1, -1):
        picks[i] = first[order[i]] + pick
        pick = parent[i, pick]
    return best


@njit(cache=True)
def extend(cost, first, order, count, forward, start) -> None:
    """forward[v]: chi phí nhỏ nhất từ nhà, qua các ô trước, tới v. Tính lại từ vị trí start."""
    for i in range(start, count):
        for v in range(first[order[i]], first[order[i] + 1]):
            forward[v] = cost[0, v] if i == 0 else np.inf
            if i > 0:
                for u in range(first[order[i - 1]], first[order[i - 1] + 1]):
                    forward[v] = min(forward[v], forward[u] + cost[u, v])


@njit(cache=True)
def extend_back(cost, first, order, count, backward, start) -> None:
    """backward[v]: chi phí nhỏ nhất từ v, qua các ô sau, về nhà. Tính lại từ vị trí start về đầu."""
    for i in range(start, -1, -1):
        for v in range(first[order[i]], first[order[i] + 1]):
            backward[v] = cost[v, 0] if i == count - 1 else np.inf
            if i < count - 1:
                for w in range(first[order[i + 1]], first[order[i + 1] + 1]):
                    backward[v] = min(backward[v], cost[v, w] + backward[w])


@njit(cache=True)
def insert_best(cost, first, order, count, cell, forward, backward) -> float:
    """Chèn cell vào chỗ cho tour ngắn nhất khi mọi cách quét được chọn lại. O(kP²).

    forward, backward phải đúng cho order[:count]; sau khi chèn chúng đúng cho order[:count + 1].
    Bảng đánh chỉ số theo đỉnh, nên chỉ cần tính lại phần sau (xuôi) và phần trước (ngược) chỗ chèn.
    """
    best, place = np.inf, 0
    for i in range(count + 1):
        for v in range(first[cell], first[cell + 1]):
            before = cost[0, v] if i == 0 else np.inf
            if i > 0:
                for u in range(first[order[i - 1]], first[order[i - 1] + 1]):
                    before = min(before, forward[u] + cost[u, v])
            if before >= best:
                continue
            after = cost[v, 0] if i == count else np.inf
            if i < count:
                for w in range(first[order[i]], first[order[i] + 1]):
                    after = min(after, cost[v, w] + backward[w])
            if before + after < best:
                best, place = before + after, i
    for i in range(count, place, -1):
        order[i] = order[i - 1]
    order[place] = cell
    extend(cost, first, order, count + 1, forward, place)
    extend_back(cost, first, order, count + 1, backward, place)
    return best


@njit(cache=True)
def destroy(order, amount, segment, kept, removed) -> None:
    """Tách order thành kept và removed: một đoạn liên tiếp, hoặc các ô ngẫu nhiên."""
    count = len(order)
    chosen = np.zeros(count, np.bool_)
    if segment:
        start = np.random.randint(count - amount + 1)
        chosen[start : start + amount] = True
    else:
        chosen[np.random.permutation(count)[:amount]] = True
    a = b = 0
    for i in range(count):
        if chosen[i]:
            removed[b] = order[i]
            b += 1
        else:
            kept[a] = order[i]
            a += 1


@njit(cache=True)
def search(cost, first, order, value, record, record_value, rounds, heat) -> tuple[float, float]:
    """rounds vòng phá – sửa – nhận theo luyện kim. Sửa order và record tại chỗ."""
    count = len(order)
    candidate, removed = np.empty(count, np.int64), np.empty(count, np.int64)
    forward, backward = np.empty(len(cost)), np.empty(len(cost))
    for _ in range(rounds):
        amount = min(count, int((count + 1.0) ** np.random.random()))  # P(m) = log((m+1)/m) / log(k+1)
        destroy(order, amount, np.random.random() < 0.5, candidate, removed)
        left, total = count - amount, value
        extend(cost, first, candidate, left, forward, 0)
        extend_back(cost, first, candidate, left, backward, left - 1)
        for cell in np.random.permutation(removed[:amount]):
            total = insert_best(cost, first, candidate, left, cell, forward, backward)
            left += 1
        if total < value or np.random.random() < math.exp(-(total - value) / max(heat * record_value, 1e-12)):
            order[:], value = candidate, total
            if value < record_value - 1e-9:
                record[:], record_value = order, value
    return value, record_value


class CompiledLns(LargeNeighborhoodSearch):
    """LNS cải tiến; cùng khung ngân sách, nhật ký và cách nhận lời giải với bản Python."""

    name = "compiled_lns"
    BATCH = 50  # số vòng giữa hai lần xem đồng hồ

    def __init__(
        self, budget: Budget, seed: int = 0, starter: Solver | None = None, *, temperature: float = 0.01
    ) -> None:
        super().__init__(budget, seed, starter, temperature=temperature)

    def _search(self, order: list[int], cost: float) -> None:
        problem = self.problem
        nodes = np.argsort(problem.cluster, kind="stable")
        matrix = problem.cost[np.ix_(nodes, nodes)]
        first = np.searchsorted(problem.cluster[nodes], np.arange(problem.n_clusters + 1))
        current, record, best = np.array(order), np.array(order), cost
        seed_generator(int(self.rng.integers(2**31)))
        while self.budget.step():
            heat = self.temperature * (1.0 - self.budget.progress())
            cost, best = search(matrix, first, current, cost, record, best, self.BATCH, heat)
            self.log.offer(record.tolist(), best)


@njit(cache=True)
def undominated(cost, members, outside, tolerance) -> np.ndarray:
    """Các đỉnh giữ lại của một cụm, như DominanceReduction nhưng dừng so ngay khi biết chắc không trội."""
    total = np.zeros(len(members))
    for u in outside:
        for j in range(len(members)):
            total[j] += cost[u, members[j]]
    for j in range(len(members)):
        for u in outside:
            total[j] += cost[members[j], u]
    kept, count = np.empty(len(members), np.int64), 0
    for v in members[np.argsort(total, kind="mergesort")]:
        dominated = False
        for s in kept[:count]:
            enter = leave = -np.inf
            for u in outside:
                enter = max(enter, cost[u, s] - cost[u, v])
                leave = max(leave, cost[s, u] - cost[v, u])
                if enter + leave > tolerance:
                    break
            dominated = enter + leave <= tolerance
            if dominated:
                break
        if not dominated:
            kept[count] = v
            count += 1
    return kept[:count]


class CompiledReduction(DominanceReduction):
    """Cùng kết quả với DominanceReduction."""

    def _reduce(self, cell: int) -> None:
        members = self.original.members(cell)
        outside = np.flatnonzero(self.alive & (self.original.cluster != cell))
        self.alive[members] = np.isin(members, undominated(self.original.cost, members, outside, self.TOLERANCE))


def warm_up() -> None:
    """Dịch sẵn mọi hàm, để thời gian dịch không bị tính vào ngân sách của lần chạy đầu."""
    cluster = np.repeat(np.arange(4), [1, 2, 2, 2])
    cost = np.random.default_rng(0).random((7, 7))
    cost[cluster[:, None] == cluster[None]] = np.inf
    CompiledLns(IterationBudget(2)).solve(CompiledReduction(GtspProblem(cost, cluster)).problem)
