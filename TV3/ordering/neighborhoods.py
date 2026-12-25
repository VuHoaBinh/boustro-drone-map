"""Các lân cận trên thứ tự ô và tìm kiếm cục bộ dùng chúng."""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import chain, combinations
from typing import Iterator, Sequence

from .selector import PatternSelector
from .solver import Budget

Order = list[int]


class Neighborhood(ABC):
    @abstractmethod
    def moves(self, order: Order) -> Iterator[Order]:
        """Sinh lần lượt mọi thứ tự láng giềng."""


class ReverseSegment(Neighborhood):
    """2-opt: đảo ngược một đoạn liên tiếp. O(k²) láng giềng."""

    def moves(self, order: Order) -> Iterator[Order]:
        for i, j in combinations(range(len(order)), 2):
            yield order[:i] + order[i : j + 1][::-1] + order[j + 1 :]


class MoveBlock(Neighborhood):
    """Or-opt: nhấc một cụm `size` ô liên tiếp, chèn vào chỗ khác, xuôi hoặc ngược."""

    def __init__(self, size: int) -> None:
        self.size = size

    def moves(self, order: Order) -> Iterator[Order]:
        for source in range(len(order) - self.size + 1):
            block = order[source : source + self.size]
            rest = order[:source] + order[source + self.size :]
            variants = [block, block[::-1]][: self.size]  # một ô thì đảo cũng như cũ
            for target in range(len(rest) + 1):
                for variant in variants:
                    yield rest[:target] + variant + rest[target:]


class LocalSearch:
    """Nhận ngay láng giềng tốt hơn đầu tiên; dừng ở cực trị cục bộ hoặc hết ngân sách.

    Chi phí giảm thực sự sau mỗi bước và số thứ tự là hữu hạn nên luôn dừng.
    """

    DEFAULT = (ReverseSegment(), MoveBlock(1), MoveBlock(2), MoveBlock(3))

    def __init__(self, neighborhoods: Sequence[Neighborhood] = DEFAULT) -> None:
        self.neighborhoods = tuple(neighborhoods)

    def improve(self, order: Order, cost: float, selector: PatternSelector, budget: Budget) -> tuple[Order, float]:
        better = (order, cost)
        while better:
            order, cost = better
            selector.anchor(order)  # láng giềng chỉ khác order ở một đoạn
            better = self._first_improvement(order, cost, selector, budget)
        return order, cost

    def _first_improvement(self, order, cost, selector, budget):
        for candidate in chain.from_iterable(n.moves(order) for n in self.neighborhoods):
            if not budget.step():
                return None
            value = selector.cost(candidate)
            if value < cost - 1e-9:
                return candidate, value
        return None
