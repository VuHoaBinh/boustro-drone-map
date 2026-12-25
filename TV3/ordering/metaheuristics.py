"""Bốn metaheuristic tìm thứ tự ô (T26): LNS, memetic, tìm kiếm cục bộ lặp và đàn kiến."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from .neighborhoods import LocalSearch
from .problem import GtspProblem
from .solver import Budget, OrderSearch, Solver

Order = list[int]


# ---------- LNS ----------
class Destroy(ABC):
    """Chọn các ô sẽ bị bỏ khỏi thứ tự hiện tại."""

    @abstractmethod
    def pick(self, order: Order, count: int, rng: np.random.Generator) -> set[int]: ...


class RandomRemoval(Destroy):
    def pick(self, order: Order, count: int, rng: np.random.Generator) -> set[int]:
        return set(rng.choice(order, size=count, replace=False).tolist())


class SegmentRemoval(Destroy):
    """Bỏ một đoạn liên tiếp: cho phép sắp lại cả một vùng của tour."""

    def pick(self, order: Order, count: int, rng: np.random.Generator) -> set[int]:
        start = int(rng.integers(len(order) - count + 1))
        return set(order[start : start + count])


class LargeNeighborhoodSearch(OrderSearch):
    """Lặp: phá (bỏ vài ô), sửa (chèn lại chỗ rẻ nhất), nhận theo kiểu luyện kim."""

    name = "lns"

    def __init__(
        self,
        budget: Budget,
        seed: int = 0,
        starter: Solver | None = None,
        *,
        destroy_fraction: float = 0.4,
        temperature: float = 0.01,
        destroys: Sequence[Destroy] = (RandomRemoval(), SegmentRemoval()),
    ) -> None:
        super().__init__(budget, seed, starter)
        self.destroy_fraction = destroy_fraction
        self.temperature = temperature
        self.destroys = tuple(destroys)

    def _search(self, order: Order, cost: float) -> None:
        largest = max(1, math.ceil(self.destroy_fraction * len(order)))
        while self.budget.step():
            destroy = self.destroys[self.rng.integers(len(self.destroys))]
            removed = destroy.pick(order, int(self.rng.integers(1, largest + 1)), self.rng)
            candidate = self._repair([c for c in order if c not in removed], removed)
            value = self.selector.cost(candidate)
            if self._accept(value - cost):
                order, cost = candidate, value
                self.log.offer(order, cost)

    def _repair(self, order: Order, removed: set[int]) -> Order:
        """Chèn từng ô (thứ tự ngẫu nhiên) vào vị trí và cách quét làm tour tăng ít nhất."""
        cost = self.problem.cost
        tour = self.selector.best_tour(order)[0]
        for cell in self.rng.permutation(sorted(removed)):
            nodes, after = self.problem.members(cell), np.roll(tour, -1)
            increase = cost[np.ix_(tour, nodes)] + cost[np.ix_(nodes, after)].T - self._leg_costs(tour, after)[:, None]
            place, pick = np.unravel_index(increase.argmin(), increase.shape)
            tour.insert(int(place) + 1, int(nodes[pick]))
        return self.problem.order_of(tour)

    def _leg_costs(self, tour, after) -> np.ndarray:
        """Chi phí từng chặng; tour chỉ còn nhà thì chặng nhà -> nhà tốn 0."""
        return np.where(np.equal(tour, after), 0.0, self.problem.cost[tour, after])

    def _accept(self, increase: float) -> bool:
        heat = self.temperature * self.log.cost * (1.0 - self.budget.progress())
        return increase < 0 or self.rng.random() < math.exp(-increase / max(heat, 1e-12))


# ---------- Memetic ----------
class MemeticSearch(OrderSearch):
    """Giải thuật di truyền trên thứ tự ô, mỗi cá thể con được cải thiện cục bộ."""

    name = "memetic"

    def __init__(
        self,
        budget: Budget,
        seed: int = 0,
        starter: Solver | None = None,
        *,
        population: int = 20,
        mutation_rate: float = 0.3,
        improvement_tries: int = 30,
    ) -> None:
        super().__init__(budget, seed, starter)
        self.population = population
        self.mutation_rate = mutation_rate
        self.improvement_tries = improvement_tries

    def _search(self, order: Order, cost: float) -> None:
        people = {tuple(order): cost}
        while len(people) < min(self.population, math.factorial(min(len(order), 8))) and self.budget.step():
            self._add(people, self.rng.permutation(order).tolist())
        while self.budget.step():
            child = self._crossover(self._parent(people), self._parent(people))
            if self.rng.random() < self.mutation_rate:
                child = self._reverse_random_segment(child)
            self._add(people, child)
            if len(people) > self.population:
                del people[max(people, key=people.get)]

    def _add(self, people: dict, order: Order) -> None:
        order, cost = self._improve(order)
        people[tuple(order)] = cost
        self.log.offer(order, cost)

    def _parent(self, people: dict) -> Order:
        """Đấu loại: lấy ngẫu nhiên hai cá thể, giữ cá thể tốt hơn."""
        names = list(people)
        rivals = [names[i] for i in self.rng.integers(len(names), size=2)]
        return list(min(rivals, key=people.get))

    def _crossover(self, first: Order, second: Order) -> Order:
        """Order crossover: giữ một đoạn của cha, điền phần còn lại theo thứ tự của mẹ."""
        i, j = np.sort(self.rng.integers(len(first) + 1, size=2))
        kept = first[i:j]
        rest = [cell for cell in second if cell not in kept]
        return rest[:i] + kept + rest[i:]

    def _reverse_random_segment(self, order: Order) -> Order:
        i, j = np.sort(self.rng.integers(len(order) + 1, size=2))
        return order[:i] + order[i:j][::-1] + order[j:]

    def _improve(self, order: Order) -> tuple[Order, float]:
        cost = self.selector.cost(order)
        self.selector.anchor(order)
        for _ in range(self.improvement_tries):
            candidate = self._reverse_random_segment(order)
            value = self.selector.cost(candidate)
            if value < cost:
                order, cost = candidate, value
                self.selector.anchor(order)
        return order, cost


# ---------- Iterated local search ----------
class IteratedLocalSearch(OrderSearch):
    """Leo tới cực trị cục bộ (2-opt + dời ô), xáo nhẹ rồi leo lại."""

    name = "ils"

    def __init__(
        self, budget: Budget, seed: int = 0, starter: Solver | None = None, *, local_search: LocalSearch | None = None
    ) -> None:
        super().__init__(budget, seed, starter)
        self.local_search = local_search or LocalSearch()

    def _search(self, order: Order, cost: float) -> None:
        order, cost = self._climb(order, cost)
        while self.budget.step():
            shaken = self._double_bridge(order)
            candidate, value = self._climb(shaken, self.selector.cost(shaken))
            if value <= cost:
                order, cost = candidate, value

    def _climb(self, order: Order, cost: float) -> tuple[Order, float]:
        order, cost = self.local_search.improve(order, cost, self.selector, self.budget)
        self.log.offer(order, cost)
        return order, cost

    def _double_bridge(self, order: Order) -> Order:
        """Cắt thứ tự thành bốn khúc A B C D rồi ghép lại A C B D."""
        a, b, c = np.sort(self.rng.integers(len(order) + 1, size=3))
        return order[:a] + order[b:c] + order[a:b] + order[c:]


# ---------- Đàn kiến ----------
class AntColony(OrderSearch):
    """MAX–MIN Ant System: mỗi con kiến dựng một thứ tự ô, con dẫn đầu để lại mùi cho đợt sau.

    Từ ô a, kiến đi tiếp tới ô b với xác suất tỉ lệ thuận với mùi[a, b] / (chi phí thêm)^greed. Chi phí thêm
    lấy từ bảng đi xuôi của quy hoạch động, tức là các ô đã qua được chọn lại cách quét cho hợp với b.
    Nhờ vậy khi kiến về tới nhà thì đã có luôn chi phí tốt nhất của thứ tự vừa dựng.

    Mùi luôn nằm trong [1 / (2 · số cụm), 1] nên không đường nào bị quên hẳn.
    """

    name = "aco"

    def __init__(
        self,
        budget: Budget,
        seed: int = 0,
        starter: Solver | None = None,
        *,
        ants: int = 10,
        evaporation: float = 0.3,
        greed: float = 2.0,
        record_share: float = 1.0,
        local_search: LocalSearch | None = LocalSearch(),
    ) -> None:
        """Các giá trị mặc định do TV3/chinh_aco.py chọn trên vùng 201–210.

        record_share: xác suất con dẫn đầu là kỷ lục từ đầu tới giờ, thay vì con tốt nhất của đợt.
        local_search: cải thiện con tốt nhất của mỗi đợt; None là không dùng.
        """
        super().__init__(budget, seed, starter)
        self.ants, self.evaporation, self.greed = ants, evaporation, greed
        self.record_share, self.local_search = record_share, local_search

    def _search(self, order: Order, cost: float) -> None:
        self._index_nodes()
        size = self.problem.n_clusters
        scent, wave = np.ones((size, size)), []
        while self.budget.step():
            wave.append(self._walk(scent))
            self.log.offer(*wave[-1])
            if len(wave) == self.ants:
                self._reinforce(scent, self._leader(wave))
                wave = []

    def _index_nodes(self) -> None:
        """Xếp đỉnh theo ô, để lấy min trong từng ô bằng một phép tính mảng."""
        by_cell = np.argsort(self.problem.cluster, kind="stable")
        self.first = np.searchsorted(self.problem.cluster[by_cell], np.arange(self.problem.n_clusters + 1))
        self.rows = [self.problem.cost[np.ix_(self.problem.members(c), by_cell)] for c in range(len(self.first) - 1)]

    def _walk(self, scent: np.ndarray) -> tuple[Order, float]:
        """Một con kiến đi từ nhà qua mọi ô rồi về nhà; O(k·P·N) với N đỉnh."""
        order, here, spent, unseen = [], GtspProblem.DEPOT, 0.0, np.ones(len(self.rows), bool)
        unseen[here] = False
        reach = self.rows[here][0]  # chi phí rẻ nhất để tới từng đỉnh, đi qua đúng các ô trong order
        while unseen.any():
            extra = np.minimum.reduceat(reach, self.first[:-1]) - spent
            appeal = np.where(unseen, scent[here] * np.maximum(extra, 1e-9) ** -self.greed, 0.0).cumsum()
            here = int(appeal.searchsorted(appeal[-1] * (1.0 - self.rng.random())))
            order.append(here)
            unseen[here] = False
            forward = reach[self.first[here] : self.first[here + 1]]
            spent = forward.min()
            reach = (forward[:, None] + self.rows[here]).min(axis=0)
        self.selector.evaluations += 1
        return order, float(reach[GtspProblem.DEPOT])

    def _leader(self, wave: list[tuple[Order, float]]) -> Order:
        """Thứ tự được để lại mùi sau một đợt."""
        order, cost = min(wave, key=lambda ant: ant[1])
        if self.local_search:
            order, cost = self.local_search.improve(order, cost, self.selector, self.budget)
            self.log.offer(order, cost)
        return self.log.order if self.rng.random() < self.record_share else order

    def _reinforce(self, scent: np.ndarray, order: Order) -> None:
        """Mùi cũ bay bớt, các chặng của order được thêm mùi; sửa scent tại chỗ."""
        scent *= 1.0 - self.evaporation
        scent[[GtspProblem.DEPOT, *order], [*order, GtspProblem.DEPOT]] += self.evaporation
        np.maximum(scent, 1.0 / (2 * len(scent)), out=scent)
