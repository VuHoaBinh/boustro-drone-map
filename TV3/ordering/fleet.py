"""Mở rộng: nhiều chuyến bay do giới hạn pin, hoặc nhiều drone bay song song.

Mỗi chuyến xuất phát từ nhà, quét trọn vài ô rồi về nhà. Cần chọn đồng thời: thứ tự
ô, cách quét mỗi ô, và chỗ cắt thứ tự thành các chuyến. Cách làm: LNS tìm thứ tự;
với mỗi thứ tự, quy hoạch động tìm cách cắt và cách quét tốt nhất.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from time import process_time
from typing import Sequence

import numpy as np

from .exact import HeldKarpSolver
from .metaheuristics import LargeNeighborhoodSearch
from .problem import GtspProblem, Solution
from .selector import PatternSelector
from .solver import Budget, Solver


@dataclass(frozen=True)
class FleetPlan:
    """Các chuyến bay; mỗi chuyến là một tour bắt đầu ở nhà."""

    trips: list[list[int]]
    costs: list[float]
    within_capacity: bool

    @property
    def total(self) -> float:
        return sum(self.costs)

    @property
    def longest(self) -> float:
        return max(self.costs, default=0.0)


class FleetObjective(ABC):
    """Cách gộp chi phí các chuyến thành mục tiêu, và số chuyến tối đa."""

    load_weight = 0.0  # khi chèn ô: mức ưu tiên những chuyến đang ngắn

    def __init__(self, capacity: float = np.inf, max_trips: int | None = None) -> None:
        self.capacity = capacity
        self.max_trips = max_trips

    @abstractmethod
    def join(self, first, second):
        """Gộp mục tiêu của hai nhóm chuyến."""

    def trip_limit(self, cells: int) -> int:
        return min(cells, self.max_trips or cells)

    def penalised(self, trips: np.ndarray, penalty: float) -> np.ndarray:
        """Chuyến vượt pin bị phạt nặng hơn mọi lời giải hợp lệ, nhưng vẫn hữu hạn để
        tìm kiếm có thể đi qua vùng không hợp lệ."""
        over = trips > self.capacity * (1 + 1e-12)
        ratio = np.divide(trips, self.capacity, out=np.zeros_like(trips), where=over)
        return np.where(over, penalty * ratio, trips)


class BatteryObjective(FleetObjective):
    """Một drone thay pin giữa các chuyến: tổng quãng đường nhỏ nhất, mỗi chuyến ≤ pin."""

    def join(self, first, second):
        return first + second


class MakespanObjective(FleetObjective):
    """m drone bay cùng lúc, mỗi drone tối đa một chuyến: chuyến dài nhất ngắn nhất."""

    load_weight = 1.0

    def __init__(self, drones: int, capacity: float = np.inf) -> None:
        super().__init__(capacity, max_trips=drones)

    def join(self, first, second):
        return np.maximum(first, second)


class TripSelector(PatternSelector):
    """Đánh giá một thứ tự ô khi được phép cắt thành nhiều chuyến.

    1. trip[i, j] = chi phí nhỏ nhất của chuyến quét order[i:j]; mọi i tính song song.
    2. best_r[j] = min_i join(best_{r-1}[i], trip[i, j]): quét j ô đầu với tối đa r chuyến.

    Chính xác cho thứ tự đã cho, vì các chuyến chỉ gặp nhau ở nhà nên độc lập với nhau,
    và cả mục tiêu lẫn giới hạn pin đều không tốt lên khi một chuyến dài ra.
    O(k²P² + R·k²) với R chuyến.
    """

    def __init__(self, problem: GtspProblem, objective: FleetObjective) -> None:
        super().__init__(problem)
        self.objective = objective
        finite = problem.cost[np.isfinite(problem.cost)].max(initial=0.0)
        self.penalty = 2.0 * problem.n_clusters * float(finite) + 1.0
        self._check_every_cell_is_reachable()

    def _check_every_cell_is_reachable(self) -> None:
        alone = [
            float((self.problem.block(0, c)[0] + self.problem.block(c, 0)[:, 0]).min()) for c in self.problem.cells
        ]
        if max(alone, default=0.0) > self.objective.capacity:
            raise ValueError(f"pin {self.objective.capacity:.1f} không đủ cho một ô cần {max(alone):.1f}")

    def anchor(self, order: Sequence[int]) -> None:
        """DP tăng dần chỉ dùng cho một tour liền, ở đây không áp dụng."""

    def trip_costs(self, order: Sequence[int]) -> np.ndarray:
        block, k = self.problem.block, len(order)
        trips = np.full((k + 1, k + 1), np.inf)
        reach = np.empty((0, 0))  # reach[i, v]: đang ở v, chuyến bắt đầu từ order[i]
        for j, cell in enumerate(order):
            start = block(0, cell)
            if j:
                step = block(order[j - 1], cell)
                reach = np.vstack([(reach[:, :, None] + step[None]).min(axis=1), start])
            else:
                reach = start
            trips[: j + 1, j + 1] = (reach + block(cell, 0)[:, 0]).min(axis=1)
        return trips

    def _split(self, order: Sequence[int]) -> tuple[float, list[int]]:
        """Trả về mục tiêu tốt nhất và các vị trí cắt."""
        trips = self.trip_costs(order)
        cost = np.where(np.isfinite(trips), self.objective.penalised(trips, self.penalty), np.inf)
        best = np.full(len(order) + 1, np.inf)
        best[0] = 0.0
        parents = []
        for _ in range(self.objective.trip_limit(len(order))):
            total = self.objective.join(best[:, None], cost)
            parent = total.argmin(axis=0)
            value = total[parent, np.arange(len(best))]
            improved = value < best - 1e-12
            if not improved.any():
                break
            parents.append(np.where(improved, parent, -1))
            best = np.where(improved, value, best)
        cuts = [len(order)]
        for parent in reversed(parents):
            if parent[cuts[-1]] >= 0:
                cuts.append(int(parent[cuts[-1]]))
        return float(best[-1]), cuts[::-1]

    def cost(self, order: Sequence[int]) -> float:
        self.evaluations += 1
        return self._split(order)[0] if order else 0.0

    def plan(self, order: Sequence[int]) -> FleetPlan:
        cuts = self._split(order)[1] if order else [0]
        single = PatternSelector(self.problem)
        solved = [single.best_tour(list(order[a:b])) for a, b in zip(cuts, cuts[1:])]
        costs = [cost for _, cost in solved]
        return FleetPlan(
            [tour for tour, _ in solved], costs, max(costs, default=0.0) <= self.objective.capacity * (1 + 1e-9)
        )

    def best_tour(self, order: Sequence[int]) -> tuple[list[int], float]:
        """Các chuyến nối liền nhau (bỏ những lần về nhà ở giữa) và giá trị mục tiêu."""
        nodes = [node for trip in self.plan(order).trips for node in trip[1:]]
        return [GtspProblem.DEPOT, *nodes], self._split(order)[0] if order else 0.0


class FleetLns(LargeNeighborhoodSearch):
    """LNS trên thứ tự ô, đánh giá trực tiếp bằng mục tiêu nhiều chuyến."""

    name = "fleet_lns"
    NOISE = 0.3  # làm nhiễu chi phí chèn, để cùng một phép phá cho nhiều cách sửa

    def __init__(
        self, objective: FleetObjective, budget: Budget, seed: int = 0, starter: Solver | None = None, **options
    ) -> None:
        super().__init__(budget, seed, starter, **options)
        self.objective = objective

    def _make_selector(self, problem: GtspProblem) -> TripSelector:
        return TripSelector(problem, self.objective)

    def _repair(self, order: list[int], removed: set[int]) -> list[int]:
        """Chèn từng ô vào một chặng của một chuyến, kể cả chặng rời nhà và về nhà."""
        cost, plan = self.problem.cost, self.selector.plan(order)
        tour = [node for trip in plan.trips for node in trip] or [GtspProblem.DEPOT]
        load = np.array(plan.costs or [0.0])
        for cell in self.rng.permutation(sorted(removed)):
            trip = np.cumsum(np.equal(tour, GtspProblem.DEPOT)) - 1
            nodes, after = self.problem.members(cell), np.roll(tour, -1)
            increase = cost[np.ix_(tour, nodes)] + cost[np.ix_(nodes, after)].T - self._leg_costs(tour, after)[:, None]
            noise = self.rng.uniform(1 - self.NOISE, 1 + self.NOISE, increase.shape)
            score = increase * noise + self.objective.load_weight * load[trip][:, None]
            place, pick = np.unravel_index(score.argmin(), score.shape)
            load[trip[place]] += increase[place, pick]
            tour.insert(int(place) + 1, int(nodes[pick]))
        return [int(self.problem.cluster[node]) for node in tour if node != GtspProblem.DEPOT]

    def solve(self, problem: GtspProblem) -> Solution:
        found = super().solve(problem)
        found.details["plan"] = self.selector.plan(problem.order_of(found.tour))
        return found


class ExactFleetSolver(Solver):
    """Lời giải chính xác cho bài nhỏ, dùng làm mốc.

    Held–Karp cho chi phí chuyến tốt nhất của MỌI tập ô; sau đó quy hoạch động chia tập
    tất cả các ô thành các chuyến. O(2^k·N² + R·3^k).
    """

    name = "exact_fleet"

    def __init__(self, objective: FleetObjective, max_cells: int = 12) -> None:
        self.objective = objective
        self.max_cells = max_cells

    def solve(self, problem: GtspProblem) -> Solution:
        k = len(problem.cells)
        if k > self.max_cells:
            raise ValueError(f"{k} ô vượt quá giới hạn {self.max_cells}")
        started = process_time()
        selector = TripSelector(problem, self.objective)
        table, parent = HeldKarpSolver.fill_table(problem)
        closed = table + problem.cost[:, GtspProblem.DEPOT]
        trip = closed.min(axis=1)
        value, groups = self._partition(self.objective.penalised(trip, selector.penalty), k)
        tours = [HeldKarpSolver.trace_back(problem, parent, s, int(closed[s].argmin())) for s in groups]
        plan = FleetPlan(
            tours,
            [float(trip[s]) for s in groups],
            max(trip[s] for s in groups) <= self.objective.capacity * (1 + 1e-9),
        )
        nodes = [node for tour in tours for node in tour[1:]]
        return Solution([GtspProblem.DEPOT, *nodes], value, process_time() - started, details={"plan": plan})

    def _partition(self, cost: np.ndarray, k: int) -> tuple[float, list[int]]:
        """best_r[S]: mục tiêu tốt nhất khi chia tập S thành tối đa r chuyến."""
        size = 1 << k
        best = np.full(size, np.inf)
        best[0] = 0.0
        choices = []
        for _ in range(self.objective.trip_limit(k)):
            following, choice = best.copy(), np.zeros(size, dtype=int)
            for group in range(1, size):
                trips = self._subsets_with_lowest_bit(group)
                total = self.objective.join(cost[trips], best[group ^ trips])
                pick = int(total.argmin())
                if total[pick] < following[group] - 1e-12:
                    following[group], choice[group] = total[pick], trips[pick]
            if np.array_equal(following, best):
                break
            best = following
            choices.append(choice)
        groups, rest = [], size - 1
        for choice in reversed(choices):
            if choice[rest]:
                groups.append(int(choice[rest]))
                rest ^= int(choice[rest])
        return float(best[-1]), groups

    @staticmethod
    def _subsets_with_lowest_bit(group: int) -> np.ndarray:
        """Mọi tập con của group chứa phần tử nhỏ nhất: tránh đếm lặp các cách chia."""
        subsets = np.array([group & -group])
        rest = group & (group - 1)
        while rest:
            bit = rest & -rest
            subsets = np.concatenate([subsets, subsets | bit])
            rest ^= bit
        return subsets


class SplitAfterwards(Solver):
    """Đối chứng: tối ưu một tour liền trước, cắt thành chuyến sau.

    greedy=True cắt tham lam: bay tiếp tới khi hết pin thì về. Ngược lại cắt tối ưu.
    """

    def __init__(self, objective: FleetObjective, tour_solver: Solver, greedy: bool = False) -> None:
        self.objective = objective
        self.tour_solver = tour_solver
        self.greedy = greedy
        self.name = "split_greedy" if greedy else "split_optimal"

    def solve(self, problem: GtspProblem) -> Solution:
        started = process_time()
        single = self.tour_solver.solve(problem)
        order = problem.order_of(single.tour)
        selector = TripSelector(problem, self.objective)
        plan = self._greedy_plan(selector, order, single.cost) if self.greedy else selector.plan(order)
        value = 0.0
        for cost in plan.costs:
            value = float(self.objective.join(value, cost))
        nodes = [node for trip in plan.trips for node in trip[1:]]
        return Solution([GtspProblem.DEPOT, *nodes], value, process_time() - started, details={"plan": plan})

    def _greedy_plan(self, selector: TripSelector, order: list[int], total: float) -> FleetPlan:
        """Mỗi chuyến đầy tới mức cho phép; drone cuối cùng nhận mọi ô còn lại."""
        trips, k = selector.trip_costs(order), len(order)
        drones = self.objective.max_trips
        target = min(self.objective.capacity, total / drones if drones else np.inf)
        cuts = [0]
        while cuts[-1] < k:
            begin, last_drone = cuts[-1], drones is not None and len(cuts) == drones
            fitting = [end for end in range(begin + 1, k + 1) if trips[begin, end] <= target]
            cuts.append(k if last_drone else max(fitting, default=begin + 1))
        single = PatternSelector(selector.problem)
        solved = [single.best_tour(order[a:b]) for a, b in zip(cuts, cuts[1:])]
        costs = [cost for _, cost in solved]
        return FleetPlan(
            [tour for tour, _ in solved], costs, max(costs, default=0.0) <= self.objective.capacity * (1 + 1e-9)
        )
