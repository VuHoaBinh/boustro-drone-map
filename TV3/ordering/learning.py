"""LNS học tăng cường: Q-learning chọn toán tử phá ở từng giai đoạn tìm kiếm.

Đây là một "hyper-heuristic": tác tử không tự dựng tour mà học xem toán tử nào
đang có ích, rồi giao phần sửa tour cho phép chèn rẻ nhất và tìm kiếm cục bộ.
Học ngay trong lúc giải từng bài nên không cần dữ liệu huấn luyện hay GPU.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .metaheuristics import Destroy, LargeNeighborhoodSearch, RandomRemoval, SegmentRemoval
from .neighborhoods import LocalSearch
from .solver import Budget, Solver


@dataclass(frozen=True)
class Action:
    """Một hành động: phá theo kiểu nào, phá bao nhiêu, có leo cục bộ sau khi sửa không."""

    destroy: Destroy
    fraction: float
    polish: LocalSearch

    def pick(self, order, rng: np.random.Generator) -> set[int]:
        count = max(1, min(len(order), round(self.fraction * len(order))))
        return self.destroy.pick(order, count, rng)


NO_POLISH = LocalSearch(neighborhoods=())  # không có láng giềng nào nên trả về ngay
ACTIONS = tuple(
    Action(kind, fraction, polish)
    for kind in (RandomRemoval(), SegmentRemoval())
    for fraction in (0.15, 0.4)
    for polish in (NO_POLISH, LocalSearch())
)


class OperatorChooser(ABC):
    """Chính sách chọn hành động."""

    def __init__(self, n_actions: int, rng: np.random.Generator) -> None:
        self.n_actions = n_actions
        self.rng = rng

    @abstractmethod
    def choose(self, state: int) -> int: ...

    def learn(self, state: int, action: int, reward: float, next_state: int) -> None:
        """Mặc định không học gì."""


class UniformChooser(OperatorChooser):
    """Chọn ngẫu nhiên đều: mốc đối chứng để biết việc học có ích hay không."""

    def choose(self, state: int) -> int:
        return int(self.rng.integers(self.n_actions))


class QLearningChooser(OperatorChooser):
    """Q-learning dạng bảng, chọn hành động ε-greedy.

    Q(s,a) <- Q(s,a) + α·(r + γ·max_a' Q(s',a') − Q(s,a))
    """

    N_STATES = 3
    ALPHA, GAMMA, EPSILON = 0.2, 0.6, 0.2

    def __init__(self, n_actions: int, rng: np.random.Generator) -> None:
        super().__init__(n_actions, rng)
        self.q = np.ones((self.N_STATES, n_actions))  # lạc quan: thử mọi hành động lúc đầu

    def choose(self, state: int) -> int:
        explore = self.rng.random() < self.EPSILON
        scores = self.rng.random(self.n_actions) if explore else self.q[state]
        return int(self.rng.choice(np.flatnonzero(scores == scores.max())))

    def learn(self, state: int, action: int, reward: float, next_state: int) -> None:
        target = reward + self.GAMMA * self.q[next_state].max()
        self.q[state, action] += self.ALPHA * (target - self.q[state, action])


class LearningLns(LargeNeighborhoodSearch):
    """Phá theo hành động đã chọn, chèn lại, leo cục bộ, rồi trả thưởng cho tác tử.

    Trạng thái: đã bao lâu chưa tìm được lời giải tốt hơn (mới, vừa, lâu).
    Thưởng: 1 nếu phá kỷ lục, 0,3 nếu tốt hơn tour hiện tại, 0 nếu không; chia cho
    lượng tính toán đã dùng (đơn vị k² lần đánh giá) để hành động đắt phải "đáng tiền".
    """

    name = "learning_lns"

    def __init__(
        self,
        budget: Budget,
        seed: int = 0,
        starter: Solver | None = None,
        *,
        chooser: Callable[..., OperatorChooser] = QLearningChooser,
        actions: Sequence[Action] = ACTIONS,
        temperature: float = 0.01,
    ) -> None:
        super().__init__(budget, seed, starter, temperature=temperature)
        self.make_chooser = chooser
        self.actions = tuple(actions)

    def _search(self, order, cost: float) -> None:
        self.chooser = self.make_chooser(len(self.actions), self.rng)
        state = stagnation = 0
        while self.budget.step():
            choice = self.chooser.choose(state)
            candidate, value, effort = self._apply(self.actions[choice], order)
            record = value < self.log.cost - 1e-9
            reward = max(1.0 * record, 0.3 * (value < cost - 1e-9)) / (1.0 + effort)
            self.log.offer(candidate, value)
            if self._accept(value - cost):
                order, cost = candidate, value
            stagnation = 0 if record else stagnation + 1
            next_state = self._state(stagnation)
            self.chooser.learn(state, choice, reward, next_state)
            state = next_state

    def _apply(self, action: Action, order):
        """Thực hiện một hành động; trả về thứ tự mới, chi phí và lượng tính toán đã dùng."""
        before = self.selector.evaluations
        removed = action.pick(order, self.rng)
        candidate = self._repair([c for c in order if c not in removed], removed)
        candidate, value = action.polish.improve(candidate, self.selector.cost(candidate), self.selector, self.budget)
        return candidate, value, (self.selector.evaluations - before) / len(order) ** 2

    @staticmethod
    def _state(stagnation: int) -> int:
        return min(QLearningChooser.N_STATES - 1, int(math.log(1 + stagnation, 6)))
