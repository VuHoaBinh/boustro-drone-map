"""Noon–Bean: biến GTSP thành ATSP, giải bằng OR-Tools hoặc LKH, ánh xạ ngược (T18, T26)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from typing import Callable

import numpy as np

from .problem import GtspProblem, Solution
from .selector import PatternSelector
from .solver import Solver


class NoonBeanTransform:
    """GTSP -> ATSP có cùng tập đỉnh.

    * Các đỉnh trong một cụm nối thành vòng chi phí 0; cung khác trong cụm bị cấm.
    * Cung x -> y giữa hai cụm có chi phí c(succ(x), y) + M. Tour vào cụm ở u, đi
      hết vòng rồi rời cụm từ đỉnh đứng ngay trước u, nên trả đúng c(u, y).
    * M lớn hơn chi phí mọi tour GTSP, nên tour tối ưu rời mỗi cụm đúng một lần:
      chi phí ATSP tối ưu = chi phí GTSP tối ưu + (số cụm)·M.
    """

    def __init__(self, problem: GtspProblem, rng: np.random.Generator | None = None) -> None:
        self.problem = problem
        arrange = rng.permutation if rng else np.asarray  # thứ tự vòng là tùy ý
        self.successor = np.arange(problem.n_nodes)
        for cluster in range(problem.n_clusters):
            ring = arrange(problem.members(cluster))
            self.successor[ring] = np.roll(ring, -1)
        same = problem.cluster[:, None] == problem.cluster[None, :]
        self.big_m = problem.n_clusters * float(problem.cost[~same].max(initial=0.0)) + 1.0
        self.matrix = problem.cost[self.successor] + self.big_m
        self.matrix[same] = np.inf
        moving = np.flatnonzero(self.successor != np.arange(problem.n_nodes))
        self.matrix[moving, self.successor[moving]] = 0.0

    def encode(self, tour) -> list[int]:
        """Tour GTSP -> tour ATSP: tại mỗi đỉnh đã chọn, đi hết vòng của cụm."""
        sequence = []
        for node in tour:
            for _ in self.problem.members(self.problem.cluster[node]):
                sequence.append(int(node))
                node = self.successor[node]
        return sequence

    def decode(self, sequence) -> list[int]:
        """Tour ATSP -> tour GTSP: đỉnh đầu tiên gặp ở mỗi cụm là đỉnh được chọn."""
        start = list(sequence).index(GtspProblem.DEPOT)
        chosen: dict[int, int] = {}
        for node in [*sequence[start:], *sequence[:start]]:
            chosen.setdefault(int(self.problem.cluster[node]), int(node))
        return list(chosen.values())

    def atsp_cost(self, sequence) -> float:
        return float(self.matrix[list(sequence), [*sequence[1:], sequence[0]]].sum())

    def cluster_exits(self, sequence) -> int:
        """Số lần tour rời một cụm; bằng số cụm nghĩa là mọi cụm được đi liền mạch."""
        clusters = self.problem.cluster[list(sequence)]
        return int(np.count_nonzero(clusters != np.roll(clusters, -1)))


class OrToolsAtsp:
    """Giải ATSP bằng thư viện định tuyến OR-Tools, tìm kiếm cục bộ có dẫn hướng.

    Hết giờ chỉ được xét sau khi đã có lời giải đầu tiên, nên luôn có kết quả; bài lớn trên máy chậm có thể
    vượt seconds một chút. Có start mà chưa kịp cải thiện thì trả lại chính start.
    """

    SCALE = 1000  # OR-Tools chỉ nhận số nguyên

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def solve(self, matrix: np.ndarray, start: list[int] | None = None) -> list[int]:
        try:
            from ortools.constraint_solver import pywrapcp, routing_enums_pb2
        except ImportError as error:
            raise ImportError("cần cài OR-Tools: python -m pip install ortools") from error
        rows = self._to_integers(matrix)
        manager = pywrapcp.RoutingIndexManager(len(rows), 1, 0)
        routing = pywrapcp.RoutingModel(manager)
        transit = routing.RegisterTransitCallback(lambda i, j: rows[manager.IndexToNode(i)][manager.IndexToNode(j)])
        routing.SetArcCostEvaluatorOfAllVehicles(transit)
        options = pywrapcp.DefaultRoutingSearchParameters()
        options.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        options.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        deadline = process_time() + self.seconds
        options.time_limit.FromSeconds(int(100 * self.seconds) + 10)  # chặn trên theo đồng hồ
        solutions = []
        routing.AddAtSolutionCallback(lambda: solutions.append(routing.CostVar().Value()))
        routing.AddSearchMonitor(routing.solver().CustomLimit(lambda: bool(solutions) and process_time() > deadline))
        routing.CloseModelWithParameters(options)
        initial = routing.ReadAssignmentFromRoutes([start[1:]], True) if start else None
        found = routing.SolveFromAssignmentWithParameters(initial, options)
        if found is None and start:
            return list(start)
        if found is None:
            raise RuntimeError("OR-Tools không tìm được lời giải")
        sequence, index = [], routing.Start(0)
        while not routing.IsEnd(index):
            sequence.append(manager.IndexToNode(index))
            index = found.Value(routing.NextVar(index))
        return sequence

    @classmethod
    def _to_integers(cls, matrix: np.ndarray) -> list[list[int]]:
        allowed = np.isfinite(matrix)
        scaled = np.rint(np.where(allowed, matrix, 0.0) * cls.SCALE)
        forbidden = scaled.max() * len(matrix) + 1  # đắt hơn mọi tour hợp lệ
        return np.where(allowed, scaled, forbidden).astype(np.int64).tolist()


class LkhAtsp:
    """Giải ATSP bằng LKH-2 của Helsgaun, một chương trình C chạy riêng; biến môi trường LKH chỉ đường tới nó.

    Giấy phép của LKH chỉ cho dùng để học tập, nghiên cứu và cấm phát tán lại, nên repo không kèm chương trình.
    Giới hạn thời gian chỉ áp cho phần tìm kiếm của LKH: phần chuẩn bị (đọc bài, tính cận dưới bằng 1-tree)
    không ngắt được, nên thời gian thật dài hơn seconds một chút.
    """

    LARGEST = 10_000_000  # LKH từ chối trọng số lớn hơn INT_MAX / 200

    def __init__(self, seconds: float, seed: int = 0) -> None:
        self.seconds, self.seed = seconds, seed

    @staticmethod
    def program() -> str | None:
        return shutil.which(os.environ.get("LKH", "LKH"))

    def solve(self, matrix: np.ndarray, start: list[int] | None = None) -> list[int]:
        if start:
            raise ValueError("LKH tự dựng tour đầu, không nhận khởi đầu ấm")
        if not self.program():
            raise FileNotFoundError("không thấy LKH: tải ở keldhelsgaun.github.io/LKH, biên dịch, đặt biến LKH")
        started = process_time()
        with TemporaryDirectory() as name:
            problem, tour, parameters = (Path(name) / file for file in ("bai.atsp", "tour.txt", "tham_so.par"))
            problem.write_text(self._as_tsplib(matrix))
            remaining = max(self.seconds - (process_time() - started), 0.01)
            parameters.write_text(
                f"PROBLEM_FILE = {problem}\nTOUR_FILE = {tour}\nRUNS = 1\nSEED = {self.seed + 1}\n"
                f"MAX_TRIALS = 1000000\nTIME_LIMIT = {remaining:.3f}\nTRACE_LEVEL = 0\n"
            )
            subprocess.run([self.program(), parameters], check=True, capture_output=True, stdin=subprocess.DEVNULL)
            cities = tour.read_text().split("TOUR_SECTION")[1].split()
        return [int(city) - 1 for city in cities[: len(matrix)]]

    @classmethod
    def _as_tsplib(cls, matrix: np.ndarray) -> str:
        """Cung bị cấm mang trọng số lớn nhất của ma trận. Trọng số đó không nhỏ hơn M, tức là lớn hơn mọi tour
        GTSP, nên tour ATSP tối ưu không bao giờ dùng cung bị cấm."""
        allowed = np.isfinite(matrix)
        largest = matrix[allowed].max(initial=1.0)
        weights = np.rint(np.where(allowed, matrix, largest) * (cls.LARGEST / largest)).astype(np.int64)
        rows = "\n".join(" ".join(map(str, row)) for row in weights.tolist())
        return (
            f"NAME: bai\nTYPE: ATSP\nDIMENSION: {len(matrix)}\nEDGE_WEIGHT_TYPE: EXPLICIT\n"
            f"EDGE_WEIGHT_FORMAT: FULL_MATRIX\nEDGE_WEIGHT_SECTION\n{rows}\nEOF\n"
        )


def cpu_seconds() -> float:
    """Giây CPU của tiến trình này cộng với các chương trình con đã chạy xong."""
    spent = os.times()
    return process_time() + spent.children_user + spent.children_system


class NoonBeanSolver(Solver):
    """GTSP -> ATSP -> tour ATSP -> tour GTSP, rồi chọn lại cách quét theo thứ tự tìm được.

    atsp(giây) tạo bộ giải ATSP. starter khác None là khởi đầu "ấm": cải thiện tiếp lời giải của starter.
    """

    name = "noon_bean"

    def __init__(
        self, seconds: float, seed: int = 0, starter: Solver | None = None, atsp: Callable = OrToolsAtsp
    ) -> None:
        self.seconds = seconds
        self.seed = seed
        self.starter = starter
        self.atsp = atsp

    def solve(self, problem: GtspProblem) -> Solution:
        started = cpu_seconds()
        transform = NoonBeanTransform(problem, np.random.default_rng(self.seed))
        warm = self.starter.solve(problem).tour if self.starter else None
        remaining = self.seconds - (cpu_seconds() - started)
        sequence = self.atsp(remaining).solve(transform.matrix, transform.encode(warm) if warm else None)
        decoded = transform.decode(sequence)
        tour, cost = PatternSelector(problem).best_tour(problem.order_of(decoded))
        return Solution(
            tour,
            cost,
            cpu_seconds() - started,
            details={"decoded_cost": problem.tour_cost(decoded), "cluster_exits": transform.cluster_exits(sequence)},
        )
