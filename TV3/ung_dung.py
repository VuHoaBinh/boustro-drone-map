"""Bốn ứng dụng thực tế trên 49 ruộng thật, chi phí là THỜI GIAN bay gồm cả lúc quay.

    python TV3/ung_dung.py [tên ứng dụng ...]     (cần numba; không ghi tên thì chạy cả bốn)

Mỗi ứng dụng là một dòng trong APPLICATIONS. Hai cách đều phải phủ ít nhất 99,9% ruộng, không
được bay ra ngoài hay cắt vật cản, và chọn từ cùng một tập hướng quét:
    TSP      thử MỌI hướng quét chung; mỗi hướng cắt chuyến tối ưu rồi bay vét, giữ hướng tốt nhất
    đề xuất  mỗi ô một hướng; tối ưu đồng thời thứ tự, cách quét, chỗ cắt chuyến và phần bay vét
Cách đề xuất xuất phát từ chính phương án TSP đó nên không bao giờ kém hơn; điều cần đo là hơn
bao nhiêu. Thời gian, độ phủ và phần bay ra ngoài đều đo lại trên đường bay đã ghép.

Tốc độ, thời gian quay và bề rộng quét là GIẢ ĐỊNH theo cỡ thiết bị phổ biến, không phải số đo.
"""

import os
import sys
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from typing import Callable

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from chay_song_song import run_all
from mo_hinh import DiscSwath, FieldModel, Plan, Swath, group
from ordering import (
    BatteryObjective,
    FleetLns,
    FleetObjective,
    GtspProblem,
    MakespanObjective,
    PatternSelector,
    TimeBudget,
    TripSelector,
)
from ordering.compiled import CompiledLns, CompiledReduction, warm_up
from ruong_that import RealField

TOUR_SECONDS, SEEDS = 0.05, 10
RESULT = HERE / "results" / "ung_dung.json"


def smallest_battery(problem: GtspProblem) -> float:
    """Pin nhỏ nhất đủ để quét riêng từng ô rồi về nhà."""
    selector = PatternSelector(problem)
    return max(selector.cost([cell]) for cell in problem.cells)


@dataclass(frozen=True)
class Application:
    name: str
    speed: float  # m/s
    turn_seconds: float  # hãm, quay và tăng tốc lại
    swath: float  # m
    objective: Callable[[float], FleetObjective]  # pin nhỏ nhất để quét MỘT hướng -> mục tiêu
    split_seconds: float = 0.0  # tối ưu thêm chỗ cắt chuyến; một drone một chuyến thì không cần
    shape: type[Swath] = Swath  # hình của vệt quét: khung ảnh vuông, hoặc đĩa tròn

    @property
    def turn_cost(self) -> float:
        """Một lần quay tốn bằng bay thêm bao nhiêu mét."""
        return self.speed * self.turn_seconds


APPLICATIONS = (
    Application("chup_anh", 10.0, 4.0, 20.0, lambda battery: MakespanObjective(1)),
    Application("phun_thuoc", 5.0, 3.0, 6.0, lambda battery: BatteryObjective(1.5 * battery), 0.1, DiscSwath),
    Application("cuu_nan_3_drone", 12.0, 4.0, 30.0, lambda battery: MakespanObjective(3), 0.1),
    Application("robot_cat_co", 1.0, 5.0, 2.0, lambda battery: MakespanObjective(1), shape=DiscSwath),
)
BY_NAME = {application.name: application for application in APPLICATIONS}


class Mission:
    """Một ứng dụng trên một vùng bay: mô hình, mục tiêu và phương án của cách cơ sở."""

    def __init__(
        self, region, application: Application, angle: float | None = None, build: Callable = FieldModel.from_polygon
    ) -> None:
        self.application = application
        self.model = build(region, application.swath, application.turn_cost, angle, shape=application.shape)
        self.tsp, problem = self.model.single_direction(), GtspProblem(self.model.sweeps.C, self.model.sweeps.cluster)
        directions = [self.tsp.nodes_of(problem, angle) for angle in self.tsp.angles]
        choices = [(nodes, problem.restrict(nodes)) for nodes in directions]
        needed = [smallest_battery(choice) for _, choice in choices]
        self.objective = application.objective(min(needed))
        possible = [choice for choice, battery in zip(choices, needed) if battery <= self.objective.capacity]
        self.base = min(
            (self.model.finish(self._one_direction(*choice), self.solver(0)) for choice in possible), key=self.value
        )

    def _one_direction(self, nodes, problem) -> Plan:
        """Thứ tự ô của TSP, mọi ô quét cùng hướng, cắt chuyến tối ưu."""
        trips = TripSelector(problem, self.objective).plan(self.tsp.order()).trips
        return Plan(self.model, self.model.sweeps, [nodes[trip].tolist() for trip in trips])

    def solver(self, seed: int) -> Callable[[GtspProblem], list[list[int]]]:
        def solve(problem: GtspProblem) -> list[list[int]]:
            reduction = CompiledReduction(problem)
            one_tour = CompiledLns(TimeBudget(TOUR_SECONDS), seed)  # khởi đầu: một tour liền, chưa cắt chuyến
            budget = TimeBudget(TOUR_SECONDS + self.application.split_seconds)
            found = FleetLns(self.objective, budget, seed, one_tour).solve(reduction.problem)
            return [reduction.decode(trip) for trip in found.details["plan"].trips]

        return solve

    def solve(self, seed: int) -> Plan:
        return self.model.optimise(self.solver(seed), self.value, self.base)

    def value(self, plan: Plan) -> float:
        """Mục tiêu (giây) theo cách gộp các chuyến của ứng dụng; vượt pin thì không dùng được."""
        allowed = max(plan.costs) <= self.objective.capacity * (1 + 1e-9)
        return float(reduce(self.objective.join, plan.costs)) / self.application.speed if allowed else np.inf

    def measure(self, plan: Plan) -> dict:
        """Đo trên đường bay đã ghép, không lấy từ hàm chi phí."""
        a, routes = self.application, plan.routes()
        metres = [route.length for route in routes]
        turns = [group().count_turns(route.waypoints) for route in routes]
        flown = [m / a.speed + n * a.turn_seconds for m, n in zip(metres, turns)]
        return {
            "seconds": float(reduce(self.objective.join, flown)),
            "modelled": self.value(plan),
            "metres": sum(metres),
            "turns": sum(turns),
            "trips": len(routes),
            "touch_ups": plan.sweeps.n_clusters - 1 - len(self.model.cells),
            "coverage": self.model.coverage(routes),
            "outside": sum(map(self.model.outside, routes)),
        }


def study(task: tuple[str, str]) -> dict:
    name, wanted = task
    mission = Mission(RealField(name).region, BY_NAME[wanted])
    problem = mission.model.problem
    return {
        "field": name,
        "application": wanted,
        "cells": len(problem.cells),
        "sweeps": len(mission.model.sweeps.nodes) - 1,
        "reduced": problem.n_nodes - 1,
        "tsp": mission.measure(mission.base),
        "ours": [mission.measure(mission.solve(seed)) for seed in range(SEEDS)],
    }


def main() -> None:
    tasks = [(name, wanted) for wanted in sys.argv[1:] or BY_NAME for name in RealField.names()]
    run_all(
        RESULT,
        study,
        tasks,
        lambda report: (report["field"], report["application"]),
        {"cpu_seconds": TOUR_SECONDS, "seeds": SEEDS},
        warm_up,
    )


if __name__ == "__main__":
    main()
