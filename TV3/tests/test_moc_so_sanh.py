"""Các mốc so sánh phải phủ đủ, bay trong vùng, và cách đề xuất không được kém điểm xuất phát của nó."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chay_duong_quet import FixedLanes, fewest_lines, new_mission, share
from duong_quet import LaneSearch
from ordering import IterationBudget
from so_sanh_pugs import lanes_in


@pytest.fixture(scope="module")
def mission():
    return new_mission("202_2")


@pytest.fixture(scope="module")
def starts(mission):
    return {
        "tsp": mission.base,
        "it_duong": fewest_lines(mission),
        "mot_huong": LaneSearch(mission.model, IterationBudget(1), 0).one_heading(),
    }


@pytest.mark.parametrize("name", ["tsp", "it_duong", "mot_huong"])
def test_baselines_cover_and_stay_inside(mission, starts, name):
    fixed = FixedLanes(mission.model, IterationBudget(200), 1).solve(starts[name])
    assert fixed.total <= starts[name].total + 1e-9
    for plan in (starts[name], fixed, share(mission, fixed, 1)):
        measured = mission.measure(plan)
        assert measured["coverage"] >= 100 * mission.model.COVERAGE - 1e-6
        assert measured["outside"] < 1e-6
        assert measured["seconds"] == pytest.approx(measured["modelled"])


def test_one_heading_is_mostly_one_heading(mission, starts):
    """Chỉ các đường bay vét được phép lệch hướng chung."""
    plan = starts["mot_huong"]
    lines = np.array([leg for v in plan.trips[0][1:] for leg in plan.sweeps.nodes[v].passes])
    step = lines[:, 1] - lines[:, 0]
    length, angle = np.linalg.norm(step, axis=1), np.degrees(np.arctan2(step[:, 1], step[:, 0])) % 180
    main = angle[length.argmax()]
    off = np.minimum(np.abs(angle - main), 180 - np.abs(angle - main))
    assert length[off < 1e-3].sum() > 0.8 * length.sum()


def test_lanes_are_read_back_from_grid_cells():
    cells = np.array([[0, 0], [1, 0], [2, 0], [2, 1], [1, 1], [0, 1], [5, 5]], float)
    lanes = lanes_in(cells)
    np.testing.assert_allclose(lanes[0], [[0, 0], [2, 0]])
    touched = {tuple(np.round(a + t * (b - a))) for a, b in lanes for t in np.linspace(0, 1, 9)}
    assert {tuple(cell) for cell in cells} <= touched
