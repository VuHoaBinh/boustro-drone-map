"""So với MRCPP: mô hình năng lượng, điểm xuất phát tùy ý, và số đo của các đường bay công bố."""

import numpy as np
import pytest
from shapely.geometry import Polygon

pytest.importorskip("numba")

from mo_hinh import FieldModel
from nang_luong import CRUISE, HOVER, SPEED, energy, turn_metres
from so_sanh_mrcpp import METHODS, SCENARIOS, DepotField, Scenario, flown, mission_for
from tai_mrcpp import FOLDER

needs_data = pytest.mark.skipif(not FOLDER.exists(), reason="chưa chạy tai_mrcpp.py")
SQUARE = Polygon([(0, 0), (100, 0), (100, 60), (0, 60)])
FAR, NEAR = (-500.0, 30.0), (40.0, 20.0)


def test_constants_equal_those_printed_by_their_program():
    assert (HOVER, CRUISE, SPEED) == pytest.approx((426.035460, 465.230723, 8.391240), abs=1e-6)


def test_long_straight_flight_costs_cruise_power():
    extra = energy([(0, 0), (5000, 0)]) - energy([(0, 0), (4000, 0)])
    assert extra == pytest.approx(1000 / SPEED * CRUISE / 3600)


def test_energy_does_not_depend_on_the_flight_direction():
    path = np.random.default_rng(0).uniform(0, 300, (12, 2))
    assert energy(path) == pytest.approx(energy(path[::-1]))


def test_sharper_turns_cost_more():
    bent = lambda degrees: energy(
        [(0, 0), (200, 0), (200 + 200 * np.cos(np.radians(degrees)), 200 * np.sin(np.radians(degrees)))]
    )
    costs = [bent(degrees) for degrees in (30, 60, 90, 120, 150)]
    assert costs == sorted(costs)
    assert 20 < turn_metres() < 27


def test_repeated_points_change_nothing():
    assert energy([(0, 0), (0, 0), (90, 0), (90, 0), (90, 50)]) == pytest.approx(energy([(0, 0), (90, 0), (90, 50)]))


@pytest.mark.parametrize("home", [FAR, NEAR], ids=["ngoai", "trong"])
def test_depot_legs_and_costs(home):
    field = DepotField.from_polygon(SQUARE, 10.0, 5.0, home=home)
    route = field.route([0, 1])
    first, last = route.waypoints[:2], route.waypoints[-2:]
    assert route.waypoints[0] == route.waypoints[-1] == home
    assert field.sweeps.C[0, 1] + field.sweeps.C[1, 0] == pytest.approx(
        route.length + 5.0 * field.metrics([0, 1])["turns"]
    )
    sweep = field.sweeps.nodes[1]
    assert first == [home, sweep.entry] and last == [sweep.exit, home]  # nhìn thẳng thì bay thẳng


def test_a_depot_inside_the_region_never_flies_outside():
    corner = Polygon([(0, 0), (100, 0), (100, 20), (20, 20), (20, 100), (0, 100)])
    field = DepotField.from_polygon(corner, 5.0, home=(95.0, 10.0))
    assert field.outside(field.route([0, len(field.sweeps.nodes) - 1])) == 0


def test_the_default_home_is_unchanged():
    assert FieldModel.from_polygon(SQUARE, 10.0).home == SQUARE.exterior.coords[0]


@needs_data
@pytest.mark.parametrize("name", SCENARIOS)
def test_published_paths_reproduce_the_published_energy(name):
    scenario = Scenario(name)
    for method in METHODS:
        run = scenario.published(method)  # tự báo lỗi nếu năng lượng tính lại khác số họ ghi
        assert 70 < run["coverage"] <= 100 and run["open_metres"] < run["metres"]


@needs_data
def test_we_must_cover_what_was_asked():
    scenario = Scenario("simple")
    mission = mission_for(scenario, 0.95)
    assert mission.model.COVERAGE == 0.95 and mission.model.region.equals(scenario.region)
    assert flown(scenario, mission.base)["coverage"] >= 95
