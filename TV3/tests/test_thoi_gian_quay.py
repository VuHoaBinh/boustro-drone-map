"""Chi phí có tính lúc quay phải bằng đúng số đo trên đường bay đã ghép."""

import numpy as np
import pytest

from mo_hinh import FieldModel, Plan, group
from ruong_that import RealField


def models():
    yield FieldModel(group().random_region(101, n_holes=2), 5.0, turn_cost=40.0)
    field = RealField("ee_field_142")
    yield FieldModel.from_polygon(field.region, field.size / 20, turn_cost=40.0)


@pytest.mark.parametrize("model", list(models()))
def test_model_equals_the_measured_route(model):
    rng = np.random.default_rng(0)
    for _ in range(40):
        order = rng.permutation(model.everything.cells)
        tour = [0, *(int(rng.choice(model.everything.members(cell))) for cell in order)]
        route = model.route(tour).waypoints
        measured = group().energy(route, c_turn=40.0)
        assert Plan(model, model.sweeps, [tour]).total == pytest.approx(measured, abs=1e-6)


def test_no_turn_cost_means_plain_length():
    region = group().random_region(101, n_holes=2)
    plain, priced = FieldModel(region, 5.0), FieldModel(region, 5.0, turn_cost=1.0)
    turns = (priced.sweeps.C - plain.sweeps.C)[np.isfinite(plain.sweeps.C)]
    assert turns.min() >= 0 and np.allclose(turns, turns.round(), atol=1e-6)
