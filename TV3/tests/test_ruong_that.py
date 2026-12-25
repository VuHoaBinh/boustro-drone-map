"""Ruộng thật: đổi tọa độ qua lại không sai lệch, và khung ảnh phải chứa trọn ruộng."""

import numpy as np
import pytest
from shapely import wkt
from shapely.geometry import box

from ruong_that import FOLDER, RealField


@pytest.mark.parametrize("name", RealField.names()[::6])
def test_doi_sang_met_roi_doi_nguoc(name):
    field = RealField(name)
    degrees = np.array(wkt.loads((FOLDER / f"{name}.wkt").read_text(encoding="utf-8")).exterior.coords)
    back = np.column_stack(field.to_degrees(*np.array(field.original.exterior.coords).T))
    assert np.abs(back - degrees).max() < 1e-10


@pytest.mark.parametrize("name", RealField.names()[::6])
def test_khung_anh_chua_tron_ruong(name):
    left, right, bottom, top = (field := RealField(name)).frame
    assert box(left, bottom, right, top).contains(field.original)
