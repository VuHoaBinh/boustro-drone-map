"""Tải ảnh chụp từ trên cao của các ruộng thật ở Estonia, nắn về hệ tọa độ mét của RealField.

    python TV3/tai_anh_ruong.py      (cần mạng, pyproj, pillow; ảnh đã có sẵn thì bỏ qua)

Nguồn: dịch vụ WMS công khai, miễn phí của Cục Đất đai và Không gian Estonia (Maa- ja Ruumiamet), lớp
EESTIFOTO. Dịch vụ chỉ nhận hệ tọa độ EPSG:3301, nên mỗi điểm ảnh được đổi: mét -> kinh/vĩ độ -> EPSG:3301.
"""

import io
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image
from pyproj import Transformer

from ruong_that import PHOTOS, RealField

SERVICE = "https://kaart.maaamet.ee/wms/fotokaart"
PIXELS = 1400  # số điểm ảnh theo cạnh dài
TO_ESTONIA = Transformer.from_crs("EPSG:4326", "EPSG:3301", always_xy=True)


def fetch(box: tuple[float, ...], width: int, height: int) -> np.ndarray:
    query = {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": "EESTIFOTO",
        "STYLES": "",
        "SRS": "EPSG:3301",
        "BBOX": ",".join(f"{value:.3f}" for value in box),
        "WIDTH": width,
        "HEIGHT": height,
        "FORMAT": "image/jpeg",
    }
    with urllib.request.urlopen(f"{SERVICE}?{urllib.parse.urlencode(query)}", timeout=60) as answer:
        return np.asarray(Image.open(io.BytesIO(answer.read())).convert("RGB"))


def photograph(field: RealField) -> Image.Image:
    left, right, bottom, top = field.frame
    step = max(right - left, top - bottom) / PIXELS
    x, y = np.meshgrid(np.arange(left + step / 2, right, step), np.arange(top - step / 2, bottom, -step))
    east, north = TO_ESTONIA.transform(*field.to_degrees(x, y))
    box = east.min() - step, north.min() - step, east.max() + step, north.max() + step
    width, height = round((box[2] - box[0]) / step), round((box[3] - box[1]) / step)
    source = fetch(box, width, height)
    column = ((east - box[0]) / (box[2] - box[0]) * width).astype(int)
    row = ((box[3] - north) / (box[3] - box[1]) * height).astype(int)
    return Image.fromarray(source[row, column])


def main() -> None:
    PHOTOS.mkdir(parents=True, exist_ok=True)
    for field in map(RealField, RealField.names()):
        if field.name.startswith("ee_") and not field.photo.exists():
            photograph(field).save(field.photo, quality=88)
            print(field.photo.name, flush=True)


if __name__ == "__main__":
    main()
