"""Năng lượng bay (Wh) theo mô hình của EAMCMP (Datsko và cộng sự, RA-L 2024), được MRCPP (RA-L 2026) dùng lại.

Máy bay bốn cánh quạt nặng 3,2 kg. Bay đều tốn công suất CRUISE; lúc hãm và tăng tốc tính theo công suất
đứng yên HOVER. Ở mỗi góc, máy bay hãm lại rồi bo góc trong sai lệch DEVIATION; phần động năng mất đi phải bù lại.
Viết lại từ công thức, giữ nguyên hằng số của họ. so_sanh_mrcpp.py kiểm lại trên mọi đường bay họ công bố.
"""

from math import cos, pi, radians, sin, sqrt, tan
from typing import NamedTuple

import numpy as np

MASS, ACCELERATION, DEVIATION = 3.2, 2.0, 2.0  # kg, m/s², m
WEIGHT, AIR, EFFICIENCY = MASS * 9.8, 1.225, 0.391  # N, kg/m³, hiệu suất động cơ và cánh quạt
ROTOR, ROTORS, BODY = 0.19, 4, 700.0  # bán kính cánh quạt (m), số cánh quạt, diện tích thân (cm²)

INDUCED = sqrt(WEIGHT / (2 * AIR * pi * ROTOR**2 * ROTORS))  # m/s, dòng khí qua cánh quạt khi đứng yên
HOVER = WEIGHT**1.5 / (EFFICIENCY * ROTOR * sqrt(2 * AIR * pi * ROTORS))  # W
CRUISE = 1.092 * HOVER  # W, ở tốc độ bay xa nhất
SPEED = INDUCED / (0.041546 + 0.041122 * INDUCED + 0.00053292 * BODY)  # m/s, tốc độ bay xa nhất


class Corner(NamedTuple):
    slow: float  # m/s, ở đỉnh góc
    fast: float  # m/s, lúc bắt đầu và lúc xong bo góc
    rate: float  # m/s², gia tốc trong lúc bo góc
    loss: float  # J, động năng phải bù lại


STOP = Corner(0.0, 0.0, ACCELERATION, MASS * SPEED**2 / 2)
STRAIGHT = Corner(0.0, SPEED, ACCELERATION, 0.0)  # mô hình của họ coi điểm giữa đoạn thẳng như một lần dừng


def corner(bend: float) -> Corner:
    """Góc mà hướng bay đổi bend radian."""
    if bend < radians(1):
        return STRAIGHT
    half = bend / 2
    side = min(sqrt(2 * DEVIATION * ACCELERATION * cos(half)), sin(bend) * SPEED / 2)
    slow, along, across = side / tan(half), SPEED * cos(bend), SPEED * sin(bend)
    fast = slow + side * tan(half)
    loss = MASS * (SPEED**2 - fast**2 + (fast**2 - along**2 + across**2) / 2)
    return Corner(slow, fast, ACCELERATION * sin(half), loss)


def _short(start: float, rise: float, end: float, fall: float, metres: float) -> float:
    """Đoạn quá ngắn để đạt tốc độ SPEED: tăng tốc tới peak rồi hãm ngay."""
    peak = sqrt((start**2 / rise + end**2 / fall + 2 * metres) / (1 / rise + 1 / fall))
    if max(start, end) <= peak <= SPEED:
        return HOVER * ((peak - start) / rise + (peak - end) / fall)
    mean = (start + end) / 2
    return metres / mean * (HOVER + (CRUISE - HOVER) * mean / SPEED)


def _straight(start: float, end: float, metres: float) -> float:
    """Tăng tốc từ start tới SPEED, bay đều, rồi hãm về end."""
    seconds = (2 * SPEED - start - end) / ACCELERATION
    changing = (2 * SPEED**2 - start**2 - end**2) / (2 * ACCELERATION)
    if changing <= metres:
        return HOVER * seconds + CRUISE * (metres - changing) / SPEED
    return _short(start, ACCELERATION, end, ACCELERATION, metres)


def _leg(first: Corner, last: Corner, metres: float) -> float:
    """Đoạn thẳng giữa hai góc, tính từ đỉnh góc này tới đỉnh góc kia."""
    seconds = sum((c.fast - c.slow) / c.rate for c in (first, last))
    bending = sum((c.fast**2 - c.slow**2) / (2 * c.rate) for c in (first, last))
    if bending < metres:
        return HOVER * seconds + _straight(first.fast, last.fast, metres - bending)
    return _short(first.slow, first.rate, last.slow, last.rate, metres)


def energy(points) -> float:
    """Năng lượng (Wh) để bay hết đường gấp khúc, đứng yên ở hai đầu."""
    steps = np.diff(np.asarray(points, float), axis=0)
    metres = np.linalg.norm(steps, axis=1)
    steps, metres = steps[metres > 0], metres[metres > 0]
    headings = np.arctan2(steps[:, 1], steps[:, 0])
    bends = np.abs((np.diff(headings) + pi) % (2 * pi) - pi)
    corners = [STOP, *map(corner, bends), STOP]
    legs = zip(corners, corners[1:], metres)
    return sum(first.loss + _leg(first, last, length) for first, last, length in legs) / 3600


def turn_metres() -> float:
    """Một góc vuông tốn bằng bay thẳng thêm bao nhiêu mét."""
    side = 1000.0
    extra = energy([(0, 0), (side, 0), (side, side)]) - energy([(0, 0), (2 * side, 0)])
    return extra * 3600 * SPEED / CRUISE
