"""Bài GTSP nhỏ, ngẫu nhiên nhưng tái lập được, dùng chung cho các test."""

import numpy as np

from ordering import GtspProblem


def random_problem(seed, cells=4, per_cell=3):
    rng = np.random.default_rng(seed)
    cluster = np.repeat(np.arange(cells + 1), [1] + [per_cell] * cells)
    points = rng.random((len(cluster), 2)) * 10
    cost = np.linalg.norm(points[:, None] - points[None], axis=2)
    cost += rng.random(cost.shape) * 3  # bất đối xứng, như đường quét thật
    cost[cluster[:, None] == cluster[None, :]] = np.inf
    return GtspProblem(cost, cluster)
