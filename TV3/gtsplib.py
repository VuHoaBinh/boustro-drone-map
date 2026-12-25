"""Kiểm tra tính tổng quát: chạy trên bộ chuẩn GTSP do người khác tạo, không liên quan tới bay quét.

    python TV3/gtsplib.py            (cần numba và mạng ở lần chạy đầu)

GTSP Instances Library (Daniel Karapetyan, http://www.cs.nott.ac.uk/~dxk/gtsp.html): bài TSPLIB
được chia cụm theo Fischetti, Salazar González và Toth (1997), kèm lời giải tốt nhất đã công bố.
Bộ này KHÔNG được dùng để chọn thuật toán hay tham số: tham số giữ nguyên như khi chạy trên ruộng.

Bài chuẩn không có nhà. Mọi tour đều đi qua cụm nhỏ nhất, nên lần lượt lấy từng đỉnh của cụm đó
làm nhà, chia đều ngân sách, rồi giữ tour ngắn nhất.
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from chay_song_song import run_all
from ordering import GtspProblem, LargeNeighborhoodSearch, ReducedSolver, TimeBudget
from ordering.compiled import CompiledLns, CompiledReduction, warm_up

SECONDS, SEEDS = 2.0, 5
CLUSTERS = range(10, 90)
SOURCE = "http://www.cs.nott.ac.uk/~dxk/gtsplib/"
FOLDER = Path(os.environ.get("TV3_GTSPLIB", HERE / "data" / "gtsplib"))
RESULT = HERE / "results" / "gtsplib.json"
SOLVERS = {
    "python": lambda seconds, seed: LargeNeighborhoodSearch(TimeBudget(seconds), seed),
    "cai_tien_rut_gon": lambda seconds, seed: ReducedSolver(
        lambda left: CompiledLns(TimeBudget(left), seed), seconds, CompiledReduction
    ),
}


def archive(name: str) -> zipfile.ZipFile:
    """Tệp nén của thư viện; chỉ tải ở lần đầu."""
    file = FOLDER / name
    if not file.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(SOURCE + name, headers={"User-Agent": "python"})
        file.write_bytes(urllib.request.urlopen(request, timeout=60).read())
    return zipfile.ZipFile(file)


class Benchmark:
    """Một bài chuẩn: ma trận chi phí, các cụm và lời giải tốt nhất đã công bố."""

    def __init__(self, name: str) -> None:
        self.name = name
        data = np.frombuffer(archive("InstancesBinary.zip").read(f"{name}.gtsp"), dtype="<i4")
        nodes, count = data[:2]
        self.symmetric, position, self.clusters = bool(data[2] & 1), 3, []
        for _ in range(count):
            size = data[position]
            self.clusters.append(data[position + 1 : position + 1 + size])
            position += 1 + size
        self.cost = data[position:].reshape(nodes, nodes).astype(float)
        self.clusters.sort(key=len)
        published = archive("SolutionsText.zip").read(f"{name}.txt").split()
        self.best_known = float(published[1])
        assert self.length([int(v) - 1 for v in published[2:]]) == self.best_known, "đọc sai định dạng"

    def length(self, tour) -> float:
        return float(self.cost[tour, np.roll(tour, -1)].sum())

    def problems(self):
        """Mỗi đỉnh của cụm nhỏ nhất làm nhà một lần; kèm cách đổi về đỉnh gốc."""
        home, *others = self.clusters
        cluster = np.repeat(np.arange(len(self.clusters)), [1, *map(len, others)])
        for depot in home:
            nodes = np.concatenate([[depot], *others])
            cost = self.cost[np.ix_(nodes, nodes)]
            cost[cluster[:, None] == cluster[None]] = np.inf
            yield nodes, GtspProblem(cost, cluster)

    def solve(self, make_solver, seed: int) -> float:
        share = SECONDS / len(self.clusters[0])
        tours = [nodes[make_solver(share, seed).solve(problem).tour] for nodes, problem in self.problems()]
        assert all(sum(np.isin(tour, c).sum() == 1 for c in self.clusters) == len(self.clusters) for tour in tours)
        return min(map(self.length, tours))


def study(name: str) -> dict:
    benchmark = Benchmark(name)
    return {
        "name": name,
        "clusters": len(benchmark.clusters),
        "nodes": len(benchmark.cost),
        "symmetric": benchmark.symmetric,
        "starts": len(benchmark.clusters[0]),
        "best_known": benchmark.best_known,
        "costs": {key: [benchmark.solve(make, seed) for seed in range(SEEDS)] for key, make in SOLVERS.items()},
    }


def names() -> list[str]:
    stems = [Path(file).stem for file in archive("InstancesBinary.zip").namelist()]
    clusters = {stem: int("".join(c if c.isdigit() else " " for c in stem).split()[0]) for stem in stems}
    return sorted((stem for stem in stems if clusters[stem] in CLUSTERS), key=clusters.get)


def show(report: dict) -> str:
    gap = lambda costs: 100 * (np.median(costs) / report["best_known"] - 1)
    return " ".join(f"{key} {gap(costs):.2f}%" for key, costs in report["costs"].items())


def main() -> None:
    run_all(
        RESULT, study, names(), lambda report: report["name"], {"cpu_seconds": SECONDS, "seeds": SEEDS}, warm_up, show
    )


if __name__ == "__main__":
    main()
