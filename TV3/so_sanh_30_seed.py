"""T26: so sánh bộ giải trên 12 vùng ngẫu nhiên, 30 seed, cùng ngân sách, Wilcoxon.

    python TV3/so_sanh_30_seed.py            (khoảng 12 phút khi máy rảnh, 4 tiến trình)

Phần hình học (phân rã, đường quét, ma trận chi phí) lấy nguyên từ mã của TV1, TV2,
TV4 chép trong notebook. Vùng seed 101–112 chỉ dùng để báo cáo, không dùng để chỉnh
tham số. Kết quả ghi vào TV3/results/t26.json sau mỗi vùng; chạy lại
thì chỉ tính các vùng chưa có đủ mọi bộ giải. Muốn chạy lại từ đầu, đổi tên hoặc xóa file đó.
"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np

from mo_hinh import FieldModel
from ordering import STANDARD_SOLVERS, PairedTest, SolverComparison, environment

SECONDS, SEEDS, WORKERS, SPACING = 0.5, 30, int(os.environ.get("TV3_WORKERS", 4)), 5.0
RESULT = HERE / "results" / "t26.json"
REGIONS = [(101 + i, 2 + i // 2) for i in range(12)]  # (seed của vùng, số lỗ)


def compare_region(region_id) -> dict:
    seed, holes = region_id
    field = FieldModel.random(seed, holes, SPACING)
    report = SolverComparison(seconds=SECONDS, seeds=range(SEEDS)).run(field.problem)
    tsp = field.best_direction_tsp()
    return {
        "map": f"seed {seed}",
        "holes": holes,
        **report,
        "tsp_best_direction_gap": 100.0 * (tsp.cost / report["reference"] - 1.0),
    }


def save(reports: list[dict], started: float) -> dict:
    """Ghi kết quả sau mỗi vùng, để không mất gì nếu bị ngắt giữa chừng."""
    names = [row["solver"] for row in reports[0]["summaries"]]
    medians = {
        name: [row["median_gap"] for r in reports for row in r["summaries"] if row["solver"] == name] for name in names
    }
    test = PairedTest(medians)
    result = {
        "cpu_seconds": SECONDS,
        "seeds": SEEDS,
        "workers": WORKERS,
        "environment": environment(),
        "total_seconds": time.time() - started,
        "maps": reports,
        "mean_of_median_gaps": {n: float(np.mean(v)) for n, v in medians.items()},
        "wilcoxon": {name: test.against(name) for name in names},
    }
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result["mean_of_median_gaps"]


def finished_reports() -> list[dict]:
    """Các vùng đã có kết quả của mọi bộ giải, với đúng ngân sách và số seed hiện tại.

    Vùng thiếu một bộ giải thì chạy lại cả vùng: kết quả đo ở hai thời điểm khác nhau không so được với nhau.
    """
    if not RESULT.exists():
        return []
    previous = json.loads(RESULT.read_text(encoding="utf-8"))
    same_setup = (previous["cpu_seconds"], previous["seeds"]) == (SECONDS, SEEDS)
    return [region for region in previous["maps"] if same_setup and region["costs"].keys() == STANDARD_SOLVERS.keys()]


def main() -> None:
    started, reports = time.time(), finished_reports()
    done = {report["map"] for report in reports}
    waiting = [region for region in REGIONS if f"seed {region[0]}" not in done]
    with ProcessPoolExecutor(WORKERS) as pool:
        for future in as_completed([pool.submit(compare_region, region) for region in waiting]):
            report = future.result()
            reports = sorted([*reports, report], key=lambda r: r["map"])
            save(reports, started)
            print(
                report["map"],
                report["cells"],
                "ô |",
                "  ".join(f"{row['solver']}={row['median_gap']:.2f}%" for row in report["summaries"]),
                flush=True,
            )
    print("XONG", len(reports), "vùng")


if __name__ == "__main__":
    main()
