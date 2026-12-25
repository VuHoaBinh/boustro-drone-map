"""Sinh mọi bảng LaTeX và hình của báo cáo TV3 từ TV3/results/*.json.

    python TV3/bang_va_hinh.py

Không số liệu nào trong bảng được gõ tay. Bảng ghi vào TV3/bang/, hình vào TV3/figures/.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

from ordering import PairedTest

RESULTS, TABLES, FIGURES = HERE / "results", HERE / "bang", HERE / "figures"
SOLVERS = {
    "noon_bean_cold": "NB lạnh",
    "noon_bean_warm": "NB ấm",
    "noon_bean_lkh": "NB+LKH",
    "lns": "LNS",
    "memetic": "Memetic",
    "aco": "ACO",
    "ils": "ILS",
    "lns_random": "LNS+LS",
    "lns_qlearning": "LNS+Q",
}
SPLITS = {"cat_tham_lam": "Cắt tham lam", "cat_toi_uu": "Cắt tối ưu", "dong_thoi": "Đồng thời", "tv2": "Cắt của TV2"}


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def number(value: float, digits: int = 2) -> str:
    """Số kiểu Việt: dấu phẩy thập phân."""
    return f"{value:.{digits}f}".replace(".", "{,}")


def p_text(p: float) -> str:
    return "$<0{,}001$" if p < 0.001 else f"${number(p, 3)}$"


def holm(p_values: list[float]) -> list[float]:
    """Hiệu chỉnh Holm cho nhiều kiểm định."""
    adjusted, highest = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(np.argsort(p_values)):
        highest = max(highest, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = float(highest)
    return adjusted


def write_table(
    name: str, columns: str, header: list[str], rows: list[list[str]], last_rule: int = 0, above: str = ""
) -> None:
    """above: hàng tiêu đề nhóm nằm trên header; last_rule: số hàng cuối được kẻ tách ra."""
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", *filter(None, [above])]
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    for index, row in enumerate(rows):
        lines += [r"\midrule"] * (last_rule > 0 and index == len(rows) - last_rule)
        lines.append(" & ".join(row) + r" \\")
    TABLES.mkdir(exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join([*lines, r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


def save_figure(figure, name: str) -> None:
    figure.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


# ---------- So sánh bộ giải ----------
def solver_comparison() -> None:
    data = load("t26")
    rows = []
    for region in data["maps"]:
        by = {row["solver"]: row for row in region["summaries"]}
        star = "" if region["reference_is_optimal"] else r"$^\ast$"
        rows.append(
            [
                region["map"].removeprefix("seed ") + star,
                str(region["cells"]),
                number(region["tsp_best_direction_gap"]),
                *(number(by[name]["median_gap"]) for name in SOLVERS),
            ]
        )
    tsp = np.mean([region["tsp_best_direction_gap"] for region in data["maps"]])
    rows.append(["TB", "", number(tsp), *(number(data["mean_of_median_gaps"][name]) for name in SOLVERS)])
    write_table("so_sanh", "@{}lr|r|" + "r" * len(SOLVERS) + "@{}", ["Vùng", "Ô", "TSP", *SOLVERS.values()], rows, 1)
    solver_spread(data["maps"])
    write_table(
        "wilcoxon",
        "@{}lrr@{}",
        ["LNS so với", "Tốt hơn / bằng / kém", "$p$ (Holm)"],
        [
            [SOLVERS[r["other"]], f"{r['better']} / {r['tied']} / {r['worse']}", p_text(r["p_holm"])]
            for r in data["wilcoxon"]["lns"]
        ],
    )
    figure, axis = plt.subplots(figsize=(7, 3.4))
    medians = [
        [row["median_gap"] for region in data["maps"] for row in region["summaries"] if row["solver"] == name]
        for name in SOLVERS
    ]
    axis.boxplot(medians, tick_labels=list(SOLVERS.values()))
    axis.set_ylabel("median khoảng cách (%)")
    axis.grid(alpha=0.3, axis="y")
    save_figure(figure, "tv3_so_sanh_30_seed")


LKH_RIVALS = {"noon_bean_lkh": "Noon--Bean + LKH", "lns": "LNS", "lns_cai_tien": "LNS cải tiến"}


def equal_time_with_lkh() -> dict:
    """LKH vượt ngân sách vì phần chuẩn bị không ngắt được; ở đây LNS được đúng số giây CPU mà LKH đã dùng."""
    reports = sorted(load("so_voi_lkh")["reports"], key=lambda r: r["region"])
    costs = {name: np.array([[run[name]["cost"] for run in r["runs"]] for r in reports]) for name in LKH_RIVALS}
    best = np.min([values.min(axis=1) for values in costs.values()], axis=0)
    best = np.array([r["optimum"] or found for r, found in zip(reports, best)])
    gaps = {name: 100 * (np.median(values, axis=1) / best - 1) for name, values in costs.items()}
    seconds = np.median([[run["noon_bean_lkh"]["seconds"] for run in r["runs"]] for r in reports], axis=1)
    write_table(
        "so_voi_lkh",
        "@{}lrr" + "r" * len(LKH_RIVALS) + "@{}",
        ["Vùng", "Ô", "CPU (s)", *LKH_RIVALS.values()],
        [
            [str(r["region"]) + ("" if r["optimum"] else r"$^\ast$"), str(r["cells"]), number(seconds[i])]
            + [number(gaps[name][i]) for name in LKH_RIVALS]
            for i, r in enumerate(reports)
        ]
        + [["TB", "", number(seconds.mean()), *(number(gaps[name].mean()) for name in LKH_RIVALS)]],
        1,
    )
    test = PairedTest(gaps)
    return {
        "mean_gaps": {name: float(values.mean()) for name, values in gaps.items()},
        **{name: test.against(name) for name in ("lns", "lns_cai_tien")},
    }


def solver_spread(regions: list[dict]) -> None:
    """Median và IQR: bảng tóm tắt theo bộ giải, bảng đầy đủ theo vùng."""
    of = {name: [row for region in regions for row in region["summaries"] if row["solver"] == name] for name in SOLVERS}
    write_table(
        "tom_tat_bo_giai",
        "@{}lrrrrr@{}",
        ["Bộ giải", "Median (\\%)", "IQR (\\%)", "Kém nhất (\\%)", "Trúng tốt nhất (\\%)", "CPU (s)"],
        [
            [
                SOLVERS[name],
                number(np.mean([row["median_gap"] for row in rows])),
                number(np.mean([row["q3_gap"] - row["q1_gap"] for row in rows])),
                number(max(row["worst_gap"] for row in rows)),
                number(np.mean([row["hit_percent"] for row in rows]), 0),
                number(np.median([row["median_seconds"] for row in rows])),
            ]
            for name, rows in of.items()
        ],
    )
    write_table(
        "so_sanh_iqr",
        "@{}l" + "r" * len(SOLVERS) + "@{}",
        ["Vùng", *SOLVERS.values()],
        [
            [
                region["map"].removeprefix("seed "),
                *(f"{number(rows[place]['q1_gap'], 1)}--{number(rows[place]['q3_gap'], 1)}" for rows in of.values()),
            ]
            for place, region in enumerate(regions)
        ],
    )


# ---------- Độ phức tạp ----------
STUDY_NAMES = {
    "dp_theo_so_o": ("DP chọn cách quét, theo $k$", "$1$"),
    "dp_theo_so_cach_quet": ("DP chọn cách quét, theo $P$", "$2$"),
    "lan_can_theo_so_o": ("Duyệt hết lân cận, theo $k$", "$3$"),
    "noon_bean_theo_so_dinh": ("Biến đổi Noon--Bean, theo $N$", "$2$"),
    "lns_100_vong_theo_so_o": ("100 vòng LNS, theo $k$", "$1$ tới $2$"),
}


def complexity() -> None:
    studies = load("do_phuc_tap")["studies"]
    write_table(
        "do_phuc_tap",
        "@{}lrrr@{}",
        ["Phép tính", "Bậc lý thuyết", "Hệ số góc đo được", "$R^2$"],
        [
            [label, theory, f"${number(s['slope'])} \\pm {number(s['margin95'])}$", number(s["r2"], 4)]
            for key, (label, theory) in STUDY_NAMES.items()
            for s in [studies[key]]
        ],
    )
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for key, (label, _) in STUDY_NAMES.items():
        study = studies[key]
        left.loglog(
            study["sizes"], study["seconds"], "o-", ms=4, label=f"{label}: {study['slope']:.2f}".replace("--", "–")
        )
    left.set(xlabel="kích thước (k, P hoặc N)", ylabel="giây CPU", title="Thang log–log, chú thích ghi hệ số góc")
    exact = studies["held_karp_theo_so_o"]
    right.semilogy(exact["sizes"], exact["seconds"], "o-", color="black", ms=4, label="Held–Karp đo được")
    k = np.array(exact["sizes"], float)
    theory = 2**k * k * (k - 1)
    right.semilogy(k, theory * exact["seconds"][-1] / theory[-1], "--", color="tab:red", label="$k(k-1)2^k$")
    right.set(xlabel="số ô k (P = 8)", ylabel="giây CPU", title="Held–Karp: tăng theo hàm mũ")
    for axis in (left, right):
        axis.grid(alpha=0.3, which="both")
    left.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    right.legend(fontsize=8)
    save_figure(figure, "tv3_do_phuc_tap")


# ---------- Bộ nhớ và profiling ----------
def short_name(function: str) -> str:
    """'~:<method 'reduce' of 'numpy.ufunc' objects>' -> 'numpy.ufunc.reduce'; 'selector.py:cost' -> 'cost'."""
    method = re.search(r"method '(\w+)' of '([\w.]+)'", function)
    return f"{method[2]}.{method[1]}" if method else function.split(":")[-1]


def memory_and_profile() -> None:
    memory, profile = load("bo_nho"), load("profile")
    write_table(
        "bo_nho",
        "@{}rrr@{}",
        ["Số ô $k$", "Đỉnh đo được (MB)", "Hai bảng, lý thuyết (MB)"],
        [[str(r["cells"]), number(r["peak_mb"], 1), number(r["table_mb"], 1)] for r in memory["held_karp"]],
    )
    names = {
        "ma_tran_chi_phi": "Ma trận chi phí $C$",
        "greedy": "Tham lam",
        "lns": "LNS",
        "memetic": "Memetic",
        "ils": "ILS",
        "noon_bean_transform": "Biến đổi Noon--Bean",
    }
    write_table(
        "bo_nho_bo_giai",
        "@{}lr@{}",
        ["Bộ giải", "Đỉnh (MB)"],
        [[label, number(memory["region_112"]["peak_mb"][key])] for key, label in names.items()],
    )
    write_table(
        "profile",
        "@{}lrr@{}",
        ["Hàm", "Số lần gọi", "Tỉ lệ thời gian"],
        [
            [
                r"\texttt{" + short_name(row["function"]).replace("_", r"\_") + "}",
                f"{row['calls']:,}".replace(",", "."),
                number(100 * row["self_s"] / profile["profiled_seconds"], 1) + r"\%",
            ]
            for row in profile["top"][:8]
        ],
    )


# ---------- Độ nhạy ----------
def sensitivity() -> None:
    data = load("do_nhay")
    tests = {row["other"]: row for row in data["wilcoxon_vs_default"]}
    medians = {name: [np.median(r["gaps"][name]) for r in data["regions"]] for name in data["mean_of_medians"]}
    worst = {name: np.mean([np.max(r["gaps"][name]) for r in data["regions"]]) for name in medians}
    label = lambda n: (
        n.replace("pha=", "tỉ lệ phá = ")
        .replace("nhiet=", "nhiệt độ = ")
        .replace(".", "{,}")
        .replace("chi_pha_ngau_nhien", "chỉ phá ngẫu nhiên")
        .replace("chi_pha_doan", "chỉ phá theo đoạn")
    )
    write_table(
        "do_nhay",
        "@{}lrrrr@{}",
        ["Biến thể", "TB median (\\%)", "TB tệ nhất (\\%)", "Tốt hơn / bằng / kém", "$p$ (Holm)"],
        [
            [
                label(name) + (" (mặc định)" if name == "pha=0.4" else ""),
                number(np.mean(values)),
                number(worst[name]),
                *(
                    [f"{t['worse']} / {t['tied']} / {t['better']}", p_text(t["p_holm"])]
                    if (t := tests.get(name))
                    else ["--", "--"]
                ),
            ]
            for name, values in medians.items()
        ],
    )
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    groups = (("pha=", "tỉ lệ ô bị phá", {}), ("nhiet=", "nhiệt độ ban đầu", {0.01: "pha=0.4"}))
    for axis, (prefix, title, default) in zip(axes, groups):
        names = {float(n.removeprefix(prefix)): n for n in medians if n.startswith(prefix)} | default
        xs = sorted(names)
        axis.boxplot([medians[names[x]] for x in xs], tick_labels=[str(x).replace(".", ",") for x in xs])
        axis.plot(range(1, len(xs) + 1), [np.mean(medians[names[x]]) for x in xs], "r.--", label="trung bình")
        axis.set(xlabel=title)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("median khoảng cách (%)")
    save_figure(figure, "tv3_do_nhay")


# ---------- Mở rộng ----------
def fleet() -> dict:
    reports = load("doi_bay")["reports"]
    labels = {
        "pin_1.1": "Pin $1{,}1B_0$",
        "pin_1.5": "Pin $1{,}5B_0$",
        "pin_2.0": "Pin $2B_0$",
        "2_drone": "2 drone",
        "3_drone": "3 drone",
        "4_drone": "4 drone",
    }
    rows, p_values, versus_tv2 = [], [], {}
    for study, label in labels.items():
        medians = {
            m: np.array([np.median(r["studies"][study]["costs"].get(m, [np.nan])) for r in reports]) for m in SPLITS
        }
        change = {m: 100 * (v / medians["cat_tham_lam"] - 1) for m, v in medians.items()}
        test = PairedTest({m: medians[m] for m in ("cat_toi_uu", "dong_thoi")})
        exact = [
            100 * (np.median(r["studies"][study]["costs"]["dong_thoi"]) / r["studies"][study]["exact"] - 1)
            for r in reports
            if r["studies"][study]["exact"]
        ]
        cell = lambda v: "--" if np.isnan(v).any() else number(np.mean(v), 1) + r"\%"
        rows.append(
            [
                label,
                cell(change["tv2"]),
                cell(change["cat_toi_uu"]),
                cell(change["dong_thoi"]),
                number(np.mean(exact)) + r"\%",
            ]
        )
        p_values.append(test.p_value("dong_thoi", "cat_toi_uu"))
        if not np.isnan(medians["tv2"]).any():
            versus_tv2[study] = (
                int(np.sum(medians["dong_thoi"] < medians["tv2"] - 1e-6)),
                PairedTest({m: medians[m] for m in ("tv2", "dong_thoi")}).p_value("dong_thoi", "tv2"),
            )
    adjusted = holm(p_values)
    rows = [[*row[:4], p_text(p), row[4]] for row, p in zip(rows, adjusted)]
    write_table(
        "doi_bay",
        "@{}lrrrrr@{}",
        ["Bài toán", "Cắt của TV2", "Cắt tối ưu", "Đồng thời", "$p$ (Holm)", "Cách tối ưu"],
        rows,
    )

    names = [m for m in SPLITS if m != "tv2"]
    figure, axis = plt.subplots(figsize=(6.5, 3.6))
    for offset, method in enumerate(names):
        values = [
            [
                np.median(r["studies"][f"{d}_drone"]["costs"][method])
                / np.median(r["studies"]["2_drone"]["costs"]["cat_tham_lam"])
                for r in reports
            ]
            for d in (2, 3, 4)
        ]
        axis.bar(np.arange(3) + 0.27 * (offset - 1), np.mean(values, axis=1), 0.25, label=SPLITS[method])
    axis.set_xticks(range(3), ["2 drone", "3 drone", "4 drone"])
    axis.set(ylabel="chuyến dài nhất (tương đối)", title="Càng thấp càng tốt; 1 = cắt tham lam với 2 drone")
    axis.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=3)
    axis.grid(alpha=0.3, axis="y")
    save_figure(figure, "tv3_doi_bay")
    return {"p_holm": adjusted, "dong_thoi_hon_tv2 (so vung, p)": versus_tv2}


def saving_summary(gtsp: np.ndarray, tsp: np.ndarray) -> dict:
    saving = 100 * (1 - gtsp / tsp)
    return {
        "mean": float(saving.mean()),
        "median": float(np.median(saving)),
        "min": float(saving.min()),
        "max": float(saving.max()),
        "wins": int(np.sum(saving > 1e-6)),
        "ties": int(np.sum(np.abs(saving) <= 1e-6)),
        "p": PairedTest({"gtsp": gtsp, "tsp": tsp}).p_value("gtsp", "tsp"),
    }


def optimality(reports: list[dict]) -> dict:
    gaps = np.array([100 * (np.median(r["lns"]) / r["exact"] - 1) for r in reports if r["exact"]])
    return {"known": len(gaps), "optimal_median": int(np.sum(gaps < 1e-6)), "worst_gap": float(gaps.max())}


def real_fields() -> dict:
    """LNS so với lời giải chính xác và chia ba drone trên 49 ruộng thật (chi phí là độ dài)."""
    reports = load("ruong_that")["reports"]
    fleet_runs = [r["fleet"]["3_drone"]["costs"] for r in reports]
    fleet_median = lambda method: np.array([np.median(c[method]) for c in fleet_runs])
    errors = [r["area_error_percent"] for r in reports]
    return {
        "fields": len(reports),
        **optimality(reports),
        "3_drone_vs_tham_lam": saving_summary(fleet_median("dong_thoi"), fleet_median("cat_tham_lam")),
        "3_drone_vs_cat_toi_uu": saving_summary(fleet_median("dong_thoi"), fleet_median("cat_toi_uu")),
        "area_error": [min(errors), float(np.mean(errors)), max(errors)],
        "sweeps_kept": float(np.mean([r["reduced"] / r["sweeps"] for r in reports])),
        "cells": [min(r["cells"] for r in reports), max(r["cells"] for r in reports)],
        "hectares": [min(r["hectares"] for r in reports), max(r["hectares"] for r in reports)],
    }


# ---------- Ứng dụng, chấm điểm cuối và bộ chuẩn ----------
APPLICATIONS = {
    "chup_anh": "Chụp ảnh, 1 drone",
    "phun_thuoc": "Phun thuốc, pin nhỏ",
    "cuu_nan_3_drone": "Cứu nạn, 3 drone",
    "robot_cat_co": "Robot cắt cỏ",
}
VARIANTS = {
    "python": "LNS Python",
    "python_rut_gon": "LNS Python + rút gọn",
    "cai_tien": "LNS cải tiến",
    "cai_tien_rut_gon": "LNS cải tiến + rút gọn",
}


def applications() -> dict:
    """Thời gian đo trên đường bay đã ghép; mỗi ruộng góp trung vị của các seed."""
    reports, summary, rows = load("ung_dung")["reports"], {}, []
    groups = {name: [r for r in reports if r["application"] == name] for name in APPLICATIONS}
    groups = {name: rs for name, rs in groups.items() if rs}  # chỉ báo cáo ứng dụng đã chạy
    ours = {
        name: np.array([np.median([run["seconds"] for run in r["ours"]]) for r in rs]) for name, rs in groups.items()
    }
    base = {name: np.array([r["tsp"]["seconds"] for r in rs]) for name, rs in groups.items()}
    runs = {name: [run for r in rs for run in (r["tsp"], *r["ours"])] for name, rs in groups.items()}
    summary = {
        name: {
            "fields": len(groups[name]),
            **saving_summary(ours[name], base[name]),
            "coverage_min": min(run["coverage"] for run in runs[name]),
            "outside_max": max(run["outside"] for run in runs[name]),
        }
        for name in groups
    }
    adjusted = holm([row["p"] for row in summary.values()])
    for (name, row), p in zip(summary.items(), adjusted):
        rows.append(
            [
                f"{APPLICATIONS[name]} ({row['fields']})",
                number(base[name].mean() / 60, 1),
                number(ours[name].mean() / 60, 1),
                number(row["mean"], 1) + r"\%",
                f"{number(row['min'], 1)}--{number(row['max'], 1)}" + r"\%",
                f"{row['wins']}/{row['ties']}/{row['fields'] - row['wins'] - row['ties']}",
                p_text(p),
                number(row["coverage_min"]),
            ]
        )
    write_table(
        "ung_dung",
        "@{}lrrrrrrr@{}",
        [
            "Ứng dụng",
            "TSP (phút)",
            "Đề xuất (phút)",
            "Giảm TB",
            "Khoảng",
            "Hơn/hòa/kém",
            "$p$ (Holm)",
            r"Phủ ít nhất (\%)",
        ],
        rows,
    )
    figure, axis = plt.subplots(figsize=(7.5, 3.4))
    savings = [100 * (1 - ours[name] / base[name]) for name in groups]
    for row, values in enumerate(savings, 1):
        axis.scatter(values, row + np.linspace(-0.18, 0.18, len(values)), s=9, alpha=0.6)
        axis.plot([np.median(values)] * 2, [row - 0.3, row + 0.3], color="black", lw=2)
    axis.set_yticks(range(1, len(savings) + 1), [APPLICATIONS[name] for name in groups])
    axis.invert_yaxis()
    axis.set_xlabel("thời gian bay giảm so với TSP một hướng tốt nhất (%); mỗi chấm là một ruộng, vạch đen là trung vị")
    axis.grid(alpha=0.3, axis="x")
    save_figure(figure, "tv3_ung_dung")
    return summary


def decomposition_direction() -> dict:
    """Bảng 2x2: hướng chia ô cố định hay được chọn, TSP hay cách đề xuất (thời gian, chụp ảnh)."""
    chosen = {r["field"]: r for r in load("huong_chia_o")["reports"] if r["application"] == "chup_anh"}
    first = lambda r: np.median([row[0] for row in r["ours_each"]])  # hướng 0 là hướng mặc định
    measured = lambda r: np.median([run["seconds"] for run in r["ours"]])
    values = {
        "tsp_co_dinh": np.array([r["tsp_each"][0] for r in chosen.values()]),
        "de_xuat_co_dinh": np.array([first(r) for r in chosen.values()]),
        "tsp_chon_huong": np.array([r["tsp"]["seconds"] for r in chosen.values()]),
        "de_xuat_chon_huong": np.array([measured(r) for r in chosen.values()]),
    }
    pairs = {
        "Chỉ tối ưu thứ tự và cách quét": ("de_xuat_co_dinh", "tsp_co_dinh"),
        "TSP, thêm chọn hướng chia ô": ("tsp_chon_huong", "tsp_co_dinh"),
        "Đề xuất, thêm chọn hướng chia ô": ("de_xuat_chon_huong", "tsp_co_dinh"),
        "Đề xuất so với TSP, cả hai chọn hướng": ("de_xuat_chon_huong", "tsp_chon_huong"),
    }
    summary = {label: saving_summary(values[a], values[b]) for label, (a, b) in pairs.items()}
    adjusted = holm([row["p"] for row in summary.values()])
    write_table(
        "huong_chia_o",
        "@{}lrrrrr@{}",
        ["So sánh", "Giảm TB", "Trung vị", "Lớn nhất", "Hơn/hòa/kém", "$p$ (Holm)"],
        [
            [
                label,
                *(number(row[key], 1) + r"\%" for key in ("mean", "median", "max")),
                f"{row['wins']}/{row['ties']}/{len(chosen) - row['wins'] - row['ties']}",
                p_text(p),
            ]
            for (label, row), p in zip(summary.items(), adjusted)
        ],
        1,
    )
    runs = [run for r in chosen.values() for run in (r["tsp"], *r["ours"])]
    return {
        "fields": len(chosen),
        **summary,
        "coverage_min": min(run["coverage"] for run in runs),
        "outside_max": max(run["outside"] for run in runs),
    }


def lane_figures(reports: list[dict]) -> None:
    """Mức giảm trên từng ruộng của ba cách."""
    base = np.array([r["tsp"]["seconds"] for r in reports])
    saving = {
        key: 100
        * (1 - np.array([np.median([run["seconds"] for run in np.atleast_1d(r[key])]) for r in reports]) / base)
        for key in ("theo_o", "mot_huong", "de_xuat")
    }
    figure, axis = plt.subplots(figsize=(8, 3.4))
    order = np.argsort(saving["de_xuat"])
    for key, label, marker in (
        ("theo_o", "GTSP theo ô", "o"),
        ("mot_huong", "Một hướng cả ruộng", "^"),
        ("de_xuat", "Đề xuất", "s"),
    ):
        axis.plot(saving[key][order], marker, ms=4, label=label)
    axis.set(xlabel="ruộng, xếp theo mức giảm của cách đề xuất", ylabel="thời gian giảm so với TSP (%)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    save_figure(figure, "tv3_duong_quet")


def gallery(reports: list[dict]) -> list[str]:
    """Đường bay (seed 0) trên năm ruộng, từ mức lợi ít nhất tới nhiều nhất so với một hướng cả ruộng."""
    from ve_ruong import CREDIT, Scene, draw_routes, photographed

    middle = lambda r, key: np.median([run["seconds"] for run in np.atleast_1d(r[key])])
    pictured = photographed()
    ranked = sorted(
        (r for r in reports if r["field"] in pictured), key=lambda r: 1 - middle(r, "de_xuat") / middle(r, "mot_huong")
    )
    chosen = [ranked[round(q * (len(ranked) - 1))] for q in (0, 0.25, 0.5, 0.75, 1)]
    shown = {"tsp": "TSP theo ô", "mot_huong": "Một hướng", "de_xuat": "Đề xuất"}
    figure, axes = plt.subplots(len(shown), len(chosen), figsize=(15, 9.5))
    for column, report in zip(axes.T, chosen):
        scene = Scene(report["field"])
        for axis, (key, title) in zip(column, shown.items()):
            measured = np.atleast_1d(report[key])[0]
            scene.draw(axis)
            draw_routes(axis, report["routes"][key], 0.9)
            axis.set_title(f"{title}: {measured['seconds']:.0f} s, {measured['turns']} lần quay", fontsize=9)
        gain = 100 * (1 - middle(report, "de_xuat") / middle(report, "mot_huong"))
        column[0].set_title(f"{report['field']} (giảm {gain:.1f}%)\n{column[0].get_title()}", fontsize=9)
    figure.text(0.5, 0.004, CREDIT, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.02, 1, 1))
    save_figure(figure, "tv3_nam_ruong")
    return [report["field"] for report in chosen]


def obstacles() -> None:
    """Ảnh thật của sáu ruộng, chọn để thấy các loại vật cản khác nhau."""
    from ve_ruong import CREDIT, Scene

    shown = {
        "ee_field_64": "ao nước",
        "ee_field_79": "hai cụm cây",
        "ee_field_9": "khu nhà và vườn",
        "ee_field_46": "bụi cây",
        "ee_field_175": "căn nhà giữa ruộng",
        "ee_field_148": "đống đá và bụi cây",
    }
    figure, axes = plt.subplots(2, 3, figsize=(12, 8.4))
    for axis, (name, kind) in zip(axes.flat, shown.items()):
        Scene(name).draw(axis)
        axis.set_title(f"{name}: {kind}", fontsize=10)
    figure.text(0.5, 0.004, CREDIT, ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.02, 1, 1))
    save_figure(figure, "tv3_vat_can_that")


LANE_STUDIES = {
    "chup_anh": "Ruộng thật, 1 drone",
    "cuu_nan_3_drone": "Ruộng thật, 3 drone",
    "vung_de_danh": "Vùng để dành",
}


BASELINES = {
    "tsp": "TSP theo ô",
    "theo_o": "GTSP theo ô",
    "tsp_tia": "TSP theo ô, được tỉa",
    "it_duong": "Ít lượt nhất mỗi ô",
    "mot_huong": "Một hướng cả ruộng",
    "tot_nhat": "Mốc tốt nhất",
}
PUGS_STARTS = ("tu_dau", "tu_pugs")
TURN_ENERGY = 0.6  # E = L + 0,6·d·(số lần quay): mô hình năng lượng của TV2 (c_q = 0,3 khi d = 0,5)


MEASURES = {
    "thoi_gian": lambda report, run: run["seconds"],
    "nang_luong": lambda report, run: run["metres"] + TURN_ENERGY * report["swath"] * run["turns"],
}


def lane_savings(group: list[dict], measure) -> dict:
    """Mức giảm của cách đề xuất so với từng mốc, theo trung vị các seed trên mỗi vùng."""
    middle = {
        key: np.array([np.median([measure(r, run) for run in np.atleast_1d(r[key])]) for r in group])
        for key in group[0].keys() & {*BASELINES, "de_xuat"}
    }
    middle["tot_nhat"] = np.min([middle[key] for key in middle.keys() - {"de_xuat"}], axis=0)
    return {key: saving_summary(middle["de_xuat"], middle[key]) for key in BASELINES if key in middle}


def lane_study(group: list[dict]) -> dict:
    runs = [run for r in group for key in r.keys() & {*BASELINES, "de_xuat"} for run in np.atleast_1d(r[key])]
    return {
        "fields": len(group),
        "coverage_min": min(run["coverage"] for run in runs),
        "outside_max": max(run["outside"] for run in runs),
        "steps": float(np.median([r["steps"] for r in group])),
        "prepared": float(np.median([r["prepared"] for r in group])),
        **{name: lane_savings(group, measure) for name, measure in MEASURES.items()},
    }


def lanes() -> dict:
    """LNS trên tập đường quét so với các mốc, theo thời gian và theo năng lượng, đo trên đường bay."""
    reports = load("duong_quet")["reports"]
    groups = {study: [r for r in reports if r["study"] == study] for study in LANE_STUDIES}
    summary = {study: lane_study(group) for study, group in groups.items() if group}
    entries = [(study, key) for study in summary for key in BASELINES]
    adjusted = holm([summary[study]["thoi_gian"][key]["p"] for study, key in entries])
    rows = []
    for (study, key), p in zip(entries, adjusted):
        fields, row = summary[study]["fields"], summary[study]["thoi_gian"][key]
        rows.append(
            [
                f"{LANE_STUDIES[study]} ({fields})" if key == "tsp" else "",
                BASELINES[key],
                number(row["mean"], 1),
                number(row["median"], 1),
                f"$[{number(row['min'], 1)};\\,{number(row['max'], 1)}]$",
                f"{row['wins']}/{row['ties']}/{fields - row['wins'] - row['ties']}",
                p_text(p),
                number(summary[study]["nang_luong"][key]["mean"], 1),
            ]
        )
    write_table(
        "duong_quet",
        "@{}llrrrrrr@{}",
        ["Bộ thử", "So với", "TB", "Trung vị", "Khoảng", "Hơn/hòa/kém", "$p$ (Holm)", "Năng lượng"],
        rows,
    )
    lane_figures(groups["chup_anh"])
    gallery(groups["chup_anh"])
    obstacles()
    return summary


def pugs_run(report: dict, start: str, rule: str) -> tuple[float, float]:
    """Độ dài và số lần quay (trung vị các seed) của cách đề xuất."""
    runs = [run[rule] for run in report["ours"][start]]
    return tuple(float(np.median([run[what] for run in runs])) for what in ("length", "turns"))


def pugs_study(group: list[dict], cost: float) -> dict:
    """Mức giảm chi phí so với đường của PUGS, theo luật chung và theo luật của họ."""
    price = lambda length, turns: length + cost * turns
    published = lambda report, rule: price(*(report["theirs"]["ours"][rule][what] for what in ("length", "turns")))
    summary = {
        "regions": len(group),
        "coverage_min": min(run["coverage"] for r in group for runs in r["ours"].values() for run in runs),
        "their_outside": [r["theirs"]["ours"]["original"]["outside"] for r in group],
    }
    for start in PUGS_STARTS:
        for rule, other in (("closed", "closed"), ("open", "original")):
            ours = np.array([price(*pugs_run(r, start, rule)) for r in group])
            theirs = np.array([published(r, other) for r in group])
            summary[f"{start}_{rule}"] = saving_summary(ours, theirs)
    return summary


def pugs() -> dict:
    """So với PUGS trên 13 vùng của họ; đường của họ do mã của tác giả sinh ra."""
    reports, rows, summary = load("pugs")["reports"], [], {}
    pair = lambda length, turns: f"{length:.0f} / {turns:.0f}"
    for cost in sorted({r["turn_cost"] for r in reports}):
        group = sorted((r for r in reports if r["turn_cost"] == cost), key=lambda r: int(r["region"][1:]))
        summary[cost] = pugs_study(group, cost)
        for r in group:
            theirs = [pair(run["length"], run["turns"]) for run in map(r["theirs"]["ours"].get, ("original", "closed"))]
            rows.append(
                [
                    number(cost, 0) if r is group[0] else "",
                    r["region"],
                    *theirs,
                    *(pair(*pugs_run(r, start, "closed")) for start in PUGS_STARTS),
                ]
            )
    write_table(
        "pugs",
        "@{}lrrrrr@{}",
        ["Phí quay", "Vùng", "PUGS, đường gốc", "PUGS, luật chung", "Đề xuất", "Đề xuất từ PUGS"],
        rows,
    )
    pugs_summary(summary)
    return summary


def pugs_summary(summary: dict) -> None:
    starts = {"tu_dau": "từ đầu", "tu_pugs": "từ PUGS"}
    rules = {"closed": "chung", "open": "của họ"}
    entries = [(cost, start, rule) for cost in summary for start in starts for rule in rules]
    compared = [summary[cost][f"{start}_{rule}"] for cost, start, rule in entries]
    write_table(
        "pugs_tom",
        "@{}rllrrrrr@{}",
        ["Phí quay", "Xuất phát", "Luật chấm", "Trung bình", "Ít nhất", "Nhiều nhất", "Số vùng tốt hơn", "$p$ (Holm)"],
        [
            [number(cost, 0), starts[start], rules[rule]]
            + [f"${number(row[k], 1)}$\\%" for k in ("mean", "min", "max")]
            + [f"{row['wins']}/{summary[cost]['regions']}", p_text(p)]
            for (cost, start, rule), row, p in zip(entries, compared, holm([row["p"] for row in compared]))
        ],
    )


RIVALS = (  # điều kiện phủ của nhóm, phương pháp của họ, tên trong bảng
    ("mrcpp", "mrcpp", "MRCPP (2026), phủ bằng họ"),
    ("du", "eamcmp", "EAMCMP (2024)"),
    ("du", "darp", "DARP+MST (2022)"),
    ("du", "popcorn", "POPCORN+SALT (2022)"),
    ("du", "mrcpp", r"MRCPP (2026), nhóm phủ 99{,}9\%"),
)
FLEET_MEASURES = {"energy": "Tổng năng lượng", "longest": "Chuyến tốn nhất", "metres": "Tổng độ dài"}


def published_fleets() -> dict:
    """So với các đường bay ba drone mà bài MRCPP công bố, trên những bản đồ mà đường của họ hợp lệ."""
    reports, rows, compared, summary = load("mrcpp")["reports"], [], [], {}
    order = {name: i for i, name in enumerate(dict.fromkeys(r["scenario"] for r in reports))}
    middle = lambda report, what: float(np.median([run[what] for run in report["de_xuat"]]))
    cells = lambda value: [number(value(what), 1) for what in ("energy", "longest", "coverage")]
    for condition, rival, label in RIVALS:
        group = [r for r in reports if r["condition"] == condition and r["theirs"][rival]["valid"]]
        group.sort(key=lambda r: order[r["scenario"]])
        summary[label] = {
            what: saving_summary(
                np.array([middle(r, what) for r in group]), np.array([r["theirs"][rival][what] for r in group])
            )
            for what in FLEET_MEASURES
        }
        compared += [(label, len(group), what, summary[label][what]) for what in FLEET_MEASURES]
        rows += [
            [
                label if r is group[0] else "",
                r["scenario"].replace("_", "-").capitalize(),
                *cells(r["theirs"][rival].get),
                *cells(lambda what: middle(r, what)),
            ]
            for r in group
        ]
    title = r" & & \multicolumn{3}{c|}{Đường bay họ công bố} & \multicolumn{3}{c}{Đề xuất} \\"
    header = ["So với", "Bản đồ"] + ["Tổng (Wh)", "Nhiều nhất", r"Phủ (\%)"] * 2
    write_table("mrcpp", "@{}ll|rrr|rrr@{}", header, rows, above=title)
    write_table(
        "mrcpp_tom",
        "@{}llrrrrr@{}",
        ["So với", "Chỉ tiêu", "Giảm TB", "Ít nhất", "Nhiều nhất", "Số bản đồ tốt hơn", "$p$ (Holm)"],
        [
            [label if what == "energy" else "", FLEET_MEASURES[what]]
            + [f"${number(row[k], 1)}$\\%" for k in ("mean", "min", "max")]
            + [f"{row['wins']}/{count}", p_text(p)]
            for (label, count, what, row), p in zip(compared, holm([row["p"] for *_, row in compared]))
        ],
    )
    return summary


APPLICATION_SOURCE = {
    "chup_anh": "duong_quet",
    "phun_thuoc": "ung_dung_de_xuat",
    "cuu_nan_3_drone": "duong_quet",
    "robot_cat_co": "ung_dung_de_xuat",
}


def custom_applications() -> dict:
    """Bốn ứng dụng: thời gian và năng lượng của từng mốc và của cách đề xuất, trung bình trên các ruộng thật."""
    rows, summary = [], {}
    for name, source in APPLICATION_SOURCE.items():
        group = [r for r in load(source)["reports"] if r["study"] == name]
        shown = [key for key in BASELINES if key in group[0] and key != "tsp_tia"]
        average = lambda measure, key: np.mean(
            [np.median([measure(r, run) for run in np.atleast_1d(r[key])]) for r in group]
        )
        savings = {what: lane_savings(group, measure) for what, measure in MEASURES.items()}
        runs = [run for r in group for key in (*shown, "de_xuat") for run in np.atleast_1d(r[key])]
        summary[name] = {
            "fields": len(group),
            "coverage_min": min(run["coverage"] for run in runs),
            "outside_max": max(run["outside"] for run in runs),
            **savings,
        }
        for key in (*shown, "de_xuat"):
            time, spent = (average(measure, key) for measure in MEASURES.values())
            row = [f"{APPLICATIONS[name]} ({len(group)})" if key == "tsp" else "", BASELINES.get(key, "Đề xuất")]
            row += [number(time / 60, 1), number(spent / 1000, 2)]
            compared = [savings[what].get(key) for what in MEASURES]
            row += [number(one["mean"], 1) if one else "" for one in compared]
            won = compared[0]
            row += [f"{won['wins']}/{won['ties']}/{len(group) - won['wins'] - won['ties']}" if won else ""]
            rows.append(row)
    write_table(
        "ung_dung_de_xuat",
        "@{}llrrrrr@{}",
        [
            "Ứng dụng (số ruộng)",
            "Cách",
            "Thời gian (phút)",
            "Năng lượng (km)",
            r"Giảm t.gian (\%)",
            r"Giảm n.lượng (\%)",
            "Hơn/hòa/kém",
        ],
        rows,
    )
    return summary


METRICS = {  # chỉ số -> (tiêu đề, số chữ số thập phân)
    "coverage_pct": (r"Độ phủ (\%)", 2),
    "length": ("Độ dài", 0),
    "turns": ("Số lần quay", 0),
    "overlap_pct": (r"Quét chồng (\%)", 1),
    "seconds": ("CPU (s)", 0),
}


def required_metrics() -> dict:
    """Năm chỉ số bắt buộc của đề; mỗi vùng góp trung vị của các seed."""
    reports = sorted(load("chi_so")["reports"], key=lambda r: r["region"])
    methods = {"tsp": "TSP", "gtsp": "GTSP", "de_xuat": "Đề xuất"}
    middle = {
        (key, name): np.array([np.median([run[name] for run in np.atleast_1d(r[key])]) for r in reports])
        for key in methods
        for name in METRICS
    }
    rows = [
        [str(r["region"]), str(r["cells"])]
        + [number(middle[key, name][i], digits) for name, (_, digits) in METRICS.items() for key in methods]
        for i, r in enumerate(reports)
    ]
    rows.append(
        ["TB", ""]
        + [number(middle[key, name].mean(), digits) for name, (_, digits) in METRICS.items() for key in methods]
    )
    write_table(
        "chi_so",
        "@{}lr" + "|rrr" * len(METRICS) + "@{}",
        ["Vùng", "Ô"] + ["T", "G", "Đ"] * len(METRICS),
        rows,
        last_rule=1,
        above=" & ".join(["", "", *(rf"\multicolumn{{3}}{{c}}{{{title}}}" for title, _ in METRICS.values())]) + r" \\",
    )
    spread = [np.subtract(*np.percentile([run["length"] for run in r["gtsp"]], [75, 25])) for r in reports]
    return {
        "gtsp_vs_tsp": saving_summary(middle["gtsp", "length"], middle["tsp", "length"]),
        "de_xuat_vs_gtsp": saving_summary(middle["de_xuat", "length"], middle["gtsp", "length"]),
        "gtsp_length_iqr_max": max(spread),
        "coverage_min": min(run["coverage_pct"] for r in reports for key in methods for run in np.atleast_1d(r[key])),
        "outside_max": max(run["outside"] for r in reports for key in methods for run in np.atleast_1d(r[key])),
    }


def stability() -> dict:
    """Trung vị và IQR của 30 seed trên từng ruộng; Mann–Whitney trong từng ruộng."""
    reports, rows, savings = load("on_dinh")["reports"], [], []
    for field in sorted({r["field"] for r in reports}):
        ours, other = (
            np.array([r[key]["seconds"] for r in reports if r["field"] == field]) for key in ("de_xuat", "mot_huong")
        )
        quartile = lambda values: "{} ({}--{})".format(*(number(np.percentile(values, q), 1) for q in (50, 25, 75)))
        savings.append(100 * (1 - np.median(ours) / np.median(other)))
        rows.append(
            [
                rf"\texttt{{{field}}}".replace("_", r"\_"),
                str(len(ours)),
                quartile(other),
                quartile(ours),
                number(savings[-1], 1) + r"\%",
                number(100 * (ours.max() / ours.min() - 1), 1) + r"\%",
                mannwhitneyu(ours, other).pvalue,
            ]
        )
    for row, p in zip(rows, holm([row[-1] for row in rows])):
        row[-1] = p_text(p)
    write_table(
        "on_dinh",
        "@{}lrrrrrr@{}",
        ["Ruộng", "Seed", "Một hướng (s)", "Đề xuất (s)", "Giảm", "Tệ nhất/tốt nhất", "$p$ (Holm)"],
        rows,
    )
    return {"fields": len(rows), "savings": savings}


def final_score() -> dict:
    """Bốn bản LNS trên 20 vùng 301–320, và hai bản trên bộ chuẩn GTSPLIB."""
    result, benchmark = load("cham_diem_cuoi"), load("gtsplib")["reports"]
    tests = {row["other"]: row for row in result["wilcoxon"]["cai_tien_rut_gon"]}
    medians = lambda name: np.array([np.median(r["costs"][name]) / r["best_known"] for r in benchmark])
    rows = [
        [
            label,
            number(result["mean_of_median_gaps"][name], 3) + r"\%",
            number(100 * result["share_of_runs_at_best_known"][name], 0) + r"\%",
            p_text(tests[name]["p_holm"]) if name in tests else "--",
        ]
        for name, label in VARIANTS.items()
    ]
    write_table(
        "cham_diem_cuoi",
        "@{}lrrr@{}",
        ["Bản LNS (1 giây CPU)", "Cách tốt nhất", "Số lần đạt tốt nhất", "$p$ (Holm)"],
        rows,
    )
    rows, summary = [], {}
    for name in ("python", "cai_tien_rut_gon"):
        gaps = 100 * (medians(name) - 1)
        summary[name] = {
            "mean": float(gaps.mean()),
            "median": float(np.median(gaps)),
            "max": float(gaps.max()),
            "at_best_known": int(np.sum(gaps < 1e-9)),
            "below_1_percent": int(np.sum(gaps < 1)),
        }
        rows.append(
            [
                VARIANTS[name],
                number(gaps.mean()) + r"\%",
                number(np.median(gaps)) + r"\%",
                number(gaps.max()) + r"\%",
                f"{summary[name]['at_best_known']}/{len(benchmark)}",
            ]
        )
    write_table(
        "gtsplib",
        "@{}lrrrr@{}",
        ["Bộ chuẩn GTSPLIB (2 giây CPU, 5 seed)", "Cách TB", "Trung vị", "Tệ nhất", "Trung vị đạt tốt nhất"],
        rows,
    )
    figure, axis = plt.subplots(figsize=(7, 3.4))
    for name, marker in (("python", "o"), ("cai_tien_rut_gon", "s")):
        axis.scatter(
            [r["clusters"] for r in benchmark], 100 * (medians(name) - 1), s=18, marker=marker, label=VARIANTS[name]
        )
    axis.set(xlabel="số cụm", ylabel="cách lời giải công bố (%)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=8)
    save_figure(figure, "tv3_gtsplib")
    return summary


if __name__ == "__main__":
    for step in (
        solver_comparison,
        equal_time_with_lkh,
        complexity,
        memory_and_profile,
        sensitivity,
        fleet,
        real_fields,
        applications,
        decomposition_direction,
        lanes,
        pugs,
        published_fleets,
        custom_applications,
        required_metrics,
        stability,
        final_score,
    ):
        try:
            print(step.__name__, step() or "xong")
        except FileNotFoundError as missing:
            print(step.__name__, "chưa có dữ liệu:", Path(missing.filename).name)
