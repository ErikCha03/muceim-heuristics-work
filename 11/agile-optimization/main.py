"""Experiment runner for Activity 22b (11/agile-optimization): reproduction of the agile algorithm of Neroni et al.
(2025) for the multi-source team orienteering problem (MS-TOP), first cluster of Table 1 (two merged Chao instances)."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

EXERCISE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXERCISE_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from shared.algorithms.mstop.agile import AgileMSTOP, merge_top_instances, solve_separately
from shared.algorithms.top.parser import load_top_instance
from shared.core.io import TOP_DATA_DIR, save_rows_csv
from shared.core.plotting import PALETTE, configure_plot_style, save_figure
from shared.data.fetchers import ChaoTOPFetcher

TOP_DIR = TOP_DATA_DIR  # Chao et al. (1996) instances, fetched with ChaoTOPFetcher (identical to the course copy)
# Table 1 of Neroni et al. (2025): instance, P1, P2, total reward of Heur, RTMeta, IntMeta, SepHeur, SepMeta.
PAPER = (
    ("g12_4_k", "p1.4.k", "p2.4.k", 310, 330, 330, 295, 300), ("g26_2_k", "p2.2.k", "p6.2.k", 1264, 1344, 1456, 1043, 1314),
    ("g57_2_n", "p5.2.n", "p7.2.n", 2308, 2481, 2589, 2264, 2331), ("g45_2_n", "p4.2.n", "p5.2.n", 2395, 2438, 2507, 2418, 2527),
    ("g57_4_c", "p5.4.c", "p7.4.c", 641, 686, 701, 346, 361), ("g45_4_n", "p4.4.n", "p5.4.n", 2416, 2437, 2484, 2322, 2381),
    ("g14_4_n", "p1.4.n", "p4.4.n", 1198, 1245, 1280, 964, 1004), ("g35_2_c", "p3.2.c", "p5.2.c", 365, 385, 430, 320, 330),
    ("g35_4_c", "p3.4.c", "p5.4.c", 155, 155, 155, 110, 110), ("g14_4_c", "p1.4.c", "p4.4.c", 274, 282, 292, 135, 145),
    ("g12_2_k", "p1.2.k", "p2.2.k", 520, 575, 590, 485, 535), ("g45_2_c", "p4.2.c", "p5.2.c", 1320, 1365, 1451, 1138, 1201),
    ("g47_2_n", "p4.2.n", "p7.2.n", 1724, 1844, 2012, 1279, 1652), ("g12_2_c", "p1.2.c", "p2.2.c", 180, 190, 195, 150, 170),
    ("g26_2_c", "p2.2.c", "p6.2.c", 159, 173, 171, 120, 145), ("g35_4_n", "p3.4.n", "p5.4.n", 1440, 1455, 1630, 890, 1135),
    ("g14_2_n", "p1.2.n", "p4.2.n", 1201, 1326, 1379, 992, 1030), ("g57_2_c", "p5.2.c", "p7.2.c", 1336, 1416, 1431, 751, 886),
    ("g47_4_c", "p4.4.c", "p7.4.c", 264, 264, 264, 46, 46), ("g14_2_c", "p1.2.c", "p4.2.c", 603, 644, 702, 516, 555),
    ("g35_2_n", "p3.2.n", "p5.2.n", 1860, 2080, 2115, 1640, 1740), ("g47_2_c", "p4.2.c", "p7.2.c", 572, 616, 617, 372, 481),
    ("g47_4_n", "p4.4.n", "p7.4.n", 1561, 1612, 1663, 1339, 1560), ("g12_4_c", "p1.4.c", "p2.4.c", 90, 90, 90, 85, 85),
    ("g57_4_n", "p5.4.n", "p7.4.n", 2229, 2295, 2388, 2190, 2260), ("g26_4_c", "p2.4.c", "p6.4.c", 88, 88, 88, 70, 70),
    ("g26_4_k", "p2.4.k", "p6.4.k", 745, 835, 871, 572, 638), ("g45_4_c", "p4.4.c", "p5.4.c", 518, 578, 646, 440, 475),
)
METHODS = ("Heur", "RTMeta", "IntMeta", "SepHeur", "SepMeta")
RT_TIME_S = 5.0  # RTMeta budget ("a few seconds"); IntMeta adds a BR savings search on the 5 best assignments
SEP_META_STARTS = 300
SEED = 2025
WORKERS = 8
RUNS_CSV = EXERCISE_DIR / "results" / "runs.csv"


def _run_task(row: tuple) -> dict[str, object]:
    name, p1, p2, *_ = row
    parts = [load_top_instance(TOP_DIR / f"{p}.txt") for p in (p1, p2)]
    inst = merge_top_instances(parts, name)
    rng = np.random.default_rng(SEED)
    out: dict[str, object] = {"instance": name, "p1": p1, "p2": p2, "customers": inst.n_customers, "tmax": inst.tmax}
    for mode in ("Heur", "RTMeta", "IntMeta"):
        t0 = time.perf_counter()
        res = AgileMSTOP(mode=mode, time_limit_s=0.0 if mode == "Heur" else RT_TIME_S).solve(inst, rng)
        out[f"{mode}_reward"] = res.objective
        out[f"{mode}_distance"] = round(res.metadata["distance"], 2)
        out[f"{mode}_time_s"] = round(time.perf_counter() - t0, 4)
        out[f"{mode}_starts"] = res.metadata["starts"]
    # Separate solving with the merged tmax (what the paper's SepHeur/SepMeta values match) and with each original tmax.
    relaxed = [dataclasses.replace(p, tmax=inst.tmax) for p in parts]
    for suffix, group in (("", relaxed), ("_original_tmax", parts)):
        for label, iters in (("SepHeur", 1), ("SepMeta", SEP_META_STARTS)):
            t0 = time.perf_counter()
            reward, dist = solve_separately(group, iters, rng)
            out[f"{label}{suffix}_reward"], out[f"{label}{suffix}_distance"] = reward, round(dist, 2)
            out[f"{label}{suffix}_time_s"] = round(time.perf_counter() - t0, 4)
    for k, m in enumerate(METHODS):
        out[f"paper_{m}"] = row[3 + k]
    return out


def summarize() -> None:
    with RUNS_CSV.open(encoding="utf-8") as fh:
        runs = list(csv.DictReader(fh))
    avg = {"instance": "Averages"}
    for key in runs[0]:
        if key.endswith(("_reward", "_distance", "_time_s")) or key.startswith("paper_"):
            avg[key] = round(float(np.mean([float(r[key]) for r in runs])), 3)
    rel = []
    for r in runs:
        rel.append({"instance": r["instance"],
                    "ours_rt_vs_heur_pct": round(100 * (float(r["RTMeta_reward"]) / float(r["Heur_reward"]) - 1), 2),
                    "paper_rt_vs_heur_pct": round(100 * (float(r["paper_RTMeta"]) / float(r["paper_Heur"]) - 1), 2),
                    "ours_int_vs_heur_pct": round(100 * (float(r["IntMeta_reward"]) / float(r["Heur_reward"]) - 1), 2),
                    "paper_int_vs_heur_pct": round(100 * (float(r["paper_IntMeta"]) / float(r["paper_Heur"]) - 1), 2),
                    "ours_ms_vs_sep_pct": round(100 * (float(r["IntMeta_reward"]) / max(float(r["SepMeta_reward"]), 1) - 1), 2),
                    "ours_ms_vs_sep_original_pct": round(100 * (float(r["IntMeta_reward"]) / max(float(r["SepMeta_original_tmax_reward"]), 1) - 1), 2),
                    "sepheur_equals_paper": float(r["SepHeur_reward"]) == float(r["paper_SepHeur"]),
                    "paper_ms_vs_sep_pct": round(100 * (float(r["paper_IntMeta"]) / max(float(r["paper_SepMeta"]), 1) - 1), 2),
                    "ours_heur_ms": round(1000 * float(r["Heur_time_s"]), 2)})
    save_rows_csv(EXERCISE_DIR / "results" / "table1_reproduction.csv", runs + [avg])
    save_rows_csv(EXERCISE_DIR / "results" / "relative_gains.csv", rel)

    configure_plot_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = np.arange(len(METHODS))
    ax.bar(x - 0.2, [avg[f"paper_{m}"] for m in METHODS], 0.4, color=PALETTE[7], label="Neroni et al. (2025)")
    ax.bar(x + 0.2, [avg[f"{m}_reward"] for m in METHODS], 0.4, color=PALETTE[0], label="Ours")
    ax.set_xticks(x, METHODS)
    ax.set_ylabel("Average total reward (28 instances)")
    ax.set_title("MS-TOP: multi-source versus separate solving")
    ax.legend(fontsize=8)
    save_figure(fig, EXERCISE_DIR / "figures" / "methods.png")

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.scatter([r["paper_int_vs_heur_pct"] for r in rel], [r["ours_int_vs_heur_pct"] for r in rel], color=PALETTE[0])
    lim = max(max(r["paper_int_vs_heur_pct"] for r in rel), max(r["ours_int_vs_heur_pct"] for r in rel)) + 2
    ax.plot([0, lim], [0, lim], color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Paper: IntMeta reward over Heur (%)")
    ax.set_ylabel("Ours: IntMeta reward over Heur (%)")
    ax.set_title("Improvement of the metaheuristic over the heuristic")
    save_figure(fig, EXERCISE_DIR / "figures" / "relative_gain.png")
    for r in runs + [avg]:
        print({k: r[k] for k in r if k.endswith("_reward") or k.startswith("paper_") or k == "instance"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        ChaoTOPFetcher().fetch(sorted({p for row in PAPER for p in row[1:3]}))
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            rows = list(pool.map(_run_task, PAPER))
        save_rows_csv(RUNS_CSV, rows)
    summarize()


if __name__ == "__main__":
    main()
