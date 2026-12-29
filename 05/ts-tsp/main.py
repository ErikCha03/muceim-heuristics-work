"""Experiment runner for Activity 13 (05/ts-tsp): Baseline STM-TS vs. Enhanced Adaptive TS."""

from __future__ import annotations

import sys
from pathlib import Path

EXERCISE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXERCISE_DIR.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(EXERCISE_DIR) not in sys.path:
    sys.path.insert(0, str(EXERCISE_DIR))

import matplotlib.pyplot as plt
import numpy as np
from src.tabu_tsp import AdaptiveTabuSearchTSPSolver, TabuSearchTSPSolver

from shared.algorithms.tsp.parser import load_standard_tsp_suite
from shared.algorithms.tsp.plotting import plot_tsp_tour
from shared.core.io import save_rows_csv
from shared.core.plotting import PALETTE, configure_plot_style, save_figure
from shared.core.results import BenchmarkRow


def plot_tabu_comparison(
    stm_res,
    enh_res,
    bks: float | None,
    output_path: Path,
    title: str,
) -> Path:
    """Plot Baseline STM-TS vs. Enhanced Adaptive-TS (LTM + Path Relinking) trajectories."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    curr_stm = stm_res.metadata["current_history"]
    ax.plot(
        [p[0] for p in curr_stm],
        [p[1] for p in curr_stm],
        color=PALETTE[7],
        alpha=0.45,
        linewidth=1.0,
        label="Baseline STM current trajectory",
    )
    ax.step(
        [p[0] for p in stm_res.history],
        [p[1] for p in stm_res.history],
        where="post",
        color=PALETTE[0],
        linewidth=1.9,
        label=f"Baseline STM best ({stm_res.objective:.0f})",
    )
    ax.step(
        [p[0] for p in enh_res.history],
        [p[1] for p in enh_res.history],
        where="post",
        color=PALETTE[2],
        linewidth=2.2,
        label=f"Enhanced Adaptive-TS LTM+PR ({enh_res.objective:.0f})",
    )
    if bks is not None:
        ax.axhline(bks, color="#333333", linestyle=":", linewidth=1.3, label=f"BKS ({bks:.0f})")
    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Tour Cost")
    ax.legend(fontsize=8.5)
    return save_figure(fig, output_path)


def main() -> None:
    suite = load_standard_tsp_suite(["bayg29", "eil51", "berlin52", "st70", "kroA100"])
    berlin = next(inst for inst in suite if inst.name == "berlin52")

    # 1. Fixed tabu tenure sensitivity on berlin52 (Baseline STM)
    tenures = [7, 15, 25, 35]
    tenure_rows: list[BenchmarkRow] = []
    best_stm_berlin = None
    for tenure in tenures:
        res = TabuSearchTSPSolver(iterations=500, tabu_tenure=tenure).solve(berlin)
        tenure_rows.append(
            BenchmarkRow(
                instance=berlin.name,
                algorithm=res.algorithm,
                objective=res.objective,
                bks=berlin.bks,
                gap_pct=res.gap_pct(berlin.bks),
                elapsed_ms=res.elapsed_ms,
            )
        )
        if best_stm_berlin is None or res.objective < best_stm_berlin.objective:
            best_stm_berlin = res

    save_rows_csv(EXERCISE_DIR / "results" / "tenure_sensitivity.csv", [r.to_dict() for r in tenure_rows])

    # 2. Multi-instance TSPLIB95 benchmark: Baseline STM-TS vs. Enhanced Adaptive-TS (LTM + PR)
    bench_rows: list[BenchmarkRow] = []
    enh_berlin = None
    for inst in suite:
        n = inst.dimension
        tenure = max(7, int(n * 0.30))
        iters = 400 if n <= 70 else 250

        res_stm = TabuSearchTSPSolver(iterations=iters, tabu_tenure=tenure).solve(inst)
        bench_rows.append(
            BenchmarkRow(
                instance=inst.name,
                algorithm="Baseline-STM-TS",
                objective=res_stm.objective,
                bks=inst.bks,
                gap_pct=res_stm.gap_pct(inst.bks),
                elapsed_ms=res_stm.elapsed_ms,
                notes=f"tenure={tenure}, iters={iters}",
            )
        )

        t_min = max(5, int(n * 0.15))
        t_max = max(t_min + 4, int(n * 0.40))
        res_enh = AdaptiveTabuSearchTSPSolver(
            iterations=iters,
            tenure_min=t_min,
            tenure_max=t_max,
            ltm_weight=0.25,
            stagnation_limit=35,
            elite_pool_size=8,
        ).solve(inst, rng=np.random.default_rng(42))
        bench_rows.append(
            BenchmarkRow(
                instance=inst.name,
                algorithm="Enhanced-Adaptive-TS(LTM+PR)",
                objective=res_enh.objective,
                bks=inst.bks,
                gap_pct=res_enh.gap_pct(inst.bks),
                elapsed_ms=res_enh.elapsed_ms,
                seed=42,
                notes=f"tenure=[{t_min},{t_max}], iters={iters}",
            )
        )
        if inst.name == "berlin52":
            enh_berlin = res_enh

    save_rows_csv(EXERCISE_DIR / "results" / "tabu_tsplib.csv", [r.to_dict() for r in bench_rows])

    assert best_stm_berlin is not None and enh_berlin is not None
    plot_tabu_comparison(
        best_stm_berlin,
        enh_berlin,
        berlin.bks,
        EXERCISE_DIR / "figures" / "tabu_trajectory_berlin52.png",
        title="Tabu Search on berlin52: Baseline STM vs. Enhanced Adaptive-TS (LTM + Path Relinking)",
    )
    plot_tsp_tour(
        berlin,
        enh_berlin.solution,
        EXERCISE_DIR / "figures" / "tour_berlin52_tabu.png",
        title=f"berlin52 — Enhanced Adaptive-TS (LTM+PR) (Cost={enh_berlin.objective:.0f})",
    )

    for r in bench_rows:
        print(f"{r.instance:<10} {r.algorithm:<30} cost={r.objective:>8.1f} gap={r.gap_pct:>6.2f}% ({r.elapsed_ms:.1f} ms)")
    stm_gaps = [r.gap_pct for r in bench_rows if r.algorithm == "Baseline-STM-TS" and r.gap_pct is not None]
    enh_gaps = [r.gap_pct for r in bench_rows if r.algorithm == "Enhanced-Adaptive-TS(LTM+PR)" and r.gap_pct is not None]
    print(f"Mean Gap -> Baseline STM-TS: {np.mean(stm_gaps):.2f}% | Enhanced Adaptive-TS: {np.mean(enh_gaps):.2f}%")


if __name__ == "__main__":
    main()
