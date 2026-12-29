"""Salidas del experimento: CSV de resultados y figuras 300 DPI (Figuras 3, 4, 5 y 6 del paper)."""

import csv
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from ..uflp_objects import UFLPInstance, UFLPSolution


def write_csv(rows: list[dict], path: Path) -> None:
    """Guarda una lista de diccionarios en formato CSV."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_iov_comparison(
    inst: UFLPInstance,
    ao_sol: UFLPSolution,
    ao_time_ms: float,
    opt_sol: UFLPSolution,
    opt_time_ms: float,
    gamma: float,
    path: Path,
) -> None:
    """Replica la Figura 4 del paper: AO (izquierda) frente a Solución Óptima MILP (derecha)."""
    assert inst.facility_coords is not None and inst.customer_coords is not None
    rsu_xy = inst.facility_coords
    car_xy = inst.customer_coords

    fig = Figure(figsize=(9.5, 4.4))
    axes = fig.subplots(1, 2, sharex=True, sharey=True)

    panels = [
        (axes[0], ao_sol, f"Agile Optimization\nCost: {ao_sol.total_cost:.2f} | Active RSUs: {len(ao_sol.open_facilities)}\nWall-Clock Time: {ao_time_ms:.2f} ms"),
        (axes[1], opt_sol, f"Optimal Solution (HiGHS MILP)\nCost: {opt_sol.total_cost:.2f} | Active RSUs: {len(opt_sol.open_facilities)}\nWall-Clock Time: {opt_time_ms:.2f} ms"),
    ]

    for ax, sol, title in panels:
        open_set = set(sol.open_facilities)
        inactive_idx = [i for i in range(inst.n_facilities) if i not in open_set]
        active_idx = list(sol.open_facilities)

        # Enlaces vehículo -> RSU asignada
        for j in range(inst.n_customers):
            i = int(sol.assignments[j])
            ax.plot(
                [car_xy[j, 0], rsu_xy[i, 0]],
                [car_xy[j, 1], rsu_xy[i, 1]],
                color="#4B5563",
                lw=0.75,
                alpha=0.7,
                zorder=1,
            )

        # Vehículos
        ax.scatter(
            car_xy[:, 0],
            car_xy[:, 1],
            facecolors="white",
            edgecolors="#1F2937",
            s=30,
            lw=0.9,
            label="Car",
            zorder=2,
        )
        # RSUs activas
        if active_idx:
            ax.scatter(
                rsu_xy[active_idx, 0],
                rsu_xy[active_idx, 1],
                color="#111827",
                marker="o",
                s=52,
                label="Active RSU",
                zorder=3,
            )
        # RSUs inactivas
        if inactive_idx:
            ax.scatter(
                rsu_xy[inactive_idx, 0],
                rsu_xy[inactive_idx, 1],
                color="#6B7280",
                marker="x",
                s=45,
                lw=1.3,
                label="Inactive RSU",
                zorder=3,
            )

        ax.set_title(title, fontsize=9.5)
        ax.set_xlim(-0.06, 1.06)
        ax.set_ylim(-0.06, 1.06)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"UFLP-IoV ({inst.n_customers} cars, {inst.n_facilities} RSUs) — γ = {int(gamma)}", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.07, 1.0, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)


def plot_beta_sensitivity(
    beta_results: dict[str, tuple[list[float], list[float], float]],
    path: Path,
) -> None:
    """Replica la Figura 3 del paper: convergencia al variar beta en [0.0, 0.9]."""
    names = list(beta_results.keys())
    fig = Figure(figsize=(5.2 * len(names), 4.0))
    axes = fig.subplots(1, len(names))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        betas, avg_costs, greedy_cost = beta_results[name]
        ax.plot(betas, avg_costs, "-o", color="#2563EB", ms=4, lw=1.6, label="BR best/avg cost")
        ax.axhline(greedy_cost, color="#F97316", ls="--", lw=1.6, label="Deterministic (β = 1)")
        ax.axvspan(0.4, 0.8, color="#10B981", alpha=0.12, label="Selected β ∈ [0.4, 0.8]")
        ax.set_title(f"Instance {name}", fontsize=10, fontweight="bold")
        ax.set_xlabel("β")
        ax.set_ylabel("Objective Function Value")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Sensitivity Analysis of Geometric Parameter β (Fig. 3)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)


def plot_thread_convergence(
    conv_data: dict[str, tuple[tuple[float, ...], float]],
    path: Path,
) -> None:
    """Replica la Figura 5 del paper: mínimo acumulado respecto al número de hilos paralelos."""
    names = list(conv_data.keys())
    fig = Figure(figsize=(5.2 * len(names), 4.0))
    axes = fig.subplots(1, len(names))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        run_costs, greedy_cost = conv_data[name]
        cum_min = np.minimum.accumulate(np.array(run_costs, dtype=np.float64))
        rel_gap = 100.0 * (cum_min - greedy_cost) / greedy_cost
        x = np.arange(1, len(run_costs) + 1)

        ax.plot(x, rel_gap, color="#2563EB", lw=1.8, label="Cumulative best vs greedy (%)")
        ax.axhline(0.0, color="#F97316", ls="--", lw=1.2, label="Deterministic baseline (0%)")
        ax.set_title(f"Instance {name}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Number of parallel runs (threads)")
        ax.set_ylabel("Improvement over greedy (%)")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Convergence of Best Solution vs Parallel Threads (Fig. 5)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)


def plot_improvement_rate(
    conv_data: dict[str, tuple[tuple[float, ...], float]],
    path: Path,
) -> None:
    """Replica la Figura 6 del paper: distribución ordenada de las 129 soluciones vs greedy."""
    names = list(conv_data.keys())
    fig = Figure(figsize=(5.2 * len(names), 4.2))
    axes = fig.subplots(1, len(names))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        run_costs, greedy_cost = conv_data[name]
        # Orden descendente de coste (de peor a mejor) para mostrar el cruce con greedy
        sorted_costs = np.sort(np.array(run_costs, dtype=np.float64))[::-1]
        rel_diff = 100.0 * (sorted_costs - greedy_cost) / greedy_cost
        x = np.arange(1, len(sorted_costs) + 1)

        n_better = int(np.sum(sorted_costs < greedy_cost - 1e-9))
        pct_better = 100.0 * n_better / len(sorted_costs)
        cross_x = len(sorted_costs) - n_better

        ax.plot(x, rel_diff, color="#2563EB", lw=1.8, label="Sorted AO runs vs greedy (%)")
        ax.axhline(0.0, color="#DC2626", ls="--", lw=1.2)
        ax.axvline(cross_x, color="#DC2626", ls="--", lw=1.2)
        ax.set_title(
            f"{name}\n% runs better than greedy: {pct_better:.2f}% | Best vs greedy: {rel_diff[-1]:.2f}%",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("Sorted run index (worst → best)")
        ax.set_ylabel("Gap vs deterministic greedy (%)")
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Improvement Rate of the 129 Parallel Runs vs Greedy Heuristic (Fig. 6)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
