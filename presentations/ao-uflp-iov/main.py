"""Experimentos del paper Martins et al. (Networks): Agile Optimization para UFLP-IoV.

    python main.py                        # ejecuta IoV (Fig. 4) + 18 instancias MED (Tabla 2, Figs. 3, 5 y 6)
    python main.py 500-10 1000-10         # solo esas instancias MED (+ escenario IoV)

Genera:
- results/iov_scenario.csv       (Escenario IoV 50 coches x 16 RSUs, gamma in {10, 30, 50}, AO vs MILP)
- results/med_benchmark.csv      (18 instancias MED, heurística determinista vs AO 129 hilos)
- results/comparison_paper.csv   (Comparativa directa con los valores publicados en la Tabla 2 del paper)
- figures/iov/fig4_gamma_*.png   (Figura 4: AO vs Óptimo para gamma = 10, 30, 50)
- figures/plots/fig3_beta_tuning.png
- figures/plots/fig5_thread_convergence.png
- figures/plots/fig6_improvement_rate.png
"""

import sys
import time
from pathlib import Path

import numpy as np

from src.iov.model import build_iov_instance
from src.uflp.agile_opt import run_agile_optimization
from src.uflp.br_savings import precompute_initial_state
from src.uflp.br_savings_numba import solve_br_savings_numba
from src.uflp.exact_milp import solve_exact_milp
from src.utils import med_instances
from src.utils.output import (
    plot_beta_sensitivity,
    plot_improvement_rate,
    plot_iov_comparison,
    plot_thread_convergence,
    write_csv,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# Parámetros de la Sección 6 del paper
N_BR_THREADS = 128          # + 1 hilo determinista = 129 hilos totales (Sec. 6.2)
BETA_RANGE = (0.4, 0.8)     # Rango óptimo hallado en la Sec. 6.1
GAMMAS_IOV = (10, 30, 50)   # Tabla 1 y Figura 4
SEED = 42


def warmup_numba() -> None:
    """Precompila el kernel Numba con una instancia diminuta para no distorsionar los tiempos."""
    tiny = build_iov_instance(gamma=10.0, n_cars=10, grid_side=3, seed=0)
    solve_br_savings_numba(tiny, beta=0.6, seed=0)


def run_iov_experiments() -> list[dict]:
    """Reproduce la Sección 6.2 / Figura 4: 50 coches, 16 RSUs, gamma in {10, 30, 50}."""
    print("\n=== 1. Escenario UFLP-IoV (50 vehículos, 16 RSUs) — AO vs Óptimo (HiGHS MILP) ===")
    rows: list[dict] = []
    for gamma in GAMMAS_IOV:
        inst = build_iov_instance(gamma=float(gamma), n_cars=50, grid_side=4, seed=SEED)

        ao_res = run_agile_optimization(
            inst, n_br_threads=N_BR_THREADS, beta_range=BETA_RANGE, seed=SEED, use_numba=True
        )
        ao_res.best_solution.validate(inst)

        opt_sol, opt_time_s = solve_exact_milp(inst)
        opt_sol.validate(inst)

        gap_ao_opt = 100.0 * (ao_res.best_solution.total_cost - opt_sol.total_cost) / opt_sol.total_cost
        gap_greedy_opt = 100.0 * (ao_res.greedy_solution.total_cost - opt_sol.total_cost) / opt_sol.total_cost
        ao_ms = ao_res.wall_clock_time_s * 1000.0
        opt_ms = opt_time_s * 1000.0

        row = {
            "gamma": gamma,
            "cars": inst.n_customers,
            "rsus": inst.n_facilities,
            "opt_cost": round(opt_sol.total_cost, 4),
            "opt_active_rsus": len(opt_sol.open_facilities),
            "opt_time_ms": round(opt_ms, 2),
            "greedy_cost": round(ao_res.greedy_solution.total_cost, 4),
            "ao_cost": round(ao_res.best_solution.total_cost, 4),
            "ao_active_rsus": len(ao_res.best_solution.open_facilities),
            "ao_wall_clock_ms": round(ao_ms, 3),
            "gap_greedy_opt_pct": round(gap_greedy_opt, 3),
            "gap_ao_opt_pct": round(gap_ao_opt, 3),
            "speedup_vs_milp": round(opt_ms / max(ao_ms, 1e-6), 1),
        }
        rows.append(row)
        print(
            f"gamma={gamma:>2} | OPT {opt_sol.total_cost:7.2f} ({len(opt_sol.open_facilities):>2} RSUs, {opt_ms:6.2f} ms)"
            f" | AO {ao_res.best_solution.total_cost:7.2f} ({len(ao_res.best_solution.open_facilities):>2} RSUs, {ao_ms:5.3f} ms)"
            f" | gap {gap_ao_opt:5.2f}% | speedup {row['speedup_vs_milp']:6.1f}x"
        )
        plot_iov_comparison(
            inst,
            ao_res.best_solution,
            ao_ms,
            opt_sol,
            opt_ms,
            float(gamma),
            FIGURES_DIR / "iov" / f"fig4_gamma_{gamma}.png",
        )
    write_csv(rows, RESULTS_DIR / "iov_scenario.csv")
    return rows


def run_beta_sensitivity_study(instance_names: list[str]) -> None:
    """Reproduce la Figura 3 (Sec. 6.1): barrido de beta de 0.0 a 0.9 en pasos de 0.1."""
    targets = [n for n in ("2500-10", "3000-10") if n in instance_names]
    if not targets:
        targets = instance_names[:2]

    print(f"\n=== 2. Análisis de sensibilidad de beta (Fig. 3) en {targets} ===")
    betas = [round(0.1 * k, 1) for k in range(10)]
    results: dict[str, tuple[list[float], list[float], float]] = {}

    for name in targets:
        inst = med_instances.load_med_instance(name, DATA_DIR)
        init_state = precompute_initial_state(inst)
        greedy_sol = solve_br_savings_numba(inst, beta=1.0, seed=SEED, initial_state=init_state)

        best_per_beta: list[float] = []
        for b in betas:
            # 10 ejecuciones por valor de beta (Sec. 6.1)
            costs = [
                solve_br_savings_numba(inst, beta=b, seed=SEED + r, initial_state=init_state).total_cost
                for r in range(10)
            ]
            best_per_beta.append(float(np.min(costs)))
        results[name] = (betas, best_per_beta, greedy_sol.total_cost)
        print(f"  {name}: mejor beta={betas[int(np.argmin(best_per_beta))]:.1f} (coste {min(best_per_beta):,.0f} vs greedy {greedy_sol.total_cost:,.0f})")

    plot_beta_sensitivity(results, FIGURES_DIR / "plots" / "fig3_beta_tuning.png")


def run_med_benchmarks(names: list[str]) -> None:
    """Reproduce la Tabla 2 y las Figuras 5 y 6 sobre las instancias MED."""
    print(f"\n=== 3. Benchmark MED ({len(names)} instancias, 129 hilos paralelos simulados) ===")
    med_rows: list[dict] = []
    comp_rows: list[dict] = []
    conv_store: dict[str, tuple[tuple[float, ...], float]] = {}

    for name in names:
        t_load = time.perf_counter()
        inst = med_instances.load_med_instance(name, DATA_DIR)
        _ = time.perf_counter() - t_load

        ao_res = run_agile_optimization(
            inst, n_br_threads=N_BR_THREADS, beta_range=BETA_RANGE, seed=SEED, use_numba=True
        )
        ao_res.greedy_solution.validate(inst)
        ao_res.best_solution.validate(inst)

        h_cost = ao_res.greedy_solution.total_cost
        ao_cost = ao_res.best_solution.total_cost
        gap_ao_h = 100.0 * (ao_cost - h_cost) / h_cost

        row = {
            "instance": name,
            "nodes": inst.n_facilities,
            "open_greedy": len(ao_res.greedy_solution.open_facilities),
            "open_ao": len(ao_res.best_solution.open_facilities),
            "greedy_cost": round(h_cost, 2),
            "greedy_time_s": round(ao_res.greedy_time_s, 4),
            "ao_cost": round(ao_cost, 2),
            "ao_avg_cost": round(ao_res.avg_cost, 2),
            "ao_wall_clock_s": round(ao_res.wall_clock_time_s, 4),
            "ao_total_cpu_s": round(ao_res.total_cpu_time_s, 2),
            "gap_ao_vs_greedy_pct": round(gap_ao_h, 2),
            "pct_runs_better_than_greedy": round(ao_res.pct_better_than_greedy, 2),
        }
        med_rows.append(row)

        if name in med_instances.PAPER_TABLE2:
            ref = med_instances.PAPER_TABLE2[name]
            comp_rows.append(
                {
                    "instance": name,
                    "paper_gurobi_opt": ref["opt"],
                    "paper_gurobi_time_s": ref["t_gurobi"],
                    "paper_heur_cost": ref["heur"],
                    "paper_ao_cost": ref["ao"],
                    "paper_ao_time_s": ref["t_ao"],
                    "paper_gap_ao_opt_pct": ref["gap_ao"],
                    "paper_gap_ao_heur_pct": ref["gap_ao_h"],
                    "our_heur_cost": round(h_cost, 0),
                    "our_ao_cost": round(ao_cost, 0),
                    "our_ao_wall_clock_s": round(ao_res.wall_clock_time_s, 4),
                    "our_gap_ao_heur_pct": round(gap_ao_h, 2),
                }
            )

        if name in ("1000-10", "2500-10", "3000-10"):
            conv_store[name] = (ao_res.run_costs, h_cost)

        print(
            f"{name:<10} | Greedy {h_cost:10,.0f} ({ao_res.greedy_time_s:5.3f}s)"
            f" | AO {ao_cost:10,.0f} (avg {ao_res.avg_cost:10,.0f}, wc {ao_res.wall_clock_time_s:5.3f}s)"
            f" | AO-Greedy {gap_ao_h:5.2f}% | >greedy {ao_res.pct_better_than_greedy:5.1f}%"
        )

    write_csv(med_rows, RESULTS_DIR / "med_benchmark.csv")
    if comp_rows:
        write_csv(comp_rows, RESULTS_DIR / "comparison_paper.csv")

    avg_wc = sum(r["ao_wall_clock_s"] for r in med_rows) / len(med_rows)
    avg_imp = sum(r["gap_ao_vs_greedy_pct"] for r in med_rows) / len(med_rows)
    print(f"\nResumen MED: wall-clock medio = {avg_wc:.3f} s | mejora media AO vs Greedy = {avg_imp:.2f}%")

    # Figuras 5 y 6
    fig5_targets = {k: conv_store[k] for k in ("2500-10", "3000-10") if k in conv_store}
    if fig5_targets:
        plot_thread_convergence(fig5_targets, FIGURES_DIR / "plots" / "fig5_thread_convergence.png")

    fig6_targets = {k: conv_store[k] for k in ("1000-10", "3000-10") if k in conv_store}
    if fig6_targets:
        plot_improvement_rate(fig6_targets, FIGURES_DIR / "plots" / "fig6_improvement_rate.png")


def main() -> None:
    warmup_numba()
    names = sys.argv[1:] or med_instances.INSTANCES
    run_iov_experiments()
    run_beta_sensitivity_study(names)
    run_med_benchmarks(names)


if __name__ == "__main__":
    main()
