"""Evaluación de nuestra mejora ágil: AO + Elite LS (Top-K) frente a Paper AO y AO+Full-LS.

    python run_improvements.py                  # evalúa todas las instancias MED (500 a 3000)
    python run_improvements.py 500-10 1000-10   # solo un subconjunto

Compara para cada instancia (129 hilos en paralelo real con Numba prange):
1. Greedy determinista (beta = 1)
2. Paper AO (129 hilos, solo fase constructiva)
3. AO + Elite LS (Top-8): aplica Add/Drop/1-Swap en paralelo solo a las 8 mejores soluciones
   construidas -> preserva la rapidez ágil con un sobrecoste mínimo.
4. AO + Full LS (129 hilos): aplica LS a los 129 hilos (referencia de techo de calidad y coste).

Guarda:
- results/improvements.csv
- figures/plots/fig_improvements_ao_ls.png
"""

import sys
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from src.iov.model import build_iov_instance
from src.uflp.ao_enhanced import run_parallel_ao
from src.uflp.br_savings_numba import solve_br_savings_numba
from src.utils import med_instances
from src.utils.output import write_csv

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

N_BR_THREADS = 128
ELITE_K = 8
BETA_RANGE = (0.4, 0.8)
SEED = 42


def warmup_kernels() -> None:
    """Precompila los kernels Numba antes de medir tiempos."""
    tiny = build_iov_instance(gamma=10.0, n_cars=10, grid_side=3, seed=0)
    solve_br_savings_numba(tiny, beta=1.0, seed=0)
    run_parallel_ao(tiny, n_br_threads=4, seed=0, apply_local_search=False)
    run_parallel_ao(tiny, n_br_threads=4, seed=0, apply_local_search=True, elite_k=2, ls_max_iters=3, ls_swap_cands=5)
    run_parallel_ao(tiny, n_br_threads=4, seed=0, apply_local_search=True, elite_k=None, ls_max_iters=3, ls_swap_cands=5)


def plot_improvements(rows: list[dict], path: Path) -> None:
    """Genera gráfica 300 DPI: calidad (Paper AO vs Elite-LS vs Full-LS) y tiempo real."""
    names = [r["instance"] for r in rows]
    x = np.arange(len(names))

    ao_imp = [-r["gap_ao_vs_greedy_pct"] for r in rows]
    elite_imp = [-r["gap_elite_vs_greedy_pct"] for r in rows]
    full_imp = [-r["gap_full_vs_greedy_pct"] for r in rows]

    t_ao = [r["ao_time_s"] for r in rows]
    t_elite = [r["elite_ls_time_s"] for r in rows]
    t_full = [r["full_ls_time_s"] for r in rows]

    fig = Figure(figsize=(12.8, 4.7))
    axes = fig.subplots(1, 2)

    w = 0.27
    axes[0].bar(x - w, ao_imp, width=w, color="#93C5FD", label="Paper AO (129 threads)")
    axes[0].bar(x, elite_imp, width=w, color="#2563EB", label=f"AO + Elite LS (Top-{ELITE_K})")
    axes[0].bar(x + w, full_imp, width=w, color="#1E3A8A", label="AO + Full LS (129 threads)")
    axes[0].set_title("Cost Reduction over Deterministic Greedy (%)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Improvement vs Greedy (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=45, ha="right", fontsize=7.5)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].plot(x, t_ao, "-o", color="#10B981", ms=4, lw=1.7, label="Paper AO (129 threads parallel)")
    axes[1].plot(x, t_elite, "-s", color="#2563EB", ms=4, lw=1.7, label=f"AO + Elite LS (Top-{ELITE_K})")
    axes[1].plot(x, t_full, "-^", color="#F97316", ms=4, lw=1.5, ls="--", label="AO + Full LS (129 threads)")
    axes[1].set_title("End-to-End Execution Time (129 Parallel Threads)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Wall-Clock Time (s)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=45, ha="right", fontsize=7.5)
    axes[1].grid(True, linestyle=":", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle(f"Agile Local Search Trade-off: Paper AO vs AO + Elite LS (Top-{ELITE_K}) vs Full LS", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)


def main() -> None:
    warmup_kernels()
    names = sys.argv[1:] or med_instances.INSTANCES

    print(f"\n=== Comparativa Ágil: Paper AO vs AO + Elite LS (Top-{ELITE_K}) vs Full LS ({len(names)} instancias) ===")
    rows: list[dict] = []

    for name in names:
        inst = med_instances.load_med_instance(name, DATA_DIR)
        greedy_sol = solve_br_savings_numba(inst, beta=1.0, seed=SEED)
        g_cost = greedy_sol.total_cost

        # 1) Paper AO (129 hilos en paralelo real)
        ao_res = run_parallel_ao(
            inst, n_br_threads=N_BR_THREADS, beta_range=BETA_RANGE, seed=SEED, apply_local_search=False
        )
        ao_res.best_solution.validate(inst)

        # 2) AO + Elite LS (Top-8)
        elite_res = run_parallel_ao(
            inst,
            n_br_threads=N_BR_THREADS,
            beta_range=BETA_RANGE,
            seed=SEED,
            apply_local_search=True,
            elite_k=ELITE_K,
            ls_max_iters=10,
            ls_swap_cands=20,
        )
        elite_res.best_solution.validate(inst)

        # 3) AO + Full LS (129 hilos)
        full_res = run_parallel_ao(
            inst,
            n_br_threads=N_BR_THREADS,
            beta_range=BETA_RANGE,
            seed=SEED,
            apply_local_search=True,
            elite_k=None,
            ls_max_iters=10,
            ls_swap_cands=20,
        )
        full_res.best_solution.validate(inst)

        ao_cost = ao_res.best_solution.total_cost
        elite_cost = elite_res.best_solution.total_cost
        full_cost = full_res.best_solution.total_cost

        gap_ao = 100.0 * (ao_cost - g_cost) / g_cost
        gap_elite = 100.0 * (elite_cost - g_cost) / g_cost
        gap_full = 100.0 * (full_cost - g_cost) / g_cost
        extra_elite = 100.0 * (elite_cost - ao_cost) / ao_cost

        ov_elite = 100.0 * (elite_res.real_wall_clock_s - ao_res.real_wall_clock_s) / max(ao_res.real_wall_clock_s, 1e-6)
        ov_full = 100.0 * (full_res.real_wall_clock_s - ao_res.real_wall_clock_s) / max(ao_res.real_wall_clock_s, 1e-6)

        row = {
            "instance": name,
            "nodes": inst.n_facilities,
            "greedy_cost": round(g_cost, 2),
            "ao_cost": round(ao_cost, 2),
            "elite_ls_cost": round(elite_cost, 2),
            "full_ls_cost": round(full_cost, 2),
            "gap_ao_vs_greedy_pct": round(gap_ao, 2),
            "gap_elite_vs_greedy_pct": round(gap_elite, 2),
            "gap_full_vs_greedy_pct": round(gap_full, 2),
            "extra_elite_vs_ao_pct": round(extra_elite, 2),
            "ao_time_s": round(ao_res.real_wall_clock_s, 3),
            "elite_ls_time_s": round(elite_res.real_wall_clock_s, 3),
            "full_ls_time_s": round(full_res.real_wall_clock_s, 3),
            "overhead_elite_pct": round(ov_elite, 1),
            "overhead_full_pct": round(ov_full, 1),
        }
        rows.append(row)
        print(
            f"{name:<10} | AO {ao_cost:10,.0f} ({ao_res.real_wall_clock_s:4.2f}s)"
            f" | Elite-8 {elite_cost:10,.0f} ({extra_elite:5.2f}% vs AO, {elite_res.real_wall_clock_s:4.2f}s, {ov_elite:+5.1f}%)"
            f" | Full {full_cost:10,.0f} ({full_res.real_wall_clock_s:4.2f}s, {ov_full:+5.1f}%)"
        )

    write_csv(rows, RESULTS_DIR / "improvements.csv")
    plot_improvements(rows, FIGURES_DIR / "plots" / "fig_improvements_ao_ls.png")

    avg_ao = sum(r["gap_ao_vs_greedy_pct"] for r in rows) / len(rows)
    avg_el = sum(r["gap_elite_vs_greedy_pct"] for r in rows) / len(rows)
    avg_fu = sum(r["gap_full_vs_greedy_pct"] for r in rows) / len(rows)
    t_ao = sum(r["ao_time_s"] for r in rows) / len(rows)
    t_el = sum(r["elite_ls_time_s"] for r in rows) / len(rows)
    t_fu = sum(r["full_ls_time_s"] for r in rows) / len(rows)
    print(
        f"\nResumen ({len(rows)} inst.):"
        f"\n  Paper AO       : {avg_ao:.2f}% vs Greedy | tiempo medio {t_ao:.3f} s"
        f"\n  AO + Elite-{ELITE_K:<2}  : {avg_el:.2f}% vs Greedy | tiempo medio {t_el:.3f} s ({100*(t_el-t_ao)/t_ao:+.1f}%)"
        f"\n  AO + Full LS   : {avg_fu:.2f}% vs Greedy | tiempo medio {t_fu:.3f} s ({100*(t_fu-t_ao)/t_ao:+.1f}%)"
    )


if __name__ == "__main__":
    main()
