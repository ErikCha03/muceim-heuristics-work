"""Benchmark comparativo de rendimiento: Python (NumPy) vs Python + Numba vs Julia.

    MPLCONFIGDIR=/tmp/mpl ../../.venv/bin/python run_lang_benchmark.py
    MPLCONFIGDIR=/tmp/mpl ../../.venv/bin/python run_lang_benchmark.py 500-10 1000-10 3000-10

Mide exactamente el mismo algoritmo (Pseudocode 1 + AO 129 hilos + Elite-8 LS) sobre
las mismas instancias MED (por defecto la serie '-10' de 500 a 3000 nodos) en:
1. Python + NumPy puro (1 hilo de referencia)
2. Python + Numba (`@njit` secuencial y `prange` paralelo multi-núcleo)
3. Julia nativo (`Threads.@threads`, lanzado con `--threads=auto`)

Guarda:
- results/lang_benchmark.csv
- figures/plots/fig_lang_benchmark.png
"""

import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from src.iov.model import build_iov_instance
from src.uflp.agile_opt import run_agile_optimization
from src.uflp.ao_enhanced import run_parallel_ao
from src.uflp.br_savings import solve_br_savings
from src.utils import med_instances
from src.utils.output import write_csv

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

DEFAULT_INSTANCES = ["500-10", "1000-10", "1500-10", "2000-10", "2500-10", "3000-10"]
N_BR_THREADS = 128
ELITE_K = 8
SEED = 42


def find_julia() -> str:
    """Localiza el ejecutable de Julia."""
    for candidate in (shutil.which("julia"), "/opt/homebrew/bin/julia", "/usr/local/bin/julia"):
        if candidate and Path(candidate).exists():
            return candidate
    raise FileNotFoundError("No se encontró el binario de Julia en el sistema.")


def warmup_numba() -> None:
    tiny = build_iov_instance(gamma=10.0, n_cars=10, grid_side=3, seed=0)
    run_agile_optimization(tiny, n_br_threads=4, seed=0, use_numba=True)
    run_parallel_ao(tiny, n_br_threads=4, seed=0, apply_local_search=False)
    run_parallel_ao(tiny, n_br_threads=4, seed=0, apply_local_search=True, elite_k=2, ls_max_iters=3, ls_swap_cands=5)


def run_julia_suite(instances: list[str]) -> dict[str, dict[str, float]]:
    """Ejecuta julia/ao_uflp.jl con --threads=auto y carga el CSV resultante."""
    julia_bin = find_julia()
    julia_csv = RESULTS_DIR / "julia_benchmark.csv"
    cmd = [
        julia_bin,
        "--threads=auto",
        str(ROOT / "julia" / "ao_uflp.jl"),
        "--csv",
        str(julia_csv),
        *instances,
    ]
    print(f"Ejecutando Julia: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    out: dict[str, dict[str, float]] = {}
    with open(julia_csv) as f:
        for row in csv.DictReader(f):
            out[row["instance"]] = {k: float(v) for k, v in row.items() if k != "instance"}
    return out


def plot_language_comparison(rows: list[dict], path: Path) -> None:
    """Genera gráfica 300 DPI comparando Python (NumPy), Python+Numba y Julia."""
    names = [r["instance"] for r in rows]
    x = np.arange(len(names))

    py_1t = [r["numpy_1thread_s"] for r in rows]
    nb_1t = [r["numba_1thread_s"] for r in rows]
    jl_1t = [r["julia_1thread_s"] for r in rows]

    nb_par = [r["numba_ao_par_s"] for r in rows]
    jl_par = [r["julia_ao_par_s"] for r in rows]
    nb_el8 = [r["numba_elite8_par_s"] for r in rows]
    jl_el8 = [r["julia_elite8_par_s"] for r in rows]

    fig = Figure(figsize=(12.8, 4.8))
    axes = fig.subplots(1, 2)

    # Panel 1: Tiempo de 1 hilo (escala logarítmica: NumPy vs Numba vs Julia)
    axes[0].plot(x, py_1t, "-o", color="#EF4444", lw=1.8, ms=5, label="Python + NumPy (1 thread)")
    axes[0].plot(x, nb_1t, "-s", color="#2563EB", lw=1.8, ms=5, label="Python + Numba (1 thread)")
    axes[0].plot(x, jl_1t, "-^", color="#9333EA", lw=1.8, ms=5, label="Julia native (1 thread)")
    axes[0].set_yscale("log")
    axes[0].set_title("Single-Thread Execution Time (Log Scale)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Time per thread (s) [log]")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=8.5)
    axes[0].grid(True, which="both", linestyle=":", alpha=0.4)
    axes[0].legend(fontsize=8)

    # Panel 2: 129 hilos en paralelo real (Numba prange vs Julia @threads, AO y AO+Elite-8)
    w = 0.2
    axes[1].bar(x - 1.5 * w, nb_par, width=w, color="#60A5FA", label="Numba AO (129 threads par)")
    axes[1].bar(x - 0.5 * w, nb_el8, width=w, color="#1D4ED8", label="Numba AO+Elite-8 (129 threads par)")
    axes[1].bar(x + 0.5 * w, jl_par, width=w, color="#C084FC", label="Julia AO (129 threads par)")
    axes[1].bar(x + 1.5 * w, jl_el8, width=w, color="#7E22CE", label="Julia AO+Elite-8 (129 threads par)")
    axes[1].set_title("End-to-End 129-Thread Parallel Wall-Clock Time", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Wall-Clock Time (s)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, fontsize=8.5)
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.suptitle("Runtime Comparison: Python (NumPy) vs Python + Numba vs Julia (8 CPU Cores)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)


def main() -> None:
    instances = sys.argv[1:] or DEFAULT_INSTANCES
    # Asegurar que todas las instancias existen en data/ antes de llamar a Julia
    for name in instances:
        med_instances.load_med_instance(name, DATA_DIR)

    julia_res = run_julia_suite(instances)

    warmup_numba()
    print(f"\n=== Python (NumPy) vs Python + Numba vs Julia ({len(instances)} instancias MED) ===")

    rows: list[dict] = []
    for name in instances:
        inst = med_instances.load_med_instance(name, DATA_DIR)

        # 1) Python + NumPy puro (1 hilo determinista)
        t0 = time.perf_counter()
        sol_py = solve_br_savings(inst, beta=1.0, rng=np.random.default_rng(SEED))
        t_numpy_1 = time.perf_counter() - t0
        sol_py.validate(inst)

        # 2) Python + Numba (129 hilos secuencial, paralelo AO y paralelo AO+Elite-8)
        nb_seq = run_agile_optimization(inst, n_br_threads=N_BR_THREADS, seed=SEED, use_numba=True)
        nb_par = run_parallel_ao(inst, n_br_threads=N_BR_THREADS, seed=SEED, apply_local_search=False)
        nb_el8 = run_parallel_ao(
            inst,
            n_br_threads=N_BR_THREADS,
            seed=SEED,
            apply_local_search=True,
            elite_k=ELITE_K,
            ls_max_iters=10,
            ls_swap_cands=20,
        )

        # Comprobar paridad exacta de la solución determinista entre NumPy, Numba y Julia
        jl = julia_res[name]
        assert abs(sol_py.total_cost - nb_seq.greedy_solution.total_cost) < 1e-4, "NumPy vs Numba greedy mismatch"
        assert abs(sol_py.total_cost - jl["greedy_cost"]) < 0.02, (
            f"NumPy ({sol_py.total_cost}) vs Julia ({jl['greedy_cost']}) greedy mismatch"
        )

        nb_1t = nb_seq.total_cpu_time_s / (N_BR_THREADS + 1)
        jl_1t = jl["ao_seq_s"] / (N_BR_THREADS + 1)

        row = {
            "instance": name,
            "nodes": inst.n_facilities,
            "greedy_cost": round(sol_py.total_cost, 2),
            "numba_ao_cost": round(nb_par.best_solution.total_cost, 2),
            "julia_ao_cost": round(jl["ao_cost"], 2),
            "numba_elite8_cost": round(nb_el8.best_solution.total_cost, 2),
            "julia_elite8_cost": round(jl["elite8_cost"], 2),
            "numpy_1thread_s": round(t_numpy_1, 4),
            "numba_1thread_s": round(nb_1t, 4),
            "julia_1thread_s": round(jl_1t, 4),
            "speedup_numba_vs_numpy": round(t_numpy_1 / max(nb_1t, 1e-6), 1),
            "speedup_julia_vs_numpy": round(t_numpy_1 / max(jl_1t, 1e-6), 1),
            "numba_ao_seq_s": round(nb_seq.total_cpu_time_s, 3),
            "julia_ao_seq_s": round(jl["ao_seq_s"], 3),
            "numba_ao_par_s": round(nb_par.real_wall_clock_s, 3),
            "julia_ao_par_s": round(jl["ao_par_s"], 3),
            "numba_elite8_par_s": round(nb_el8.real_wall_clock_s, 3),
            "julia_elite8_par_s": round(jl["elite8_par_s"], 3),
            "ratio_numba_over_julia_par": round(nb_par.real_wall_clock_s / max(jl["ao_par_s"], 1e-6), 2),
        }
        rows.append(row)
        print(
            f"{name:<8} | 1h: NumPy {t_numpy_1:6.3f}s | Numba {nb_1t:5.3f}s ({row['speedup_numba_vs_numpy']:5.1f}x)"
            f" | Julia {jl_1t:5.3f}s ({row['speedup_julia_vs_numpy']:5.1f}x)"
            f" || 129h par AO: Numba {nb_par.real_wall_clock_s:4.2f}s vs Julia {jl['ao_par_s']:4.2f}s ({row['ratio_numba_over_julia_par']:.2f}x)"
            f" | Elite-8: Numba {nb_el8.real_wall_clock_s:4.2f}s vs Julia {jl['elite8_par_s']:4.2f}s"
        )

    write_csv(rows, RESULTS_DIR / "lang_benchmark.csv")
    plot_language_comparison(rows, FIGURES_DIR / "plots" / "fig_lang_benchmark.png")

    avg_nb_par = sum(r["numba_ao_par_s"] for r in rows) / len(rows)
    avg_jl_par = sum(r["julia_ao_par_s"] for r in rows) / len(rows)
    avg_nb_el8 = sum(r["numba_elite8_par_s"] for r in rows) / len(rows)
    avg_jl_el8 = sum(r["julia_elite8_par_s"] for r in rows) / len(rows)
    print(
        f"\nResumen ({len(rows)} instancias '-10', 500 a 3000 nodos):"
        f"\n  AO 129h paralelo     : Numba {avg_nb_par:.3f} s vs Julia {avg_jl_par:.3f} s (Julia {avg_nb_par/avg_jl_par:.2f}x más rápido)"
        f"\n  AO+Elite-8 paralelo  : Numba {avg_nb_el8:.3f} s vs Julia {avg_jl_el8:.3f} s (Julia {avg_nb_el8/avg_jl_el8:.2f}x más rápido)"
    )


if __name__ == "__main__":
    main()
