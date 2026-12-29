"""Framework de Optimización Ágil (AO) (Sección 5.3 y Figura 2 de Martins et al.).

Ejecuta 1 hilo determinista (beta = 1) más N hilos Biased-Randomized independientes
(por defecto N = 128 -> 129 hilos en total, con beta ~ U[0.4, 0.8] según Sec. 6.1-6.2).

Como describe el paper en la Sección 6.1, el paralelismo se simula midiendo el tiempo
de cada ejecución independiente y tomando el tiempo de la ejecución más lenta como
wall-clock time del framework AO.
"""

from dataclasses import dataclass
import time

import numpy as np

from ..uflp_objects import UFLPInstance, UFLPSolution
from .br_savings import precompute_initial_state, solve_br_savings
from .br_savings_numba import solve_br_savings_numba


@dataclass(frozen=True)
class AgileOptResult:
    """Resultado completo de una ejecución del framework Agile Optimization."""

    greedy_solution: UFLPSolution
    greedy_time_s: float
    best_solution: UFLPSolution
    avg_cost: float
    wall_clock_time_s: float
    total_cpu_time_s: float
    run_costs: tuple[float, ...]
    run_betas: tuple[float, ...]
    pct_better_than_greedy: float


def run_agile_optimization(
    inst: UFLPInstance,
    n_br_threads: int = 128,
    beta_range: tuple[float, float] = (0.4, 0.8),
    seed: int = 42,
    use_numba: bool = True,
) -> AgileOptResult:
    """Ejecuta AO (1 hilo voraz + n_br_threads hilos BR) y devuelve métricas detalladas."""
    rng = np.random.default_rng(seed)

    # Precalcular el estado inicial (todas abiertas)
    t_init_start = time.perf_counter()
    init_state = precompute_initial_state(inst)
    t_init = time.perf_counter() - t_init_start

    # Hilo 0: heurística voraz determinista (beta = 1.0)
    t0 = time.perf_counter()
    if use_numba:
        greedy_sol = solve_br_savings_numba(inst, beta=1.0, seed=seed, initial_state=init_state)
    else:
        greedy_sol = solve_br_savings(inst, beta=1.0, rng=np.random.default_rng(seed), initial_state=init_state)
    greedy_time = (time.perf_counter() - t0) + t_init

    best_sol = greedy_sol
    run_costs: list[float] = [greedy_sol.total_cost]
    run_betas: list[float] = [1.0]
    thread_times: list[float] = [greedy_time]

    betas = rng.uniform(beta_range[0], beta_range[1], size=n_br_threads)
    thread_seeds = rng.integers(1, 2**31 - 1, size=n_br_threads)

    better_count = 0
    for k in range(n_br_threads):
        beta_k = float(betas[k])
        seed_k = int(thread_seeds[k])
        tk = time.perf_counter()
        if use_numba:
            sol_k = solve_br_savings_numba(inst, beta=beta_k, seed=seed_k, initial_state=init_state)
        else:
            sol_k = solve_br_savings(
                inst, beta=beta_k, rng=np.random.default_rng(seed_k), initial_state=init_state
            )
        elapsed_k = (time.perf_counter() - tk) + t_init

        run_costs.append(sol_k.total_cost)
        run_betas.append(beta_k)
        thread_times.append(elapsed_k)

        if sol_k.total_cost < greedy_sol.total_cost - 1e-9:
            better_count += 1
        if sol_k.total_cost < best_sol.total_cost:
            best_sol = sol_k

    # Wall-clock time en ejecución paralela = tiempo del hilo más lento (Sec. 6.1)
    wall_clock = max(thread_times)
    total_cpu = sum(thread_times)
    pct_better = 100.0 * better_count / len(run_costs)

    return AgileOptResult(
        greedy_solution=greedy_sol,
        greedy_time_s=greedy_time,
        best_solution=best_sol,
        avg_cost=float(np.mean(run_costs)),
        wall_clock_time_s=wall_clock,
        total_cpu_time_s=total_cpu,
        run_costs=tuple(run_costs),
        run_betas=tuple(run_betas),
        pct_better_than_greedy=pct_better,
    )
