"""Mejoras propuestas sobre el framework AO del paper (Martins et al.):

Mejora 1 — Búsqueda local rápida Add/Drop/1-Swap en Numba (AO+LS):
    El paper termina cada hilo tras la fase constructiva de cierre (Pseudocode 1).
    Aquí aplicamos una búsqueda local rápida (Drop, Add y 1-Swap acotado a los
    candidatos más prometedores) sobre la solución construida en cada hilo,
    reduciendo sustancialmente el coste sin salir del régimen sub-segundo.

Mejora 2 — Paralelismo real multi-hilo sin GIL (`@nb.njit(parallel=True)` + `prange`):
    En la Sección 6.1 el paper simula los 129 hilos secuencialmente tomando el hilo
    más lento como wall-clock time. Aquí ejecutamos los 129 hilos realmente en
    paralelo en los núcleos de la CPU y medimos el wall-clock real end-to-end.
"""

from dataclasses import dataclass
import time

import numba as nb
import numpy as np

from ..uflp_objects import UFLPInstance, UFLPSolution, build_solution_from_open
from .br_savings import precompute_initial_state
from .br_savings_numba import _br_savings_kernel


@nb.njit(cache=True)
def _eval_and_recompute_top2(
    opening_costs: np.ndarray,
    assignment_costs: np.ndarray,
    open_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Calcula best1, cost1, best2, cost2 y coste total dado un vector open_mask."""
    m, n = assignment_costs.shape
    open_list = np.empty(m, dtype=np.int32)
    open_count = 0
    total_open = 0.0
    for i in range(m):
        if open_mask[i]:
            open_list[open_count] = i
            open_count += 1
            total_open += opening_costs[i]

    best1 = np.empty(n, dtype=np.int32)
    cost1 = np.empty(n, dtype=np.float64)
    best2 = np.empty(n, dtype=np.int32)
    cost2 = np.empty(n, dtype=np.float64)

    total_assign = 0.0
    for j in range(n):
        f1 = -1
        c1 = 1e300
        f2 = -1
        c2 = 1e300
        for k in range(open_count):
            f = open_list[k]
            val = assignment_costs[f, j]
            if val < c1:
                c2 = c1
                f2 = f1
                c1 = val
                f1 = f
            elif val < c2:
                c2 = val
                f2 = f
        best1[j] = f1
        cost1[j] = c1
        best2[j] = f2
        cost2[j] = c2
        total_assign += c1

    return best1, cost1, best2, cost2, total_open + total_assign


@nb.njit(cache=True)
def _local_search_add_drop_swap(
    opening_costs: np.ndarray,
    assignment_costs: np.ndarray,
    open_mask_in: np.ndarray,
    max_iters: int = 20,
    max_swap_candidates: int = 40,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Búsqueda local rápida (Drop -> Add -> 1-Swap acotado) en Numba.

    - Drop: cierra una instalación abierta si reduce el coste total.
    - Add: abre una instalación cerrada si el ahorro en asignaciones supera f_i.
    - 1-Swap: intercambia una instalación abierta por una cerrada cercana/prometedora
      (acotado a las `max_swap_candidates` mejores cerradas para mantener tiempo < 1 s
      en instancias de hasta 3000 nodos).
    """
    m, n = assignment_costs.shape
    open_mask = open_mask_in.copy()
    best1, cost1, best2, cost2, _ = _eval_and_recompute_top2(
        opening_costs, assignment_costs, open_mask
    )

    for _ in range(max_iters):
        improved = False

        # Contar abiertas
        open_count = 0
        for i in range(m):
            if open_mask[i]:
                open_count += 1

        # 1) Mejor movimiento DROP (cerrar una abierta si saving > 0)
        if open_count > 1:
            drop_saving = np.zeros(m, dtype=np.float64)
            for i in range(m):
                if open_mask[i]:
                    drop_saving[i] = opening_costs[i]
            for j in range(n):
                drop_saving[best1[j]] -= cost2[j] - cost1[j]

            best_drop = -1
            best_drop_gain = 1e-9
            for i in range(m):
                if open_mask[i] and drop_saving[i] > best_drop_gain:
                    best_drop_gain = drop_saving[i]
                    best_drop = i

            if best_drop != -1:
                open_mask[best_drop] = False
                best1, cost1, best2, cost2, _ = _eval_and_recompute_top2(
                    opening_costs, assignment_costs, open_mask
                )
                improved = True
                continue

        # 2) Mejor movimiento ADD (abrir una cerrada si gain > 0)
        add_gain = np.full(m, -1e300, dtype=np.float64)
        best_add = -1
        best_add_val = 1e-9
        for i in range(m):
            if not open_mask[i]:
                gain = -opening_costs[i]
                for j in range(n):
                    diff = cost1[j] - assignment_costs[i, j]
                    if diff > 0.0:
                        gain += diff
                add_gain[i] = gain
                if gain > best_add_val:
                    best_add_val = gain
                    best_add = i

        if best_add != -1:
            open_mask[best_add] = True
            best1, cost1, best2, cost2, _ = _eval_and_recompute_top2(
                opening_costs, assignment_costs, open_mask
            )
            improved = True
            continue

        # 3) 1-SWAP: intercambiar abierta i_out por cerrada i_in entre las top-K cerradas
        # Seleccionar las `max_swap_candidates` instalaciones cerradas con mayor add_gain
        closed_idx = np.empty(m, dtype=np.int32)
        closed_scores = np.empty(m, dtype=np.float64)
        n_closed = 0
        for i in range(m):
            if not open_mask[i]:
                closed_idx[n_closed] = i
                closed_scores[n_closed] = -add_gain[i]
                n_closed += 1

        if n_closed > 0 and open_count > 0:
            k_cand = min(n_closed, max_swap_candidates)
            order = np.argsort(closed_scores[:n_closed])
            top_closed = np.empty(k_cand, dtype=np.int32)
            for k in range(k_cand):
                top_closed[k] = closed_idx[order[k]]

            # Lista de abiertas
            open_idx = np.empty(open_count, dtype=np.int32)
            p = 0
            for i in range(m):
                if open_mask[i]:
                    open_idx[p] = i
                    p += 1

            best_swap_out = -1
            best_swap_in = -1
            best_swap_gain = 1e-9

            # Evaluar exactamente swap(i_out -> i_in) en O(n) por par
            # Coste delta = f_in - f_out + sum_j (new_c1[j] - cost1[j])
            for idx_in in range(k_cand):
                i_in = top_closed[idx_in]
                # Precalcular para cada cliente si i_in mejora a cost1[j] o a cost2[j]
                base_gain = -opening_costs[i_in]
                for j in range(n):
                    d_in = assignment_costs[i_in, j]
                    if d_in < cost1[j]:
                        base_gain += cost1[j] - d_in

                # Para cada i_out abierta, ajustar solo los clientes con best1[j] == i_out
                extra_by_out = np.zeros(m, dtype=np.float64)
                for j in range(n):
                    f1 = best1[j]
                    d_in = assignment_costs[i_in, j]
                    # Si f1 se cierra, el cliente j va a min(cost2[j], d_in)
                    # En base_gain ya sumamos max(0, cost1[j] - d_in); ahora sustituimos cost1 por min(cost2, d_in)
                    c_old_after_in = d_in if d_in < cost1[j] else cost1[j]
                    c_new = d_in if d_in < cost2[j] else cost2[j]
                    extra_by_out[f1] -= c_new - c_old_after_in

                for idx_out in range(open_count):
                    i_out = open_idx[idx_out]
                    total_gain = base_gain + opening_costs[i_out] + extra_by_out[i_out]
                    if total_gain > best_swap_gain:
                        best_swap_gain = total_gain
                        best_swap_out = i_out
                        best_swap_in = i_in

            if best_swap_out != -1:
                open_mask[best_swap_out] = False
                open_mask[best_swap_in] = True
                best1, cost1, best2, cost2, _ = _eval_and_recompute_top2(
                    opening_costs, assignment_costs, open_mask
                )
                improved = True

        if not improved:
            break

    total_open = 0.0
    for i in range(m):
        if open_mask[i]:
            total_open += opening_costs[i]
    total_assign = 0.0
    for j in range(n):
        total_assign += cost1[j]
    return open_mask, best1, total_open, total_assign


@nb.njit(parallel=True, cache=True)
def _run_ao_parallel_kernel(
    opening_costs: np.ndarray,
    assignment_costs: np.ndarray,
    best1_init: np.ndarray,
    cost1_init: np.ndarray,
    best2_init: np.ndarray,
    cost2_init: np.ndarray,
    savings_init: np.ndarray,
    betas: np.ndarray,
    seeds: np.ndarray,
    apply_local_search: bool,
    ls_max_iters: int,
    ls_swap_cands: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Ejecuta todos los hilos AO en paralelo real (prange sin GIL)."""
    n_threads = betas.shape[0]
    m = opening_costs.shape[0]
    costs = np.empty(n_threads, dtype=np.float64)
    masks = np.empty((n_threads, m), dtype=np.bool_)

    for t in nb.prange(n_threads):
        open_mask, _, t_open, t_assign = _br_savings_kernel(
            opening_costs,
            assignment_costs,
            best1_init,
            cost1_init,
            best2_init,
            cost2_init,
            savings_init,
            betas[t],
            seeds[t],
        )
        if apply_local_search:
            open_mask, _, t_open, t_assign = _local_search_add_drop_swap(
                opening_costs,
                assignment_costs,
                open_mask,
                ls_max_iters,
                ls_swap_cands,
            )
        costs[t] = t_open + t_assign
        masks[t, :] = open_mask

    return costs, masks


@nb.njit(parallel=True, cache=True)
def _run_elite_ls_kernel(
    opening_costs: np.ndarray,
    assignment_costs: np.ndarray,
    elite_masks: np.ndarray,
    ls_max_iters: int,
    ls_swap_cands: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica la búsqueda local Add/Drop/1-Swap en paralelo solo a las K mejores soluciones."""
    k = elite_masks.shape[0]
    m = opening_costs.shape[0]
    costs = np.empty(k, dtype=np.float64)
    out_masks = np.empty((k, m), dtype=np.bool_)

    for t in nb.prange(k):
        open_mask, _, t_open, t_assign = _local_search_add_drop_swap(
            opening_costs,
            assignment_costs,
            elite_masks[t],
            ls_max_iters,
            ls_swap_cands,
        )
        costs[t] = t_open + t_assign
        out_masks[t, :] = open_mask

    return costs, out_masks


@dataclass(frozen=True)
class EnhancedAOResult:
    """Resultado de la ejecución paralela real de AO, AO+Elite-LS o AO+Full-LS."""

    best_solution: UFLPSolution
    avg_cost: float
    real_wall_clock_s: float
    run_costs: tuple[float, ...]


def run_parallel_ao(
    inst: UFLPInstance,
    n_br_threads: int = 128,
    beta_range: tuple[float, float] = (0.4, 0.8),
    seed: int = 42,
    apply_local_search: bool = False,
    elite_k: int | None = None,
    ls_max_iters: int = 15,
    ls_swap_cands: int = 30,
) -> EnhancedAOResult:
    """Ejecuta 1 + n_br_threads hilos en paralelo real (Numba prange).

    Modos de búsqueda local:
    - apply_local_search=False: Paper AO puro (solo cierre constructivo BR).
    - apply_local_search=True, elite_k=K: AO + Elite LS (aplica LS en paralelo solo a las
      K mejores soluciones construidas, manteniendo el espíritu ágil con mínimo sobrecoste).
    - apply_local_search=True, elite_k=None: AO + Full LS (aplica LS a los 129 hilos).
    """
    rng = np.random.default_rng(seed)
    betas = np.empty(n_br_threads + 1, dtype=np.float64)
    betas[0] = 1.0
    betas[1:] = rng.uniform(beta_range[0], beta_range[1], size=n_br_threads)

    seeds = np.empty(n_br_threads + 1, dtype=np.int64)
    seeds[0] = seed
    seeds[1:] = rng.integers(1, 2**31 - 1, size=n_br_threads)

    t0 = time.perf_counter()
    init_state = precompute_initial_state(inst)
    best1_init, cost1_init, best2_init, cost2_init, savings_init = init_state

    full_ls = apply_local_search and (elite_k is None)
    costs, masks = _run_ao_parallel_kernel(
        inst.opening_costs,
        inst.assignment_costs,
        best1_init,
        cost1_init,
        best2_init,
        cost2_init,
        savings_init,
        betas,
        seeds,
        full_ls,
        ls_max_iters,
        ls_swap_cands,
    )

    if apply_local_search and elite_k is not None:
        k = min(elite_k, costs.shape[0])
        top_idx = np.argsort(costs)[:k]
        elite_in = np.ascontiguousarray(masks[top_idx])
        elite_costs, elite_out = _run_elite_ls_kernel(
            inst.opening_costs,
            inst.assignment_costs,
            elite_in,
            ls_max_iters,
            ls_swap_cands,
        )
        best_e = int(np.argmin(elite_costs))
        best_mask = elite_out[best_e]
        # Actualizar costes de las K élites para estadísticas
        costs[top_idx] = elite_costs
    else:
        best_idx = int(np.argmin(costs))
        best_mask = masks[best_idx]

    elapsed = time.perf_counter() - t0
    best_sol = build_solution_from_open(inst, best_mask)
    return EnhancedAOResult(
        best_solution=best_sol,
        avg_cost=float(np.mean(costs)),
        real_wall_clock_s=elapsed,
        run_costs=tuple(float(c) for c in costs),
    )
