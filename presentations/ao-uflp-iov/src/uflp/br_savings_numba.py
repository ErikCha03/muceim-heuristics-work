"""Versión acelerada con Numba de Pseudocode 1 (BR-Savings).

Produce exactamente la misma lógica que br_savings.py pero compilada a código máquina,
alcanzando tiempos de milisegundos incluso en las instancias MED de 3000 nodos
(en línea con los 0.01 s - 0.76 s reportados en la Tabla 2 del paper).
"""

import math

import numba as nb
import numpy as np

from ..uflp_objects import UFLPInstance, UFLPSolution
from .br_savings import precompute_initial_state


@nb.njit(cache=True)
def _sort_candidates_desc(candidates: np.ndarray, size: int, savings: np.ndarray) -> None:
    """Ordena candidates[:size] en orden descendente por savings[f] con ordenación estable."""
    vals = np.empty(size, dtype=np.float64)
    for k in range(size):
        vals[k] = -savings[candidates[k]]
    order = np.argsort(vals, kind="mergesort")
    tmp = np.empty(size, dtype=np.int32)
    for k in range(size):
        tmp[k] = candidates[order[k]]
    for k in range(size):
        candidates[k] = tmp[k]


@nb.njit(cache=True)
def _br_savings_kernel(
    opening_costs: np.ndarray,
    assignment_costs: np.ndarray,
    best1_init: np.ndarray,
    cost1_init: np.ndarray,
    best2_init: np.ndarray,
    cost2_init: np.ndarray,
    savings_init: np.ndarray,
    beta: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Núcleo compilado de Pseudocode 1 con actualización incremental de ahorros."""
    np.random.seed(seed)
    m, n = assignment_costs.shape

    best1 = best1_init.copy()
    cost1 = cost1_init.copy()
    best2 = best2_init.copy()
    cost2 = cost2_init.copy()
    savings = savings_init.copy()

    open_mask = np.ones(m, dtype=np.bool_)
    open_count = m

    # Lista de instalaciones abiertas para iterar solo sobre las activas
    open_list = np.arange(m, dtype=np.int32)
    pos_in_open = np.arange(m, dtype=np.int32)

    # Líneas 1-2: crear y ordenar lista de candidatos L
    candidates = np.arange(m, dtype=np.int32)
    cand_size = m
    _sort_candidates_desc(candidates, cand_size, savings)

    log_one_minus_beta = math.log(1.0 - beta) if (0.0 < beta < 1.0) else 0.0

    # Línea 3: while L is not empty
    while cand_size > 0 and open_count > 1:
        # Líneas 4-5: seleccionar posición según Geom(beta)
        if beta >= 1.0 or cand_size == 1:
            pos = 0
        elif beta <= 0.0:
            pos = np.random.randint(0, cand_size)
        else:
            u = np.random.random()
            pos = int(math.log(1.0 - u) / log_one_minus_beta) % cand_size

        f = candidates[pos]
        saving_cost = savings[f]

        # Línea 14: eliminar f de L preservando el orden
        for k in range(pos, cand_size - 1):
            candidates[k] = candidates[k + 1]
        cand_size -= 1

        # Línea 7: solo aceptar cierres con ahorro positivo
        if saving_cost > 0.0:
            # Línea 8: closeFacility(f) en O(1)
            open_mask[f] = False
            idx_open = pos_in_open[f]
            last_f = open_list[open_count - 1]
            open_list[idx_open] = last_f
            pos_in_open[last_f] = idx_open
            open_count -= 1

            # Líneas 9-11: reasignar clientes afectados y actualizar ahorros
            for j in range(n):
                if best1[j] == f:
                    new_f1 = best2[j]
                    new_c1 = cost2[j]
                    best1[j] = new_f1
                    cost1[j] = new_c1

                    if open_count == 1:
                        best2[j] = new_f1
                        cost2[j] = new_c1
                    else:
                        new_f2 = -1
                        new_c2 = 1e300
                        for k in range(open_count):
                            cand_f = open_list[k]
                            if cand_f != new_f1:
                                val = assignment_costs[cand_f, j]
                                if val < new_c2:
                                    new_c2 = val
                                    new_f2 = cand_f
                        best2[j] = new_f2
                        cost2[j] = new_c2
                        savings[new_f1] -= new_c2 - new_c1
                elif best2[j] == f and open_count > 1:
                    f1_keep = best1[j]
                    old_c2 = cost2[j]
                    new_f2 = -1
                    new_c2 = 1e300
                    for k in range(open_count):
                        cand_f = open_list[k]
                        if cand_f != f1_keep:
                            val = assignment_costs[cand_f, j]
                            if val < new_c2:
                                new_c2 = val
                                new_f2 = cand_f
                    best2[j] = new_f2
                    cost2[j] = new_c2
                    savings[f1_keep] -= new_c2 - old_c2

            # Línea 12: reordenar L
            if cand_size > 1:
                _sort_candidates_desc(candidates, cand_size, savings)

    # Costes finales exactos
    total_open = 0.0
    for k in range(open_count):
        total_open += opening_costs[open_list[k]]
    total_assign = 0.0
    for j in range(n):
        total_assign += cost1[j]

    return open_mask, best1, total_open, total_assign


def solve_br_savings_numba(
    inst: UFLPInstance,
    beta: float = 1.0,
    seed: int = 0,
    initial_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> UFLPSolution:
    """Ejecuta la versión Numba de Pseudocode 1 y devuelve UFLPSolution."""
    if initial_state is None:
        initial_state = precompute_initial_state(inst)
    best1_init, cost1_init, best2_init, cost2_init, savings_init = initial_state

    open_mask, assignments, opening_cost, assignment_cost = _br_savings_kernel(
        inst.opening_costs,
        inst.assignment_costs,
        best1_init,
        cost1_init,
        best2_init,
        cost2_init,
        savings_init,
        float(beta),
        int(seed),
    )
    open_idx = tuple(int(i) for i in np.flatnonzero(open_mask))
    return UFLPSolution(
        open_facilities=open_idx,
        assignments=assignments,
        opening_cost=float(opening_cost),
        assignment_cost=float(assignment_cost),
        total_cost=float(opening_cost + assignment_cost),
    )
