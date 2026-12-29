"""Heurística constructiva de ahorros y su versión Biased-Randomized (Pseudocode 1, Sec. 5.1-5.2).

Implementación de referencia en Python/NumPy siguiendo Pseudocode 1 línea a línea:
- Parte con todas las instalaciones abiertas (sol = F).
- Calcula el ahorro neto de cerrar cada instalación:
    saving(f) = f_opening + coste_asignación_actual - coste_reasignación_alternativa.
- Ordena la lista L en orden descendente de ahorros.
- En cada paso selecciona una posición con Geom(beta):
    * beta = 1.0 -> heurística voraz determinista (siempre el primero).
    * 0 < beta < 1 -> Biased-Randomized (BR).
- Si savingCost > 0, cierra la instalación, reasigna solo los clientes afectados C'
  y actualiza la lista de ahorros.
"""

import numpy as np

from ..uflp_objects import UFLPInstance, UFLPSolution, build_solution_from_open
from ..utils.biased_random import geometric_index


def precompute_initial_state(
    inst: UFLPInstance,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precalcula (best1, cost1, best2, cost2, savings) con todas las instalaciones abiertas."""
    c = inst.assignment_costs
    m, n = c.shape
    if m < 2:
        best1 = np.zeros(n, dtype=np.int32)
        cost1 = c[0].copy()
        return best1, cost1, best1.copy(), cost1.copy(), np.full(m, -np.inf)

    # Dos mejores instalaciones por cliente usando argpartition O(m * n)
    top2 = np.argpartition(c, 1, axis=0)[:2, :]
    cols = np.arange(n)
    c0 = c[top2[0], cols]
    c1 = c[top2[1], cols]
    swap = c1 < c0

    best1 = np.where(swap, top2[1], top2[0]).astype(np.int32)
    best2 = np.where(swap, top2[0], top2[1]).astype(np.int32)
    cost1 = np.where(swap, c1, c0).astype(np.float64)
    cost2 = np.where(swap, c0, c1).astype(np.float64)

    # saving(f) = f_opening - sum_{j: best1[j] == f} (cost2[j] - cost1[j])
    penalties = np.bincount(best1, weights=(cost2 - cost1), minlength=m)
    savings = inst.opening_costs - penalties
    return best1, cost1, best2, cost2, savings


def solve_br_savings(
    inst: UFLPInstance,
    beta: float = 1.0,
    rng: np.random.Generator | None = None,
    initial_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> UFLPSolution:
    """Ejecuta Pseudocode 1 (BR-Savings) y devuelve la solución factible del UFLP."""
    if rng is None:
        rng = np.random.default_rng(0)

    c = inst.assignment_costs
    m, _ = c.shape
    if m == 1:
        return build_solution_from_open(inst, np.ones(1, dtype=np.bool_))

    if initial_state is None:
        best1, cost1, best2, cost2, savings = precompute_initial_state(inst)
    else:
        best1, cost1, best2, cost2, savings = (arr.copy() for arr in initial_state)

    open_mask = np.ones(m, dtype=np.bool_)
    open_count = m

    # Líneas 1-2: L <- createSavingsList(sol); L <- sort(L) (orden descendente)
    candidates = np.arange(m, dtype=np.int32)
    candidates = candidates[np.argsort(-savings[candidates], kind="mergesort")]

    # Línea 3: while L is not empty do
    while candidates.size > 0 and open_count > 1:
        # Líneas 4-6: seleccionar posición x según Geom(beta) y obtener ahorro
        pos = geometric_index(int(candidates.size), beta, rng)
        f = int(candidates[pos])
        saving_cost = float(savings[f])

        # Línea 14: eliminar f de L (se cierre o se descarte)
        candidates = np.delete(candidates, pos)

        # Línea 7: if savingCost > 0 then
        if saving_cost > 0.0:
            # Línea 8: closeFacility(f)
            open_mask[f] = False
            open_count -= 1
            open_idx = np.flatnonzero(open_mask)

            # Línea 9: clientes afectados cuya mejor o segunda mejor instalación era f
            aff1 = np.flatnonzero(best1 == f)
            aff2 = np.flatnonzero(best2 == f)

            # Línea 10-11: reasignar clientes de aff1 y actualizar ahorros incrementales
            if aff1.size > 0:
                new_f1 = best2[aff1]
                new_c1 = cost2[aff1]
                best1[aff1] = new_f1
                cost1[aff1] = new_c1

                if open_count == 1:
                    best2[aff1] = new_f1
                    cost2[aff1] = new_c1
                else:
                    sub = c[np.ix_(open_idx, aff1)]
                    # Enmascarar new_f1 para encontrar el segundo mejor abierto
                    pos_in_open = np.searchsorted(open_idx, new_f1)
                    sub[pos_in_open, np.arange(aff1.size)] = np.inf
                    min_local = np.argmin(sub, axis=0)
                    new_f2 = open_idx[min_local]
                    new_c2 = sub[min_local, np.arange(aff1.size)]
                    best2[aff1] = new_f2
                    cost2[aff1] = new_c2
                    np.add.at(savings, new_f1, -(new_c2 - new_c1))

            # Clientes que solo perdieron su segunda mejor alternativa
            if aff2.size > 0 and open_count > 1:
                f1_keep = best1[aff2]
                old_c2 = cost2[aff2]
                sub = c[np.ix_(open_idx, aff2)]
                pos_in_open = np.searchsorted(open_idx, f1_keep)
                sub[pos_in_open, np.arange(aff2.size)] = np.inf
                min_local = np.argmin(sub, axis=0)
                new_f2 = open_idx[min_local]
                new_c2 = sub[min_local, np.arange(aff2.size)]
                best2[aff2] = new_f2
                cost2[aff2] = new_c2
                np.add.at(savings, f1_keep, -(new_c2 - old_c2))

            # Línea 12: L <- sort(L)
            if candidates.size > 1:
                candidates = candidates[np.argsort(-savings[candidates], kind="mergesort")]

    return build_solution_from_open(inst, open_mask)
