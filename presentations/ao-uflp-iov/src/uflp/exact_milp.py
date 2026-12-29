"""Solver exacto MILP para el UFLP (Ecuaciones 1-5) usando SciPy HiGHS.

Permite obtener soluciones óptimas garantizadas en instancias pequeñas/medianas
(p. ej. el escenario IoV de 50 vehículos y 16 RSUs de la Figura 4) sin depender de
una licencia comercial de Gurobi.
"""

import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from ..uflp_objects import UFLPInstance, UFLPSolution, build_solution_from_open


def solve_exact_milp(inst: UFLPInstance) -> tuple[UFLPSolution, float]:
    """Resuelve el modelo MIP (1)-(5) exactamente con HiGHS y devuelve (solución, tiempo_s)."""
    m, n = inst.n_facilities, inst.n_customers
    n_vars = m + m * n  # [y_0..y_{m-1}, x_{0,0}..x_{m-1,n-1}]

    t0 = time.perf_counter()

    # Función objetivo (1): sum f_i y_i + sum c_ij x_ij
    c_obj = np.concatenate([inst.opening_costs, inst.assignment_costs.ravel()])

    # Restricción (2): sum_i x_ij = 1 para cada cliente j (n filas)
    # Restricción (3): x_ij - y_i <= 0 para cada (i, j) (m * n filas)
    n_rows = n + m * n
    A = lil_matrix((n_rows, n_vars), dtype=np.float64)
    lb = np.empty(n_rows, dtype=np.float64)
    ub = np.empty(n_rows, dtype=np.float64)

    for j in range(n):
        for i in range(m):
            A[j, m + i * n + j] = 1.0
        lb[j] = 1.0
        ub[j] = 1.0

    row = n
    for i in range(m):
        for j in range(n):
            A[row, i] = -1.0
            A[row, m + i * n + j] = 1.0
            lb[row] = -np.inf
            ub[row] = 0.0
            row += 1

    integrality = np.ones(n_vars, dtype=np.int8)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))
    constraints = LinearConstraint(A.tocsc(), lb=lb, ub=ub)

    res = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=constraints)
    elapsed = time.perf_counter() - t0

    if not res.success or res.x is None:
        raise RuntimeError(f"HiGHS no encontró solución óptima para {inst.name}: {res.message}")

    y_sol = res.x[:m] > 0.5
    sol = build_solution_from_open(inst, y_sol)
    return sol, elapsed
