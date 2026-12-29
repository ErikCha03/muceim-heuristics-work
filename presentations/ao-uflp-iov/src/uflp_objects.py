"""Modelos inmutables de instancia y solución para el UFLP / UFLP-IoV (Secciones 3 y 4)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UFLPInstance:
    """Instancia del Uncapacitated Facility Location Problem (G = (F, C, E)).

    Attributes:
        name: Identificador de la instancia (p. ej. '500-10' o 'iov-50-16-g10').
        opening_costs: Vector f_i de costes de apertura / energía ON-OFF, forma (m,).
        assignment_costs: Matriz c_ij de costes de asignación, forma (m, n).
        facility_coords: Coordenadas opcionales de las instalaciones (RSUs), forma (m, 2).
        customer_coords: Coordenadas opcionales de los clientes (vehículos), forma (n, 2).
    """

    name: str
    opening_costs: np.ndarray
    assignment_costs: np.ndarray
    facility_coords: np.ndarray | None = None
    customer_coords: np.ndarray | None = None

    @property
    def n_facilities(self) -> int:
        return int(self.opening_costs.shape[0])

    @property
    def n_customers(self) -> int:
        return int(self.assignment_costs.shape[1])


@dataclass(frozen=True)
class UFLPSolution:
    """Solución factible del UFLP con instalaciones abiertas y asignación por cliente."""

    open_facilities: tuple[int, ...]
    assignments: np.ndarray
    opening_cost: float
    assignment_cost: float
    total_cost: float

    def validate(self, inst: UFLPInstance, tol: float = 1e-6) -> None:
        """Comprueba las restricciones (2)-(5) y recalcula la función objetivo (1)."""
        if not self.open_facilities:
            raise ValueError("Debe haber al menos una instalación abierta.")

        open_set = set(self.open_facilities)
        if len(open_set) != len(self.open_facilities):
            raise ValueError("Existen instalaciones repetidas en open_facilities.")

        for i in open_set:
            if i < 0 or i >= inst.n_facilities:
                raise ValueError(f"Índice de instalación fuera de rango: {i}")

        if self.assignments.shape != (inst.n_customers,):
            raise ValueError(
                f"assignments tiene forma {self.assignments.shape}, esperada ({inst.n_customers},)"
            )

        # Restricción (3): todo cliente debe estar asignado a una instalación abierta
        assigned_facilities = set(int(x) for x in np.unique(self.assignments))
        if not assigned_facilities.issubset(open_set):
            closed_used = assigned_facilities - open_set
            raise ValueError(f"Clientes asignados a instalaciones cerradas: {closed_used}")

        # Recálculo exacto de la función objetivo (1)
        expected_open = float(np.sum(inst.opening_costs[list(self.open_facilities)]))
        expected_assign = float(
            np.sum(inst.assignment_costs[self.assignments, np.arange(inst.n_customers)])
        )
        expected_total = expected_open + expected_assign

        if abs(expected_open - self.opening_cost) > tol * max(1.0, abs(expected_open)):
            raise ValueError(
                f"opening_cost inconsistente: {self.opening_cost} vs {expected_open}"
            )
        if abs(expected_assign - self.assignment_cost) > tol * max(1.0, abs(expected_assign)):
            raise ValueError(
                f"assignment_cost inconsistente: {self.assignment_cost} vs {expected_assign}"
            )
        if abs(expected_total - self.total_cost) > tol * max(1.0, abs(expected_total)):
            raise ValueError(
                f"total_cost inconsistente: {self.total_cost} vs {expected_total}"
            )


def build_solution_from_open(inst: UFLPInstance, open_mask: np.ndarray) -> UFLPSolution:
    """Construye la asignación óptima de clientes dado un conjunto de instalaciones abiertas."""
    open_idx = np.flatnonzero(open_mask)
    if open_idx.size == 0:
        raise ValueError("No se puede construir solución sin instalaciones abiertas.")

    sub_costs = inst.assignment_costs[open_idx, :]
    best_local = np.argmin(sub_costs, axis=0)
    assignments = open_idx[best_local]

    opening_cost = float(np.sum(inst.opening_costs[open_idx]))
    assignment_cost = float(
        np.sum(inst.assignment_costs[assignments, np.arange(inst.n_customers)])
    )
    return UFLPSolution(
        open_facilities=tuple(int(i) for i in open_idx),
        assignments=assignments,
        opening_cost=opening_cost,
        assignment_cost=assignment_cost,
        total_cost=opening_cost + assignment_cost,
    )
