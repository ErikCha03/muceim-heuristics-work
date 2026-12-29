"""Modelado UFLP-IoV (Sección 4 y Tabla 1 de Martins et al.).

Traduce un escenario urbano de vehículos y Roadside Units (RSUs) en una instancia UFLP:
- Coste de apertura f_i = E_i (consumo energético ON/OFF de la RSU i).
- Coste de asignación c_ij = gamma * Q_ij + E_i^oh, donde:
    Q_ij = w1 * g1(S_ij) + w2 * g2(t_ij) in [0, 1]
  combina satisfacción de throughput S_ij y retardo t_ij mediante funciones logísticas.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from ..uflp_objects import UFLPInstance


@dataclass(frozen=True)
class IoVParams:
    """Parámetros del escenario IoV tomados de la Tabla 1 del paper."""

    s_bar: float = 10.0          # Throughput objetivo [Mb/s]
    t_bar: float = 0.5           # Retardo objetivo [s]
    s_min: float = 0.5           # Throughput mínimo garantizado [Mb/s]
    t_max: float = 10.0          # Retardo máximo garantizado [s]
    alpha_1: float = 0.8         # Pendiente logística throughput (escala Mb/s)
    alpha_2: float = 1.5         # Pendiente logística retardo (escala s)
    w_1: float = 0.5             # Peso throughput
    w_2: float = 0.5             # Peso retardo
    e_oh: float = 0.13           # Overhead energético de enlace [W*s]
    e_open: float = 2.5          # Coste energético de apertura ON/OFF de RSU E_i


def qos_cost_matrix(
    throughput: np.ndarray,
    delay: np.ndarray,
    params: IoVParams,
) -> np.ndarray:
    """Calcula la matriz Q_ij in [0, 1] según las funciones logísticas de la Sección 4.

    El coste se aproxima a 1 cuando S_ij <= S_min o t_ij >= t_max, y tiende a 0
    cuando el enlace supera cómodamente el throughput objetivo y mantiene bajo retardo.
    """
    # g1: menor throughput -> mayor coste (satisface g1(s_min) ~ 1)
    g1 = 1.0 / (1.0 + np.exp(params.alpha_1 * (throughput - params.s_bar)))
    # g2: mayor retardo -> mayor coste (satisface g2(t_max) ~ 1)
    g2 = 1.0 / (1.0 + np.exp(-params.alpha_2 * (delay - params.t_bar)))

    q_ij = params.w_1 * g1 + params.w_2 * g2

    # Restricciones de nivel mínimo garantizado (Sección 4, pág. 7)
    violated = (throughput < params.s_min) | (delay > params.t_max)
    q_ij = np.where(violated, 1.0, q_ij)
    return np.clip(q_ij, 0.0, 1.0)


def build_iov_instance(
    gamma: float,
    n_cars: int = 50,
    grid_side: int = 4,
    params: IoVParams | None = None,
    seed: int = 42,
) -> UFLPInstance:
    """Construye la instancia IoV de la Sección 6.2 (50 coches y 16 RSUs en [0, 1]^2).

    Las RSUs se colocan en una malla regular en [0, 1]^2 y los vehículos de forma
    uniforme. El throughput decrece y el retardo crece con la distancia euclídea
    RSU-vehículo, reproduciendo el efecto de propagación inalámbrica descrito en la Sec. 4.
    """
    p = params or IoVParams()
    rng = np.random.default_rng(seed)

    # Malla regular de RSUs en [0, 1]^2
    axis = np.linspace(0.0, 1.0, grid_side)
    gx, gy = np.meshgrid(axis, axis)
    rsu_coords = np.column_stack([gx.ravel(), gy.ravel()])

    # Vehículos circulando en el área urbana [0, 1]^2
    car_coords = rng.uniform(0.0, 1.0, size=(n_cars, 2))

    # Distancias RSU (m) x Vehículos (n)
    dist = cdist(rsu_coords, car_coords, metric="euclidean")

    # Modelo físico simplificado dependiente de la distancia (Sec. 4):
    # - A distancia 0: throughput ~ 20 Mb/s, retardo ~ 0.05 s
    # - Al alejarse: throughput decae por path-loss y el retardo crece
    throughput = 20.0 / (1.0 + (dist / 0.25) ** 2)
    delay = 0.05 + 4.5 * (dist ** 2)

    q_ij = qos_cost_matrix(throughput, delay, p)
    assignment_costs = gamma * q_ij + p.e_oh
    opening_costs = np.full(rsu_coords.shape[0], p.e_open, dtype=np.float64)

    return UFLPInstance(
        name=f"iov-{n_cars}cars-{rsu_coords.shape[0]}rsus-g{int(gamma)}",
        opening_costs=opening_costs,
        assignment_costs=assignment_costs,
        facility_coords=rsu_coords,
        customer_coords=car_coords,
    )
