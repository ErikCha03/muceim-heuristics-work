"""Instancias MED (Ahn et al., 1988; Barahona & Chudak, 2005) y valores de la Tabla 2 del paper.

El servidor original de UflLib (MPI-INF) actualmente devuelve 403 Forbidden.
Por ello este módulo:
1. Soporta lectura directa de ficheros de texto en formato MED / UflLib si existen en data/.
2. Genera de forma determinista y reproducible las 18 instancias MED (500 a 3000 nodos,
   sufijos 10, 100 y 1000) siguiendo la especificación exacta de Barahona & Chudak (2005):
   - n puntos uniformes en [0, 10000]^2 (cada punto es simultáneamente cliente e instalación).
   - c_ij = distancia euclídea entre i y j.
   - f_i = 10000 * sqrt(n) / sufijo (a mayor sufijo, menor coste de apertura).
"""

from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from ..uflp_objects import UFLPInstance

SIZES = (500, 1000, 1500, 2000, 2500, 3000)
SUFFIXES = (10, 100, 1000)
INSTANCES: list[str] = [f"{n}-{s}" for n in SIZES for s in SUFFIXES]

# Valores publicados en la Tabla 2 de Martins et al. (Networks)
PAPER_TABLE2: dict[str, dict[str, float]] = {
    "500-10": {"opt": 798577, "t_gurobi": 15.54, "heur": 816911, "t_heur": 0.06, "ao": 811769, "ao_avg": 825083.54, "t_ao": 0.06, "gap_h": 2.3, "gap_ao": 1.7, "gap_ao_h": -0.6},
    "500-100": {"opt": 326790, "t_gurobi": 12.69, "heur": 334182, "t_heur": 0.01, "ao": 332657, "ao_avg": 334433.03, "t_ao": 0.01, "gap_h": 2.3, "gap_ao": 1.8, "gap_ao_h": -0.5},
    "500-1000": {"opt": 99169, "t_gurobi": 15.12, "heur": 99630, "t_heur": 0.02, "ao": 99512, "ao_avg": 99645.53, "t_ao": 0.02, "gap_h": 0.5, "gap_ao": 0.3, "gap_ao_h": -0.1},
    "1000-10": {"opt": 1434154, "t_gurobi": 516.45, "heur": 1496913, "t_heur": 0.03, "ao": 1476219, "ao_avg": 1496014.28, "t_ao": 0.07, "gap_h": 4.4, "gap_ao": 2.9, "gap_ao_h": -1.4},
    "1000-100": {"opt": 607878, "t_gurobi": 117.60, "heur": 623351, "t_heur": 0.03, "ao": 621723, "ao_avg": 623898.95, "t_ao": 0.05, "gap_h": 2.5, "gap_ao": 2.3, "gap_ao_h": -0.3},
    "1000-1000": {"opt": 220560, "t_gurobi": 84.18, "heur": 225232, "t_heur": 0.03, "ao": 224811, "ao_avg": 225290.53, "t_ao": 0.04, "gap_h": 2.1, "gap_ao": 1.9, "gap_ao_h": -0.2},
    "1500-10": {"opt": 2000801, "t_gurobi": 12109.82, "heur": 2081386, "t_heur": 0.08, "ao": 2065163, "ao_avg": 2092176.60, "t_ao": 0.14, "gap_h": 4.0, "gap_ao": 3.2, "gap_ao_h": -0.8},
    "1500-100": {"opt": 866454, "t_gurobi": 286.26, "heur": 900077, "t_heur": 0.08, "ao": 896471, "ao_avg": 900586.16, "t_ao": 0.10, "gap_h": 3.9, "gap_ao": 3.5, "gap_ao_h": -0.4},
    "1500-1000": {"opt": 334962, "t_gurobi": 211.74, "heur": 344279, "t_heur": 0.07, "ao": 343719, "ao_avg": 344272.48, "t_ao": 0.07, "gap_h": 2.8, "gap_ao": 2.6, "gap_ao_h": -0.2},
    "2000-10": {"opt": 2558118, "t_gurobi": 2407.97, "heur": 2683346, "t_heur": 0.15, "ao": 2655188, "ao_avg": 2687506.16, "t_ao": 0.21, "gap_h": 4.9, "gap_ao": 3.8, "gap_ao_h": -1.0},
    "2000-100": {"opt": 1122748, "t_gurobi": 488.35, "heur": 1166994, "t_heur": 0.14, "ao": 1161132, "ao_avg": 1165985.98, "t_ao": 0.23, "gap_h": 3.9, "gap_ao": 3.4, "gap_ao_h": -0.5},
    "2000-1000": {"opt": 437686, "t_gurobi": 419.54, "heur": 450549, "t_heur": 0.15, "ao": 449843, "ao_avg": 450552.88, "t_ao": 0.22, "gap_h": 2.9, "gap_ao": 2.8, "gap_ao_h": -0.2},
    "2500-10": {"opt": 3099907, "t_gurobi": 240588.51, "heur": 3223279, "t_heur": 0.50, "ao": 3191427, "ao_avg": 3231097.21, "t_ao": 0.50, "gap_h": 4.0, "gap_ao": 3.0, "gap_ao_h": -1.0},
    "2500-100": {"opt": 1347516, "t_gurobi": 1534.58, "heur": 1398526, "t_heur": 0.23, "ao": 1392504, "ao_avg": 1397435.05, "t_ao": 0.48, "gap_h": 3.8, "gap_ao": 3.3, "gap_ao_h": -0.4},
    "2500-1000": {"opt": 534405, "t_gurobi": 758.51, "heur": 547825, "t_heur": 0.46, "ao": 546985, "ao_avg": 548023.74, "t_ao": 0.49, "gap_h": 2.5, "gap_ao": 2.4, "gap_ao_h": -0.2},
    "3000-10": {"opt": 3570766, "t_gurobi": 2960.90, "heur": 3714590, "t_heur": 0.61, "ao": 3684684, "ao_avg": 3736407.78, "t_ao": 0.76, "gap_h": 4.0, "gap_ao": 3.2, "gap_ao_h": -0.8},
    "3000-100": {"opt": 1602154, "t_gurobi": 8873.80, "heur": 1653616, "t_heur": 0.72, "ao": 1649793, "ao_avg": 1654669.25, "t_ao": 0.72, "gap_h": 3.2, "gap_ao": 3.0, "gap_ao_h": -0.2},
    "3000-1000": {"opt": 643463, "t_gurobi": 1692.01, "heur": 660541, "t_heur": 0.69, "ao": 659298, "ao_avg": 660499.33, "t_ao": 0.69, "gap_h": 2.7, "gap_ao": 2.5, "gap_ao_h": -0.2},
}

SQUARE_SCALE = 10000.0


def parse_med_name(name: str) -> tuple[int, int]:
    """Devuelve (n_nodes, suffix) a partir de un nombre tipo '2500-10'."""
    parts = name.split("-")
    if len(parts) != 2:
        raise ValueError(f"Nombre de instancia MED inválido: {name}")
    return int(parts[0]), int(parts[1])


def generate_med_file(name: str, path: Path, base_seed: int = 2021) -> Path:
    """Genera un fichero de coordenadas MED (Barahona & Chudak, 2005) reproducible."""
    n, suffix = parse_med_name(name)
    # Mismas coordenadas para 500-10, 500-100 y 500-1000 (solo cambia el coste de apertura)
    rng = np.random.default_rng(base_seed + n)
    coords = rng.uniform(0.0, SQUARE_SCALE, size=(n, 2))
    opening_cost = SQUARE_SCALE * np.sqrt(n) / suffix

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"MED_COORDS {name}\n")
        f.write(f"{n} {opening_cost:.6f}\n")
        for idx, (x, y) in enumerate(coords):
            f.write(f"{idx} {x:.6f} {y:.6f}\n")
    return path


def load_med_instance(name: str, data_dir: Path) -> UFLPInstance:
    """Carga una instancia MED desde data/<name>.txt (o la genera si no existe).

    Soporta tanto el formato compacto de coordenadas MED_COORDS como el formato
    estándar de matriz completa de UflLib (FILE: ... / m n / idx f_i c_i0 ...).
    """
    path = data_dir / f"{name}.txt"
    if not path.exists():
        generate_med_file(name, path)

    with open(path) as f:
        header = f.readline().strip()
        if header.startswith("MED_COORDS"):
            meta = f.readline().strip().split()
            n = int(meta[0])
            f_val = float(meta[1])
            coords = np.empty((n, 2), dtype=np.float64)
            for row in range(n):
                parts = f.readline().split()
                coords[row, 0] = float(parts[1])
                coords[row, 1] = float(parts[2])
            opening_costs = np.full(n, f_val, dtype=np.float64)
            assignment_costs = cdist(coords, coords, metric="euclidean")
            return UFLPInstance(
                name=name,
                opening_costs=opening_costs,
                assignment_costs=assignment_costs,
                facility_coords=coords,
                customer_coords=coords,
            )

        # Formato estándar UflLib (primera línea "FILE: ...", segunda "m n 0")
        meta = f.readline().strip().split()
        m, n = int(meta[0]), int(meta[1])
        opening_costs = np.empty(m, dtype=np.float64)
        assignment_costs = np.empty((m, n), dtype=np.float64)
        for i in range(m):
            parts = f.readline().split()
            opening_costs[i] = float(parts[1])
            assignment_costs[i, :] = [float(v) for v in parts[2 : 2 + n]]
        return UFLPInstance(
            name=name,
            opening_costs=opening_costs,
            assignment_costs=assignment_costs,
        )
