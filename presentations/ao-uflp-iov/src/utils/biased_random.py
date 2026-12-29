"""Aleatorización sesgada mediante distribución geométrica Geom(beta) (Sección 5.2)."""

import math

import numpy as np


def geometric_index(k: int, beta: float, rng: np.random.Generator) -> int:
    """Devuelve una posición en {0, ..., k - 1} según Geom(beta).

    - beta == 1.0: comportamiento voraz determinista (siempre devuelve 0).
    - beta <= 0.0: comportamiento uniforme aleatorio en {0, ..., k - 1}.
    - 0 < beta < 1: distribución geométrica sesgada hacia los primeros elementos.
    """
    if k <= 1 or beta >= 1.0:
        return 0
    if beta <= 0.0:
        return int(rng.integers(0, k))
    # 1 - u en (0, 1]: evita log(0). El módulo envuelve colas largas a [0, k - 1].
    u = float(rng.random())
    return int(math.log(1.0 - u) / math.log(1.0 - beta)) % k
