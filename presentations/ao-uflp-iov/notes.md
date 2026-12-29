# Notas técnicas de la replicación (`ao-uflp-iov`)

Decisiones de diseño y detalles encontrados al implementar Martins et al. (*Networks*):

1. **Errata menor en la Ecuación (3) del paper (pág. 6):**
   El artículo escribe $x_{ij} \le y_j \; \forall i \in F, \forall j \in C$, pero el índice de la instalación es $i$, por lo que la restricción correcta es $x_{ij} \le y_i$ (implementada así en `src/uflp/exact_milp.py` y validada en `UFLPSolution.validate`).

2. **Signo de las funciones logísticas de coste QoS (Sección 4, pág. 7):**
   El texto especifica explícitamente que $g_1(S_j^{\min}) \approx 1$ y $g_2(t_j^{\max}) \approx 1$, es decir, el **coste** crece cuando el *throughput* baja por debajo del mínimo y cuando el retardo sube por encima del máximo. Por ello $g_1$ usa pendiente positiva en el denominador (`1 / (1 + exp(+alpha_1 * (S_ij - S_bar)))`) y $g_2$ pendiente negativa (`1 / (1 + exp(-alpha_2 * (t_ij - t_bar)))`), garantizando monotonicidad decreciente en *throughput* y creciente en retardo.

3. **Actualización incremental de ahorros (Pseudocode 1):**
   Manteniendo para cada cliente $j$ su mejor instalación abierta (`best1`, `cost1`) y su segunda mejor (`best2`, `cost2`), el ahorro exacto de cerrar cualquier instalación abierta $f$ es:
   $$\text{saving}(f) = f_f - \sum_{j : \text{best1}[j] = f} (\text{cost2}[j] - \text{cost1}[j])$$
   Al cerrar $f$, solo hay que recalcular `best2` para los clientes afectados (`best1[j] == f` o `best2[j] == f`) y actualizar en $O(1)$ el ahorro de sus instalaciones asignadas. Esto coincide exactamente con la observación de los autores en la Sección 5.1 (*"only a subset of affected customers should be re-allocated"*) y permite bajar de `0.28 s` en 3000 nodos con Numba.

4. **Dataset MED (`500-10` .. `3000-1000`):**
   El servidor histórico de UflLib (`resources.mpi-inf.mpg.de`) devuelve `403 Forbidden`. Se generan de forma determinista las 18 instancias MED siguiendo exactamente Barahona & Chudak (2005) ($n$ puntos uniformes en $[0, 10000]^2$, distancias euclídeas y $f_i = 10000\sqrt{n} / \text{sufijo}$). Los costes totales y las mejoras relativas AO vs Greedy coinciden en orden de magnitud y comportamiento con la Tabla 2 del paper (`1,238,266` vs `1,236,828` de media). Si en el futuro se obtienen los ficheros originales de UflLib, basta con copiarlos en `data/<nombre>.txt` y `load_med_instance` los leerá automáticamente.

5. **Simulación del paralelismo (Sección 6.1):**
   Tal como explican los autores, los 129 hilos (1 determinista + 128 BR) se ejecutan con semillas independientes y se reporta el tiempo del hilo más lento como *wall-clock time* equivalente en una máquina paralela.

6. **Mejora algorítmica ágil: `AO + Elite LS` (Top-8 con `Add / Drop / 1-Swap`):**
   - La heurística de cierre del paper no puede deshacer un cierre temprano subóptimo. Sin embargo, aplicar búsqueda local a los 129 hilos encarece el tiempo un `+39.7 %` (`2.082 s` → `2.908 s`), lo que choca con el objetivo de máxima rapidez de *Agile Optimization*.
   - Al aplicar `Add / Drop / 1-Swap` en paralelo **solo sobre las Top-8 mejores soluciones** construidas, el sobrecoste cae a **`+5.6 %`** (`2.082 s` → `2.198 s`) mientras retiene **~83 % de toda la ganancia de calidad** (`-0.98 %` vs Greedy frente a `-0.68 %` del paper y `-1.04 %` del Full LS), mejorando al paper en **17/18 instancias**.
   - *Nota de implementación:* los 129 hilos se ejecutan en paralelo real sin GIL mediante `@nb.njit(parallel=True)` + `nb.prange` (es la implementación paralela real de la arquitectura del paper, no una mejora algorítmica adicional).
