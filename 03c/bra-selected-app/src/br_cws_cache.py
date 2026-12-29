"""Full SR-GCWS-CS algorithm for CVRP (Juan et al. 2010, 2011; slides 03b / 03c).

Implements all three pillars of the published SR-GCWS-CS paper:
1. Biased-Randomized Clarke & Wright Savings (geometric distribution).
2. Route Cache (frozenset-indexed memory + open-path intra-route 2-opt).
3. Geometric Splitting (polar angular decomposition into sectors around the depot,
   solving sub-instances via BR-CWS and merging routes through the shared RouteCache).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from shared.algorithms.vrp.models import CVRPInstance, CVRPSolution, Route
from shared.algorithms.vrp.savings import ClarkeWrightSolver, _try_merge_routes, build_savings_list
from shared.core.interfaces import BiasedSampler
from shared.core.randomization import GeometricSampler
from shared.core.results import SolveResult


def improve_route_two_opt(instance: CVRPInstance, customers: tuple[int, ...]) -> Route:
    """Apply fast intra-route 2-opt local search (open path from depot 0 to depot 0)."""
    seq = list(customers)
    k = len(seq)
    if k < 3:
        return Route.from_customers(instance, seq)

    dm = instance.dist_matrix
    improved = True
    while improved:
        improved = False
        for i in range(k - 1):
            prev_node = 0 if i == 0 else seq[i - 1]
            for j in range(i + 1, k):
                next_node = 0 if j == k - 1 else seq[j + 1]
                old_len = float(dm[prev_node, seq[i]] + dm[seq[j], next_node])
                new_len = float(dm[prev_node, seq[j]] + dm[seq[i], next_node])
                if new_len < old_len - 1e-9:
                    seq[i : j + 1] = reversed(seq[i : j + 1])
                    improved = True
                    break
            if improved:
                break
    return Route.from_customers(instance, seq)


@dataclass
class RouteCache:
    """Hash-table cache remembering the best known ordering for each customer subset."""

    _best_by_set: dict[frozenset[int], Route] = field(default_factory=dict)
    hits: int = 0
    updates: int = 0

    def lookup_or_refine(self, instance: CVRPInstance, route: Route) -> Route:
        key = frozenset(route.customers)
        cached = self._best_by_set.get(key)
        if cached is not None:
            self.hits += 1
            if route.cost < cached.cost - 1e-9:
                refined = improve_route_two_opt(instance, route.customers)
                if refined.cost < cached.cost - 1e-9:
                    self._best_by_set[key] = refined
                    self.updates += 1
                    return refined
            return cached

        refined = improve_route_two_opt(instance, route.customers)
        self._best_by_set[key] = refined
        self.updates += 1
        return refined


def geometric_split_sectors(
    instance: CVRPInstance,
    num_sectors: int,
    angle_offset: float,
) -> list[list[int]]:
    """Partition customers into ``num_sectors`` polar sectors radiating from depot 0 (slides 03b)."""
    coords = instance.coords
    x0, y0 = float(coords[0, 0]), float(coords[0, 1])
    two_pi = 2.0 * math.pi
    sector_width = two_pi / num_sectors

    sectors: list[list[int]] = [[] for _ in range(num_sectors)]
    for c in range(1, instance.dimension):
        ang = math.atan2(float(coords[c, 1]) - y0, float(coords[c, 0]) - x0)
        shifted = (ang - angle_offset) % two_pi
        sec_idx = min(num_sectors - 1, int(shifted // sector_width))
        sectors[sec_idx].append(c)
    return [sec for sec in sectors if sec]


def _construct_sector_br_cws(
    instance: CVRPInstance,
    customers: list[int],
    sampler: BiasedSampler,
    rng: np.random.Generator,
) -> list[Route]:
    """Run biased-randomized parallel CWS restricted to a single geometric sector."""
    dm = instance.dist_matrix
    routes: dict[int, list[int]] = {c: [c] for c in customers}
    demands: dict[int, float] = {c: float(instance.demands[c]) for c in customers}
    cust_to_route: dict[int, int] = {c: c for c in customers}

    sub_savings: list[tuple[float, int, int]] = []
    for idx_i, i in enumerate(customers):
        for j in customers[idx_i + 1 :]:
            val = float(dm[0, i] + dm[0, j] - dm[i, j])
            if val > 0.0:
                sub_savings.append((val, i, j))
    sub_savings.sort(key=lambda item: item[0], reverse=True)

    while sub_savings:
        pick = sampler.sample_index(len(sub_savings), rng)
        _, i, j = sub_savings.pop(pick)
        _try_merge_routes(routes, demands, cust_to_route, i, j, instance.capacity)

    return [Route.from_customers(instance, seq) for seq in routes.values()]


@dataclass(frozen=True)
class CachedBRCWSSolver:
    """SR-GCWS-CS implementation (Juan et al. 2010, 2011; slides 03b / 03c).

    When ``use_splitting=False``, runs SR-GCWS-C (BR-CWS + RouteCache + 2-opt).
    When ``use_splitting=True``, activates Pillar 3 (Geometric Splitting into polar
    sectors centered at the depot) interleaved with global cached BR-CWS iterations.
    """

    sampler: BiasedSampler = field(default_factory=lambda: GeometricSampler(beta=0.25))
    iterations: int = 500
    use_splitting: bool = True
    split_interval: int = 4
    split_sectors: tuple[int, ...] = (2, 4)

    @property
    def name(self) -> str:
        tag = "SR-GCWS-CS" if self.use_splitting else "SR-GCWS-C"
        return f"{tag}({self.sampler.name}, n={self.iterations})"

    def solve(
        self,
        instance: CVRPInstance,
        rng: np.random.Generator | None = None,
    ) -> SolveResult[CVRPSolution]:
        generator = rng if rng is not None else np.random.default_rng(42)
        t0 = time.perf_counter()

        base_savings = build_savings_list(instance)
        constructor = ClarkeWrightSolver(sampler=self.sampler, iterations=1)
        cache = RouteCache()

        best_sol: CVRPSolution | None = None
        best_cost = float("inf")
        history: list[tuple[int, float]] = []
        split_improvements = 0

        for it in range(1, self.iterations + 1):
            is_split_iter = self.use_splitting and (it % self.split_interval == 0)
            if is_split_iter:
                k_sec = int(self.split_sectors[int(generator.integers(0, len(self.split_sectors)))])
                offset = float(generator.random()) * 2.0 * math.pi
                sectors = geometric_split_sectors(instance, k_sec, offset)
                raw_routes: list[Route] = []
                for sec in sectors:
                    raw_routes.extend(_construct_sector_br_cws(instance, sec, self.sampler, generator))
                refined_routes = tuple(cache.lookup_or_refine(instance, r) for r in raw_routes)
            else:
                raw_sol = constructor._construct_once(instance, base_savings, generator)
                refined_routes = tuple(cache.lookup_or_refine(instance, r) for r in raw_sol.routes)

            sol = CVRPSolution(routes=refined_routes)
            if sol.total_cost < best_cost - 1e-9:
                best_cost = sol.total_cost
                best_sol = sol
                history.append((it, best_cost))
                if is_split_iter:
                    split_improvements += 1

        if history and history[-1][0] != self.iterations:
            history.append((self.iterations, best_cost))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert best_sol is not None
        best_sol.validate(instance)
        return SolveResult(
            algorithm=self.name,
            instance_name=instance.name,
            solution=best_sol,
            objective=best_sol.total_cost,
            elapsed_ms=elapsed_ms,
            history=tuple(history),
            metadata={
                "num_routes": best_sol.num_routes,
                "cache_hits": cache.hits,
                "cache_unique_subsets": len(cache._best_by_set),
                "split_improvements": split_improvements,
            },
        )
