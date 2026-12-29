"""Optional Activity 27 extension: Capacitated VRP (CVRP) using DEAP + Lagrange Penalty.

Strictly aligned with 13 Genetic Algorithms II (Slides 30-41 & Slide 55):
- Baseline (Slide 55): Separator-token permutation chromosome compatible with DEAP's
  ``cxOrdered`` and ``mutShuffleIndexes``, enforcing vehicle capacity Q as a soft
  constraint via a Lagrange multiplier penalty lambda * sum_k max(0, load(R_k) - Q).
- Proposed Enhancement (slides 03a, 06e, 13 Slide 49 & 55): BR-CWS warm-start seeding
  (15% of generation 0), capacity-feasible repair (splitting any remaining overloaded
  route), and open-path intra-route 2-opt polishing on the Hall-of-Fame elites.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np
from deap import base, creator, tools

from shared.algorithms.ga.elitism import ea_simple_with_elitism
from shared.algorithms.vrp.models import CVRPInstance, CVRPSolution, Route
from shared.algorithms.vrp.savings import ClarkeWrightSolver
from shared.core.randomization import GeometricSampler
from shared.core.results import SolveResult


def _ensure_deap_cvrp_types() -> None:
    if not hasattr(creator, "FitnessMinCVRP"):
        creator.create("FitnessMinCVRP", base.Fitness, weights=(-1.0,))
    if not hasattr(creator, "IndividualCVRP"):
        creator.create("IndividualCVRP", list, fitness=creator.FitnessMinCVRP)


def decode_separator_cvrp(
    chrom: list[int],
    n_customers: int,
) -> list[list[int]]:
    """Decode separator-encoded DEAP chromosome into customer routes (IDs 1..n_customers).

    Genes in [0, n_customers - 1] map to customer ID (gene + 1); genes >= n_customers
    act as virtual route separators, matching 13 Genetic Algorithms II Slides 30-41.
    """
    routes: list[list[int]] = []
    curr: list[int] = []
    for gene in chrom:
        if gene >= n_customers:
            if curr:
                routes.append(curr)
                curr = []
        else:
            curr.append(gene + 1)
    if curr:
        routes.append(curr)
    return routes


def evaluate_lagrange_cvrp(
    instance: CVRPInstance,
    chrom: list[int],
    lagrange_lambda: float,
) -> tuple[float, float, float]:
    """Compute (penalized_fitness, total_distance, total_capacity_excess) per Slide 55."""
    n_cust = instance.num_customers
    dm = instance.dist_matrix
    demands = instance.demands
    cap = float(instance.capacity)

    total_dist = 0.0
    total_excess = 0.0
    load = 0.0
    prev = 0

    for gene in chrom:
        if gene >= n_cust:
            if prev != 0:
                total_dist += float(dm[prev, 0])
                if load > cap:
                    total_excess += load - cap
                prev = 0
                load = 0.0
        else:
            cust = gene + 1
            total_dist += float(dm[prev, cust])
            load += float(demands[cust])
            prev = cust

    if prev != 0:
        total_dist += float(dm[prev, 0])
        if load > cap:
            total_excess += load - cap

    return total_dist + lagrange_lambda * total_excess, total_dist, total_excess


def repair_overloaded_routes(instance: CVRPInstance, raw_routes: list[list[int]]) -> list[list[int]]:
    """Split any route exceeding vehicle capacity Q into capacity-feasible sub-routes (Slide 49)."""
    demands = instance.demands
    cap = float(instance.capacity)
    feasible: list[list[int]] = []
    for route in raw_routes:
        curr: list[int] = []
        load = 0.0
        for c in route:
            d = float(demands[c])
            if curr and load + d > cap + 1e-9:
                feasible.append(curr)
                curr = [c]
                load = d
            else:
                curr.append(c)
                load += d
        if curr:
            feasible.append(curr)
    return feasible


def _two_opt_cvrp_route(instance: CVRPInstance, customers: list[int]) -> list[int]:
    """First-improvement intra-route 2-opt preserving depot 0 at both ends."""
    n = len(customers)
    if n < 2:
        return list(customers)
    dm = instance.dist_matrix
    seq = list(customers)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a = 0 if i == 0 else seq[i - 1]
            b = seq[i]
            for j in range(i + 1, n):
                c = seq[j]
                d = 0 if j == n - 1 else seq[j + 1]
                if (dm[a, c] + dm[b, d]) - (dm[a, b] + dm[c, d]) < -1e-9:
                    seq[i : j + 1] = reversed(seq[i : j + 1])
                    improved = True
                    break
            if improved:
                break
    return seq


def _encode_cvrp_solution_as_separators(
    solution: CVRPSolution,
    n_customers: int,
    num_separators: int,
) -> list[int]:
    """Encode a feasible CVRPSolution into a separator-token permutation of length n_cust + num_sep."""
    chrom: list[int] = []
    sep_id = n_customers
    for idx, route in enumerate(solution.routes):
        for cust in route.customers:
            chrom.append(cust - 1)
        if idx < len(solution.routes) - 1 and sep_id < n_customers + num_separators:
            chrom.append(sep_id)
            sep_id += 1
    while sep_id < n_customers + num_separators:
        chrom.append(sep_id)
        sep_id += 1
    return chrom


@dataclass(frozen=True)
class DEAPCVRPConfig:
    population_size: int = 260
    max_generations: int = 280
    p_crossover: float = 0.90
    p_mutation: float = 0.25
    indpb: float = 0.04
    tournament_size: int = 3
    hall_of_fame_size: int = 26
    lagrange_lambda: float = 120.0
    extra_vehicles: int = 2
    br_cws_seed_fraction: float = 0.0
    polish_two_opt: bool = True


@dataclass(frozen=True)
class DEAPCVRPSolver:
    """DEAP elitist GA for CVRP using separator chromosomes + Lagrange capacity penalty (Slide 55)."""

    config: DEAPCVRPConfig = DEAPCVRPConfig()

    @property
    def name(self) -> str:
        c = self.config
        tag = "DEAP-CVRP-Lagrange+Seed+2opt" if c.br_cws_seed_fraction > 0 else "DEAP-CVRP-Lagrange"
        return f"{tag}(pop={c.population_size}, gen={c.max_generations})"

    def solve(
        self,
        instance: CVRPInstance,
        rng: np.random.Generator | None = None,
    ) -> SolveResult[CVRPSolution]:
        _ensure_deap_cvrp_types()
        generator = rng if rng is not None else np.random.default_rng(42)
        seed = int(generator.integers(0, 2**31 - 1))
        random.seed(seed)
        np.random.seed(seed)

        cfg = self.config
        n_cust = instance.num_customers
        min_fleet = max(1, int(math.ceil(float(np.sum(instance.demands[1:])) / float(instance.capacity))))
        num_vehicles = min_fleet + cfg.extra_vehicles
        num_separators = num_vehicles - 1
        chrom_len = n_cust + num_separators

        def eval_ind(ind: list[int]) -> tuple[float]:
            pen_fit, _, _ = evaluate_lagrange_cvrp(instance, ind, cfg.lagrange_lambda)
            return (pen_fit,)

        toolbox = base.Toolbox()
        toolbox.register("indices", random.sample, range(chrom_len), chrom_len)
        toolbox.register("individual", tools.initIterate, creator.IndividualCVRP, toolbox.indices)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", eval_ind)
        toolbox.register("select", tools.selTournament, tournsize=cfg.tournament_size)
        toolbox.register("mate", tools.cxOrdered)
        toolbox.register("mutate", tools.mutShuffleIndexes, indpb=cfg.indpb)

        stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        stats.register("min", np.min)
        stats.register("avg", np.mean)
        hof = tools.HallOfFame(cfg.hall_of_fame_size)

        t0 = time.perf_counter()
        pop = toolbox.population(n=cfg.population_size)

        # Proposed enhancement: seed fraction of gen 0 with BR-CWS solutions (slides 03a + 13)
        n_seeded = int(round(cfg.population_size * cfg.br_cws_seed_fraction))
        if n_seeded > 0:
            br_solver = ClarkeWrightSolver(sampler=GeometricSampler(beta=0.30), iterations=1)
            for idx in range(n_seeded):
                br_sol = br_solver.solve(instance, rng=generator).solution
                if br_sol.num_routes <= num_vehicles:
                    encoded = _encode_cvrp_solution_as_separators(br_sol, n_cust, num_separators)
                    if len(encoded) == chrom_len:
                        pop[idx] = creator.IndividualCVRP(encoded)

        _, logbook = ea_simple_with_elitism(
            pop,
            toolbox,
            cxpb=cfg.p_crossover,
            mutpb=cfg.p_mutation,
            ngen=cfg.max_generations,
            stats=stats,
            halloffame=hof,
            verbose=False,
        )

        # Measure raw Lagrange feasibility of the best evolved chromosome before any repair
        _, _, raw_excess = evaluate_lagrange_cvrp(instance, list(hof.items[0]), cfg.lagrange_lambda)

        # Materialize best strictly feasible CVRPSolution from top Hall-of-Fame elites
        best_sol: CVRPSolution | None = None
        for elite in hof.items[: min(5, len(hof.items))]:
            raw_routes = decode_separator_cvrp(list(elite), n_cust)
            feas_routes = repair_overloaded_routes(instance, raw_routes)
            if cfg.polish_two_opt:
                feas_routes = [_two_opt_cvrp_route(instance, r) for r in feas_routes]
            cand = CVRPSolution(routes=tuple(Route.from_customers(instance, r) for r in feas_routes))
            if best_sol is None or cand.total_cost < best_sol.total_cost - 1e-9:
                best_sol = cand

        assert best_sol is not None
        best_sol.validate(instance)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gens = logbook.select("gen")
        mins = logbook.select("min")
        return SolveResult(
            algorithm=self.name,
            instance_name=instance.name,
            solution=best_sol,
            objective=best_sol.total_cost,
            elapsed_ms=elapsed_ms,
            history=tuple((int(g), float(m)) for g, m in zip(gens, mins, strict=True)),
            metadata={
                "num_routes": len(best_sol.routes),
                "raw_lagrange_excess": round(raw_excess, 2),
                "raw_feasible": raw_excess <= 1e-9,
            },
        )
