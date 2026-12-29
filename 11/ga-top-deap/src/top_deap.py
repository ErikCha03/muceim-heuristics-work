"""DEAP Elitist Genetic Algorithm for the Team Orienteering Problem (TOP).

Addresses the Slide 51 extension of 13 Genetic Algorithms II using strictly course techniques:
- Baseline: Pure DEAP permutation GA (cxOrdered, mutShuffleIndexes, ea_simple_with_elitism).
- Proposed Enhancement (slides 04, 03a, 06e, 13): BR-PJS population seeding (15% of initial
  population built via geometric Parallel Juan Savings) + elite polishing with TOPLocalSearch
  (2-opt, unvisited insertion, 1-for-1 swap).
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import numpy as np
from deap import base, creator, tools

from shared.algorithms.ga.elitism import ea_simple_with_elitism
from shared.algorithms.top.local_search import TOPLocalSearch
from shared.algorithms.top.models import TOPInstance, TOPRoute, TOPSolution
from shared.algorithms.top.pjs import ParallelJuanSavingsSolver
from shared.core.randomization import GeometricSampler
from shared.core.results import SolveResult


def _ensure_deap_top_types() -> None:
    if not hasattr(creator, "FitnessMaxTOP"):
        creator.create("FitnessMaxTOP", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "IndividualTOP"):
        creator.create("IndividualTOP", list, fitness=creator.FitnessMaxTOP)


def decode_top_permutation(
    instance: TOPInstance,
    reachable: list[int],
    perm: list[int],
) -> TOPSolution:
    """Decode a giant-tour permutation of reachable customers into up to m feasible routes."""
    dm = instance.dist_matrix
    s, e = instance.start_depot, instance.end_depot
    tmax = instance.tmax
    m = instance.fleet_size

    routes: list[list[int]] = [[] for _ in range(m)]
    route_costs: list[float] = [0.0 for _ in range(m)]

    for gene in perm:
        cust = reachable[gene]
        best_r = -1
        best_new_cost = tmax + 1.0
        best_delta = float("inf")

        for r_idx in range(m):
            seq = routes[r_idx]
            if not seq:
                new_cost = float(dm[s, cust] + dm[cust, e])
                delta = new_cost
            else:
                last = seq[-1]
                delta = float(dm[last, cust] + dm[cust, e] - dm[last, e])
                new_cost = route_costs[r_idx] + delta

            if new_cost <= tmax + 1e-9 and delta < best_delta:
                best_delta = delta
                best_new_cost = new_cost
                best_r = r_idx

        if best_r != -1:
            routes[best_r].append(cust)
            route_costs[best_r] = best_new_cost

    built = [TOPRoute.from_customers(instance, seq) for seq in routes if seq]
    built.sort(key=lambda r: (r.reward, -r.cost), reverse=True)
    return TOPSolution(routes=tuple(built))


def _fast_eval_top_perm(
    instance: TOPInstance,
    reachable: list[int],
    perm: list[int],
) -> tuple[float]:
    """Allocation-free fitness evaluation returning (reward - 1e-4 * travel_cost,)."""
    dm = instance.dist_matrix
    rewards = instance.rewards
    s, e = instance.start_depot, instance.end_depot
    tmax = instance.tmax
    m = instance.fleet_size

    tails = [-1] * m
    route_costs = [0.0] * m
    total_reward = 0.0

    for gene in perm:
        cust = reachable[gene]
        best_r = -1
        best_new_cost = 0.0
        best_delta = float("inf")

        for r_idx in range(m):
            last = tails[r_idx]
            if last == -1:
                new_cost = float(dm[s, cust] + dm[cust, e])
                delta = new_cost
            else:
                delta = float(dm[last, cust] + dm[cust, e] - dm[last, e])
                new_cost = route_costs[r_idx] + delta

            if new_cost <= tmax + 1e-9 and delta < best_delta:
                best_delta = delta
                best_new_cost = new_cost
                best_r = r_idx

        if best_r != -1:
            tails[best_r] = cust
            route_costs[best_r] = best_new_cost
            total_reward += float(rewards[cust])

    return (total_reward - 1e-4 * sum(route_costs),)


def _build_br_pjs_seed_permutations(
    instance: TOPInstance,
    reachable: list[int],
    num_seeds: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Generate diverse initial chromosomes from BR-PJS routes (slides 04 & 03a)."""
    if num_seeds <= 0:
        return []
    cust_to_gene = {cust: idx for idx, cust in enumerate(reachable)}
    alphas = (0.3, 0.5, 0.7, 0.9)
    seeds: list[list[int]] = []

    for k in range(num_seeds):
        alpha = alphas[k % len(alphas)]
        pjs_res = ParallelJuanSavingsSolver(
            alpha=alpha,
            sampler=GeometricSampler(beta=0.30),
            iterations=1,
        ).solve(instance, rng=rng)

        # Interleave customers from BR-PJS routes so the min-detour decoder recreates them cleanly
        ordered_genes: list[int] = []
        seen: set[int] = set()
        routes = [list(r.customers) for r in pjs_res.solution.routes]
        max_len = max((len(r) for r in routes), default=0)
        for pos in range(max_len):
            for r in routes:
                if pos < len(r):
                    g = cust_to_gene[r[pos]]
                    if g not in seen:
                        seen.add(g)
                        ordered_genes.append(g)

        remaining = [g for g in range(len(reachable)) if g not in seen]
        rng.shuffle(remaining)
        ordered_genes.extend(remaining)
        seeds.append(ordered_genes)
    return seeds


@dataclass(frozen=True)
class DEAPTOPConfig:
    population_size: int = 200
    max_generations: int = 180
    p_crossover: float = 0.90
    p_mutation: float = 0.25
    indpb: float = 0.05
    tournament_size: int = 3
    hall_of_fame_size: int = 20
    polish_elites_ls: bool = True
    br_pjs_seed_fraction: float = 0.0


@dataclass(frozen=True)
class DEAPTOPSolver:
    """DEAP elitist Genetic Algorithm solver for TOP (pure, LS-polished, and BR-PJS seeded)."""

    config: DEAPTOPConfig = DEAPTOPConfig()
    local_search: TOPLocalSearch = field(default_factory=TOPLocalSearch)

    @property
    def name(self) -> str:
        c = self.config
        if c.br_pjs_seed_fraction > 0 and c.polish_elites_ls:
            tag = "BR-PJS-Seeded-GA-TOP"
        elif c.polish_elites_ls:
            tag = "Memetic-GA-TOP"
        else:
            tag = "GA-TOP-DEAP"
        return f"{tag}(pop={c.population_size}, gen={c.max_generations})"

    def solve(
        self,
        instance: TOPInstance,
        rng: np.random.Generator | None = None,
    ) -> SolveResult[TOPSolution]:
        _ensure_deap_top_types()
        generator = rng if rng is not None else np.random.default_rng(42)
        seed = int(generator.integers(0, 2**31 - 1))
        random.seed(seed)
        np.random.seed(seed)

        cfg = self.config
        dm = instance.dist_matrix
        s, e = instance.start_depot, instance.end_depot
        reachable = [c for c in range(1, e) if dm[s, c] + dm[c, e] <= instance.tmax + 1e-9]
        n_reach = len(reachable)

        if n_reach == 0:
            empty = TOPSolution(routes=())
            return SolveResult(
                algorithm=self.name,
                instance_name=instance.name,
                solution=empty,
                objective=0.0,
                elapsed_ms=0.0,
            )

        if n_reach == 1:
            sol = TOPSolution(routes=(TOPRoute.from_customers(instance, [reachable[0]]),))
            sol.validate(instance)
            return SolveResult(
                algorithm=self.name,
                instance_name=instance.name,
                solution=sol,
                objective=sol.total_reward,
                elapsed_ms=0.0,
            )

        def eval_ind(ind: list[int]) -> tuple[float]:
            return _fast_eval_top_perm(instance, reachable, ind)

        toolbox = base.Toolbox()
        toolbox.register("indices", random.sample, range(n_reach), n_reach)
        toolbox.register("individual", tools.initIterate, creator.IndividualTOP, toolbox.indices)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", eval_ind)
        toolbox.register("select", tools.selTournament, tournsize=cfg.tournament_size)
        toolbox.register("mate", tools.cxOrdered)
        toolbox.register("mutate", tools.mutShuffleIndexes, indpb=cfg.indpb)

        stats = tools.Statistics(lambda ind: ind.fitness.values[0])
        stats.register("max", np.max)
        stats.register("avg", np.mean)
        hof = tools.HallOfFame(cfg.hall_of_fame_size)

        t0 = time.perf_counter()
        pop = toolbox.population(n=cfg.population_size)

        # Optional Enhancement: seed a fraction of initial population with BR-PJS (slides 04 & 03a)
        n_seeded = int(round(cfg.population_size * cfg.br_pjs_seed_fraction))
        seeded_perms = _build_br_pjs_seed_permutations(instance, reachable, n_seeded, generator)
        for idx, perm in enumerate(seeded_perms):
            pop[idx] = creator.IndividualTOP(perm)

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

        best_sol = decode_top_permutation(instance, reachable, list(hof.items[0]))
        if cfg.polish_elites_ls:
            for elite in hof.items[: min(5, len(hof.items))]:
                cand = self.local_search.improve(
                    instance,
                    decode_top_permutation(instance, reachable, list(elite)),
                )
                if cand.total_reward > best_sol.total_reward + 1e-9 or (
                    abs(cand.total_reward - best_sol.total_reward) <= 1e-9
                    and cand.total_cost < best_sol.total_cost
                ):
                    best_sol = cand

        best_sol.validate(instance)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gens = logbook.select("gen")
        maxs = logbook.select("max")
        avgs = logbook.select("avg")
        return SolveResult(
            algorithm=self.name,
            instance_name=instance.name,
            solution=best_sol,
            objective=best_sol.total_reward,
            elapsed_ms=elapsed_ms,
            history=tuple((int(g), float(m)) for g, m in zip(gens, maxs, strict=True)),
            metadata={
                "total_cost": best_sol.total_cost,
                "num_routes": len(best_sol.routes),
                "avg_history": [(int(g), float(a)) for g, a in zip(gens, avgs, strict=True)],
            },
        )
