"""METHOD 2 - Genetic-algorithm wrapper feature selection (DEAP).

Chromosome  : binary vector, one gene per selection unit (1 = unit kept, 0 = excluded)
Fitness     : inner-CV validation score (F1 by default) - lambda * (selected units / all units)   [TRAINING rows only]
Selection   : tournament | Crossover: uniform or two-point | Mutation: bit flip | Elitism: best individuals copied unchanged
Stopping    : max generations OR no improvement of the best fitness for `patience` generations
Lambda      : fixed, or tuned on a held-out part of the TRAINING fold (never on test data)
"""
from __future__ import annotations

import random
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from deap import base, creator, tools
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

from src.base_models.registry import BASE_SPECS, build_pipeline
from src.feature_selection.evaluator import METRICS, UnitEvaluator
from src.preprocessing.splits import inner_splits

if not hasattr(creator, "FitnessMaxEvo"):
    creator.create("FitnessMaxEvo", base.Fitness, weights=(1.0,))
if not hasattr(creator, "IndividualEvo"):
    creator.create("IndividualEvo", list, fitness=creator.FitnessMaxEvo)


def run_ga(evaluator: UnitEvaluator, unit_names: List[str], ga: Dict[str, Any], lam: float, seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    state = random.getstate()
    random.seed(seed)
    try:
        n = len(unit_names)
        pop_size, n_gen = int(ga["population_size"]), int(ga["generations"])
        cxpb, mutpb = float(ga["crossover_prob"]), float(ga["mutation_prob"])
        indpb = ga.get("mutation_indpb") or (1.0 / n)
        elite, tournsize = int(ga["elite_size"]), int(ga["tournament_size"])
        patience, init_prob = int(ga["patience"]), float(ga["init_prob"])

        cache: Dict[tuple, tuple] = {}

        def fitness(ind):
            key = tuple(ind)
            if sum(key) == 0:
                return (-1.0,)
            if key not in cache:
                names = [u for u, bit in zip(unit_names, key) if bit]
                score, _ = evaluator.score(names)
                cache[key] = (score - lam * (sum(key) / n), score)
            return (cache[key][0],)

        toolbox = base.Toolbox()
        toolbox.register("select", tools.selTournament, tournsize=tournsize)
        if ga.get("crossover_op", "uniform") == "two_point" and n >= 3:
            toolbox.register("mate", tools.cxTwoPoint)
        else:
            toolbox.register("mate", tools.cxUniform, indpb=0.5)
        toolbox.register("mutate", tools.mutFlipBit, indpb=indpb)

        def fix(ind):
            if sum(ind) == 0:
                ind[random.randrange(n)] = 1

        pop = [creator.IndividualEvo([1] * n)]                       # all-units baseline is always present
        while len(pop) < pop_size:
            bits = [1 if random.random() < init_prob else 0 for _ in range(n)]
            ind = creator.IndividualEvo(bits)
            fix(ind)
            pop.append(ind)

        history, best_so_far, stale, gens_run = [], -np.inf, 0, 0
        for gen in range(n_gen + 1):
            for ind in pop:
                if not ind.fitness.valid:
                    ind.fitness.values = fitness(ind)
            fits = np.array([ind.fitness.values[0] for ind in pop])
            best_ind = max(pop, key=lambda i: (round(i.fitness.values[0], 12), -sum(i)))
            history.append({"generation": gen, "best_fitness": float(fits.max()), "mean_fitness": float(fits.mean()),
                            "worst_fitness": float(fits.min()), "best_inner_score": float(cache[tuple(best_ind)][1]),
                            "best_n_units": int(sum(best_ind)), "unique_evaluations": int(evaluator.n_evals)})
            gens_run = gen
            if fits.max() > best_so_far + 1e-12:
                best_so_far, stale = float(fits.max()), 0
            else:
                stale += 1
            if gen == n_gen or stale >= patience:
                break
            elites = [toolbox.clone(i) for i in tools.selBest(pop, elite)]
            offspring = [toolbox.clone(i) for i in toolbox.select(pop, max(0, pop_size - elite))]
            for c1, c2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < cxpb:
                    toolbox.mate(c1, c2)
                    del c1.fitness.values, c2.fitness.values
            for m in offspring:
                if random.random() < mutpb:
                    toolbox.mutate(m)
                    del m.fitness.values
            for ind in offspring:
                fix(ind)
                if ind.fitness.valid and sum(ind) == 0:
                    del ind.fitness.values
            pop = elites + offspring

        best = max(pop, key=lambda i: (round(i.fitness.values[0], 12), -sum(i)))
        chosen = [u for u, bit in zip(unit_names, best) if bit]
        return {"units": chosen, "fitness": float(best.fitness.values[0]), "inner_score": float(cache[tuple(best)][1]),
                "history": pd.DataFrame(history), "generations_run": gens_run, "n_unique_evals": int(evaluator.n_evals),
                "runtime_s": time.perf_counter() - t0}
    finally:
        random.setstate(state)


def tune_lambda(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, schema, units, ga: Dict[str, Any], inner_n: int,
                fitness_model: str, metric: str, seed: int):
    """Choose the complexity penalty on a held-out slice of the TRAINING fold (GA never sees that slice)."""
    grid = [float(v) for v in ga["lambda_grid"]]
    fit_idx, val_idx = next(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    Xf, yf, gf = X.iloc[fit_idx].reset_index(drop=True), y[fit_idx], groups[fit_idx]
    Xv, yv = X.iloc[val_idx], y[val_idx]
    scale = float(ga.get("lambda_search_scale", 0.5))
    small = dict(ga)
    small["population_size"] = max(6, int(round(ga["population_size"] * scale)))
    small["generations"] = max(2, int(round(ga["generations"] * scale)))
    evaluator = UnitEvaluator(Xf, yf, schema, units, inner_splits(yf, gf, inner_n, seed), fitness_model, seed, metric)
    spec, rows = BASE_SPECS[fitness_model], []
    for lam in grid:
        res = run_ga(evaluator, list(units), small, lam, seed)
        cols = evaluator.columns(res["units"])
        model = build_pipeline(spec, cols, schema, seed).fit(Xf, yf)
        rows.append({"lambda": lam, "validation_score": float(METRICS[metric](yv, model.predict(Xv))), "n_units": len(res["units"])})
    df = pd.DataFrame(rows)
    best = df["validation_score"].max()
    cand = df[df["validation_score"] >= best - 0.005].sort_values(["n_units", "lambda"], ascending=[True, False])
    return float(cand.iloc[0]["lambda"]), df


def select_ga(evaluator: UnitEvaluator, X, y, groups, schema, units, ga: Dict[str, Any], inner_n: int, fitness_model: str,
              metric: str, seed: int) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lam, lam_df = float(ga.get("lambda_fixed", 0.02)), None
    if ga.get("lambda_mode", "fixed") == "validation":
        lam, lam_df = tune_lambda(X, y, groups, schema, units, ga, inner_n, fitness_model, metric, seed)
    res = run_ga(evaluator, list(units), ga, lam, seed)
    res.update({"method": "ga", "lambda": lam, "lambda_search": lam_df, "runtime_s": time.perf_counter() - t0})
    return res
