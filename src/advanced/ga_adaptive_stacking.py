"""RESEARCH EXTENSION - Genetic-algorithm-optimised adaptive weighted stacking ensemble (GA-AWS).

A new, UNPROVEN technique: it is compared against conventional baselines on the same outer folds, never assumed to be better.

Chromosome (all genes in [0, 1]):
    [ select_1..select_M | weight_1..weight_M | gamma | beta | tau | meta ]
      base-classifier     per-learner         adaptivity  blend   decision  meta-learner
      selection (>0.5)    weights             exponent    weight  threshold choice

Prediction for a sample x with selected members j and out-of-fold-trained meta-learner:
    c_j(x)  = |2 p_j(x) - 1| + eps                      (confidence of member j)
    p_adapt = sum_j w_j c_j(x)^gamma p_j(x) / sum_j w_j c_j(x)^gamma      (adaptive weighted average; gamma = 0 -> static weights)
    p_meta  = meta([p_j(x)]_j)                           (logistic regression or random forest, trained on OOF probabilities)
    p       = beta p_adapt + (1 - beta) p_meta ;  class = 1 if p >= tau
Fitness (TRAINING data only): second-level CV F1 on the out-of-fold probability matrix  -  penalty * (selected learners / pool size)
"""
from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from deap import base, creator, tools
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict

from src.evaluation.complexity import _count

if not hasattr(creator, "FitnessMaxAdv"):
    creator.create("FitnessMaxAdv", base.Fitness, weights=(1.0,))
if not hasattr(creator, "IndividualAdv"):
    creator.create("IndividualAdv", list, fitness=creator.FitnessMaxAdv)

EPS = 1e-6


def _make_meta(kind: str, seed: int):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=60, max_depth=3, min_samples_leaf=3, random_state=seed, n_jobs=1)
    return LogisticRegression(C=1.0, max_iter=1000, random_state=seed)


def decode(genes: np.ndarray, m: int, metas: List[str]) -> Dict[str, Any]:
    g = np.clip(np.asarray(genes, float), 0.0, 1.0)
    sel = g[:m] > 0.5
    w = g[m:2 * m]
    if not sel.any():                                   # never allow an empty ensemble: keep the heaviest-weighted learner
        sel[int(np.argmax(w))] = True
    return {"sel": sel, "w": w, "gamma": 3.0 * g[2 * m], "beta": float(g[2 * m + 1]), "tau": 0.3 + 0.4 * g[2 * m + 2],
            "meta": metas[min(int(g[2 * m + 3] * len(metas)), len(metas) - 1)]}


def combine(P_tr: np.ndarray, y_tr: np.ndarray, P_te: np.ndarray, dec: Dict[str, Any], seed: int, meta=None):
    """Return (probability for P_te, fitted meta-learner or None)."""
    sel = dec["sel"]
    Ps, Pt = P_tr[:, sel], P_te[:, sel]
    w = dec["w"][sel] + EPS
    a = w[None, :] * (np.abs(2 * Pt - 1) + EPS) ** dec["gamma"]
    p_adapt = (a * Pt).sum(axis=1) / a.sum(axis=1)
    beta = dec["beta"]
    if beta >= 0.999:
        return p_adapt, None
    if meta is None:
        meta = _make_meta(dec["meta"], seed).fit(Ps, y_tr)
    p_meta = meta.predict_proba(Pt)[:, 1]
    return beta * p_adapt + (1 - beta) * p_meta, meta


class GAAdaptiveStacking(ClassifierMixin, BaseEstimator):
    def __init__(self, members: List[Tuple[str, Any]], cv, ga: Dict[str, Any], seed: int = 0):
        self.members = members
        self.cv = cv
        self.ga = ga
        self.seed = seed

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        t0 = time.perf_counter()
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        m = len(self.members)
        P = np.column_stack([cross_val_predict(clone(e), X, y, cv=self.cv, method="predict_proba")[:, 1] for _, e in self.members])
        metas = list(self.ga.get("meta_candidates", ["logreg"]))
        splits = list(self.cv)
        penalty = float(self.ga.get("penalty", 0.01))

        def fitness(ind) -> Tuple[float]:
            dec = decode(np.asarray(ind), m, metas)
            scores = []
            for tr, va in splits:
                p, _ = combine(P[tr], y[tr], P[va], dec, self.seed)
                scores.append(f1_score(y[va], (p >= dec["tau"]).astype(int), zero_division=0))
            return (float(np.mean(scores)) - penalty * dec["sel"].sum() / m,)

        best_genes, hist = self._evolve(fitness, 2 * m + 4)
        dec = decode(best_genes, m, metas)
        self.dec_ = dec
        idx = [j for j in range(m) if dec["sel"][j]]
        self.fitted_ = [(self.members[j][0], clone(self.members[j][1]).fit(X, y)) for j in idx]
        _, self.meta_ = combine(P, y, P, dec, self.seed)                 # meta trained on OOF probabilities only
        self.idx_ = idx
        self.complexity_ = float(sum(_count(est)[0] for _, est in self.fitted_))
        self.history_ = hist
        self.report_ = {"selected_learners": [self.members[j][0] for j in idx],
                        "weights": {self.members[j][0]: round(float(dec["w"][j]), 4) for j in idx},
                        "gamma_adaptivity": round(float(dec["gamma"]), 4), "beta_blend": round(dec["beta"], 4),
                        "tau_threshold": round(float(dec["tau"]), 4), "meta_learner": dec["meta"],
                        "ga_best_fitness": round(float(hist["best_fitness"].iloc[-1]), 5), "ga_generations_run": int(hist["generation"].iloc[-1]),
                        "ga_unique_evaluations": int(hist["evaluations"].iloc[-1]), "ga_runtime_s": round(time.perf_counter() - t0, 3)}
        return self

    # ------------------------------------------------------------------ GA loop
    def _evolve(self, fitness, n_genes: int):
        ga = self.ga
        state = random.getstate()
        random.seed(self.seed)
        try:
            pop_size, n_gen = int(ga["population_size"]), int(ga["generations"])
            cxpb, mutpb = float(ga["crossover_prob"]), float(ga["mutation_prob"])
            elite, tournsize, patience = int(ga["elite_size"]), int(ga["tournament_size"]), int(ga["patience"])
            tb = base.Toolbox()
            tb.register("select", tools.selTournament, tournsize=tournsize)
            tb.register("mate", tools.cxUniform, indpb=0.5)
            tb.register("mutate", tools.mutGaussian, mu=0.0, sigma=0.25, indpb=1.5 / n_genes)

            def clip(ind):
                for i, v in enumerate(ind):
                    ind[i] = min(1.0, max(0.0, v))

            pop = []
            for k in range(pop_size):
                genes = [random.random() for _ in range(n_genes)]
                if k == 0:                                           # seed: all learners selected, equal weights, static, beta=0.5
                    m_ = (n_genes - 4) // 2
                    genes = [1.0] * m_ + [0.5] * m_ + [0.0, 0.5, 0.5, 0.0]
                pop.append(creator.IndividualAdv(genes))
            history, best_so_far, stale, evals = [], -np.inf, 0, 0
            for gen in range(n_gen + 1):
                for ind in pop:
                    if not ind.fitness.valid:
                        ind.fitness.values = fitness(ind)
                        evals += 1
                fits = np.array([i.fitness.values[0] for i in pop])
                history.append({"generation": gen, "best_fitness": float(fits.max()), "mean_fitness": float(fits.mean()), "evaluations": evals})
                if fits.max() > best_so_far + 1e-12:
                    best_so_far, stale = float(fits.max()), 0
                else:
                    stale += 1
                if gen == n_gen or stale >= patience:
                    break
                elites = [tb.clone(i) for i in tools.selBest(pop, elite)]
                off = [tb.clone(i) for i in tb.select(pop, max(0, pop_size - elite))]
                for a, b in zip(off[::2], off[1::2]):
                    if random.random() < cxpb:
                        tb.mate(a, b)
                        del a.fitness.values, b.fitness.values
                for o in off:
                    if random.random() < mutpb:
                        tb.mutate(o)
                        del o.fitness.values
                    clip(o)
                pop = elites + off
            best = tools.selBest(pop, 1)[0]
            return np.array(best), pd.DataFrame(history)
        finally:
            random.setstate(state)

    # ------------------------------------------------------------------ predict
    def predict_proba(self, X):
        P = np.column_stack([est.predict_proba(X)[:, 1] for _, est in self.fitted_])
        full = np.zeros((len(P), len(self.members)))
        full[:, self.idx_] = P
        p, _ = combine(full, np.zeros(len(P), int), full, self.dec_, self.seed, meta=self.meta_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.dec_["tau"]).astype(int)
