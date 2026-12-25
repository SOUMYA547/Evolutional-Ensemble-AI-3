# Methodology (what every number in this repository means)

Research screening prototype. Labels are questionnaire-derived screening outcomes - nothing here is a clinical diagnosis or a clinical decision tool.

## 1. Experimental design (leak-free by construction)

| Rule | Where it is enforced |
|---|---|
| No statistic is fitted before the split | all scaling / imputation / encoding lives in `Pipeline` + `ColumnTransformer` (`src/preprocessing/pipeline.py`) and is refitted on the training rows of every fold |
| Identical rows never straddle train and test | `groups` = hash of the full feature row -> `StratifiedGroupKFold` (outer and inner) (`src/preprocessing/splits.py`) |
| Identical folds everywhere | splits depend only on `(y, groups, seed)`; every view, model, feature-selection method and stage sees the same outer folds -> paired comparisons are exact |
| Tuning uses training rows only | inner grouped CV (`GridSearchCV(cv=inner_splits)`) inside each outer training fold |
| Feature selection uses training rows only | `select_units_for_fold(...)` receives only the training rows; unit test flips the test labels and checks the selection is unchanged |
| Stacking / weighted voting / calibration use out-of-fold predictions | members are re-fitted per inner split with the *same* grouped inner splits |
| "Reduced datasets" are per-fold masks | MI/GA are re-run inside every outer training fold; the file in `datasets/reduced/` (selection on all rows) is documentation only |
| Fixed seeds | `seed` (config) -> outer split `seed + repeat`, models/GA `seed + 1000*repeat + fold` |
| Nothing is overwritten | versioned CSV (`__v001`, `__v002`, ...) |

Because there are no participant ids, repeated respondents cannot be detected; only exact duplicate rows are grouped. This is the main splitting limitation.

## 2. Feature views (see `docs/DATASET_NOTES.md`)
* `as_provided` - every supplied column except row ids. The label is a threshold of the A1-A10 sum, so scores are circular.
* `leakage_controlled` - A1-A10 (and for D2 the SRS / CARS clinical scales) removed.
Both views are run through all stages and reported separately.

## 3. Stage 1 - base classifiers (`src/base_models/registry.py`)
| Model | Algorithm | Why it fits these data | Tuned (level `small`) |
|---|---|---|---|
| KNN | majority vote of the k nearest training rows (Euclidean on scaled features) | non-parametric baseline for binary questionnaire patterns | k in {5,11,21}, weights |
| SVM | maximum-margin classifier, RBF or linear kernel, Platt-scaled probabilities | strong on small, high-dimensional one-hot data | C in {0.1,1,10}, kernel |
| Logistic Regression | linear log-odds model, L2 penalty | the label is a (near-)linear function of the items -> natural reference; interpretable | C |
| Naive Bayes | Bernoulli NB on binary / binned features | cheap probabilistic baseline for indicator features | alpha |
| Decision Tree | recursive axis-aligned splits (CART) | can represent threshold rules; interpretable | depth, min leaf |
Tuning metric: F1 of the positive class. Larger grids: `tuning_level: medium`.

## 4. Stage 2 - ensembles (`src/ensemble/`)
* **Hard voting** - majority class of the five tuned base models. **Soft voting** - mean of their raw probabilities. **Weighted voting** - soft voting with weights proportional to each member's out-of-fold F1 squared (training data only).
* **Probability averaging** - members are first *calibrated* (sigmoid/Platt on inner splits) and then averaged (uniform, or weights = 1 / out-of-fold Brier score). Plain soft voting and *uncalibrated* uniform averaging are the same computation; the calibration step is what makes this a distinct method. Averaging is only used because all five members expose `predict_proba`.
* **Bagging family** - bootstrap aggregation of trees in parallel (variance reduction): Bagging, Random Forest, Extra Trees.
* **Boosting family** - sequential learners that correct earlier errors: AdaBoost (re-weighted stumps), Gradient Boosting (stage-wise loss minimisation), XGBoost. Boosting is *not* "combining already-trained arbitrary classifiers".
* **Stacking** - the five tuned pipelines produce out-of-fold probabilities on the training fold; a logistic-regression (or random-forest) meta-learner is trained only on those. `stacking_lr`, `stacking_rf`.
Ensembles are not assumed to beat single models: `ensemble_vs_best_base` reports the comparison per dataset.

## 5. Stage 3 - feature selection (`src/feature_selection/`)
Selection operates on **units**: a one-hot block (e.g. `ethnicity_*`) is one unit, every other column is its own unit. Fast wrapper model for both methods: logistic regression, inner-CV F1.
* **Mutual Information (filter).** MI between each column and the target (discrete estimator for binary/categorical, k-NN estimator for numeric); a unit scores the max MI of its columns; units are ranked; the number k of units is the one with the best inner-CV F1 (ties -> fewest units).
* **Genetic algorithm (wrapper, DEAP).** Binary chromosome, one gene per unit. Fitness = inner-CV F1 - lambda x (selected units / all units). Tournament selection (size 3), uniform crossover (p = 0.8), bit-flip mutation (individual p = 0.4, gene p = 1/n_units), elitism (2), initial population = random (p(1) = 0.6) + the all-units individual; stop at the generation limit or after `patience` generations without improvement. lambda is chosen from `lambda_grid` on a held-out third of the **training** fold (the GA never sees it) - parsimony wins ties. Fitness evaluations are cached per subset.
* Reported: selected units, original/selected counts, reduction % = (original - selected) / original x 100 (units and columns), runtime, fitness history, selection stability (mean pairwise Jaccard across folds).

## 6. Stage 4 - reduced datasets
Stage 1+2 are repeated with the per-fold masks of each method. `original_vs_reduced_*` pairs reduced and original results on identical folds: delta F1 / accuracy / balanced accuracy / ROC-AUC / MCC, fit and predict time, model complexity (tree nodes, parameters, support vectors, ...), fold-to-fold standard deviation (stability) and a paired Wilcoxon signed-rank p-value per model (needs >= 6 paired folds, i.e. `standard` or `thorough`; `NaN` otherwise; folds share training rows, so p-values are descriptive). Fewer features are not assumed to be better.

## 7. Metrics
accuracy, precision, recall, F1 (positive class), ROC-AUC, PR-AUC, balanced accuracy, MCC, specificity, Brier score, confusion counts (per fold and pooled), fit / tune / predict time. With 60-70 % positives F1 alone is misleading (predict-everybody-positive scores 0.75-0.82): read it with ROC-AUC, balanced accuracy and MCC. Mean +- std over outer folds; fold-level rows are stored.

## 8. Research extension - GA-optimised adaptive weighted stacking (`src/advanced/`)
Chromosome (real genes in [0,1]): base-learner selection bits, per-learner weights, adaptivity exponent gamma, blend beta, decision threshold tau, meta-learner type (LR or RF).
Prediction: `p_adapt = sum_j w_j c_j(x)^gamma p_j(x) / sum_j w_j c_j(x)^gamma` with confidence `c_j = |2 p_j - 1|`; `p = beta p_adapt + (1-beta) p_meta`; class 1 if `p >= tau`. The meta-learner is trained on out-of-fold probabilities. Fitness = second-level inner-CV F1 on the OOF probability matrix minus a per-learner penalty. It is compared with the best single classifier, Random Forest, AdaBoost, soft voting, stacking and the best MI/GA-feature-selected model on the same folds. It is an experiment, not an assumed improvement; comparators picked post hoc by mean test F1 favour the baseline.
Feature-subset optimisation is handled by running the extension on the Stage-3 masks (`python main.py advanced --fs ga`), not inside the same chromosome.

## 9. Threats to validity
Circular labels (as-provided view); questionnaire-derived rather than clinical labels; small samples (D6 n = 104); possible overlap between files (D1/D4, D2/D6/D7); no participant ids; same-family datasets are not independent evidence of generalisation; GA/MI use inner CV on small training folds -> selection noise (see Jaccard stability); statistical tests across only six datasets have little power - do not rank methods across datasets from p-values.
