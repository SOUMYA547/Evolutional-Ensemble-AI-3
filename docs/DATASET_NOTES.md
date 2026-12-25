# Dataset notes (computed by `python main.py audit` on the six supplied files)

All six files are questionnaire-based **screening** datasets from the same ASDTests-style family (toddler Q-CHAT-10, child / adolescent / adult AQ-10).
Target = `ASD_traits` (1 = screening-positive). It is a **questionnaire-derived screening outcome, not a clinical diagnosis**.
Source files carry only row numbers (no participant identifier), no licence statement and no citation: *verify provenance and licence of every file before publishing the data*.

| ID | File | Population | Rows | Feature cols | Selection units | Positive rate | Missing | Exact-duplicate rows |
|---|---|---|---|---|---|---|---|---|
| D1 | Dataset_1_... | toddler 12-36 months (Q-CHAT-10) | 1054 | 28 | 16 | 69.1 % | 0 % | 138 (59 groups) |
| D2 | Dataset_2_... | child/adolescent 1-18 y, + SRS & CARS columns | 1329 | 43 | 25 | 63.6 % | 0 % | 154 (72 groups) |
| D3 | Dataset_3_... | adult (AQ-10) | 699 | 95 | 18 | 26.8 % | 0.002 % | 0 |
| D4 | Dataset_4_... | toddler 12-36 months, Saudi regions | 481 | 26 | 15 | 68.4 % | 0 % | 0 |
| D6 | Dataset_6_... | adolescent 12-16 y (AQ-10) | 104 | 61 | 19 | 60.6 % | 0 % | 2 (1 group) |
| D7 | Dataset_7_... | child 4-11 y (AQ-10) | 292 | 81 | 18 | 48.3 % | 0 % | 4 (2 groups) |

(`Dataset_5` was not supplied.) Feature columns are counted after removing id and constant columns. *Selection units* = feature groups used by the
MI/GA selectors (a one-hot block such as `ethnicity_*` is one unit).

## 1. Target leakage / circularity  (most important finding)

The `Stage0_No_Result_No_ScreeningScore` files no longer contain the `result` / screening-score column, **but the ten item columns A1-A10 are still there and
the label is a threshold on their sum.** Measured on the supplied files:

| ID | Rule `label = (sum(A1..A10) >= t)` agrees on | 5-fold grouped-CV logistic regression: items only (F1) | without items (F1 / AUC) | trivial "everybody positive" F1 | Risk |
|---|---|---|---|---|---|
| D1 | **100 %** (t = 4) | 1.000 | 0.808 / 0.603 | 0.817 | CRITICAL |
| D2 | 90.9 % (t = 4) | 0.865 | 0.805 / 0.705 | 0.777 | MEDIUM (+ SRS/CARS columns) |
| D3 | **100 %** (t = 7) | 1.000 | 0.403 / 0.749 | 0.422 | CRITICAL |
| D4 | **100 %** (t = 4) | 0.998 | 0.820 / 0.697 | 0.812 | CRITICAL |
| D6 | **100 %** (t = 7) | 0.984 | 0.723 / 0.632 | 0.754 | CRITICAL |
| D7 | **100 %** (t = 7) | 1.000 | 0.547 / 0.609 | 0.651 | CRITICAL |

Consequences, and what the pipeline does about them:

* On the **`as_provided` view** every model will reach ~0.95-1.00 F1: the models simply re-learn the scoring rule. This says nothing about diagnostic ability.
  Feature selection (MI and GA) will keep the items - exactly what the selection-frequency plots show.
* The **`leakage_controlled` view** removes A1-A10 (and, for D2, the SRS and CARS clinical rating scales) and keeps demographics / history. This is the
  honest benchmark: signal is weak (ROC-AUC roughly 0.57-0.76 in the reference run).
* With a majority-positive class **F1 is misleading**: for D1/D4/D6 the best controlled-view F1 is about the "predict everybody positive" F1.
  Always read ROC-AUC, balanced accuracy and MCC next to F1 (the report does).
* D2 is the only dataset whose label is *not* a pure item rule (90.9 % agreement), but its `Social_Responsiveness_Scale` and `Childhood Autism Rating Scale` columns are
  clinical instruments, i.e. diagnosis proxies - they are removed in the controlled view.

## 2. Possible overlap between files (same age unit; items + age + sex + label key)

| Pair | Rows of A also in B | Rows of B also in A | Verdict |
|---|---|---|---|
| D1 vs D4 (toddlers) | 14.9 % | 19.1 % | POSSIBLE OVERLAP - verify source |
| D2 vs D6 | 2.6 % | 10.6 % | POSSIBLE OVERLAP |
| D2 vs D7 | 4.7 % | 11.6 % | POSSIBLE OVERLAP |
| D2 vs D3, D3 vs D6/D7, D6 vs D7 | 0-0.4 % | 0-0.4 % | low |

These are upper bounds (short binary patterns can collide by chance). Until the sources are checked, do **not** treat D1/D4 or D2/D6/D7 as fully independent
datasets, and never merge or concatenate the files.

## 3. Other data-quality observations

* D3: one record has age 383 -> treated as missing (`valid_ranges` in `configs/datasets.yaml`), imputed inside CV folds.
* D2: the comorbidity flags `Depression`, `Social_Behavioural_Issues`, `Anxiety_disorder`, `Global_developmental_delay_...`, `Speech_Delay_...` are almost perfectly
  correlated (|r| = 0.987-0.998). This is unusual for independent clinical history items - check how the column was created.
* D6: `ethnicity_Unknown` and `relation_Unknown` are identical (|r| = 1.0); D7: `ethnicity_Turkish` and `contry_of_res_Turkey` are identical (|r| = 1.0).
* Duplicates (D1, D2, D6, D7) are kept but **grouped**: identical rows always fall in the same CV fold. No duplicate group has conflicting labels.
* No participant identifiers exist, so repeated respondents cannot be detected.
* Dataset sizes are small (D6: 104 rows) -> fold-to-fold F1 standard deviations of 0.03-0.10 are normal.
