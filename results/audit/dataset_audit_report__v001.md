# Dataset audit report  (run 20261223-112946-smoke)

> Research screening prototype - not a clinical decision tool. All numbers are computed from the supplied files.

## 1. Data quality
| dataset_id | population | rows_used | feature_columns | selection_units | missing_pct | duplicate_pct | positive_rate | imbalance_ratio | age_min | age_max |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | toddler (12-36 months) | 1054 | 28 | 16 | 0.000 | 13.093 | 0.691 | 2.233 | 12.000 | 36.000 |
| D2 | child/adolescent (1-18 years) | 1329 | 43 | 25 | 0.000 | 11.588 | 0.636 | 1.746 | 1.000 | 18.000 |
| D3 | adult | 699 | 95 | 18 | 0.002 | 0.000 | 0.268 | 2.738 | 17.000 | 64.000 |
| D4 | toddler (12-36 months) | 481 | 26 | 15 | 0.000 | 0.000 | 0.684 | 2.164 | 12.000 | 36.000 |
| D6 | adolescent (12-16 years) | 104 | 61 | 19 | 0.000 | 1.923 | 0.606 | 1.537 | 12.000 | 16.000 |
| D7 | child (4-11 years) | 292 | 81 | 18 | 0.000 | 1.370 | 0.483 | 1.071 | 4.000 | 11.000 |

## 2. Target-leakage / circularity audit  (KEY FINDING)
| dataset_id | risk_level | best_item_sum_threshold | threshold_rule_agreement | probe_items_only_f1 | probe_non_item_features_f1 | probe_non_item_features_auc | probe_all_features_f1 | trivial_all_positive_f1 | majority_class_accuracy | max_single_feature | max_single_feature_auc |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | CRITICAL | 4 | 1.000 | 1.000 | 0.808 | 0.603 | 0.999 | 0.817 | 0.691 | A9 | 0.812 |
| D2 | MEDIUM | 4 | 0.909 | 0.865 | 0.805 | 0.705 | 0.970 | 0.777 | 0.636 | A6 | 0.775 |
| D3 | CRITICAL | 7 | 1.000 | 1.000 | 0.403 | 0.749 | 0.981 | 0.422 | 0.732 | A9_Score | 0.834 |
| D4 | CRITICAL | 4 | 1.000 | 0.998 | 0.820 | 0.697 | 0.992 | 0.812 | 0.684 | A6 | 0.859 |
| D6 | CRITICAL | 7 | 1.000 | 0.984 | 0.723 | 0.632 | 0.962 | 0.754 | 0.606 | A3_Score | 0.738 |
| D7 | CRITICAL | 7 | 1.000 | 1.000 | 0.547 | 0.609 | 0.986 | 0.651 | 0.517 | A4_Score | 0.783 |

`threshold_rule_agreement` = accuracy of the rule *label = (sum of A1..A10 >= t)*.  `probe_*` = 5-fold grouped-CV logistic regression on items only / without items / everything.  `trivial_all_positive_f1` = F1 you get by predicting *positive for everybody* - compare any F1 against it (with a majority-positive class a high F1 can mean no skill); always read AUC / balanced accuracy / MCC too.

* **D1 - CRITICAL**: label == (sum of 10 items >= 4) for 100.0% of rows: the target is a deterministic function of the items. Scores on the as-provided view are circular.
* **D2 - MEDIUM**: item-sum rule agrees on 90.9% of rows; clinical rating-scale columns present (diagnostic-instrument proxies).
* **D3 - CRITICAL**: label == (sum of 10 items >= 7) for 100.0% of rows: the target is a deterministic function of the items. Scores on the as-provided view are circular.
* **D4 - CRITICAL**: label == (sum of 10 items >= 4) for 100.0% of rows: the target is a deterministic function of the items. Scores on the as-provided view are circular.
* **D6 - CRITICAL**: label == (sum of 10 items >= 7) for 100.0% of rows: the target is a deterministic function of the items. Scores on the as-provided view are circular.
* **D7 - CRITICAL**: label == (sum of 10 items >= 7) for 100.0% of rows: the target is a deterministic function of the items. Scores on the as-provided view are circular.

## 3. Cross-dataset overlap (same age unit)
| dataset_a | dataset_b | age_unit | rows_a | rows_b | shared_distinct_keys | frac_rows_a_in_b | frac_rows_b_in_a | interpretation |
|---|---|---|---|---|---|---|---|---|
| D1 | D4 | months | 1054 | 481 | 64 | 0.149 | 0.191 | POSSIBLE OVERLAP - verify source before treating as independent |
| D2 | D3 | years | 1329 | 699 | 3 | 0.003 | 0.004 | low |
| D2 | D6 | years | 1329 | 104 | 10 | 0.026 | 0.106 | POSSIBLE OVERLAP - verify source before treating as independent |
| D2 | D7 | years | 1329 | 292 | 26 | 0.047 | 0.116 | POSSIBLE OVERLAP - verify source before treating as independent |
| D3 | D6 | years | 699 | 104 | 0 | 0.000 | 0.000 | low |
| D3 | D7 | years | 699 | 292 | 0 | 0.000 | 0.000 | low |
| D6 | D7 | years | 104 | 292 | 0 | 0.000 | 0.000 | low |

Overlap fractions are upper bounds (short binary patterns can collide by chance). Treat flagged pairs as non-independent until the source is checked.

## 4. Highly correlated feature pairs (|r| >= 0.9)
| dataset_id | feature_a | feature_b | abs_pearson_r |
|---|---|---|---|
| D2 | Depression | Social_Behavioural_Issues | 0.998 |
| D2 | Global_developmental_delay_intellectual_disability | Social_Behavioural_Issues | 0.995 |
| D2 | Social_Behavioural_Issues | Anxiety_disorder | 0.993 |
| D2 | Speech_Delay_Language_Disorder | Social_Behavioural_Issues | 0.993 |
| D2 | Depression | Global_developmental_delay_intellectual_disability | 0.993 |
| D2 | Depression | Anxiety_disorder | 0.991 |
| D2 | Speech_Delay_Language_Disorder | Depression | 0.991 |
| D2 | Global_developmental_delay_intellectual_disability | Anxiety_disorder | 0.989 |
| D2 | Speech_Delay_Language_Disorder | Global_developmental_delay_intellectual_disability | 0.989 |
| D2 | Speech_Delay_Language_Disorder | Anxiety_disorder | 0.987 |
| D6 | ethnicity_Unknown | relation_Unknown | 1.000 |
| D7 | ethnicity_Turkish | contry_of_res_Turkey | 1.000 |
| D7 | ethnicity_Unknown | relation_Unknown | 1.000 |
