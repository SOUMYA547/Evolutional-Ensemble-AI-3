# EvoEnsemble-AI - experiment summary

* run: `20261223-162146-smoke`  |  profile: **smoke**  |  outer CV: 3 folds x 1 repeat(s)  |  inner folds: 2  |  tuning: none  |  seed: 42
* datasets: D1, D2, D3, D4, D6, D7  |  views: as_provided, leakage_controlled

> **Research screening prototype - not clinically validated and not a clinical decision tool.** All numbers below are computed from the supplied datasets by the code in this repository (mean ± std over outer cross-validation folds, positive class = ASD-traits label).

## 1. Read this first - label circularity

| dataset_id | risk_level | best_item_sum_threshold | threshold_rule_agreement | probe_non_item_features_f1 | probe_non_item_features_auc | trivial_all_positive_f1 |
|---|---|---|---|---|---|---|
| D1 | CRITICAL | 4 | 1.000 | 0.808 | 0.603 | 0.817 |
| D2 | MEDIUM | 4 | 0.909 | 0.805 | 0.705 | 0.777 |
| D3 | CRITICAL | 7 | 1.000 | 0.403 | 0.749 | 0.422 |
| D4 | CRITICAL | 4 | 1.000 | 0.820 | 0.697 | 0.812 |
| D6 | CRITICAL | 7 | 1.000 | 0.723 | 0.632 | 0.754 |
| D7 | CRITICAL | 7 | 1.000 | 0.547 | 0.609 | 0.651 |

Datasets flagged **CRITICAL** have a label that is a deterministic function of the questionnaire items. On the `as_provided` view (items kept) near-perfect scores are therefore an artefact of how the label was built, **not evidence of diagnostic ability**. Use the `leakage_controlled` view for honest signal and read F1 together with balanced accuracy, MCC and ROC-AUC (F1 alone rewards predicting the majority-positive class).

## 2. Best model per dataset

| dataset_id | view | stage | fs_method | best_model | f1_mean | f1_std | accuracy_mean | roc_auc_mean | balanced_accuracy_mean | mcc_mean |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | as_provided | stage1_base | none | LogReg | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| D1 | as_provided | stage2_ensemble | none | adaboost | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| D1 | leakage_controlled | stage1_base | none | SVM | 0.818 | 0.005 | 0.707 | 0.590 | 0.553 | 0.187 |
| D1 | leakage_controlled | stage2_ensemble | none | prob_averaging | 0.821 | 0.002 | 0.701 | 0.630 | 0.523 | 0.114 |
| D2 | as_provided | stage1_base | none | SVM | 0.983 | 0.005 | 0.978 | 0.999 | 0.974 | 0.953 |
| D2 | as_provided | stage2_ensemble | none | xgboost | 0.985 | 0.001 | 0.980 | 0.998 | 0.980 | 0.958 |
| D2 | leakage_controlled | stage1_base | none | SVM | 0.832 | 0.014 | 0.751 | 0.717 | 0.668 | 0.461 |
| D2 | leakage_controlled | stage2_ensemble | none | hard_voting | 0.832 | 0.014 | 0.754 | 0.677 | 0.679 | 0.453 |
| D3 | as_provided | stage1_base | none | LogReg | 0.981 | 0.005 | 0.990 | 1.000 | 0.983 | 0.974 |
| D3 | as_provided | stage2_ensemble | none | adaboost | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| D3 | leakage_controlled | stage1_base | none | NaiveBayes | 0.500 | 0.052 | 0.708 | 0.755 | 0.655 | 0.298 |
| D3 | leakage_controlled | stage2_ensemble | none | weighted_soft_voting | 0.459 | 0.045 | 0.725 | 0.756 | 0.633 | 0.277 |
| D4 | as_provided | stage1_base | none | LogReg | 0.989 | 0.011 | 0.985 | 1.000 | 0.989 | 0.968 |
| D4 | as_provided | stage2_ensemble | none | adaboost | 0.987 | 0.018 | 0.983 | 0.999 | 0.988 | 0.964 |
| D4 | leakage_controlled | stage1_base | none | LogReg | 0.819 | 0.032 | 0.732 | 0.722 | 0.639 | 0.330 |
| D4 | leakage_controlled | stage2_ensemble | none | prob_averaging | 0.816 | 0.006 | 0.713 | 0.715 | 0.586 | 0.249 |
| D6 | as_provided | stage1_base | none | LogReg | 0.962 | 0.012 | 0.952 | 0.982 | 0.944 | 0.903 |
| D6 | as_provided | stage2_ensemble | none | soft_voting | 0.962 | 0.013 | 0.952 | 0.970 | 0.940 | 0.903 |
| D6 | leakage_controlled | stage1_base | none | KNN | 0.763 | 0.011 | 0.654 | 0.570 | 0.580 | 0.210 |
| D6 | leakage_controlled | stage2_ensemble | none | soft_voting | 0.734 | 0.072 | 0.645 | 0.657 | 0.595 | 0.229 |
| D7 | as_provided | stage1_base | none | LogReg | 0.964 | 0.023 | 0.966 | 0.996 | 0.966 | 0.932 |
| D7 | as_provided | stage2_ensemble | none | adaboost | 0.979 | 0.010 | 0.979 | 0.999 | 0.980 | 0.960 |
| D7 | leakage_controlled | stage1_base | none | NaiveBayes | 0.580 | 0.052 | 0.572 | 0.601 | 0.573 | 0.147 |
| D7 | leakage_controlled | stage2_ensemble | none | soft_voting | 0.541 | 0.031 | 0.551 | 0.581 | 0.551 | 0.103 |

## TABLE 1 - base classifiers (F1)

**view: as_provided**

| Dataset | KNN | SVM | Logistic Regression | Naive Bayes | Decision Tree |
|---|---|---|---|---|---|
| D1 | 0.957 ± 0.002 | 0.984 ± 0.007 | 1.000 ± 0.000 | 0.966 ± 0.004 | 0.924 ± 0.012 |
| D2 | 0.961 ± 0.002 | 0.983 ± 0.005 | 0.973 ± 0.001 | 0.854 ± 0.012 | 0.916 ± 0.022 |
| D3 | 0.872 ± 0.030 | 0.941 ± 0.008 | 0.981 ± 0.005 | 0.905 ± 0.027 | 0.812 ± 0.021 |
| D4 | 0.956 ± 0.026 | 0.980 ± 0.007 | 0.989 ± 0.011 | 0.967 ± 0.022 | 0.928 ± 0.041 |
| D6 | 0.851 ± 0.010 | 0.954 ± 0.021 | 0.962 ± 0.012 | 0.916 ± 0.034 | 0.879 ± 0.061 |
| D7 | 0.826 ± 0.019 | 0.936 ± 0.029 | 0.964 ± 0.023 | 0.919 ± 0.037 | 0.860 ± 0.042 |

**view: leakage_controlled**

| Dataset | KNN | SVM | Logistic Regression | Naive Bayes | Decision Tree |
|---|---|---|---|---|---|
| D1 | 0.775 ± 0.026 | 0.818 ± 0.005 | 0.816 ± 0.010 | 0.800 ± 0.013 | 0.808 ± 0.010 |
| D2 | 0.812 ± 0.009 | 0.832 ± 0.014 | 0.805 ± 0.022 | 0.753 ± 0.009 | 0.819 ± 0.015 |
| D3 | 0.361 ± 0.015 | 0.238 ± 0.157 | 0.365 ± 0.061 | 0.500 ± 0.052 | 0.291 ± 0.145 |
| D4 | 0.763 ± 0.044 | 0.811 ± 0.016 | 0.819 ± 0.032 | 0.785 ± 0.028 | 0.781 ± 0.023 |
| D6 | 0.763 ± 0.011 | 0.711 ± 0.080 | 0.710 ± 0.081 | 0.716 ± 0.061 | 0.675 ± 0.060 |
| D7 | 0.515 ± 0.027 | 0.495 ± 0.064 | 0.497 ± 0.070 | 0.580 ± 0.052 | 0.442 ± 0.173 |

## TABLE 2 - ensembles (F1)

**view: as_provided**

| Dataset | Hard Voting | Soft Voting | Weighted Voting | Probability Averaging | Bagging | Random Forest | AdaBoost | Gradient Boosting | Stacking (LR meta) | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 0.988 ± 0.006 | 0.988 ± 0.011 | 0.989 ± 0.009 | 0.985 ± 0.004 | 0.953 ± 0.009 | 0.969 ± 0.007 | 1.000 ± 0.000 | 0.978 ± 0.010 | 0.994 ± 0.006 | 0.986 ± 0.007 |
| D2 | 0.978 ± 0.001 | 0.975 ± 0.003 | 0.979 ± 0.001 | 0.975 ± 0.004 | 0.965 ± 0.011 | 0.975 ± 0.005 | 0.974 ± 0.004 | 0.979 ± 0.001 | 0.982 ± 0.003 | 0.985 ± 0.001 |
| D3 | 0.938 ± 0.016 | 0.930 ± 0.005 | 0.944 ± 0.006 | 0.923 ± 0.007 | 0.869 ± 0.030 | 0.906 ± 0.002 | 1.000 ± 0.000 | 0.932 ± 0.028 | 0.955 ± 0.004 | 0.965 ± 0.013 |
| D4 | 0.978 ± 0.012 | 0.973 ± 0.019 | 0.972 ± 0.022 | 0.977 ± 0.013 | 0.961 ± 0.027 | 0.976 ± 0.010 | 0.987 ± 0.018 | 0.966 ± 0.018 | 0.983 ± 0.010 | 0.977 ± 0.016 |
| D6 | 0.955 ± 0.022 | 0.962 ± 0.013 | 0.962 ± 0.013 | 0.940 ± 0.012 | 0.882 ± 0.039 | 0.932 ± 0.019 | 0.929 ± 0.002 | 0.907 ± 0.022 | 0.961 ± 0.027 | 0.950 ± 0.053 |
| D7 | 0.948 ± 0.018 | 0.933 ± 0.024 | 0.934 ± 0.016 | 0.940 ± 0.022 | 0.876 ± 0.057 | 0.929 ± 0.041 | 0.979 ± 0.010 | 0.901 ± 0.047 | 0.935 ± 0.023 | 0.916 ± 0.039 |

**view: leakage_controlled**

| Dataset | Hard Voting | Soft Voting | Weighted Voting | Probability Averaging | Bagging | Random Forest | AdaBoost | Gradient Boosting | Stacking (LR meta) | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 0.818 ± 0.006 | 0.815 ± 0.004 | 0.817 ± 0.004 | 0.821 ± 0.002 | 0.780 ± 0.023 | 0.776 ± 0.024 | 0.810 ± 0.017 | 0.807 ± 0.009 | 0.819 ± 0.005 | 0.807 ± 0.011 |
| D2 | 0.832 ± 0.014 | 0.824 ± 0.014 | 0.824 ± 0.014 | 0.830 ± 0.008 | 0.773 ± 0.021 | 0.779 ± 0.016 | 0.803 ± 0.018 | 0.815 ± 0.026 | 0.818 ± 0.019 | 0.812 ± 0.031 |
| D3 | 0.314 ± 0.131 | 0.348 ± 0.064 | 0.459 ± 0.045 | 0.108 ± 0.096 | 0.396 ± 0.029 | 0.400 ± 0.022 | 0.306 ± 0.082 | 0.339 ± 0.046 | 0.292 ± 0.076 | 0.396 ± 0.023 |
| D4 | 0.804 ± 0.029 | 0.809 ± 0.017 | 0.809 ± 0.017 | 0.816 ± 0.006 | 0.758 ± 0.018 | 0.754 ± 0.015 | 0.812 ± 0.048 | 0.780 ± 0.012 | 0.814 ± 0.021 | 0.792 ± 0.008 |
| D6 | 0.729 ± 0.072 | 0.734 ± 0.072 | 0.734 ± 0.072 | 0.729 ± 0.042 | 0.684 ± 0.075 | 0.678 ± 0.043 | 0.714 ± 0.072 | 0.646 ± 0.065 | 0.726 ± 0.051 | 0.693 ± 0.087 |
| D7 | 0.523 ± 0.045 | 0.541 ± 0.031 | 0.536 ± 0.036 | 0.316 ± 0.280 | 0.501 ± 0.050 | 0.484 ± 0.056 | 0.448 ± 0.050 | 0.504 ± 0.026 | 0.420 ± 0.196 | 0.497 ± 0.037 |

Accuracy, precision, recall, ROC-AUC, balanced accuracy and MCC tables: `results/comparisons/result_tables_1_to_4__vNNN.xlsx`.

## 3. Do ensembles beat the best single classifier?

| dataset_id | view | best_base | best_base_f1 | best_ensemble | best_ensemble_f1 | delta_f1 | ensemble_beats_base |
|---|---|---|---|---|---|---|---|
| D1 | as_provided | LogReg | 1.000 | adaboost | 1.000 | 0.000 | False |
| D1 | leakage_controlled | SVM | 0.818 | prob_averaging | 0.821 | 0.002 | True |
| D2 | as_provided | SVM | 0.983 | xgboost | 0.985 | 0.002 | True |
| D2 | leakage_controlled | SVM | 0.832 | hard_voting | 0.832 | -0.001 | False |
| D3 | as_provided | LogReg | 0.981 | adaboost | 1.000 | 0.019 | True |
| D3 | leakage_controlled | NaiveBayes | 0.500 | weighted_soft_voting | 0.459 | -0.041 | False |
| D4 | as_provided | LogReg | 0.989 | adaboost | 0.987 | -0.002 | False |
| D4 | leakage_controlled | LogReg | 0.819 | prob_averaging | 0.816 | -0.003 | False |
| D6 | as_provided | LogReg | 0.962 | soft_voting | 0.962 | 0.000 | True |
| D6 | leakage_controlled | KNN | 0.763 | soft_voting | 0.734 | -0.029 | False |
| D7 | as_provided | LogReg | 0.964 | adaboost | 0.979 | 0.015 | True |
| D7 | leakage_controlled | NaiveBayes | 0.580 | soft_voting | 0.541 | -0.039 | False |

## 4. Feature-selection report (per outer fold, training data only)

| dataset_id | view | method | n_units_original | n_cols_original | n_units_selected_mean | reduction_units_pct_mean | reduction_cols_pct_mean | selection_time_s_mean | stability_jaccard | units_selected_in_majority |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | as_provided | ga | 16 | 28 | 14.667 | 8.333 | 15.476 | 0.719 | 0.833 | A9;A4;A1;A7;A5;A10;A6;Who_completed_the_test;A8;A2;Jaundice;Sex;Ethnicity;Family_mem_with_ASD;A3;Age_Mons |
| D1 | as_provided | mi | 16 | 28 | 12.000 | 25.000 | 35.714 | 0.589 | 0.846 | A9;A4;A7;A2;A5;A10;A3;A6;A8;A1;Age_Mons;Ethnicity;Sex |
| D1 | leakage_controlled | ga | 6 | 18 | 1.333 | 77.778 | 75.926 | 0.506 | 0.333 | Family_mem_with_ASD |
| D1 | leakage_controlled | mi | 6 | 18 | 2.000 | 66.667 | 55.556 | 0.266 | 0.333 | Age_Mons;Ethnicity;Sex |
| D2 | as_provided | ga | 25 | 43 | 19.667 | 21.333 | 15.504 | 1.030 | 0.660 | A9;A8;A10_Autism_Spectrum_Quotient;A5;Social_Behavioural_Issues;Global_developmental_delay_intellectual_disability;Speech_Delay_Language_Disorder;A2;Sex;A4;Ethnicity;A6;A1;A3;Anxiety_disorder;Who_completed_the_test;Learning_disorder;Childhood_Autism_Rating_Scale;A7;Depression;Jaundice |
| D2 | as_provided | mi | 25 | 43 | 22.000 | 12.000 | 13.178 | 1.170 | 0.861 | A9;Social_Responsiveness_Scale;Genetic_Disorders;A8;A10_Autism_Spectrum_Quotient;A5;A3;Anxiety_disorder;Social_Behavioural_Issues;Global_developmental_delay_intellectual_disability;Learning_disorder;Speech_Delay_Language_Disorder;A2;Sex;A4;A7;Ethnicity;Depression;A6;A1;Family_mem_with_ASD |
| D2 | leakage_controlled | ga | 13 | 31 | 7.000 | 46.154 | 19.355 | 0.856 | 0.448 | Ethnicity;Family_mem_with_ASD;Who_completed_the_test;Anxiety_disorder;Genetic_Disorders |
| D2 | leakage_controlled | mi | 13 | 31 | 5.333 | 58.974 | 33.333 | 0.621 | 0.244 | Ethnicity;Sex |
| D3 | as_provided | ga | 18 | 95 | 15.667 | 12.963 | 26.316 | 1.529 | 0.741 | A4_Score;ethnicity;A1_Score;A2_Score;A6_Score;A8_Score;A3_Score;A7_Score;A5_Score;A9_Score;A10_Score;relation;austim;contry_of_res;used_app_before;jundice;age;gender |
| D3 | as_provided | mi | 18 | 95 | 11.333 | 37.037 | 78.596 | 1.025 | 0.944 | A4_Score;A6_Score;A1_Score;A2_Score;A8_Score;A3_Score;A7_Score;A5_Score;A9_Score;A10_Score;ethnicity |
| D3 | leakage_controlled | ga | 8 | 85 | 7.000 | 12.500 | 2.353 | 0.840 | 0.833 | austim;contry_of_res;gender;used_app_before;jundice;ethnicity;relation |
| D3 | leakage_controlled | mi | 8 | 85 | 5.667 | 29.167 | 2.745 | 0.683 | 0.621 | relation;austim;contry_of_res;ethnicity;jundice |
| D4 | as_provided | ga | 15 | 26 | 13.667 | 8.889 | 19.231 | 0.780 | 0.822 | A9;A4;A7;A1;Age;A10;A3;A6;A8;A2;Who_is_completing_the_test;A5;Gender;Region;Family_member_with_ASD_history |
| D4 | as_provided | mi | 15 | 26 | 12.333 | 17.778 | 10.256 | 0.552 | 0.897 | A9;A4;A7;A1;A5;A10;A3;A6;Region;A8;A2;Age;Family_member_with_ASD_history |
| D4 | leakage_controlled | ga | 5 | 16 | 2.333 | 53.333 | 62.500 | 0.359 | 0.133 | Gender;Age |
| D4 | leakage_controlled | mi | 5 | 16 | 4.000 | 20.000 | 6.250 | 0.210 | 1.000 | Who_is_completing_the_test;Region;Family_member_with_ASD_history;Age |
| D6 | as_provided | ga | 19 | 61 | 13.000 | 31.579 | 40.437 | 1.207 | 0.530 | A3_Score;A7_Score;A5_Score;used_app_before;jundice;gender;relation;A2_Score;contry_of_res;A9_Score;A10_Score;A6_Score;A8_Score;age_desc_12_16_years;age |
| D6 | as_provided | mi | 19 | 61 | 12.333 | 35.088 | 33.880 | 0.939 | 0.533 | A4_Score;A6_Score;A8_Score;A3_Score;A5_Score;A10_Score;relation;ethnicity;A1_Score;A2_Score;A7_Score;contry_of_res;A9_Score;age |
| D6 | leakage_controlled | ga | 9 | 51 | 5.000 | 44.444 | 19.608 | 0.776 | 0.508 | contry_of_res;age;relation;age_desc_12_16_years;gender;used_app_before |
| D6 | leakage_controlled | mi | 9 | 51 | 3.000 | 66.667 | 21.569 | 0.543 | 0.378 | contry_of_res;age;ethnicity |
| D7 | as_provided | ga | 18 | 81 | 16.333 | 9.259 | 3.704 | 1.375 | 0.815 | A4_Score;austim;ethnicity;A1_Score;A2_Score;A6_Score;A8_Score;A3_Score;A7_Score;contry_of_res;A5_Score;A9_Score;A10_Score;relation;used_app_before;jundice;age;gender |
| D7 | as_provided | mi | 18 | 81 | 10.000 | 44.444 | 87.654 | 0.950 | 1.000 | A4_Score;A1_Score;A6_Score;A8_Score;A2_Score;A3_Score;A7_Score;A5_Score;A9_Score;A10_Score |
| D7 | leakage_controlled | ga | 8 | 71 | 5.333 | 33.333 | 31.455 | 0.833 | 0.444 | relation;gender;ethnicity;contry_of_res;used_app_before;jundice |
| D7 | leakage_controlled | mi | 8 | 71 | 5.667 | 29.167 | 3.286 | 0.630 | 0.542 | relation;contry_of_res;ethnicity;austim;gender;used_app_before |

`stability_jaccard` = mean pairwise Jaccard similarity of the selected sets across folds (1 = identical every fold).

## 5. Reduced datasets

### TABLE 3 - base classifiers on reduced data (F1)

**as_provided - MI**

| Dataset | KNN | SVM | Logistic Regression | Naive Bayes | Decision Tree |
|---|---|---|---|---|---|
| D1 | 0.961 ± 0.007 | 0.985 ± 0.009 | 0.999 ± 0.001 | 0.970 ± 0.007 | 0.926 ± 0.012 |
| D2 | 0.966 ± 0.002 | 0.986 ± 0.001 | 0.974 ± 0.001 | 0.856 ± 0.015 | 0.917 ± 0.023 |
| D3 | 0.912 ± 0.011 | 0.956 ± 0.013 | 0.997 ± 0.005 | 0.931 ± 0.011 | 0.811 ± 0.039 |
| D4 | 0.954 ± 0.028 | 0.982 ± 0.000 | 0.991 ± 0.008 | 0.965 ± 0.025 | 0.929 ± 0.042 |
| D6 | 0.863 ± 0.040 | 0.931 ± 0.025 | 0.939 ± 0.026 | 0.917 ± 0.032 | 0.862 ± 0.043 |
| D7 | 0.930 ± 0.010 | 0.949 ± 0.017 | 0.990 ± 0.018 | 0.965 ± 0.027 | 0.861 ± 0.053 |

**as_provided - GA**

| Dataset | KNN | SVM | Logistic Regression | Naive Bayes | Decision Tree |
|---|---|---|---|---|---|
| D1 | 0.956 ± 0.003 | 0.980 ± 0.007 | 0.996 ± 0.007 | 0.966 ± 0.004 | 0.923 ± 0.011 |
| D2 | 0.965 ± 0.005 | 0.979 ± 0.013 | 0.968 ± 0.005 | 0.862 ± 0.013 | 0.924 ± 0.021 |
| D3 | 0.890 ± 0.030 | 0.949 ± 0.012 | 0.986 ± 0.012 | 0.919 ± 0.020 | 0.814 ± 0.023 |
| D4 | 0.957 ± 0.025 | 0.975 ± 0.015 | 0.983 ± 0.022 | 0.972 ± 0.013 | 0.941 ± 0.027 |
| D6 | 0.842 ± 0.029 | 0.913 ± 0.055 | 0.924 ± 0.072 | 0.889 ± 0.057 | 0.802 ± 0.092 |
| D7 | 0.834 ± 0.005 | 0.940 ± 0.034 | 0.968 ± 0.022 | 0.919 ± 0.037 | 0.864 ± 0.048 |

**leakage_controlled - MI**

| Dataset | KNN | SVM | Logistic Regression | Naive Bayes | Decision Tree |
|---|---|---|---|---|---|
| D1 | 0.801 ± 0.011 | 0.816 ± 0.001 | 0.813 ± 0.003 | 0.800 ± 0.017 | 0.806 ± 0.008 |
| D2 | 0.766 ± 0.067 | 0.812 ± 0.038 | 0.804 ± 0.027 | 0.784 ± 0.031 | 0.798 ± 0.029 |
| D3 | 0.351 ± 0.028 | 0.240 ± 0.159 | 0.352 ± 0.077 | 0.491 ± 0.031 | 0.217 ± 0.054 |
| D4 | 0.787 ± 0.031 | 0.827 ± 0.033 | 0.820 ± 0.035 | 0.780 ± 0.026 | 0.811 ± 0.022 |
| D6 | 0.644 ± 0.038 | 0.716 ± 0.131 | 0.731 ± 0.119 | 0.698 ± 0.093 | 0.645 ± 0.102 |
| D7 | 0.523 ± 0.030 | 0.495 ± 0.064 | 0.500 ± 0.064 | 0.581 ± 0.033 | 0.432 ± 0.188 |

**leakage_controlled - GA**

| Dataset | KNN | SVM | Logistic Regression | Naive Bayes | Decision Tree |
|---|---|---|---|---|---|
| D1 | 0.813 ± 0.007 | 0.817 ± 0.001 | 0.815 ± 0.004 | 0.806 ± 0.021 | 0.817 ± 0.001 |
| D2 | 0.794 ± 0.040 | 0.828 ± 0.012 | 0.804 ± 0.023 | 0.755 ± 0.007 | 0.828 ± 0.008 |
| D3 | 0.336 ± 0.027 | 0.258 ± 0.198 | 0.366 ± 0.072 | 0.508 ± 0.043 | 0.250 ± 0.180 |
| D4 | 0.494 ± 0.429 | 0.808 ± 0.009 | 0.811 ± 0.005 | 0.795 ± 0.032 | 0.781 ± 0.031 |
| D6 | 0.679 ± 0.047 | 0.718 ± 0.061 | 0.723 ± 0.099 | 0.701 ± 0.063 | 0.665 ± 0.059 |
| D7 | 0.463 ± 0.101 | 0.444 ± 0.065 | 0.533 ± 0.111 | 0.589 ± 0.057 | 0.467 ± 0.140 |

### TABLE 4 - ensembles on reduced data (F1)

**as_provided - MI**

| Dataset | Hard Voting | Soft Voting | Weighted Voting | Probability Averaging | Bagging | Random Forest | AdaBoost | Gradient Boosting | Stacking (LR meta) | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 0.990 ± 0.003 | 0.985 ± 0.009 | 0.986 ± 0.010 | 0.988 ± 0.005 | 0.952 ± 0.004 | 0.968 ± 0.006 | 1.000 ± 0.000 | 0.979 ± 0.011 | 0.996 ± 0.004 | 0.985 ± 0.006 |
| D2 | 0.981 ± 0.002 | 0.977 ± 0.005 | 0.981 ± 0.003 | 0.976 ± 0.006 | 0.965 ± 0.011 | 0.977 ± 0.003 | 0.973 ± 0.003 | 0.979 ± 0.004 | 0.987 ± 0.006 | 0.984 ± 0.003 |
| D3 | 0.960 ± 0.001 | 0.954 ± 0.010 | 0.960 ± 0.001 | 0.951 ± 0.017 | 0.899 ± 0.018 | 0.932 ± 0.009 | 1.000 ± 0.000 | 0.948 ± 0.010 | 0.960 ± 0.007 | 0.965 ± 0.005 |
| D4 | 0.973 ± 0.020 | 0.973 ± 0.025 | 0.973 ± 0.025 | 0.980 ± 0.007 | 0.968 ± 0.024 | 0.974 ± 0.007 | 0.989 ± 0.015 | 0.965 ± 0.019 | 0.981 ± 0.013 | 0.974 ± 0.015 |
| D6 | 0.932 ± 0.023 | 0.931 ± 0.025 | 0.931 ± 0.025 | 0.931 ± 0.041 | 0.892 ± 0.030 | 0.924 ± 0.016 | 0.930 ± 0.025 | 0.899 ± 0.014 | 0.930 ± 0.040 | 0.937 ± 0.037 |
| D7 | 0.972 ± 0.006 | 0.969 ± 0.000 | 0.972 ± 0.006 | 0.982 ± 0.012 | 0.894 ± 0.037 | 0.939 ± 0.053 | 0.990 ± 0.018 | 0.913 ± 0.064 | 0.979 ± 0.010 | 0.930 ± 0.050 |

**as_provided - GA**

| Dataset | Hard Voting | Soft Voting | Weighted Voting | Probability Averaging | Bagging | Random Forest | AdaBoost | Gradient Boosting | Stacking (LR meta) | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 0.982 ± 0.007 | 0.982 ± 0.012 | 0.983 ± 0.011 | 0.981 ± 0.011 | 0.952 ± 0.008 | 0.966 ± 0.011 | 0.997 ± 0.006 | 0.969 ± 0.006 | 0.988 ± 0.010 | 0.978 ± 0.008 |
| D2 | 0.976 ± 0.007 | 0.975 ± 0.008 | 0.976 ± 0.010 | 0.974 ± 0.010 | 0.966 ± 0.012 | 0.969 ± 0.012 | 0.973 ± 0.004 | 0.975 ± 0.006 | 0.981 ± 0.010 | 0.979 ± 0.012 |
| D3 | 0.943 ± 0.021 | 0.940 ± 0.019 | 0.951 ± 0.009 | 0.931 ± 0.020 | 0.888 ± 0.006 | 0.927 ± 0.020 | 1.000 ± 0.000 | 0.946 ± 0.013 | 0.957 ± 0.005 | 0.965 ± 0.017 |
| D4 | 0.977 ± 0.014 | 0.973 ± 0.019 | 0.973 ± 0.019 | 0.975 ± 0.016 | 0.963 ± 0.024 | 0.971 ± 0.016 | 0.984 ± 0.023 | 0.963 ± 0.020 | 0.981 ± 0.013 | 0.972 ± 0.021 |
| D6 | 0.913 ± 0.055 | 0.885 ± 0.083 | 0.885 ± 0.083 | 0.922 ± 0.039 | 0.873 ± 0.055 | 0.882 ± 0.088 | 0.909 ± 0.064 | 0.871 ± 0.066 | 0.930 ± 0.025 | 0.862 ± 0.139 |
| D7 | 0.951 ± 0.022 | 0.937 ± 0.028 | 0.944 ± 0.026 | 0.940 ± 0.022 | 0.876 ± 0.057 | 0.929 ± 0.041 | 0.979 ± 0.010 | 0.904 ± 0.051 | 0.939 ± 0.028 | 0.913 ± 0.036 |

**leakage_controlled - MI**

| Dataset | Hard Voting | Soft Voting | Weighted Voting | Probability Averaging | Bagging | Random Forest | AdaBoost | Gradient Boosting | Stacking (LR meta) | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 0.814 ± 0.003 | 0.815 ± 0.004 | 0.814 ± 0.003 | 0.816 ± 0.004 | 0.792 ± 0.023 | 0.788 ± 0.030 | 0.810 ± 0.002 | 0.812 ± 0.010 | 0.816 ± 0.005 | 0.814 ± 0.004 |
| D2 | 0.809 ± 0.037 | 0.809 ± 0.035 | 0.809 ± 0.035 | 0.809 ± 0.035 | 0.793 ± 0.023 | 0.795 ± 0.025 | 0.802 ± 0.030 | 0.807 ± 0.035 | 0.804 ± 0.030 | 0.807 ± 0.032 |
| D3 | 0.285 ± 0.128 | 0.363 ± 0.062 | 0.437 ± 0.015 | 0.083 ± 0.073 | 0.434 ± 0.011 | 0.433 ± 0.011 | 0.253 ± 0.058 | 0.311 ± 0.058 | 0.318 ± 0.127 | 0.398 ± 0.106 |
| D4 | 0.815 ± 0.028 | 0.815 ± 0.023 | 0.815 ± 0.023 | 0.813 ± 0.006 | 0.773 ± 0.032 | 0.764 ± 0.022 | 0.812 ± 0.048 | 0.796 ± 0.030 | 0.831 ± 0.027 | 0.802 ± 0.023 |
| D6 | 0.713 ± 0.099 | 0.704 ± 0.094 | 0.704 ± 0.094 | 0.728 ± 0.112 | 0.696 ± 0.118 | 0.730 ± 0.113 | 0.685 ± 0.137 | 0.720 ± 0.114 | 0.699 ± 0.088 | 0.696 ± 0.114 |
| D7 | 0.538 ± 0.028 | 0.536 ± 0.022 | 0.531 ± 0.018 | 0.326 ± 0.286 | 0.479 ± 0.027 | 0.481 ± 0.033 | 0.475 ± 0.042 | 0.499 ± 0.020 | 0.385 ± 0.201 | 0.468 ± 0.076 |

**leakage_controlled - GA**

| Dataset | Hard Voting | Soft Voting | Weighted Voting | Probability Averaging | Bagging | Random Forest | AdaBoost | Gradient Boosting | Stacking (LR meta) | XGBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 0.815 ± 0.004 | 0.815 ± 0.004 | 0.815 ± 0.004 | 0.815 ± 0.004 | 0.817 ± 0.001 | 0.817 ± 0.001 | 0.815 ± 0.004 | 0.817 ± 0.001 | 0.815 ± 0.004 | 0.817 ± 0.001 |
| D2 | 0.824 ± 0.013 | 0.824 ± 0.012 | 0.823 ± 0.012 | 0.827 ± 0.009 | 0.782 ± 0.046 | 0.791 ± 0.033 | 0.815 ± 0.008 | 0.813 ± 0.031 | 0.825 ± 0.012 | 0.818 ± 0.023 |
| D3 | 0.281 ± 0.193 | 0.351 ± 0.104 | 0.471 ± 0.053 | 0.089 ± 0.082 | 0.394 ± 0.068 | 0.394 ± 0.067 | 0.312 ± 0.082 | 0.313 ± 0.097 | 0.341 ± 0.045 | 0.388 ± 0.022 |
| D4 | 0.801 ± 0.022 | 0.809 ± 0.007 | 0.809 ± 0.007 | 0.815 ± 0.003 | 0.775 ± 0.037 | 0.775 ± 0.036 | 0.804 ± 0.016 | 0.791 ± 0.023 | 0.808 ± 0.010 | 0.788 ± 0.024 |
| D6 | 0.717 ± 0.057 | 0.682 ± 0.055 | 0.693 ± 0.037 | 0.716 ± 0.056 | 0.683 ± 0.055 | 0.664 ± 0.062 | 0.716 ± 0.087 | 0.683 ± 0.099 | 0.705 ± 0.048 | 0.706 ± 0.094 |
| D7 | 0.472 ± 0.091 | 0.477 ± 0.096 | 0.470 ± 0.089 | 0.370 ± 0.211 | 0.441 ± 0.063 | 0.425 ± 0.055 | 0.310 ± 0.272 | 0.465 ± 0.051 | 0.384 ± 0.203 | 0.415 ± 0.035 |

## 6. Original vs reduced (paired on identical folds)

| dataset_id | view | fs_method | stage | n_models | mean_delta_f1 | share_models_improved | mean_delta_accuracy | mean_delta_roc_auc | mean_delta_fit_time_s | mean_delta_predict_time_s | mean_delta_complexity | reduction_cols_pct | reduction_units_pct | mean_f1_std_orig | mean_f1_std_red |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | as_provided | ga | stage4_base | 5 | -0.002 | 0.000 | -0.003 | -0.001 | -0.004 | -0.001 | -5.333 | 15.476 | 8.333 | 0.005 | 0.006 |
| D1 | as_provided | ga | stage4_ensemble | 10 | -0.005 | 0.000 | -0.007 | -0.001 | -0.022 | -0.002 | 12.667 | 15.476 | 8.333 | 0.007 | 0.009 |
| D1 | as_provided | mi | stage4_base | 5 | 0.002 | 0.800 | 0.003 | 0.002 | -0.005 | -0.001 | -9.267 | 35.714 | 25.000 | 0.005 | 0.007 |
| D1 | as_provided | mi | stage4_ensemble | 10 | -0.000 | 0.400 | -0.000 | 0.000 | -0.037 | -0.003 | -96.733 | 35.714 | 25.000 | 0.007 | 0.006 |
| D1 | leakage_controlled | ga | stage4_base | 5 | 0.010 | 0.600 | -0.001 | -0.079 | -0.013 | -0.002 | -26.933 | 75.926 | 77.778 | 0.013 | 0.007 |
| D1 | leakage_controlled | ga | stage4_ensemble | 10 | 0.009 | 0.600 | -0.003 | -0.096 | -0.076 | -0.009 | -4663.933 | 75.926 | 77.778 | 0.011 | 0.003 |
| D1 | leakage_controlled | mi | stage4_base | 5 | 0.004 | 0.200 | -0.002 | -0.030 | -0.007 | -0.002 | -16.067 | 55.556 | 66.667 | 0.013 | 0.008 |
| D1 | leakage_controlled | mi | stage4_ensemble | 10 | 0.002 | 0.500 | -0.003 | -0.035 | -0.043 | -0.005 | -3107.467 | 55.556 | 66.667 | 0.011 | 0.009 |
| D2 | as_provided | ga | stage4_base | 5 | 0.002 | 0.600 | 0.003 | 0.001 | -0.009 | -0.002 | -12.400 | 15.504 | 21.333 | 0.008 | 0.011 |
| D2 | as_provided | ga | stage4_ensemble | 10 | -0.002 | 0.200 | -0.003 | -0.002 | -0.038 | -0.003 | 63.067 | 15.504 | 21.333 | 0.003 | 0.009 |
| D2 | as_provided | mi | stage4_base | 5 | 0.002 | 1.000 | 0.003 | 0.001 | 0.008 | 0.002 | -12.133 | 13.178 | 12.000 | 0.008 | 0.008 |
| D2 | as_provided | mi | stage4_ensemble | 10 | 0.001 | 0.700 | 0.002 | 0.001 | 0.073 | 0.007 | -88.667 | 13.178 | 12.000 | 0.003 | 0.005 |
| D2 | leakage_controlled | ga | stage4_base | 5 | -0.003 | 0.400 | -0.002 | -0.003 | -0.009 | -0.001 | -11.400 | 19.355 | 46.154 | 0.014 | 0.018 |
| D2 | leakage_controlled | ga | stage4_ensemble | 10 | 0.003 | 0.600 | 0.001 | 0.010 | -0.054 | -0.005 | -2415.267 | 19.355 | 46.154 | 0.018 | 0.020 |
| D2 | leakage_controlled | mi | stage4_base | 5 | -0.012 | 0.200 | -0.006 | -0.019 | 0.006 | 0.001 | -15.867 | 33.333 | 58.974 | 0.014 | 0.038 |
| D2 | leakage_controlled | mi | stage4_ensemble | 10 | -0.006 | 0.200 | -0.001 | -0.017 | 0.036 | 0.005 | -3565.733 | 33.333 | 58.974 | 0.018 | 0.032 |
| D3 | as_provided | ga | stage4_base | 5 | 0.009 | 1.000 | 0.005 | 0.003 | -0.013 | -0.002 | -17.267 | 26.316 | 12.963 | 0.018 | 0.020 |
| D3 | as_provided | ga | stage4_ensemble | 10 | 0.009 | 0.800 | 0.004 | 0.002 | -0.088 | -0.005 | -112.600 | 26.316 | 12.963 | 0.011 | 0.013 |
| D3 | as_provided | mi | stage4_base | 5 | 0.019 | 0.800 | 0.010 | 0.006 | -0.031 | -0.002 | -50.600 | 78.596 | 37.037 | 0.018 | 0.016 |
| D3 | as_provided | mi | stage4_ensemble | 10 | 0.017 | 0.800 | 0.008 | 0.003 | -0.198 | -0.009 | -400.867 | 78.596 | 37.037 | 0.011 | 0.008 |
| D3 | leakage_controlled | ga | stage4_base | 5 | -0.008 | 0.600 | -0.007 | 0.006 | -0.003 | -0.001 | -3.933 | 2.353 | 12.500 | 0.086 | 0.104 |
| D3 | leakage_controlled | ga | stage4_ensemble | 10 | -0.003 | 0.400 | 0.001 | 0.005 | -0.031 | -0.004 | -434.267 | 2.353 | 12.500 | 0.061 | 0.081 |
| D3 | leakage_controlled | mi | stage4_base | 5 | -0.021 | 0.200 | -0.008 | 0.010 | -0.004 | -0.001 | -5.133 | 2.745 | 29.167 | 0.086 | 0.070 |
| D3 | leakage_controlled | mi | stage4_ensemble | 10 | -0.004 | 0.500 | -0.000 | 0.006 | -0.032 | -0.004 | -624.067 | 2.745 | 29.167 | 0.061 | 0.065 |
| D4 | as_provided | ga | stage4_base | 5 | 0.002 | 0.600 | 0.002 | 0.001 | -0.012 | -0.002 | -3.933 | 19.231 | 8.889 | 0.021 | 0.021 |
| D4 | as_provided | ga | stage4_ensemble | 10 | -0.002 | 0.300 | -0.002 | -0.002 | -0.018 | -0.001 | -17.333 | 19.231 | 8.889 | 0.016 | 0.019 |
| D4 | as_provided | mi | stage4_base | 5 | -0.000 | 0.600 | 0.000 | -0.000 | -0.007 | -0.002 | -2.867 | 10.256 | 17.778 | 0.021 | 0.021 |
| D4 | as_provided | mi | stage4_ensemble | 10 | 0.000 | 0.400 | 0.000 | -0.000 | -0.023 | -0.003 | 44.800 | 10.256 | 17.778 | 0.016 | 0.017 |
| D4 | leakage_controlled | ga | stage4_base | 5 | -0.054 | 0.200 | -0.050 | -0.147 | -0.006 | -0.001 | -10.933 | 62.500 | 53.333 | 0.029 | 0.101 |
| D4 | leakage_controlled | ga | stage4_ensemble | 10 | 0.003 | 0.500 | -0.019 | -0.153 | -0.041 | -0.004 | -1519.067 | 62.500 | 53.333 | 0.019 | 0.018 |
| D4 | leakage_controlled | mi | stage4_base | 5 | 0.013 | 0.800 | 0.020 | 0.013 | 0.000 | 0.000 | -1.733 | 6.250 | 20.000 | 0.029 | 0.029 |
| D4 | leakage_controlled | mi | stage4_ensemble | 10 | 0.009 | 0.800 | 0.018 | 0.010 | 0.002 | 0.000 | -160.200 | 6.250 | 20.000 | 0.019 | 0.026 |
| D6 | as_provided | ga | stage4_base | 5 | -0.039 | 0.000 | -0.043 | -0.031 | -0.010 | -0.002 | -14.933 | 40.437 | 31.579 | 0.028 | 0.061 |
| D6 | as_provided | ga | stage4_ensemble | 10 | -0.045 | 0.000 | -0.051 | -0.032 | -0.061 | -0.003 | -3.533 | 40.437 | 31.579 | 0.022 | 0.070 |
| D6 | as_provided | mi | stage4_base | 5 | -0.010 | 0.400 | -0.014 | -0.019 | -0.008 | -0.001 | -13.933 | 33.880 | 35.088 | 0.028 | 0.033 |
| D6 | as_provided | mi | stage4_ensemble | 10 | -0.014 | 0.200 | -0.019 | -0.007 | -0.041 | -0.002 | -58.600 | 33.880 | 35.088 | 0.022 | 0.028 |
| D6 | leakage_controlled | ga | stage4_base | 5 | -0.018 | 0.400 | -0.029 | -0.075 | -0.003 | -0.000 | -6.133 | 19.608 | 44.444 | 0.059 | 0.066 |
| D6 | leakage_controlled | ga | stage4_ensemble | 10 | -0.010 | 0.300 | -0.013 | -0.001 | -0.015 | -0.000 | -25.667 | 19.608 | 44.444 | 0.065 | 0.065 |
| D6 | leakage_controlled | mi | stage4_base | 5 | -0.028 | 0.400 | -0.015 | -0.029 | -0.003 | -0.000 | -8.067 | 21.569 | 66.667 | 0.059 | 0.097 |
| D6 | leakage_controlled | mi | stage4_ensemble | 10 | 0.001 | 0.400 | 0.017 | -0.026 | -0.025 | -0.002 | -96.067 | 21.569 | 66.667 | 0.065 | 0.108 |
| D7 | as_provided | ga | stage4_base | 5 | 0.004 | 0.800 | 0.005 | 0.004 | 0.003 | -0.000 | -3.133 | 3.704 | 9.259 | 0.030 | 0.029 |
| D7 | as_provided | ga | stage4_ensemble | 10 | 0.002 | 0.600 | 0.002 | 0.000 | -0.009 | -0.001 | -1.867 | 3.704 | 9.259 | 0.030 | 0.032 |
| D7 | as_provided | mi | stage4_base | 5 | 0.038 | 1.000 | 0.040 | 0.021 | -0.027 | -0.003 | -50.200 | 87.654 | 44.444 | 0.030 | 0.025 |
| D7 | as_provided | mi | stage4_ensemble | 10 | 0.025 | 1.000 | 0.024 | 0.008 | -0.163 | -0.008 | -377.400 | 87.654 | 44.444 | 0.030 | 0.026 |
| D7 | leakage_controlled | ga | stage4_base | 5 | -0.006 | 0.600 | -0.021 | -0.020 | -0.004 | -0.001 | -15.667 | 31.455 | 33.333 | 0.077 | 0.095 |
| D7 | leakage_controlled | ga | stage4_ensemble | 10 | -0.054 | 0.100 | -0.027 | -0.003 | -0.025 | -0.002 | -817.200 | 31.455 | 33.333 | 0.081 | 0.117 |
| D7 | leakage_controlled | mi | stage4_base | 5 | 0.001 | 0.600 | -0.002 | -0.001 | -0.004 | -0.001 | -4.200 | 3.286 | 29.167 | 0.077 | 0.076 |
| D7 | leakage_controlled | mi | stage4_ensemble | 10 | -0.005 | 0.300 | -0.006 | 0.006 | -0.029 | -0.004 | -400.000 | 3.286 | 29.167 | 0.081 | 0.075 |

`mean_delta_f1` > 0 means the reduced feature set scored higher on average over all models. Fewer features do not automatically mean better scores - check `share_models_improved`, the paired Wilcoxon p-values in `results/comparisons/original_vs_reduced_by_model__vNNN.csv`, fold stability (`mean_f1_std_*`) and the time/complexity deltas.

## 7. Research extension: GA-optimised adaptive weighted stacking (GA-AWS)

| dataset_id | view | fs_method | comparator | n_folds | ga_aws_f1_mean | comparator_f1_mean | delta_f1_mean | folds_better | folds_tied | folds_worse | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D4 | as_provided | none | best individual classifier (LogReg) | 3 | 0.986 | 0.989 | -0.003 | 1 | 0 | 2 |  |
| D4 | as_provided | none | soft_voting | 3 | 0.986 | 0.973 | 0.013 | 2 | 1 | 0 |  |
| D4 | as_provided | none | stacking_lr | 3 | 0.986 | 0.983 | 0.003 | 2 | 1 | 0 |  |
| D4 | as_provided | none | random_forest | 3 | 0.986 | 0.976 | 0.010 | 3 | 0 | 0 |  |
| D4 | as_provided | none | adaboost | 3 | 0.986 | 0.987 | -0.001 | 1 | 0 | 2 |  |
| D4 | as_provided | none | best feature-selected model (MI: LogReg) | 3 | 0.986 | 0.991 | -0.005 | 0 | 0 | 3 |  |
| D4 | as_provided | none | best feature-selected model (GA: adaboost) | 3 | 0.986 | 0.984 | 0.002 | 1 | 0 | 2 |  |
| D4 | leakage_controlled | none | best individual classifier (LogReg) | 3 | 0.810 | 0.819 | -0.009 | 2 | 0 | 1 |  |
| D4 | leakage_controlled | none | soft_voting | 3 | 0.810 | 0.809 | 0.001 | 2 | 0 | 1 |  |
| D4 | leakage_controlled | none | stacking_lr | 3 | 0.810 | 0.814 | -0.004 | 1 | 0 | 2 |  |
| D4 | leakage_controlled | none | random_forest | 3 | 0.810 | 0.754 | 0.056 | 3 | 0 | 0 |  |
| D4 | leakage_controlled | none | adaboost | 3 | 0.810 | 0.812 | -0.002 | 2 | 0 | 1 |  |
| D4 | leakage_controlled | none | best feature-selected model (MI: stacking_lr) | 3 | 0.810 | 0.831 | -0.021 | 0 | 0 | 3 |  |
| D4 | leakage_controlled | none | best feature-selected model (GA: prob_averaging) | 3 | 0.810 | 0.815 | -0.005 | 0 | 1 | 2 |  |
| D6 | as_provided | none | best individual classifier (LogReg) | 3 | 0.977 | 0.962 | 0.015 | 1 | 2 | 0 |  |
| D6 | as_provided | none | soft_voting | 3 | 0.977 | 0.962 | 0.015 | 1 | 1 | 1 |  |
| D6 | as_provided | none | stacking_lr | 3 | 0.977 | 0.961 | 0.016 | 2 | 1 | 0 |  |
| D6 | as_provided | none | random_forest | 3 | 0.977 | 0.932 | 0.045 | 3 | 0 | 0 |  |
| D6 | as_provided | none | adaboost | 3 | 0.977 | 0.929 | 0.048 | 3 | 0 | 0 |  |
| D6 | as_provided | none | best feature-selected model (MI: LogReg) | 3 | 0.977 | 0.939 | 0.037 | 2 | 1 | 0 |  |
| D6 | as_provided | none | best feature-selected model (GA: stacking_lr) | 3 | 0.977 | 0.930 | 0.047 | 3 | 0 | 0 |  |
| D6 | leakage_controlled | ga | best individual classifier (LogReg) | 3 | 0.701 | 0.723 | -0.022 | 1 | 0 | 2 |  |
| D6 | leakage_controlled | ga | soft_voting | 3 | 0.701 | 0.682 | 0.019 | 3 | 0 | 0 |  |
| D6 | leakage_controlled | ga | stacking_lr | 3 | 0.701 | 0.705 | -0.004 | 1 | 0 | 2 |  |
| D6 | leakage_controlled | ga | random_forest | 3 | 0.701 | 0.664 | 0.037 | 3 | 0 | 0 |  |
| D6 | leakage_controlled | ga | adaboost | 3 | 0.701 | 0.716 | -0.014 | 1 | 0 | 2 |  |
| D6 | leakage_controlled | ga | best feature-selected model (MI: LogReg) | 3 | 0.701 | 0.731 | -0.030 | 1 | 0 | 2 |  |
| D6 | leakage_controlled | ga | best feature-selected model (GA: LogReg) | 3 | 0.701 | 0.723 | -0.022 | 1 | 0 | 2 |  |
| D6 | leakage_controlled | none | best individual classifier (KNN) | 3 | 0.734 | 0.763 | -0.030 | 1 | 0 | 2 |  |
| D6 | leakage_controlled | none | soft_voting | 3 | 0.734 | 0.734 | -0.000 | 2 | 0 | 1 |  |
| D6 | leakage_controlled | none | stacking_lr | 3 | 0.734 | 0.726 | 0.008 | 1 | 2 | 0 |  |
| D6 | leakage_controlled | none | random_forest | 3 | 0.734 | 0.678 | 0.055 | 3 | 0 | 0 |  |
| D6 | leakage_controlled | none | adaboost | 3 | 0.734 | 0.714 | 0.020 | 2 | 0 | 1 |  |
| D6 | leakage_controlled | none | best feature-selected model (MI: LogReg) | 3 | 0.734 | 0.731 | 0.003 | 2 | 0 | 1 |  |
| D6 | leakage_controlled | none | best feature-selected model (GA: LogReg) | 3 | 0.734 | 0.723 | 0.010 | 2 | 0 | 1 |  |
| D7 | as_provided | none | best individual classifier (LogReg) | 3 | 0.929 | 0.964 | -0.035 | 0 | 0 | 3 |  |
| D7 | as_provided | none | soft_voting | 3 | 0.929 | 0.933 | -0.004 | 1 | 0 | 2 |  |
| D7 | as_provided | none | stacking_lr | 3 | 0.929 | 0.935 | -0.006 | 1 | 0 | 2 |  |
| D7 | as_provided | none | random_forest | 3 | 0.929 | 0.929 | 0.001 | 1 | 0 | 2 |  |
| D7 | as_provided | none | adaboost | 3 | 0.929 | 0.979 | -0.050 | 0 | 0 | 3 |  |
| D7 | as_provided | none | best feature-selected model (MI: LogReg) | 3 | 0.929 | 0.990 | -0.060 | 0 | 0 | 3 |  |
| D7 | as_provided | none | best feature-selected model (GA: adaboost) | 3 | 0.929 | 0.979 | -0.050 | 0 | 0 | 3 |  |
| D7 | leakage_controlled | none | best individual classifier (NaiveBayes) | 3 | 0.630 | 0.580 | 0.050 | 3 | 0 | 0 |  |
| D7 | leakage_controlled | none | soft_voting | 3 | 0.630 | 0.541 | 0.089 | 3 | 0 | 0 |  |
| D7 | leakage_controlled | none | stacking_lr | 3 | 0.630 | 0.420 | 0.209 | 3 | 0 | 0 |  |
| D7 | leakage_controlled | none | random_forest | 3 | 0.630 | 0.484 | 0.145 | 3 | 0 | 0 |  |
| D7 | leakage_controlled | none | adaboost | 3 | 0.630 | 0.448 | 0.182 | 3 | 0 | 0 |  |
| D7 | leakage_controlled | none | best feature-selected model (MI: NaiveBayes) | 3 | 0.630 | 0.581 | 0.048 | 3 | 0 | 0 |  |
| D7 | leakage_controlled | none | best feature-selected model (GA: NaiveBayes) | 3 | 0.630 | 0.589 | 0.040 | 2 | 0 | 1 |  |

Treat as an experiment, not an assumed improvement: comparators were chosen post hoc by mean test F1 (favourable to the baseline).

## Limitations

* Questionnaire-derived screening labels, not clinical diagnoses. Datasets share one provenance family (ASDTests-style apps) - possible overlap is listed in the audit report.
* No participant identifiers: identical rows are grouped so duplicates never cross train/test, but repeated respondents cannot be detected.
* Small samples (D6: 104 rows) -> wide fold-to-fold variance; do not over-interpret rankings.
* Results depend on the profile used (`smoke` = pipeline check only). Report `standard`/`thorough` numbers.
