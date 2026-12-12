# Baseline reproduction

This analysis preserves the existing 956-reaction population, two label definitions, 46 LOPO splits and baseline estimator settings. No data or labels were adjusted to match expected results.

## Evaluation and aggregation

Each reaction contains two distinct precursors and is evaluated twice: once with each precursor held out. The 1,912 pooled fold predictions estimate ranking across individual held-out-precursor scenarios, mixing scores from different fitted models. Every reaction has equal total weight because coverage is exactly two. These predictions are correlated and are not 1,912 independent experiments.

The separate unique-reaction analysis first averages the two out-of-fold probabilities, then thresholds and computes metrics for 956 reactions. Both constituent models exclude that reaction from training, but each may have seen its other precursor. This is a two-model OOF ensemble view, not an estimate of performance with both precursors unseen simultaneously. Averaging may change rankings and threshold decisions; the two metric sets answer different questions. Neither pooling nor averaging is a fold-macro average.

All classification metrics use probability >= 0.5. ROC-AUC and average precision use continuous probabilities. Balanced accuracy is the mean of positive and negative recalls. Confusion matrices use true rows [0, 1], predicted columns [0, 1], stored as tn, fp, fn, tp. Average precision is not trapezoidal PR-AUC. Class weighting is preserved; probabilities are not calibrated and no threshold is optimized.

Single-class test folds are retained. ROC-AUC, balanced accuracy and average precision are reported as undefined (empty CSV cells), including all-positive AP under the explicit two-class reporting policy. Precision is undefined without predicted positives, recall without actual positives, and F1 when 2tp+fp+fn is zero. Otherwise F1 is defined even if precision or recall is undefined. `undefined_metrics` lists all such cases. Every metric has fold median, Q25, Q75, IQR and defined/undefined fold counts in metrics.csv; linear pandas quantiles use only defined values. These are descriptive precursor-level spreads, not confidence intervals. Folds overlap heavily, so no independence-based significance claims are made.

## Configuration and provenance

Random Forest: 300 trees, min_samples_leaf=3, class_weight='balanced', random_state=0; all other sklearn defaults remain unchanged and are saved explicitly. All ablations share the same ordered samples, folds and seeds for both targets. No feature selection, tuning, imputation or added normalization is performed. Baseline single-feature models retain train-fold StandardScaler plus balanced LogisticRegression; always-no remains the constant-zero DummyClassifier. Thus RF-only ablations must not be interpreted as the same models as the logistic one-feature baselines.

Energy-containing models are provenance-limited diagnostics, excluded from the conservative prospective subset. Published methods support intended-target DFT thermodynamics, but do not establish the provenance of the exact ledger scalar. No experimental-outcome dependence was demonstrated. This precaution preserves all requested comparisons without claiming verified energy independence. See [audit](../audit/REPORT.md) and [DFT evidence](../../scripts/docs/dft_provenance.json). Energy-free models are prospective candidates conditional on planned conditions being available before synthesis; prospective validation has not been performed.

## Results

### Joint compound

| Experiment | roc_auc | mean_OOF_AUC | balanced_accuracy | average_precision | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Always no | 0.500 | 0.500 | 0.500 | 0.248 | undefined | 0.000 | 0.000 |
| DFT energy only | 0.561 | 0.558 | 0.547 | 0.267 | 0.300 | 0.411 | 0.347 |
| Heating temperature only | 0.693 | 0.679 | 0.675 | 0.402 | 0.515 | 0.506 | 0.511 |
| Random Forest, all inputs | 0.850 | 0.875 | 0.742 | 0.710 | 0.704 | 0.561 | 0.624 |

Full-feature RF: pooled AUC 0.850290, unique-reaction AUC 0.875131, fold median 0.866, Q25–Q75 0.782–0.915. 0 of 46 folds have undefined AUC. The full-feature confusion matrix is [[1326, 112], [208, 266]].

### Complete only

| Experiment | roc_auc | mean_OOF_AUC | balanced_accuracy | average_precision | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Always no | 0.500 | 0.500 | 0.500 | 0.141 | undefined | 0.000 | 0.000 |
| DFT energy only | 0.473 | 0.464 | 0.495 | 0.128 | 0.138 | 0.356 | 0.199 |
| Heating temperature only | 0.710 | 0.698 | 0.707 | 0.281 | 0.348 | 0.600 | 0.440 |
| Random Forest, all inputs | 0.817 | 0.837 | 0.712 | 0.560 | 0.612 | 0.474 | 0.534 |

Full-feature RF: pooled AUC 0.817228, unique-reaction AUC 0.836929, fold median 0.821, Q25–Q75 0.686–0.888. 4 of 46 folds have undefined AUC. The full-feature confusion matrix is [[1561, 81], [142, 128]].

All eight supplied pooled ROC-AUC values were reproduced to three decimals. The pre-extension checkpoint is retained in `legacy_reproduction.json`; the extended evaluator also matches all checkpoint metrics to 1e-12. Full precision outputs are stored in the CSVs. The older README's rounded RF balanced accuracies (0.76/0.74) do not match the pre-extension evaluator at threshold 0.5 (0.741648/0.712372); this documentation discrepancy is reported, not repaired through model changes.

## Interpretation and limitations

Heating temperature and melting/decomposition descriptors are strongly related by the source scheduling protocol (audit Pearson r=0.978749 for temperature versus lower melting point). One can act as a proxy for the other. The literal source schedule matches 755/956 samples; all 201 deviations are retained. Changes after removing either or both features measure predictive dependence under this dataset and fixed estimator, not physical causality or the effect of experimentally changing temperature. Other chemistry descriptors may retain proxies, and the original chemistry group includes melting point.

The two targets differ in positive prevalence (237/956 versus 135/956), which changes average-precision reference levels (0.247908 versus 0.141213). Always-no obtains ROC-AUC and balanced accuracy 0.5 despite zero recall. AUC alone does not establish a useful operating threshold. The 46 held-out precursors vary in difficulty and class support; pooled gains need not apply to every precursor. No causal inference or feature-importance interpretation is made.

Filtering excludes physical failures and missing-temperature records, and retains the original mixture of XRD label quality, including quality-3 and missing-quality active refinements. Conditions are recorded values with unverified pre-experiment availability; chemistry represents curated elements and may omit formula detail. DFT generation, historical elemental-property package version, independent category reassessment, calibration, quality sensitivity and external generalization remain unresolved. No CatBoost, hyperparameter search, SHAP, SEM/EDS or product prediction was added.

## Stored artifacts

`metrics.csv` stores both aggregation types and all fold summaries. `per_fold_metrics.csv` retains sample counts, train class counts, confusion matrices and undefined flags for all 46 folds. `predictions.csv` includes both individual fold predictions and averaged reaction rows, marked by `aggregation`, with sample IDs, positional rows, constituent precursor formulas, held-out precursor IDs, labels, probabilities and decisions. Filter by aggregation before counting rows. `config.json` stores explicit estimator parameters, exact ordered feature lists, full train/test sample memberships, input hashes, source hashes and dependency versions. Ablations additionally save paired fold differences from the full model; their distributions remain descriptive. See [test record](../TESTING.md).

## Figures

Figures are supplied as vector PDFs and 300-dpi PNGs. Comparison plots show pooled and averaged-OOF AUC separately. Per-precursor points and boxplots exclude only undefined AUCs; boxes span Q25–Q75 with median bars and whiskers at 1.5 IQR. Differences are absolute AUC units and do not imply statistical significance. Temperature–prevalence curves are descriptive, unadjusted proportions under the recorded protocol; line segments only connect recorded setpoints.

### How to read prediction quality

Start with `prediction_quality_confusion.png`. Rows show the actual label and columns the model's label at probability 0.5; darker or larger counts mean more reactions. The companion bars show, within each actual class, the fraction predicted no versus yes. `prediction_quality_curves.png` shows sensitivity/ranking across all cutoffs: ROC compares true-positive rate with false-positive rate; precision–recall focuses on positive reactions. Curves above the dashed reference generally rank better than chance or the class-prevalence reference, respectively. `prediction_probability_by_actual_label.png` compares predicted scores for actually positive and negative reactions; better separation is helpful, but this histogram does not establish probability calibration. These plots use one averaged score per unique reaction for the full-feature Random Forest and both targets. The 0.5 cutoff is a chosen operating point, not an optimized or validated threshold. The averaged scores combine two LOPO models; each withheld its named precursor, while its partner precursor may have appeared in training.

![Prediction quality curves](figures/prediction_quality_curves.png)

![Prediction quality confusion](figures/prediction_quality_confusion.png)

![Prediction probability by actual label](figures/prediction_probability_by_actual_label.png)

![Baseline comparison](figures/baseline_comparison.png)

![Per precursor roc auc](figures/per_precursor_roc_auc.png)
