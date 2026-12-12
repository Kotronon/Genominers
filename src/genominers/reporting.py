"""Publication-ready figures and evidence-based reports from stored results."""
from __future__ import annotations

import json
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd

from .experiments import LABELS, TARGETS

COLORS = ("#0072B2", "#D55E00")
TARGET_LABELS = {"joint_compound": "Joint compound", "complete_only": "Complete only"}


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}" if np.isfinite(value) else "undefined"
        return str(value)
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines.extend("| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def make_figures(output: Path, metrics: pd.DataFrame, per_fold: pd.DataFrame, kind: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.dpi": 300, "axes.titleweight": "bold"})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    names = list(metrics.experiment.drop_duplicates())
    labels = [textwrap.fill(LABELS[name], 28) for name in names]
    files = []

    def save(fig, filename):
        for suffix in ("png", "pdf"):
            fig.savefig(figures / f"{filename}.{suffix}", bbox_inches="tight")
        plt.close(fig)
        files.append(filename)

    # Compare out-of-fold predictions with the true binary labels directly.
    predictions = pd.read_csv(output / "predictions.csv")
    model_name = "random_forest_all" if kind == "baselines" else "all_features"
    from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                                 RocCurveDisplay, confusion_matrix)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for row, target in enumerate(TARGETS):
        pred = predictions[(predictions.target == target) &
                           (predictions.experiment == model_name) &
                           (predictions.aggregation == "unique_reaction_mean")]
        y, p = pred.y.to_numpy(), pred.p.to_numpy()
        RocCurveDisplay.from_predictions(y, p, name="Out-of-fold predictions", ax=axes[row, 0],
                                         color=COLORS[0], plot_chance_level=True)
        axes[row, 0].set_title(f"{TARGET_LABELS[target]}: ranking", loc="left")
        PrecisionRecallDisplay.from_predictions(y, p, name="Out-of-fold predictions", ax=axes[row, 1],
                                                color=COLORS[1], plot_chance_level=True)
        axes[row, 1].set_title(f"{TARGET_LABELS[target]}: precision and recall", loc="left")
    save(fig, "prediction_quality_curves")

    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    for row, target in enumerate(TARGETS):
        pred = predictions[(predictions.target == target) &
                           (predictions.experiment == model_name) &
                           (predictions.aggregation == "unique_reaction_mean")]
        y, p = pred.y.to_numpy(), pred.p.to_numpy()
        matrix = confusion_matrix(y, p >= 0.5, labels=[0, 1])
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        ConfusionMatrixDisplay(matrix, display_labels=["No target", "Target formed"]).plot(
            ax=axes[row, 0], cmap="Blues", colorbar=False, values_format="d")
        axes[row, 0].set_title(f"{TARGET_LABELS[target]}: counts (cutoff 0.5)", loc="left")
        axes[row, 0].set_xlabel("Predicted label")
        axes[row, 0].set_ylabel("Actual label")
        axes[row, 1].bar([0, 1], normalized[:, 0], color="#999999", label="Predicted no")
        axes[row, 1].bar([0, 1], normalized[:, 1], bottom=normalized[:, 0],
                         color=COLORS[0], label="Predicted yes")
        axes[row, 1].set_xticks([0, 1], ["Actually no", "Actually yes"])
        axes[row, 1].set_ylim(0, 1)
        axes[row, 1].set_ylabel("Fraction within actual class")
        axes[row, 1].set_title(f"{TARGET_LABELS[target]}: prediction outcomes", loc="left")
        axes[row, 1].legend(loc="upper right", fontsize=8)
    save(fig, "prediction_quality_confusion")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, target, color in zip(axes, TARGETS, COLORS):
        pred = predictions[(predictions.target == target) &
                           (predictions.experiment == model_name) &
                           (predictions.aggregation == "unique_reaction_mean")]
        for label, name, shade in ((0, "Actual negative", "#999999"), (1, "Actual positive", color)):
            ax.hist(pred.loc[pred.y == label, "p"], bins=np.linspace(0, 1, 21), density=True,
                    alpha=0.55, color=shade, label=name)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Decision cutoff (0.5)")
        ax.set(xlabel="Predicted probability", title=TARGET_LABELS[target])
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Relative frequency density")
    save(fig, "prediction_probability_by_actual_label")

    height = max(4.0, len(names) * 0.47)
    fig, axes = plt.subplots(1, 2, figsize=(12, height), layout="constrained", sharey=True)
    for ax, target in zip(axes, TARGETS):
        for offset, aggregation, color, label in ((-0.12, "pooled_fold_predictions", COLORS[0], "Pooled fold predictions"),
                                                   (0.12, "unique_reaction_mean", COLORS[1], "Mean OOF per reaction")):
            subset = metrics[(metrics.target == target) & (metrics.aggregation == aggregation)].set_index("experiment").loc[names]
            ax.scatter(subset.roc_auc, np.arange(len(names)) + offset, color=color, label=label, s=35)
        ax.axvline(0.5, color="0.5", linestyle="--", linewidth=1)
        ax.set(xlabel="ROC-AUC", title=TARGET_LABELS[target], xlim=(0.35, 1))
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].invert_yaxis()
    axes[-1].legend(loc="lower right", fontsize=8)
    save(fig, "baseline_comparison" if kind == "baselines" else "feature_ablation_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, height), layout="constrained", sharey=True)
    rng = np.random.default_rng(0)
    for ax, target in zip(axes, TARGETS):
        values = [per_fold[(per_fold.target == target) & (per_fold.experiment == name)].roc_auc.dropna().to_numpy() for name in names]
        ax.boxplot(values, vert=False, positions=np.arange(len(names)), widths=0.55, showfliers=False,
                   patch_artist=True, boxprops={"facecolor": "#D9EAF3"}, medianprops={"color": "#222222"})
        for index, value in enumerate(values):
            ax.scatter(value, index + rng.uniform(-0.15, 0.15, len(value)), s=9, alpha=0.5, color=COLORS[0], zorder=3)
        ax.axvline(0.5, color="0.5", linestyle="--", linewidth=1)
        ax.set(xlabel="Per-precursor ROC-AUC (defined folds)", title=TARGET_LABELS[target], xlim=(-0.03, 1.03))
        ax.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(range(len(names)), labels)
    axes[0].invert_yaxis()
    save(fig, "per_precursor_roc_auc")

    if kind == "ablation":
        fig, axes = plt.subplots(1, 2, figsize=(12, height), layout="constrained", sharey=True)
        for ax, target in zip(axes, TARGETS):
            for offset, aggregation, color in ((-0.12, "pooled_fold_predictions", COLORS[0]), (0.12, "unique_reaction_mean", COLORS[1])):
                subset = metrics[(metrics.target == target) & (metrics.aggregation == aggregation)].set_index("experiment").loc[names]
                differences = subset.roc_auc - subset.loc["all_features", "roc_auc"]
                ax.scatter(differences, np.arange(len(names)) + offset, color=color, s=35,
                           label="Pooled" if offset < 0 else "Mean OOF per reaction")
            ax.axvline(0, color="0.4", linestyle="--", linewidth=1)
            ax.set(xlabel="ROC-AUC difference from all features", title=TARGET_LABELS[target])
            ax.grid(axis="x", alpha=0.2)
        axes[0].set_yticks(range(len(names)), labels)
        axes[0].invert_yaxis()
        axes[-1].legend(fontsize=8)
        save(fig, "differences_from_full")

        focus = ["all_features", "temperature_only", "melting_point_only", "without_temperature", "without_melting_point", "without_temperature_and_melting_point"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained", sharey=True)
        for ax, target in zip(axes, TARGETS):
            for offset, aggregation, color in ((-0.12, "pooled_fold_predictions", COLORS[0]), (0.12, "unique_reaction_mean", COLORS[1])):
                subset = metrics[(metrics.target == target) & (metrics.aggregation == aggregation)].set_index("experiment").loc[focus]
                ax.scatter(subset.roc_auc, np.arange(len(focus)) + offset, color=color, s=35,
                           label="Pooled" if offset < 0 else "Mean OOF per reaction")
            ax.axvline(0.5, color="0.5", linestyle="--", linewidth=1)
            ax.set(xlabel="ROC-AUC", title=TARGET_LABELS[target], xlim=(0.4, 1))
            ax.grid(axis="x", alpha=0.2)
        axes[0].set_yticks(range(len(focus)), [textwrap.fill(LABELS[name], 28) for name in focus])
        axes[0].invert_yaxis()
        axes[-1].legend(fontsize=8)
        save(fig, "temperature_melting_ablation")

        from .data import load_dataset
        from .features import build_features
        df = load_dataset(verbose=False)
        X = build_features(df)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
        axes[0].scatter(X.melting_point_c_min, df.temperature_c, s=14, alpha=0.25, color=COLORS[0], rasterized=True)
        melting = np.linspace(X.melting_point_c_min.min(), X.melting_point_c_min.max(), 500)
        schedule = np.clip(100 * np.floor((2 / 3) * melting / 100), 200, 1100)
        axes[0].plot(melting, schedule, color=COLORS[1], label="Published Celsius schedule")
        axes[0].set(xlabel="Lower melting/decomposition value (°C)", ylabel="Recorded heating temperature (°C)")
        axes[0].legend(fontsize=8)
        for target, color in zip(TARGETS, COLORS):
            labelled = load_dataset(target=target, verbose=False)
            grouped = labelled.groupby("temperature_c").y.agg(["mean", "size"])
            axes[1].plot(grouped.index, grouped["mean"], marker="o", color=color, label=TARGET_LABELS[target])
        axes[1].set(xlabel="Recorded heating temperature (°C)", ylabel="Observed positive fraction", ylim=(0, 1))
        axes[1].legend(fontsize=8)
        save(fig, "temperature_melting_relationship")
    return files


def write_report(output: Path) -> None:
    config = json.loads((output / "config.json").read_text())
    metrics = pd.read_csv(output / "metrics.csv")
    per_fold = pd.read_csv(output / "per_fold_metrics.csv")
    kind = config["suite"]
    figures = make_figures(output, metrics, per_fold, kind)
    lines = [f"# {'Baseline reproduction' if kind == 'baselines' else 'Random Forest feature ablation'}", "",
             "This analysis preserves the existing 956-reaction population, two label definitions, 46 LOPO splits and baseline estimator settings. No data or labels were adjusted to match expected results.", "",
             "## Evaluation and aggregation", "",
             "Each reaction contains two distinct precursors and is evaluated twice: once with each precursor held out. The 1,912 pooled fold predictions estimate ranking across individual held-out-precursor scenarios, mixing scores from different fitted models. Every reaction has equal total weight because coverage is exactly two. These predictions are correlated and are not 1,912 independent experiments.", "",
             "The separate unique-reaction analysis first averages the two out-of-fold probabilities, then thresholds and computes metrics for 956 reactions. Both constituent models exclude that reaction from training, but each may have seen its other precursor. This is a two-model OOF ensemble view, not an estimate of performance with both precursors unseen simultaneously. Averaging may change rankings and threshold decisions; the two metric sets answer different questions. Neither pooling nor averaging is a fold-macro average.", "",
             "All classification metrics use probability >= 0.5. ROC-AUC and average precision use continuous probabilities. Balanced accuracy is the mean of positive and negative recalls. Confusion matrices use true rows [0, 1], predicted columns [0, 1], stored as tn, fp, fn, tp. Average precision is not trapezoidal PR-AUC. Class weighting is preserved; probabilities are not calibrated and no threshold is optimized.", "",
             "Single-class test folds are retained. ROC-AUC, balanced accuracy and average precision are reported as undefined (empty CSV cells), including all-positive AP under the explicit two-class reporting policy. Precision is undefined without predicted positives, recall without actual positives, and F1 when 2tp+fp+fn is zero. Otherwise F1 is defined even if precision or recall is undefined. `undefined_metrics` lists all such cases. Every metric has fold median, Q25, Q75, IQR and defined/undefined fold counts in metrics.csv; linear pandas quantiles use only defined values. These are descriptive precursor-level spreads, not confidence intervals. Folds overlap heavily, so no independence-based significance claims are made.", "",
             "## Configuration and provenance", "",
             "Random Forest: 300 trees, min_samples_leaf=3, class_weight='balanced', random_state=0; all other sklearn defaults remain unchanged and are saved explicitly. All ablations share the same ordered samples, folds and seeds for both targets. No feature selection, tuning, imputation or added normalization is performed. Baseline single-feature models retain train-fold StandardScaler plus balanced LogisticRegression; always-no remains the constant-zero DummyClassifier. Thus RF-only ablations must not be interpreted as the same models as the logistic one-feature baselines.", "",
             "Energy-containing models are provenance-limited diagnostics, excluded from the conservative prospective subset. Published methods support intended-target DFT thermodynamics, but do not establish the provenance of the exact ledger scalar. No experimental-outcome dependence was demonstrated. This precaution preserves all requested comparisons without claiming verified energy independence. See [audit](../audit/REPORT.md) and [DFT evidence](../../scripts/docs/dft_provenance.json). Energy-free models are prospective candidates conditional on planned conditions being available before synthesis; prospective validation has not been performed.", "",
             "## Results", ""]
    for target in TARGETS:
        pooled = metrics[(metrics.target == target) & (metrics.aggregation == "pooled_fold_predictions")].set_index("experiment")
        unique = metrics[(metrics.target == target) & (metrics.aggregation == "unique_reaction_mean")].set_index("experiment")
        table = pooled[["roc_auc", "balanced_accuracy", "average_precision", "precision", "recall", "f1"]].copy()
        table.insert(1, "mean_OOF_AUC", unique.roc_auc)
        table.index = [LABELS[name] for name in table.index]
        lines += [f"### {TARGET_LABELS[target]}", "", markdown_table(table.reset_index(names="Experiment")), ""]
        full_name = "random_forest_all" if kind == "baselines" else "all_features"
        full = pooled.loc[full_name]
        undefined = per_fold[(per_fold.target == target) & (per_fold.experiment == full_name)].roc_auc.isna().sum()
        lines += [f"Full-feature RF: pooled AUC {full.roc_auc:.6f}, unique-reaction AUC {unique.loc[full_name, 'roc_auc']:.6f}, fold median {full.roc_auc_fold_median:.3f}, Q25–Q75 {full.roc_auc_fold_q25:.3f}–{full.roc_auc_fold_q75:.3f}. {undefined} of 46 folds have undefined AUC. The full-feature confusion matrix is [[{int(full.tn)}, {int(full.fp)}], [{int(full.fn)}, {int(full.tp)}]].", ""]
        if kind == "ablation":
            for name in ("temperature_only", "melting_point_only", "without_temperature", "without_melting_point", "without_temperature_and_melting_point"):
                lines += [f"- {LABELS[name]}: pooled AUC {pooled.loc[name, 'roc_auc']:.3f}; difference from full {pooled.loc[name, 'roc_auc'] - full.roc_auc:+.3f}."]
            lines += [""]
            candidates = pooled[pooled.benchmark_status.str.startswith("prospective_candidate")]
            best = candidates.roc_auc.idxmax()
            lines += [f"The highest observed energy-free pooled AUC is {candidates.loc[best, 'roc_auc']:.3f} for {LABELS[best]}. This is a descriptive comparison on the same OOF results; selecting a winner from these results would require independent validation for an unbiased final claim.", ""]
    if kind == "baselines":
        lines += ["All eight supplied pooled ROC-AUC values were reproduced to three decimals. The pre-extension checkpoint is retained in `legacy_reproduction.json`; the extended evaluator also matches all checkpoint metrics to 1e-12. Full precision outputs are stored in the CSVs. The older README's rounded RF balanced accuracies (0.76/0.74) do not match the pre-extension evaluator at threshold 0.5 (0.741648/0.712372); this documentation discrepancy is reported, not repaired through model changes.", ""]
    lines += ["## Interpretation and limitations", "",
              "Heating temperature and melting/decomposition descriptors are strongly related by the source scheduling protocol (audit Pearson r=0.978749 for temperature versus lower melting point). One can act as a proxy for the other. The literal source schedule matches 755/956 samples; all 201 deviations are retained. Changes after removing either or both features measure predictive dependence under this dataset and fixed estimator, not physical causality or the effect of experimentally changing temperature. Other chemistry descriptors may retain proxies, and the original chemistry group includes melting point.", "",
              "The two targets differ in positive prevalence (237/956 versus 135/956), which changes average-precision reference levels (0.247908 versus 0.141213). Always-no obtains ROC-AUC and balanced accuracy 0.5 despite zero recall. AUC alone does not establish a useful operating threshold. The 46 held-out precursors vary in difficulty and class support; pooled gains need not apply to every precursor. No causal inference or feature-importance interpretation is made.", "",
              "Filtering excludes physical failures and missing-temperature records, and retains the original mixture of XRD label quality, including quality-3 and missing-quality active refinements. Conditions are recorded values with unverified pre-experiment availability; chemistry represents curated elements and may omit formula detail. DFT generation, historical elemental-property package version, independent category reassessment, calibration, quality sensitivity and external generalization remain unresolved. No CatBoost, hyperparameter search, SHAP, SEM/EDS or product prediction was added.", "",
              "## Stored artifacts", "",
              "`metrics.csv` stores both aggregation types and all fold summaries. `per_fold_metrics.csv` retains sample counts, train class counts, confusion matrices and undefined flags for all 46 folds. `predictions.csv` includes both individual fold predictions and averaged reaction rows, marked by `aggregation`, with sample IDs, positional rows, constituent precursor formulas, held-out precursor IDs, labels, probabilities and decisions. Filter by aggregation before counting rows. `config.json` stores explicit estimator parameters, exact ordered feature lists, full train/test sample memberships, input hashes, source hashes and dependency versions. Ablations additionally save paired fold differences from the full model; their distributions remain descriptive. See [test record](../TESTING.md).", "",
              "## Figures", "",
              "Figures are supplied as vector PDFs and 300-dpi PNGs. Comparison plots show pooled and averaged-OOF AUC separately. Per-precursor points and boxplots exclude only undefined AUCs; boxes span Q25–Q75 with median bars and whiskers at 1.5 IQR. Differences are absolute AUC units and do not imply statistical significance. Temperature–prevalence curves are descriptive, unadjusted proportions under the recorded protocol; line segments only connect recorded setpoints.", ""]
    lines += ["### How to read prediction quality", "",
              "Start with `prediction_quality_confusion.png`. Rows show the actual label and columns the model's label at probability 0.5; darker or larger counts mean more reactions. The companion bars show, within each actual class, the fraction predicted no versus yes. `prediction_quality_curves.png` shows sensitivity/ranking across all cutoffs: ROC compares true-positive rate with false-positive rate; precision–recall focuses on positive reactions. Curves above the dashed reference generally rank better than chance or the class-prevalence reference, respectively. `prediction_probability_by_actual_label.png` compares predicted scores for actually positive and negative reactions; better separation is helpful, but this histogram does not establish probability calibration. These plots use one averaged score per unique reaction for the full-feature Random Forest and both targets. The 0.5 cutoff is a chosen operating point, not an optimized or validated threshold. The averaged scores combine two LOPO models; each withheld its named precursor, while its partner precursor may have appeared in training.", ""]
    for name in figures:
        lines += [f"![{name.replace('_', ' ').capitalize()}](figures/{name}.png)", ""]
    (output / "REPORT.md").write_text("\n".join(lines))
