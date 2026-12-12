"""Fixed CatBoost LOPO comparison against the preserved Random Forest runs."""
from __future__ import annotations

from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .data import DEFAULT_LEDGER, REPO_ROOT, load_dataset
from .evaluate import METRIC_NAMES, evaluate
from .experiments import benchmark_status, file_hash, fingerprint, json_safe
from .features import PRECURSOR_TABLE, ablation_feature_sets, build_features
from .splits import leave_one_precursor_out

TARGETS = ("joint_compound", "complete_only")
CATBOOST_PARAMETERS = {
    "iterations": 500,
    "depth": 6,
    "learning_rate": 0.03,
    "l2_leaf_reg": 5,
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "random_seed": 42,
    "allow_writing_files": False,
    # Relative class weights match sklearn's class_weight="balanced". CatBoost
    # computes them from labels passed to fit, which are only the training fold.
    "auto_class_weights": "Balanced",
    # Explicit single-thread execution makes CPU runs reproducible across hosts.
    "thread_count": 1,
    "verbose": False,
}
EXPERIMENTS = {
    "all_features": ("all_features", "All Features"),
    "without_dft": ("conditions_chemistry", "Without DFT"),
    "chemistry_only": ("chemistry_only", "Chemistry Only"),
}
RF_EXPERIMENTS = {
    "all_features": "all_features",
    "without_dft": "conditions_chemistry",
    "chemistry_only": "chemistry_only",
}


def catboost_classifier():
    """Construct the fixed, numeric-only CatBoost classifier."""
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError(
            "CatBoost is required for Phase 4.1. Install the project dependency with `python -m pip install catboost`."
        ) from exc
    return CatBoostClassifier(**CATBOOST_PARAMETERS)


def _fold_memberships(df: pd.DataFrame, splits: list) -> list[dict]:
    return [
        {
            "held_out_precursor_id": name,
            "train_sample_ids": df.iloc[tr].sample_id.tolist(),
            "test_sample_ids": df.iloc[te].sample_id.tolist(),
        }
        for name, tr, te in splits
    ]


def _validate_split_integrity(df: pd.DataFrame, splits: list) -> None:
    if len(splits) != 46:
        raise ValueError(f"Expected the existing 46 LOPO folds, found {len(splits)}")
    counts = np.zeros(len(df), dtype=int)
    for precursor, train, test in splits:
        train, test = np.asarray(train), np.asarray(test)
        if np.intersect1d(train, test).size:
            raise ValueError(f"Overlapping train/test samples in {precursor}")
        held_out_in_train = df.iloc[train][["precursor_a", "precursor_b"]].eq(precursor).any(axis=1)
        held_out_in_test = df.iloc[test][["precursor_a", "precursor_b"]].eq(precursor).any(axis=1)
        if held_out_in_train.any() or not held_out_in_test.all():
            raise ValueError(f"LOPO leakage or incorrect test membership in {precursor}")
        if len(train) + len(test) != len(df):
            raise ValueError(f"Incomplete LOPO split in {precursor}")
        counts[test] += 1
    if not np.all(counts == 2):
        raise ValueError("Every reaction must receive exactly two precursor-held-out predictions")


def smoke_test_catboost(df: pd.DataFrame, X: pd.DataFrame, splits: list,
                        columns: list[str]) -> dict:
    """Fit the fixed model on two existing folds and check output compatibility."""
    target = load_dataset(target="joint_compound", verbose=False)
    sample_splits = splits[:2]
    smoke = evaluate(catboost_classifier, X[columns], target.y, sample_splits,
                     sample_metadata=df)
    expected_prediction_columns = {
        "fold", "held_out_precursor_id", "row", "sample_id", "y", "p", "prediction"
    }
    if not expected_prediction_columns.issubset(smoke["predictions"].columns):
        raise ValueError("CatBoost smoke predictions do not match the existing output schema")
    if len(smoke["predictions"]) != sum(len(test) for _, _, test in sample_splits):
        raise ValueError("CatBoost smoke test lost fold-level predictions")
    if len(smoke["per_fold"]) != len(sample_splits):
        raise ValueError("CatBoost smoke test returned an incompatible fold metrics table")
    result = {
        "performed": True,
        "target": "joint_compound",
        "folds": [name for name, _, _ in sample_splits],
        "model_parameters": catboost_classifier().get_params(),
        "prediction_columns_compatible": True,
        "split_integrity_checked_for_all_46_folds": True,
        "pooled_prediction_rows": len(smoke["predictions"]),
        "reaction_averaging_schema_columns": list(smoke["unique_predictions"].columns),
    }
    print(f"CatBoost smoke test passed: {len(sample_splits)} folds, "
          f"{result['pooled_prediction_rows']} fold predictions, output schema compatible.", flush=True)
    return result


def _load_preserved_comparison(df: pd.DataFrame, X: pd.DataFrame, splits: list) -> tuple[dict, pd.DataFrame]:
    baseline_dir = REPO_ROOT / "results" / "baselines"
    ablation_dir = REPO_ROOT / "results" / "ablation"
    baseline_config_path = baseline_dir / "config.json"
    ablation_config_path = ablation_dir / "config.json"
    if not baseline_config_path.exists() or not ablation_config_path.exists():
        raise ValueError("Phase 4.1 requires the preserved baseline and ablation results")
    baseline = json.loads(baseline_config_path.read_text())
    ablation = json.loads(ablation_config_path.read_text())
    if not baseline.get("baseline_reproduction_passed"):
        raise ValueError("Preserved Random Forest baseline has not passed reproduction checks")
    if baseline.get("population_sha256") != fingerprint(df.sample_id.tolist()):
        raise ValueError("Current sample population differs from the preserved Random Forest baseline")
    memberships = _fold_memberships(df, splits)
    if baseline.get("splits_sha256") != fingerprint(memberships):
        raise ValueError("Generated LOPO folds differ from the preserved Random Forest folds")
    if baseline.get("features_sha256") != fingerprint(X.to_dict(orient="list")):
        raise ValueError("Current feature table differs from the preserved Random Forest baseline")
    for key in ("ledger_sha256", "precursor_table_sha256", "population_sha256", "splits_sha256", "features_sha256"):
        if ablation.get(key) != baseline.get(key):
            raise ValueError(f"Preserved RF ablation does not match the baseline: {key}")

    rf_metrics = pd.read_csv(ablation_dir / "metrics.csv")
    rf_predictions = pd.read_csv(ablation_dir / "predictions.csv")
    rf_features = ablation.get("experiments", {})
    group_mapping = {
        "all_features": "all_features",
        "without_dft": "conditions_chemistry",
        "chemistry_only": "chemistry_only",
    }
    for group, rf_name in group_mapping.items():
        if rf_name not in rf_features:
            raise ValueError(f"Missing preserved RF experiment: {rf_name}")
    # The all-features ablation was already checked against the untouched baseline
    # during Phase 3; verify its stored predictions still agree before comparing.
    base_predictions = pd.read_csv(baseline_dir / "predictions.csv")
    left = base_predictions[
        (base_predictions.target == "joint_compound")
        & (base_predictions.experiment == "random_forest_all")
        & (base_predictions.aggregation == "pooled_fold_predictions")
    ].sort_values(["fold", "row"]).p.to_numpy()
    right = rf_predictions[
        (rf_predictions.target == "joint_compound")
        & (rf_predictions.experiment == "all_features")
        & (rf_predictions.aggregation == "pooled_fold_predictions")
    ].sort_values(["fold", "row"]).p.to_numpy()
    if left.shape != right.shape or not np.allclose(left, right, atol=1e-15, rtol=0):
        raise ValueError("Preserved all-features RF ablation differs from the original baseline")
    return {
        "baseline": baseline,
        "ablation": ablation,
        "metrics": rf_metrics,
        "baseline_config_sha256": file_hash(baseline_config_path),
        "ablation_config_sha256": file_hash(ablation_config_path),
    }, rf_predictions


def _make_comparison(cat_metrics: pd.DataFrame, rf_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_names = ["n_samples", "n_pos", "n_neg", *METRIC_NAMES, "tn", "fp", "fn", "tp"]
    rows = []
    for target in TARGETS:
        for group, (rf_name, label) in EXPERIMENTS.items():
            cat_rows = cat_metrics[(cat_metrics.target == target) & (cat_metrics.experiment == group)]
            rf_rows = rf_metrics[(rf_metrics.target == target) & (rf_metrics.experiment == rf_name)]
            for aggregation in ("pooled_fold_predictions", "unique_reaction_mean"):
                cat_row = cat_rows[cat_rows.aggregation == aggregation]
                rf_row = rf_rows[rf_rows.aggregation == aggregation]
                if len(cat_row) != 1 or len(rf_row) != 1:
                    raise ValueError(f"Expected one RF and CatBoost row for {target}/{group}/{aggregation}")
                record = {"target": target, "feature_group": label, "experiment": group,
                          "aggregation": aggregation}
                cat_row, rf_row = cat_row.iloc[0], rf_row.iloc[0]
                for metric in metric_names:
                    record[f"random_forest_{metric}"] = rf_row[metric]
                    record[f"catboost_{metric}"] = cat_row[metric]
                    if metric in METRIC_NAMES:
                        record[f"catboost_minus_random_forest_{metric}"] = cat_row[metric] - rf_row[metric]
                rows.append(record)
    return pd.DataFrame(rows)


def _fmt(value, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if pd.notna(value) and np.isfinite(value) else "undefined"


def _write_report(output: Path, comparison: pd.DataFrame, config: dict, metrics: pd.DataFrame) -> None:
    lines = [
        "# Phase 4.1: CatBoost baseline",
        "",
        "## Scope and validation",
        "",
        f"This suite evaluates {config['n_reactions']} reactions involving {config['n_precursors']} precursors, using both existing labels and the same {config['n_folds']} LOPO folds as the preserved Random Forest suite. Each reaction receives two out-of-fold predictions, one for each held-out precursor. The held-out precursor is absent from every training reaction in its fold.",
        "",
        "The existing evaluator stores every precursor-held-out prediction, pooled metrics over all 1,912 predictions, and metrics after averaging the two probabilities per reaction. It uses a fixed probability threshold of 0.5 for classification metrics. AUC, average precision, and balanced accuracy are undefined on single-class folds; they remain NaN and are excluded only from fold summaries. Precision, recall, F1, and confusion-matrix counts use the existing denominator rules.",
        "",
        "No test-fold data is used for fitting, class weighting, preprocessing, early stopping, threshold selection, or tuning. There is no preprocessing. CatBoost receives only the existing numeric features; `compound_pair` is retained in the source feature builder but is not included.",
        "",
        "## Model configuration",
        "",
        "CatBoostClassifier parameters: " + ", ".join(f"`{key}={value}`" for key, value in CATBOOST_PARAMETERS.items()) + ". No hyperparameter search or early stopping was used.",
        "",
        "The Random Forest uses `class_weight='balanced'`. CatBoost uses `auto_class_weights='Balanced'`, computed from each training fold's labels by CatBoost. The relative inverse-frequency weights match sklearn's balanced weighting; CatBoost scales their absolute values differently. Neither method uses the held-out labels to set weights.",
        "",
        "## Feature groups",
        "",
        "| Group | Existing numerical features |",
        "| --- | --- |",
    ]
    for group, (_, label) in EXPERIMENTS.items():
        columns = config["experiments"][group]["features"]
        lines.append(f"| {label} | {', '.join(f'`{c}`' for c in columns)} |")

    for target, target_label in (("joint_compound", "Joint compound"), ("complete_only", "Complete only")):
        subset = comparison[(comparison.target == target) & (comparison.aggregation == "pooled_fold_predictions")]
        lines += ["", f"## Results: {target_label}", "",
                  "Pooled OOF metrics count each reaction twice, once in each precursor's held-out fold. The reaction-averaged results are in the CSV comparison table and are not an independent test set.", "",
                  "| Feature group | RF ROC-AUC | CatBoost ROC-AUC | Δ ROC-AUC | RF AP | CatBoost AP | RF balanced accuracy | CatBoost balanced accuracy | RF F1 | CatBoost F1 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for _, row in subset.iterrows():
            lines.append("| {feature_group} | {rf_auc} | {cat_auc} | {delta} | {rf_ap} | {cat_ap} | {rf_ba} | {cat_ba} | {rf_f1} | {cat_f1} |".format(
                feature_group=row.feature_group,
                rf_auc=_fmt(row.random_forest_roc_auc), cat_auc=_fmt(row.catboost_roc_auc),
                delta=_fmt(row.catboost_minus_random_forest_roc_auc),
                rf_ap=_fmt(row.random_forest_average_precision), cat_ap=_fmt(row.catboost_average_precision),
                rf_ba=_fmt(row.random_forest_balanced_accuracy), cat_ba=_fmt(row.catboost_balanced_accuracy),
                rf_f1=_fmt(row.random_forest_f1), cat_f1=_fmt(row.catboost_f1)))
        defined = subset.dropna(subset=["catboost_roc_auc"])
        best = defined.sort_values("catboost_roc_auc", ascending=False).iloc[0] if not defined.empty else None
        if best is not None:
            lines.append("")
            lines.append(f"Highest CatBoost pooled ROC-AUC: **{best.feature_group}** ({_fmt(best.catboost_roc_auc)}); RF on the same features: {_fmt(best.random_forest_roc_auc)}. This is a descriptive winner among the fixed configurations, not an independently validated selection.")
        all_row = subset[subset.experiment == "all_features"].iloc[0]
        no_dft_row = subset[subset.experiment == "without_dft"].iloc[0]
        lines.append(f"Removing DFT changes CatBoost pooled ROC-AUC by {_fmt(no_dft_row.catboost_roc_auc - all_row.catboost_roc_auc, 3)} (Without DFT minus All Features). The chemistry-only result is {_fmt(subset.loc[subset.experiment == 'chemistry_only', 'catboost_roc_auc'].iloc[0])}; compare with the all-feature result {_fmt(all_row.catboost_roc_auc)} and RF chemistry-only {_fmt(subset.loc[subset.experiment == 'chemistry_only', 'random_forest_roc_auc'].iloc[0])}.")

    target_means = []
    for target, label in (("joint_compound", "joint_compound"), ("complete_only", "complete_only")):
        row = comparison[(comparison.target == target) & (comparison.experiment == "all_features") & (comparison.aggregation == "pooled_fold_predictions")].iloc[0]
        target_means.append((label, row))
    jrow, crow = target_means[0][1], target_means[1][1]
    lines += ["", "## Label comparison", "",
              f"For All Features, CatBoost pooled ROC-AUC is {_fmt(jrow.catboost_roc_auc)} for `joint_compound` and {_fmt(crow.catboost_roc_auc)} for `complete_only` (RF: {_fmt(jrow.random_forest_roc_auc)} and {_fmt(crow.random_forest_roc_auc)}). The labels have different positive counts ({config['positive_counts']['joint_compound']} and {config['positive_counts']['complete_only']} of {config['n_reactions']}), so precision-recall metrics have different prevalence baselines. All metrics for both labels and groups are in `comparison.csv`.",
              "",
              "## Limitations and protocol notes",
              "",
              "- Only the requested fixed CatBoost settings were evaluated; model selection from these same OOF results can overstate the selected configuration's performance.",
              "- The two OOF predictions for a reaction are correlated because they share the same reaction and one precursor is allowed in the other fold's training set, as prescribed by LOPO. Pooled predictions therefore are not 1,912 independent reactions.",
              "- The 0.5 cutoff is inherited from the existing evaluation protocol and was not optimized. Threshold-specific precision, recall, F1, and confusion matrices may change under another cutoff.",
              "- DFT provenance remains subject to the existing audit. Energy-containing All Features results retain the provenance-limited diagnostic status; no causal interpretation is made.",
              "- The suite uses the curated 956-reaction filtered population and exact existing labels/features. The chemistry-only set still contains precursor melting-point descriptors.",
              "",
              "## Files",
              "",
              "`predictions.csv` contains individual fold predictions plus one row per reaction with averaged probability, distinguished by `aggregation`. `metrics.csv` contains pooled and reaction-averaged metrics plus per-fold distribution summaries. `per_fold_metrics.csv` contains the 46 fold-level metric rows per target and feature group. `comparison.csv` pairs each CatBoost result with its matching stored Random Forest result. `config.json` records exact parameters, feature columns, hashes, sample IDs, fold memberships, dependency versions, and smoke-test checks.",
              ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def run_catboost_suite(output: Path | None = None, *, smoke_test: bool = True) -> None:
    """Run the fixed six CatBoost experiments without modifying earlier suites."""
    output = output or (REPO_ROOT / "results" / "catboost")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {output}")
    output.mkdir(parents=True, exist_ok=True)

    # Fail before creating any result artifacts when the optional dependency is absent.
    model_template = catboost_classifier()
    df = load_dataset(verbose=False)
    X = build_features(df)
    splits = list(leave_one_precursor_out(df))
    _validate_split_integrity(df, splits)
    preserved, rf_predictions = _load_preserved_comparison(df, X, splits)
    groups = ablation_feature_sets(X)
    runs = {name: (rf_group, label, groups[rf_group])
            for name, (rf_group, label) in EXPERIMENTS.items()}
    for name, (_, _, columns) in runs.items():
        if "compound_pair" in columns or not np.isfinite(X[columns].to_numpy(dtype=float)).all():
            raise ValueError(f"{name} must contain only finite numerical features")

    smoke_info = {"performed": False}
    if smoke_test:
        # A fixed-parameter, two-fold run verifies CatBoost fit/predict, split
        # integrity, single-fold metric schema and compatibility before the suite.
        smoke_info = smoke_test_catboost(df, X, splits, runs["all_features"][2])

    provenance = json.loads((REPO_ROOT / "scripts/docs/dft_provenance.json").read_text())
    memberships = _fold_memberships(df, splits)
    dependencies = {}
    for package in ("numpy", "pandas", "scikit-learn", "catboost"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = "not installed"
    labelled_targets = {target: load_dataset(target=target, verbose=False) for target in TARGETS}
    if any(not target_df.sample_id.equals(df.sample_id) for target_df in labelled_targets.values()):
        raise ValueError("Targets must use the exact same sample IDs and order")
    positive_counts = {target: int(target_df.y.sum()) for target, target_df in labelled_targets.items()}
    config = {
        "suite": "catboost_phase_4_1",
        "created_at": datetime.now(ZoneInfo("Europe/Berlin")).isoformat(),
        "python": platform.python_version(), "dependencies": dependencies,
        "ledger_sha256": file_hash(DEFAULT_LEDGER), "precursor_table_sha256": file_hash(PRECURSOR_TABLE),
        "population_sha256": fingerprint(df.sample_id.tolist()),
        "splits_sha256": fingerprint(memberships),
        "features_sha256": fingerprint(X.to_dict(orient="list")),
        "baseline_config_sha256": preserved["baseline_config_sha256"],
        "ablation_config_sha256": preserved["ablation_config_sha256"],
        "n_reactions": len(df), "n_precursors": int(df[["precursor_a", "precursor_b"]].stack().nunique()),
        "n_folds": len(splits), "n_predictions_per_reaction": 2, "threshold": 0.5,
        "targets": list(TARGETS), "positive_counts": positive_counts,
        "sample_ids_in_order": df.sample_id.tolist(), "splits": memberships,
        "class_weight_strategy": {
            "random_forest": "sklearn class_weight='balanced' on each training fold",
            "catboost": "auto_class_weights='Balanced' computed by CatBoost from each training fold only",
            "equivalence": "same relative inverse-frequency weights; absolute scaling differs by implementation",
        },
        "parameters": CATBOOST_PARAMETERS,
        "no_categorical_features": True,
        "categorical_feature_policy": "compound_pair remains available in build_features but is excluded from all initial CatBoost and RF comparison groups",
        "dft_provenance": provenance,
        "experiments": {
            name: {"label": label, "features": columns, "estimator": "CatBoostClassifier",
                   "parameters": CATBOOST_PARAMETERS,
                   "benchmark_status": benchmark_status(columns, provenance),
                   "matching_random_forest_experiment": RF_EXPERIMENTS[name]}
            for name, (_, label, columns) in runs.items()
        },
        "random_forest_parameters": preserved["baseline"].get("rf_parameters"),
        "undefined_metric_policy": "NaN in CSV; AUC, AP and balanced accuracy undefined on single-class folds. Precision, recall and F1 use their explicit denominators. Fold summaries exclude only undefined metric values and report counts.",
        "aggregation": {
            "pooled_fold_predictions": "1,912 predictions; each reaction twice, once per held-out precursor",
            "unique_reaction_mean": "956 reactions; average the two out-of-fold probabilities before computing metrics",
        },
        "fit_policy": "Only training-fold features and labels are passed to fit. No preprocessing, early stopping, test-fold-informed weighting, threshold selection, or tuning is used.",
        "smoke_test": smoke_info,
        "source_sha256": {str(path.relative_to(REPO_ROOT)): file_hash(path)
                          for path in sorted((REPO_ROOT / "src/genominers").glob("*.py"))},
    }

    metric_rows, fold_tables, prediction_tables = [], [], []
    for target, labelled in labelled_targets.items():
        for name, (_, label, columns) in runs.items():
            print(f"catboost: {target} / {label} ({len(columns)} numeric features)", flush=True)
            result = evaluate(catboost_classifier, X[columns], labelled.y, splits, sample_metadata=df)
            if not result["unique_predictions"].n_predictions.eq(2).all():
                raise ValueError("Each reaction must have exactly two LOPO predictions")
            expected_rows = len(df) * 2
            if len(result["predictions"]) != expected_rows or len(result["unique_predictions"]) != len(df):
                raise ValueError("Unexpected pooled or reaction-averaged prediction coverage")
            status = config["experiments"][name]["benchmark_status"]
            for aggregation, key in (("pooled_fold_predictions", "pooled"), ("unique_reaction_mean", "unique_reaction")):
                metric_rows.append({"target": target, "experiment": name, "experiment_label": label,
                                    "aggregation": aggregation, "benchmark_status": status,
                                    **result[key], **result["fold_summary"]})
            fold_tables.append(result["per_fold"].assign(target=target, experiment=name,
                                                          experiment_label=label, benchmark_status=status))
            for aggregation, key in (("pooled_fold_predictions", "predictions"),
                                     ("unique_reaction_mean", "unique_predictions")):
                table = result[key].copy()
                if key == "predictions":
                    table["n_predictions"] = 1
                    table["held_out_precursor_ids"] = table.fold
                prediction_tables.append(table.assign(target=target, experiment=name,
                                                       experiment_label=label, aggregation=aggregation,
                                                       benchmark_status=status))
            print(f"  pooled AUC={result['pooled']['roc_auc']:.6f}; averaged OOF AUC={result['unique_reaction']['roc_auc']:.6f}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    per_fold = pd.concat(fold_tables, ignore_index=True)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    comparison = _make_comparison(metrics, preserved["metrics"])
    metrics.to_csv(output / "metrics.csv", index=False)
    per_fold.to_csv(output / "per_fold_metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    comparison.to_csv(output / "comparison.csv", index=False)
    (output / "config.json").write_text(json.dumps(json_safe(config), indent=2, allow_nan=False) + "\n")
    _write_report(output, comparison, config, metrics)
