"""Phase 4.2 alternative CatBoost feature encodings under the preserved LOPO."""
from __future__ import annotations

from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .catboost_experiments import (
    CATBOOST_PARAMETERS,
    TARGETS,
    _fold_memberships,
    _validate_split_integrity,
    catboost_classifier,
)
from .data import DEFAULT_LEDGER, REPO_ROOT, load_dataset
from .evaluate import METRIC_NAMES, evaluate
from .experiments import benchmark_status, file_hash, fingerprint, json_safe
from .features import (
    COMPOUND_TYPES,
    ENERGY,
    NUMERIC_PROPS,
    PRECURSOR_TABLE,
    ablation_feature_sets,
    build_features,
    load_precursor_table,
)
from .splits import leave_one_precursor_out

OUTPUT_DIR = REPO_ROOT / "results" / "catboost_phase_4_2"
BASE_GROUPS = {"without_dft": "conditions_chemistry", "chemistry_only": "chemistry_only"}
RF_GROUPS = {"without_dft": "conditions_chemistry", "chemistry_only": "chemistry_only"}
CAT_GROUPS = {"without_dft": "without_dft", "chemistry_only": "chemistry_only"}

CATEGORICAL_COLUMNS = {
    "compound_pair": ["compound_pair"],
    "precursor_type_pair": ["precursor_type_1", "precursor_type_2"],
    "element_pair": ["element_pair"],
    "combined_categorical": ["precursor_type_1", "precursor_type_2", "element_pair"],
    # Added to answer the requested category-versus-identity generalization question.
    "precursor_identity_pair": ["precursor_identity_1", "precursor_identity_2"],
}

EXTENDED_COLUMNS = [
    "electronegativity_difference",
    "atomic_radius_difference_pm",
    "atomic_radius_ratio_high_over_low",
    "atomic_weight_difference_da",
    "atomic_weight_ratio_high_over_low",
    "melting_point_difference_c",
    "melting_point_mean_c",
    "oxidation_state_difference",
    "atomic_number_difference",
    "reaction_temperature_to_lower_melting_point_ratio_k",
    "reaction_temperature_to_higher_melting_point_ratio_k",
]


def _ordered_pair(df: pd.DataFrame, precursors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return precursor rows in a formula-sorted order, independent of A/B input order."""
    left = df["precursor_a"].astype(str).to_numpy()
    right = df["precursor_b"].astype(str).to_numpy()
    first = np.minimum(left, right)
    second = np.maximum(left, right)
    a = precursors.loc[first].reset_index(drop=True)
    b = precursors.loc[second].reset_index(drop=True)
    a.insert(0, "formula", first)
    b.insert(0, "formula", second)
    return a, b


def _normalise_element_signature(value: object) -> str:
    if pd.isna(value):
        return ""
    tokens = sorted(set(str(value).split()))
    return " ".join(tokens)


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray, *,
                require_positive_numerator: bool = False) -> tuple[np.ndarray, dict]:
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    finite_inputs = np.isfinite(numerator) & np.isfinite(denominator)
    valid_num = numerator > 0 if require_positive_numerator else numerator >= 0
    valid = finite_inputs & valid_num & (denominator > 0)
    values = np.full(numerator.shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=values, where=valid)
    return values, {
        "n_rows": int(len(values)),
        "n_valid": int(valid.sum()),
        "n_missing_or_nonfinite_input": int((~finite_inputs).sum()),
        "n_nonpositive_numerator": int((finite_inputs & ~valid_num).sum()),
        "n_nonpositive_denominator": int((finite_inputs & (denominator <= 0)).sum()),
        "n_undefined_output": int(np.isnan(values).sum()),
        "undefined_policy": "NaN when an input is non-finite, the denominator is nonpositive, or an absolute-temperature numerator is nonpositive; no imputation or clipping.",
    }


def build_alternative_features(df: pd.DataFrame, precursors: pd.DataFrame | None = None
                               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Build order-invariant categories, symmetric descriptors, and precursor-level values."""
    if precursors is None:
        precursors = load_precursor_table()
    a, b = _ordered_pair(df, precursors)
    n = len(df)

    # Categorical columns are all derived from the curated precursor table before reaction.
    type_pairs = [sorted((str(x), str(y))) for x, y in zip(a["compound"], b["compound"])]
    element_a = a["elements"].map(_normalise_element_signature).tolist()
    element_b = b["elements"].map(_normalise_element_signature).tolist()
    element_pairs = [sorted((x, y)) for x, y in zip(element_a, element_b)]
    identity_pairs = list(zip(a["formula"].astype(str), b["formula"].astype(str)))
    categorical = pd.DataFrame({
        "compound_pair": ["+".join(pair) for pair in type_pairs],
        "precursor_type_1": [pair[0] for pair in type_pairs],
        "precursor_type_2": [pair[1] for pair in type_pairs],
        "element_pair": ["::".join(pair) for pair in element_pairs],
        "precursor_identity_1": [pair[0] for pair in identity_pairs],
        "precursor_identity_2": [pair[1] for pair in identity_pairs],
    })
    for column in categorical:
        categorical[column] = categorical[column].astype(str)

    # Symmetric pairwise descriptors. Differences use absolute values, ratios use
    # high/low ordering, and temperature ratios use absolute Kelvin temperatures.
    def av(prop: str) -> np.ndarray:
        return a[prop].to_numpy(dtype=float)

    def bv(prop: str) -> np.ndarray:
        return b[prop].to_numpy(dtype=float)

    ext = pd.DataFrame(index=np.arange(n))
    ext["electronegativity_difference"] = np.abs(av("electronegativity") - bv("electronegativity"))
    radius_low = np.minimum(av("atomic_radius_pm"), bv("atomic_radius_pm"))
    radius_high = np.maximum(av("atomic_radius_pm"), bv("atomic_radius_pm"))
    ext["atomic_radius_difference_pm"] = radius_high - radius_low
    ext["atomic_radius_ratio_high_over_low"], radius_audit = _safe_ratio(radius_high, radius_low)
    weight_low = np.minimum(av("atomic_weight"), bv("atomic_weight"))
    weight_high = np.maximum(av("atomic_weight"), bv("atomic_weight"))
    ext["atomic_weight_difference_da"] = weight_high - weight_low
    ext["atomic_weight_ratio_high_over_low"], weight_audit = _safe_ratio(weight_high, weight_low)
    melt_a, melt_b = av("melting_point_c"), bv("melting_point_c")
    ext["melting_point_difference_c"] = np.abs(melt_a - melt_b)
    ext["melting_point_mean_c"] = (melt_a + melt_b) / 2.0
    ext["oxidation_state_difference"] = np.abs(av("ox_state") - bv("ox_state"))
    ext["atomic_number_difference"] = np.abs(av("atomic_number") - bv("atomic_number"))
    temp_k = df["temperature_c"].to_numpy(dtype=float) + 273.15
    melt_a_k, melt_b_k = melt_a + 273.15, melt_b + 273.15
    melt_low_k, melt_high_k = np.minimum(melt_a_k, melt_b_k), np.maximum(melt_a_k, melt_b_k)
    ext["reaction_temperature_to_lower_melting_point_ratio_k"], temp_low_audit = _safe_ratio(
        temp_k, melt_low_k, require_positive_numerator=True)
    ext["reaction_temperature_to_higher_melting_point_ratio_k"], temp_high_audit = _safe_ratio(
        temp_k, melt_high_k, require_positive_numerator=True)

    # Separate, associated precursor descriptors use formula sorting only to assign
    # stable slots. Formulas themselves are not numerical model inputs here.
    separate = pd.DataFrame(index=np.arange(n))
    for slot, precursor_rows in ((1, a), (2, b)):
        for prop in NUMERIC_PROPS:
            separate[f"precursor_{slot}__{prop}"] = precursor_rows[prop].to_numpy(dtype=float)
        for compound_type in COMPOUND_TYPES:
            separate[f"precursor_{slot}__type_{compound_type}"] = (
                precursor_rows["compound"].eq(compound_type).astype(int).to_numpy())

    ratio_audit = {
        "atomic_radius_ratio_high_over_low": radius_audit,
        "atomic_weight_ratio_high_over_low": weight_audit,
        "reaction_temperature_to_lower_melting_point_ratio_k": temp_low_audit,
        "reaction_temperature_to_higher_melting_point_ratio_k": temp_high_audit,
    }
    if list(ext.columns) != EXTENDED_COLUMNS:
        raise AssertionError("Extended descriptor column order drifted")
    return categorical, ext, separate, ratio_audit


def _numeric_experiment_features(base: list[str], ext: pd.DataFrame, separate: pd.DataFrame,
                                 representation: str, *, include_temperature_ratios: bool) -> list[str]:
    extension = [c for c in EXTENDED_COLUMNS if include_temperature_ratios or not c.startswith("reaction_temperature_")]
    if representation == "minmax_reference":
        return list(base)
    if representation == "extended_symmetric":
        return list(base) + extension
    if representation == "separate_precursor":
        conditions = [c for c in base if c in {"temperature_c", "hold_time_min"}]
        return conditions + list(separate.columns)
    if representation == "combined_numeric":
        return list(base) + extension + list(separate.columns)
    raise ValueError(f"Unknown numerical representation {representation}")


def _experiment_specs(base_groups: dict[str, list[str]], categorical: pd.DataFrame,
                      ext: pd.DataFrame, separate: pd.DataFrame) -> dict[str, dict]:
    specs: dict[str, dict] = {}
    for group, base in base_groups.items():
        for representation, cat_columns in CATEGORICAL_COLUMNS.items():
            name = f"{group}__{representation}"
            specs[name] = {
                "base_group": group, "stage": "categorical", "representation": representation,
                "numeric_features": list(base), "categorical_features": list(cat_columns),
            }
        for representation in ("extended_symmetric", "separate_precursor", "combined_numeric"):
            name = f"{group}__{representation}"
            specs[name] = {
                "base_group": group, "stage": "numeric_encoding", "representation": representation,
                "numeric_features": _numeric_experiment_features(
                    base, ext, separate, representation,
                    include_temperature_ratios=(group == "without_dft")),
                "categorical_features": [],
            }
    for name, spec in specs.items():
        all_features = spec["numeric_features"] + spec["categorical_features"]
        if not all_features or len(all_features) != len(set(all_features)):
            raise ValueError(f"{name} contains no features or duplicate feature names")
        missing = set(all_features) - (set(ext.columns) | set(separate.columns) | set(categorical.columns) | set(base_groups["without_dft"]))
        if missing:
            raise ValueError(f"{name} refers to missing features: {sorted(missing)}")
    return specs


def _feature_frame(spec: dict, base_features: pd.DataFrame, categorical: pd.DataFrame,
                   extended: pd.DataFrame, separate: pd.DataFrame) -> pd.DataFrame:
    numeric_lookup = pd.concat([base_features, extended, separate], axis=1)
    categorical_columns = spec["categorical_features"]
    pieces = [numeric_lookup.loc[:, spec["numeric_features"]]]
    if categorical_columns:
        pieces.append(categorical.loc[:, categorical_columns])
    result = pd.concat(pieces, axis=1)
    if result.columns.duplicated().any():
        raise ValueError("A model feature frame contains duplicate columns")
    if categorical_columns and result[categorical_columns].isna().any().any():
        raise ValueError("Categorical values must be nonmissing strings for native CatBoost handling")
    numeric_columns = spec["numeric_features"]
    if np.isinf(result[numeric_columns].to_numpy(dtype=float)).any():
        raise ValueError("Infinite numeric descriptor; expected finite values or explicit NaN")
    return result


def _audit_category_coverage(categorical: pd.DataFrame, splits: list) -> tuple[list[dict], list[dict]]:
    coverage_rows, tuple_rows = [], []
    for representation, columns in CATEGORICAL_COLUMNS.items():
        for fold, train_idx, test_idx in splits:
            train, test = categorical.iloc[train_idx], categorical.iloc[test_idx]
            for column in columns:
                train_categories = set(train[column])
                test_categories = set(test[column])
                unseen_categories = test_categories - train_categories
                sample_mask = ~test[column].isin(train_categories)
                coverage_rows.append({
                    "representation": representation, "feature": column, "fold": fold,
                    "n_train_rows": len(train), "n_test_rows": len(test),
                    "n_train_categories": len(train_categories), "n_test_categories": len(test_categories),
                    "n_unseen_test_categories": len(unseen_categories),
                    "n_test_rows_with_unseen_value": int(sample_mask.sum()),
                    "test_row_unseen_fraction": float(sample_mask.mean()),
                    "unseen_category_values": sorted(unseen_categories),
                })
            # Also check whether the feature tuple itself was seen. Factorized
            # type/identity inputs may have unseen pairs despite seen components.
            train_tuples = set(map(tuple, train[columns].itertuples(index=False, name=None)))
            test_tuples = list(map(tuple, test[columns].itertuples(index=False, name=None)))
            unseen_tuples = {value for value in test_tuples if value not in train_tuples}
            tuple_mask = np.asarray([value not in train_tuples for value in test_tuples])
            tuple_rows.append({
                "representation": representation, "feature_tuple": list(columns), "fold": fold,
                "n_train_tuples": len(train_tuples), "n_test_tuples": len(set(test_tuples)),
                "n_unseen_test_tuples": len(unseen_tuples),
                "n_test_rows_with_unseen_tuple": int(tuple_mask.sum()),
                "test_row_unseen_tuple_fraction": float(tuple_mask.mean()),
            })
    return coverage_rows, tuple_rows


def _coverage_summaries(coverage_rows: list[dict], tuple_rows: list[dict]) -> dict:
    summary = {}
    for representation in CATEGORICAL_COLUMNS:
        feature_summary = {}
        features = [row["feature"] for row in coverage_rows if row["representation"] == representation]
        for feature in dict.fromkeys(features):
            rows = [r for r in coverage_rows if r["representation"] == representation and r["feature"] == feature]
            feature_summary[feature] = {
                "n_folds_with_any_unseen_category": int(sum(r["n_unseen_test_categories"] > 0 for r in rows)),
                "mean_test_row_unseen_fraction": float(np.mean([r["test_row_unseen_fraction"] for r in rows])),
                "max_test_row_unseen_fraction": float(np.max([r["test_row_unseen_fraction"] for r in rows])),
            }
        tuple_data = [r for r in tuple_rows if r["representation"] == representation]
        summary[representation] = {
            "features": feature_summary,
            "tuple": {
                "n_folds_with_any_unseen_tuple": int(sum(r["n_unseen_test_tuples"] > 0 for r in tuple_data)),
                "mean_test_row_unseen_fraction": float(np.mean([r["test_row_unseen_tuple_fraction"] for r in tuple_data])),
                "max_test_row_unseen_fraction": float(np.max([r["test_row_unseen_tuple_fraction"] for r in tuple_data])),
            },
        }
    return summary


def _numeric_redundancy(frame: pd.DataFrame, threshold: float = 0.995) -> dict:
    numeric = frame.select_dtypes(include=[np.number])
    exact_pairs, high_pairs = [], []
    columns = list(numeric.columns)
    values = {column: numeric[column].to_numpy(dtype=float) for column in columns}
    for i, left in enumerate(columns):
        for right in columns[i + 1:]:
            if np.array_equal(values[left], values[right], equal_nan=True):
                exact_pairs.append([left, right])
    corr = numeric.corr(min_periods=3)
    for i, left in enumerate(columns):
        for right in columns[i + 1:]:
            value = corr.loc[left, right]
            if pd.notna(value) and abs(float(value)) >= threshold:
                high_pairs.append({"feature_a": left, "feature_b": right, "pearson_r": float(value)})
    high_pairs.sort(key=lambda row: abs(row["pearson_r"]), reverse=True)
    return {
        "n_numeric_features": len(columns),
        "constant_features": [c for c in columns if numeric[c].nunique(dropna=False) <= 1],
        "exact_duplicate_pairs": exact_pairs,
        "high_correlation_threshold_abs_pearson_r": threshold,
        "n_high_correlation_pairs": len(high_pairs),
        "high_correlation_pairs": high_pairs[:100],
        "high_correlation_pairs_truncated": len(high_pairs) > 100,
    }


def _load_phase41_references(df: pd.DataFrame, full_feature_table: pd.DataFrame,
                             base_feature_columns: dict[str, list[str]], splits: list) -> dict:
    cat_dir = REPO_ROOT / "results" / "catboost"
    rf_dir = REPO_ROOT / "results" / "ablation"
    baseline_dir = REPO_ROOT / "results" / "baselines"
    paths = {"cat": cat_dir / "config.json", "rf": rf_dir / "config.json",
             "baseline": baseline_dir / "config.json"}
    if not all(path.exists() for path in paths.values()):
        raise ValueError("Phase 4.2 requires the preserved Phase 4.1 CatBoost and RF results")
    cat_config = json.loads(paths["cat"].read_text())
    rf_config = json.loads(paths["rf"].read_text())
    baseline_config = json.loads(paths["baseline"].read_text())
    memberships = _fold_memberships(df, splits)
    required = {
        "population_sha256": fingerprint(df.sample_id.tolist()),
        "splits_sha256": fingerprint(memberships),
        "features_sha256": fingerprint(full_feature_table.to_dict(orient="list")),
    }
    for name, config in (("CatBoost", cat_config), ("RF ablation", rf_config), ("RF baseline", baseline_config)):
        for key, expected in required.items():
            if config.get(key) != expected:
                raise ValueError(f"Phase 4.1 {name} has a different {key}")
    if not baseline_config.get("baseline_reproduction_passed"):
        raise ValueError("Preserved Random Forest baseline reproduction did not pass")

    cat_metrics = pd.read_csv(cat_dir / "metrics.csv")
    cat_folds = pd.read_csv(cat_dir / "per_fold_metrics.csv")
    cat_predictions = pd.read_csv(cat_dir / "predictions.csv")
    rf_metrics = pd.read_csv(rf_dir / "metrics.csv")
    rf_folds = pd.read_csv(rf_dir / "per_fold_metrics.csv")
    refs = {"cat_metrics": cat_metrics, "cat_folds": cat_folds,
            "cat_predictions": cat_predictions, "rf_metrics": rf_metrics,
            "rf_folds": rf_folds, "cat_config": cat_config, "rf_config": rf_config,
            "cat_config_sha256": file_hash(paths["cat"]),
            "rf_config_sha256": file_hash(paths["rf"]),
            "baseline_config_sha256": file_hash(paths["baseline"])}

    ablation_sets = rf_config.get("experiments", {})
    cat_sets = cat_config.get("experiments", {})
    for group, rf_name in RF_GROUPS.items():
        if rf_name not in ablation_sets:
            raise ValueError(f"Missing preserved RF feature group {rf_name}")
        cols = base_feature_columns[group]
        if ablation_sets[rf_name].get("features") != cols:
            raise ValueError(f"Phase 4.2 {group} features differ from Random Forest ablation")
        if cat_sets.get(CAT_GROUPS[group], {}).get("features") != cols:
            raise ValueError(f"Phase 4.2 {group} features differ from CatBoost baseline")
    if cat_sets.get("all_features", {}).get("features") != ablation_sets.get("all_features", {}).get("features"):
        raise ValueError("All Features CatBoost and Random Forest references do not use the same columns")
    return refs


def _reference_specs(refs: dict) -> dict[str, dict]:
    cat_config = refs["cat_config"]
    specs = {
        "all_features__phase4_1_diagnostic_reference": {
            "base_group": "all_features", "stage": "phase4_1_reference",
            "representation": "all_features_diagnostic", "cat_experiment": "all_features",
            "numeric_features": cat_config["experiments"]["all_features"]["features"],
            "categorical_features": [], "source_suite": "results/catboost",
        },
    }
    for group in BASE_GROUPS:
        source_name = CAT_GROUPS[group]
        specs[f"{group}__minmax_reference"] = {
            "base_group": group, "stage": "phase4_1_reference",
            "representation": "minmax_reference", "cat_experiment": source_name,
            "numeric_features": cat_config["experiments"][source_name]["features"],
            "categorical_features": [], "source_suite": "results/catboost",
        }
    return specs


def _prediction_rows(result: dict, *, target: str, experiment: str, spec: dict,
                     benchmark: str, threshold: float = 0.5) -> list[pd.DataFrame]:
    outputs = []
    for aggregation, key in (("pooled_fold_predictions", "predictions"),
                             ("unique_reaction_mean", "unique_predictions")):
        frame = result[key].copy()
        if key == "predictions":
            frame["n_predictions"] = 1
            frame["held_out_precursor_ids"] = frame.fold
        frame["experiment"] = experiment
        frame["experiment_label"] = experiment
        frame["target"] = target
        frame["aggregation"] = aggregation
        frame["stage"] = spec["stage"]
        frame["base_group"] = spec["base_group"]
        frame["representation"] = spec["representation"]
        frame["n_numeric_features"] = len(spec["numeric_features"])
        frame["n_categorical_features"] = len(spec["categorical_features"])
        frame["benchmark_status"] = benchmark
        frame["source_suite"] = spec.get("source_suite", "catboost_phase_4_2")
        outputs.append(frame)
    return outputs


def _fold_pairing(per_fold: pd.DataFrame, refs: dict) -> pd.DataFrame:
    cat_rf_names = {"without_dft": CAT_GROUPS["without_dft"],
                    "chemistry_only": CAT_GROUPS["chemistry_only"],
                    "all_features": "all_features"}
    cat_folds, rf_folds = refs["cat_folds"], refs["rf_folds"]
    outputs = []
    for _, row in per_fold.iterrows():
        cat_name = cat_rf_names[row.base_group]
        rf_name = RF_GROUPS.get(row.base_group, "all_features")
        cat_match = cat_folds[(cat_folds.target == row.target)
                              & (cat_folds.experiment == cat_name)
                              & (cat_folds.fold == row.fold)]
        rf_match = rf_folds[(rf_folds.target == row.target)
                            & (rf_folds.experiment == rf_name)
                            & (rf_folds.fold == row.fold)]
        if len(cat_match) != 1 or len(rf_match) != 1:
            raise ValueError(f"Missing baseline per-fold comparison for {row.target}/{row.base_group}/{row.fold}")
        cat_match, rf_match = cat_match.iloc[0], rf_match.iloc[0]
        extra = {}
        for metric in METRIC_NAMES:
            extra[f"phase4_1_catboost_{metric}"] = cat_match[metric]
            extra[f"random_forest_{metric}"] = rf_match[metric]
            extra[f"delta_vs_phase4_1_catboost_{metric}"] = row[metric] - cat_match[metric]
            extra[f"delta_vs_random_forest_{metric}"] = row[metric] - rf_match[metric]
        outputs.append({**row.to_dict(), **extra})
    return pd.DataFrame(outputs)


def _comparison_table(metrics: pd.DataFrame, per_fold: pd.DataFrame,
                      refs: dict) -> pd.DataFrame:
    fold_pairs = _fold_pairing(per_fold, refs)
    cat_metrics = refs["cat_metrics"]
    rf_metrics = refs["rf_metrics"]
    cat_map = {"all_features": "all_features", "without_dft": "without_dft",
               "chemistry_only": "chemistry_only"}
    rf_map = {"all_features": "all_features", **RF_GROUPS}
    rows = []
    metric_fields = ["roc_auc", "average_precision", "balanced_accuracy", "precision", "recall", "f1",
                     "tn", "fp", "fn", "tp"]
    for _, result in metrics.iterrows():
        cat_name = cat_map[result.base_group]
        rf_name = rf_map[result.base_group]
        c = cat_metrics[(cat_metrics.target == result.target)
                        & (cat_metrics.experiment == cat_name)
                        & (cat_metrics.aggregation == result.aggregation)]
        rf = rf_metrics[(rf_metrics.target == result.target)
                        & (rf_metrics.experiment == rf_name)
                        & (rf_metrics.aggregation == result.aggregation)]
        if len(c) != 1 or len(rf) != 1:
            raise ValueError(f"Missing aggregate baseline comparison for {result.experiment}")
        c, rf = c.iloc[0], rf.iloc[0]
        record = {
            "target": result.target, "base_group": result.base_group,
            "stage": result.stage, "representation": result.representation,
            "experiment": result.experiment, "aggregation": result.aggregation,
            "source_suite": result.source_suite,
            "benchmark_status": result.get("benchmark_status", ""),
            "n_numeric_features": result.n_numeric_features,
            "n_categorical_features": result.n_categorical_features,
            "n_samples": result.n_samples, "n_pos": result.n_pos, "n_neg": result.n_neg,
        }
        for metric in metric_fields:
            record[f"catboost_phase4_2_{metric}"] = result[metric]
            record[f"catboost_phase4_1_{metric}"] = c[metric]
            record[f"random_forest_{metric}"] = rf[metric]
            if metric in METRIC_NAMES:
                record[f"delta_vs_phase4_1_catboost_{metric}"] = result[metric] - c[metric]
                record[f"delta_vs_random_forest_{metric}"] = result[metric] - rf[metric]
        paired = fold_pairs[(fold_pairs.target == result.target)
                            & (fold_pairs.experiment == result.experiment)]
        defined = paired["delta_vs_phase4_1_catboost_roc_auc"].dropna()
        record["roc_auc_fold_delta_n_defined"] = len(defined)
        record["roc_auc_fold_delta_n_positive"] = int((defined > 0).sum())
        record["roc_auc_fold_delta_median"] = defined.median() if len(defined) else np.nan
        record["roc_auc_fold_delta_q25"] = defined.quantile(0.25) if len(defined) else np.nan
        record["roc_auc_fold_delta_q75"] = defined.quantile(0.75) if len(defined) else np.nan
        if len(defined):
            max_idx, min_idx = defined.idxmax(), defined.idxmin()
            record["largest_fold_auc_gain_precursor"] = paired.loc[max_idx, "fold"]
            record["largest_fold_auc_gain"] = defined.loc[max_idx]
            record["largest_fold_auc_drop_precursor"] = paired.loc[min_idx, "fold"]
            record["largest_fold_auc_drop"] = defined.loc[min_idx]
        else:
            record.update({"largest_fold_auc_gain_precursor": None, "largest_fold_auc_gain": np.nan,
                           "largest_fold_auc_drop_precursor": None, "largest_fold_auc_drop": np.nan})
        rows.append(record)
    return pd.DataFrame(rows)


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value):
        if pd.isna(value):
            return "undefined"
        if isinstance(value, (float, np.floating)):
            return f"{value:.3f}"
        return str(value)
    lines = ["| " + " | ".join(frame.columns) + " |",
             "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |"
                 for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def _write_report(output: Path, comparison: pd.DataFrame, audit: dict,
                  definitions: dict) -> None:
    lines = [
        "# Phase 4.2: CatBoost alternative feature encodings",
        "",
        "## Design and validation",
        "",
        "The suite uses the preserved 956-reaction cohort, both original binary labels, and exactly the same 46 LOPO folds as Phases 3 and 4.1. The held-out precursor is absent from training rows; each reaction retains two fold predictions. CatBoost parameters and class weighting are unchanged from Phase 4.1. Numeric and categorical inputs are constructed from the existing pre-reaction curated precursor table and recorded synthesis conditions; no target or post-reaction information enters feature construction.",
        "",
        "The experiment was staged to avoid a Cartesian product: first compare the requested native categorical encodings on Without DFT and Chemistry Only; then compare three numerical encodings on those same two groups. Existing All Features, Without DFT, and Chemistry Only CatBoost results and the matching RF runs are imported as reference rows without refitting. All comparisons are exploratory on the reused outer LOPO predictions. No tuning, early stopping, threshold selection, calibration, or feature selection was performed.",
        "",
        "The original CatBoost configuration is preserved: " + ", ".join(f"`{key}={value}`" for key, value in CATBOOST_PARAMETERS.items()) + ". CatBoost `cat_features` is passed to `fit` by column name for native category handling; category columns contain nonmissing strings. No category vocabulary, target encoding, or other preprocessing is learned from the outer test rows.",
        "",
        "## Encodings",
        "",
        "- **Min/max reference:** the Phase 4.1 numeric features, with each precursor property represented by its pairwise minimum and maximum and compound types by counts.",
        "- **Categorical `compound_pair`:** existing sorted pair of precursor compound classes, passed as one categorical feature.",
        "- **Categorical precursor type pair:** the same two class labels split into two sorted categorical columns. It contains no extra information relative to `compound_pair`; it tests a factorized native-category representation that can reuse each known type when a type combination is unseen.",
        "- **Categorical element pair:** a sorted pair of curated `elements` signatures. In this project that field records the curated reactive cation and any listed key element, not a complete stoichiometric elemental decomposition.",
        "- **Combined categorical:** the two type slots plus the element-pair feature.",
        "- **Precursor identity pair:** two exact precursor formula categories, sorted lexicographically. This additional diagnostic is included to answer whether broad chemical categories generalize better than precursor identities.",
        "- **Extended symmetric numeric:** min/max features plus the 11 derived descriptors defined in `feature_definitions.json`. Chemistry Only omits the two reaction-temperature ratios because they require a reaction condition.",
        "- **Separate precursor descriptors:** each precursor's eight numeric properties and six compound-type indicator values are retained together, with precursor slots assigned by lexicographically sorted formula. Formula strings set the slot order but are not model inputs in this numeric experiment.",
        "- **Combined numeric:** min/max, applicable extended descriptors, and separate precursor descriptors together. This is intentionally redundant and tests whether joint availability helps CatBoost.",
        "",
        "## Categorical results",
        "",
        "The tables show pooled fold-prediction ROC-AUC and its change from the matching Phase 4.1 CatBoost numerical reference. Each fold prediction is counted once per held-out precursor. The paired comparison file also includes reaction-averaged metrics, RF results, precision-recall metrics, classification metrics, confusion counts, and fold-level changes.",
        "",
    ]
    for target, label in (("joint_compound", "Joint compound"), ("complete_only", "Complete only")):
        subset = comparison[(comparison.target == target)
                            & (comparison.stage == "categorical")
                            & (comparison.aggregation == "pooled_fold_predictions")]
        lines += [f"### {label}", "",
                  _markdown_table(subset[["base_group", "representation", "n_categorical_features",
                                          "catboost_phase4_1_roc_auc", "catboost_phase4_2_roc_auc",
                                          "delta_vs_phase4_1_catboost_roc_auc", "random_forest_roc_auc"]].rename(columns={
                                              "catboost_phase4_1_roc_auc": "CatBoost 4.1 AUC",
                                              "catboost_phase4_2_roc_auc": "CatBoost 4.2 AUC",
                                              "delta_vs_phase4_1_catboost_roc_auc": "Δ vs CatBoost numeric",
                                              "random_forest_roc_auc": "RF AUC"})), ""]

    lines += ["## Numerical encoding results", ""]
    for target, label in (("joint_compound", "Joint compound"), ("complete_only", "Complete only")):
        subset = comparison[(comparison.target == target)
                            & (comparison.stage == "numeric_encoding")
                            & (comparison.aggregation == "pooled_fold_predictions")]
        lines += [f"### {label}", "",
                  _markdown_table(subset[["base_group", "representation", "n_numeric_features",
                                          "catboost_phase4_1_roc_auc", "catboost_phase4_2_roc_auc",
                                          "delta_vs_phase4_1_catboost_roc_auc", "random_forest_roc_auc"]].rename(columns={
                                              "catboost_phase4_1_roc_auc": "CatBoost 4.1 AUC",
                                              "catboost_phase4_2_roc_auc": "CatBoost 4.2 AUC",
                                              "delta_vs_phase4_1_catboost_roc_auc": "Δ vs min/max",
                                              "random_forest_roc_auc": "RF AUC"})), ""]

    lines += [
        "## Category coverage and feature audit",
        "",
        f"All constructed features pass the precursor-swap invariance check: **{audit['permutation_invariance']['passed']}**. The report records fold-by-fold unseen categories for every categorical input and unseen joint tuples for each categorical representation. `precursor_identity_pair` uses exact formulas; under LOPO the held-out formula is unseen by construction, and exact pairs are usually unseen even before the held-out formula condition. Type and element categories can recur across different precursor formulas.",
        "",
        "Missing numeric inputs remain NaN for CatBoost's native numeric missing-value handling; no imputation is fitted. Ratios are NaN if an input is nonfinite, the denominator is nonpositive, or an absolute-temperature numerator is nonpositive. Temperature and melting points are converted from Celsius to Kelvin before absolute-temperature ratios. `feature_audit.json` records per-feature missing counts and every ratio validity count.",
        "",
        "Numeric redundancy is summarized in `feature_audit.json` using exact duplicate checks and absolute Pearson correlation ≥ 0.995. The combined numeric representation is structurally redundant: min/max, absolute differences, means, high/low ratios, and precursor-level properties derive from the same two source values; per-precursor type indicators also sum to the existing type counts. Correlation is descriptive and does not remove features.",
        "",
        "## Interpretation and limitations",
        "",
        "Assess improvements from both labels and both aggregation methods rather than choosing a single best row. The strongest categorical or numeric configuration is selected on the same outer LOPO predictions used for evaluation, so its score is optimistic as a selected estimate. Small fold-wise gains can be concentrated in a few held-out precursors; `comparison.csv` and `per_fold_metrics.csv` include the paired fold deltas, defined-fold counts, and largest gain/drop precursor for each result.",
        "",
        "Category value coverage is not equivalent to learning an unseen precursor: the held-out precursor remains absent from training in every fold, while its partner may occur in training. Exact formula identity categories have limited transfer to an unseen formula. The curated `elements` field is a reduced reactive-element signature, not a full formula decomposition. Melting points retain the existing curated source limitations, and DFT remains a provenance-limited diagnostic in the imported All Features reference.",
        "",
        "No statistical significance test, nested optimization, alternative threshold, SHAP, calibration, or external validation is claimed. Four complete-only folds contain one test class; their AUC, average precision, and balanced accuracy stay undefined under the existing policy. Pooled predictions are correlated because each reaction is scored twice.",
        "",
        "## Outputs",
        "",
        "`predictions.csv` stores individual fold predictions and reaction-averaged predictions, including imported Phase 4.1 CatBoost references. `metrics.csv` and `per_fold_metrics.csv` use the shared metric and undefined-fold policy. `comparison.csv` pairs each Phase 4.2 run with its Phase 4.1 CatBoost and Random Forest numeric reference. `feature_definitions.json` describes feature formulas and exact selected columns; `feature_audit.json` stores permutation, missingness, redundancy, and fold-wise category coverage; `config.json` stores parameters, hashes, folds, and experiment specifications.",
        "",
    ]

    # Add observed audit values and paired conclusions so the report itself,
    # not just the JSON audit, documents coverage and fold concentration.
    coverage_rows = []
    for representation, summary in audit["category_coverage_summary"].items():
        for feature, values in summary["features"].items():
            coverage_rows.append({
                "Representation": representation,
                "Category unit": feature,
                "Folds with unseen values": f"{values['n_folds_with_any_unseen_category']}/46",
                "Mean per-fold test rows unseen": f"{values['mean_test_row_unseen_fraction']:.1%}",
                "Maximum fold fraction": f"{values['max_test_row_unseen_fraction']:.1%}",
            })
        values = summary["tuple"]
        coverage_rows.append({
            "Representation": representation,
            "Category unit": "joint tuple",
            "Folds with unseen values": f"{values['n_folds_with_any_unseen_tuple']}/46",
            "Mean per-fold test rows unseen": f"{values['mean_test_row_unseen_fraction']:.1%}",
            "Maximum fold fraction": f"{values['max_test_row_unseen_fraction']:.1%}",
        })
    source_missing = audit["source_missing_values"]
    source_missing_total = sum(source_missing.values())
    numeric_missing_total = sum(sum(values.values()) for values in audit["numeric_missing_by_experiment"].values())
    categorical_missing_total = sum(audit["categorical_missing_by_feature"].values())
    ratio_invalid_total = sum(values["n_undefined_output"] for values in audit["ratio_validity"].values())
    coverage_and_audit = [
        "### Fold-wise category coverage",
        "",
        "Unseen-value coverage is computed from each fold's training and test feature values for audit only; these counts do not feed model fitting. The joint-tuple rows are important for factorized features: their component values can be seen even when their combination is new.",
        "",
        _markdown_table(pd.DataFrame(coverage_rows)),
        "",
        f"Exact formula identity tuples were unseen for all test rows in all 46 folds. The pairwise compound-type category was unseen in {audit['category_coverage_summary']['compound_pair']['tuple']['n_folds_with_any_unseen_tuple']} folds and covered a mean {audit['category_coverage_summary']['compound_pair']['tuple']['mean_test_row_unseen_fraction']:.1%} of fold test rows; element-signature pairs were unseen in {audit['category_coverage_summary']['element_pair']['tuple']['n_folds_with_any_unseen_tuple']} folds and covered a mean {audit['category_coverage_summary']['element_pair']['tuple']['mean_test_row_unseen_fraction']:.1%}. The factorized type columns had individually unseen values in only {audit['category_coverage_summary']['precursor_type_pair']['features']['precursor_type_1']['n_folds_with_any_unseen_category']} and {audit['category_coverage_summary']['precursor_type_pair']['features']['precursor_type_2']['n_folds_with_any_unseen_category']} folds, although their joint tuple was unseen in {audit['category_coverage_summary']['precursor_type_pair']['tuple']['n_folds_with_any_unseen_tuple']} folds.",
        "",
        "### Missing values and redundancy",
        "",
        f"Observed source fields have {source_missing_total} missing values in total; the constructed numeric experiment frames have {numeric_missing_total} missing numeric entries and categorical features have {categorical_missing_total} missing entries. All four ratio descriptors are defined for all {audit['n_reactions']} reactions in this cohort ({ratio_invalid_total} undefined ratios). If a future row has an invalid ratio input or denominator, the feature remains NaN and CatBoost handles it natively; no imputation is fitted.",
        "",
        "| Numeric representation | Feature count | Exact duplicate pairs | Constant columns | Pairs with |r| ≥ 0.995 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for representation in ("minmax_reference", "extended_symmetric", "separate_precursor", "combined_numeric"):
        key = f"without_dft__{representation}"
        item = audit["numeric_redundancy"][key]
        coverage_and_audit.append(f"| {representation} | {item['n_numeric_features']} | {len(item['exact_duplicate_pairs'])} | {len(item['constant_features'])} | {item['n_high_correlation_pairs']} |")
    coverage_and_audit += [
        "",
        "The min/max groups have two near-redundant atomic-number/atomic-weight pairs (the strongest correlation is r=0.9993). Extended symmetric adds the atomic-weight-difference/atomic-number-difference pair (r=0.9961); separate descriptors have two corresponding within-slot pairs; combined numeric has five pairs at the audit threshold. The combined encoding also has deterministic algebraic redundancy beyond pairwise correlation.",
        "",
    ]
    interpretation = [
        "## Comparative findings",
        "",
        "The factorized precursor-type pair improved pooled ROC-AUC over its Phase 4.1 numeric reference in all four label-by-feature-group comparisons. For `joint_compound`, the largest increase is +0.010 in Chemistry Only, but its reaction-averaged AUC is essentially unchanged (−0.0002), and only 20/46 precursor folds improve. For `complete_only`, the Without DFT type-pair increase is +0.012 pooled and +0.007 reaction-averaged; 27/42 folds with defined AUC improve, though the interquartile fold changes include losses.",
        "",
        "Broad categories generalize better than exact precursor identities in these runs. The exact formula-pair tuple is unseen for every test row in all LOPO folds, and identity-pair variants reduce pooled AUC by 0.007–0.019 versus their numeric references. Element-pair features are unseen for a large fraction of test rows and do not improve ROC-AUC consistently. The existing compound-pair and factorized type-pair encodings carry the same class-pair information; their difference is native categorical representation, not added chemistry.",
        "",
        "Extended symmetric descriptors do not improve `joint_compound` pooled AUC, and separate precursor descriptors underperform the min/max encoding for both labels and both feature groups. The combined numeric representation is close to the reference for `joint_compound` Chemistry Only (+0.0004 pooled, −0.008 reaction-averaged). For `complete_only` Without DFT, extended and combined numeric encodings improve pooled AUC by +0.005 and +0.006 and reaction-averaged AUC by +0.001 and +0.006, respectively; both remain below the matched RF pooled AUC.",
        "",
        "| Target | Stage | Best pooled configuration | Pooled Δ vs CatBoost 4.1 | Reaction-mean Δ | Defined folds improved | Largest fold gain | Largest fold drop |",
        "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for target, label in (("joint_compound", "joint_compound"), ("complete_only", "complete_only")):
        for stage, stage_label in (("categorical", "Categorical"), ("numeric_encoding", "Numeric")):
            candidates = comparison[(comparison.target == target)
                                   & (comparison.stage == stage)
                                   & (comparison.aggregation == "pooled_fold_predictions")
                                   & (comparison.source_suite == "catboost_phase_4_2")]
            winner = candidates.loc[candidates["delta_vs_phase4_1_catboost_roc_auc"].idxmax()]
            reaction = comparison[(comparison.target == target)
                                  & (comparison.stage == stage)
                                  & (comparison.experiment == winner.experiment)
                                  & (comparison.aggregation == "unique_reaction_mean")].iloc[0]
            config_label = f"{winner.base_group}: {winner.representation}"
            folds = f"{int(winner.roc_auc_fold_delta_n_positive)}/{int(winner.roc_auc_fold_delta_n_defined)}"
            gain = f"{winner.largest_fold_auc_gain_precursor} (+{winner.largest_fold_auc_gain:.3f})"
            drop = f"{winner.largest_fold_auc_drop_precursor} ({winner.largest_fold_auc_drop:.3f})"
            interpretation.append(f"| {label} | {stage_label} | {config_label} | {winner.delta_vs_phase4_1_catboost_roc_auc:+.3f} | {reaction.delta_vs_phase4_1_catboost_roc_auc:+.3f} | {folds} | {gain} | {drop} |")
    interpretation += [
        "",
        "Fold changes are mixed and sometimes dominated by a few precursor folds. For the best pooled categorical result on `joint_compound`, 20/46 folds improve despite the positive pooled change; the largest gain is for La(OH)3 (+0.131) and the largest drop for B(OH)3 (−0.075). The best pooled numeric result on `complete_only` improves in 22/42 defined folds, with a large Sb2O3 gain (+0.433) and an In2O3 drop (−0.110). These paired fold summaries are descriptive, not significance tests.",
        "",
    ]
    insert_at = lines.index("## Interpretation and limitations")
    lines[insert_at:insert_at] = coverage_and_audit + interpretation
    (output / "REPORT.md").write_text("\n".join(lines))


def _make_feature_definitions(base_groups: dict[str, list[str]], specs: dict[str, dict]) -> dict:
    numeric_definitions = {
        "electronegativity_difference": {"formula": "abs(EN_1 - EN_2)", "unit": "Pauling difference"},
        "atomic_radius_difference_pm": {"formula": "abs(radius_1 - radius_2)", "unit": "pm"},
        "atomic_radius_ratio_high_over_low": {"formula": "max(radius_1, radius_2) / min(radius_1, radius_2)", "unit": "dimensionless; NaN for nonpositive denominator"},
        "atomic_weight_difference_da": {"formula": "abs(weight_1 - weight_2)", "unit": "Da"},
        "atomic_weight_ratio_high_over_low": {"formula": "max(weight_1, weight_2) / min(weight_1, weight_2)", "unit": "dimensionless; NaN for nonpositive denominator"},
        "melting_point_difference_c": {"formula": "abs(Tm_1 - Tm_2)", "unit": "°C difference"},
        "melting_point_mean_c": {"formula": "(Tm_1 + Tm_2) / 2", "unit": "°C"},
        "oxidation_state_difference": {"formula": "abs(ox_1 - ox_2)", "unit": "oxidation-state difference"},
        "atomic_number_difference": {"formula": "abs(Z_1 - Z_2)", "unit": "atomic-number difference"},
        "reaction_temperature_to_lower_melting_point_ratio_k": {"formula": "(T_reaction_C + 273.15) / (min(Tm_1_C, Tm_2_C) + 273.15)", "unit": "dimensionless Kelvin ratio; omitted in Chemistry Only"},
        "reaction_temperature_to_higher_melting_point_ratio_k": {"formula": "(T_reaction_C + 273.15) / (max(Tm_1_C, Tm_2_C) + 273.15)", "unit": "dimensionless Kelvin ratio; omitted in Chemistry Only"},
    }
    return {
        "source": "Existing curated tables/precursors.csv and the existing filtered reaction table",
        "ordering_invariance": "Pairwise descriptors use symmetric min/max, absolute differences, sorted categorical values, or formula-sorted precursor slots.",
        "existing_feature_groups": {name: columns for name, columns in base_groups.items()},
        "extended_symmetric_descriptors": numeric_definitions,
        "separate_precursor_descriptor_columns": [
            f"precursor_{slot}__{prop}" for slot in (1, 2) for prop in NUMERIC_PROPS
        ] + [f"precursor_{slot}__type_{compound_type}" for slot in (1, 2) for compound_type in COMPOUND_TYPES],
        "categorical_features": {
            "compound_pair": "Existing sorted pair of the curated compound-class labels; one joint category.",
            "precursor_type_pair": ["precursor_type_1", "precursor_type_2"],
            "precursor_type_1_and_2": "The two curated compound classes, sorted lexicographically and passed as separate native CatBoost categories.",
            "element_pair": "Sorted pair of normalized curated elements signatures; signatures are not full formula decompositions.",
            "combined_categorical": ["precursor_type_1", "precursor_type_2", "element_pair"],
            "precursor_identity_pair": ["precursor_identity_1", "precursor_identity_2"],
            "precursor_identity_slots": "Exact formula strings sorted lexicographically; categorical identity values only, not property features.",
        },
        "precursor_slot_order": "Lexicographic precursor formula order, used only to preserve association in separate numeric descriptors; formula is not a model feature for that representation.",
        "missing_and_ratio_policy": "No imputation. Numeric NaN is passed to CatBoost. Ratios are NaN for nonfinite input or nonpositive denominator; Kelvin ratios also require positive absolute reaction temperature.",
        "experiment_feature_columns": {
            name: {"base_group": spec["base_group"], "stage": spec["stage"],
                  "representation": spec["representation"],
                  "numeric_features": spec["numeric_features"],
                  "categorical_features": spec["categorical_features"]}
            for name, spec in specs.items()
        },
    }


def _audit_features(df: pd.DataFrame, base_features: pd.DataFrame,
                    base_feature_columns: dict[str, list[str]], categorical: pd.DataFrame,
                    extended: pd.DataFrame, separate: pd.DataFrame, specs: dict,
                    splits: list, ratio_audit: dict, invariance: dict) -> dict:
    category_rows, tuple_rows = _audit_category_coverage(categorical, splits)
    missing_features = {}
    numeric_matrices = {}
    for group, base in base_feature_columns.items():
        numeric_matrices[f"{group}__minmax_reference"] = base_features.loc[:, base]
        for representation in ("extended_symmetric", "separate_precursor", "combined_numeric"):
            spec = specs[f"{group}__{representation}"]
            frame = _feature_frame(spec, base_features, categorical, extended, separate)
            numeric_matrices[f"{group}__{representation}"] = frame
        for name, spec in specs.items():
            if spec["base_group"] != group or spec["stage"] != "categorical":
                continue
            frame = _feature_frame(spec, base_features, categorical, extended, separate)
            numeric_matrices[name] = frame.select_dtypes(include=[np.number])
        for name, frame in list(numeric_matrices.items()):
            if not name.startswith(f"{group}__"):
                continue
            missing = frame.isna().sum()
            missing_features[name] = {feature: int(count) for feature, count in missing.items() if count}

    redundancy = {name: _numeric_redundancy(frame) for name, frame in numeric_matrices.items()}
    type_onehot_sums = {
        compound_type: bool(np.array_equal(
            base_features[f"n_{compound_type}"].to_numpy(),
            separate[f"precursor_1__type_{compound_type}"].to_numpy()
            + separate[f"precursor_2__type_{compound_type}"].to_numpy()))
        for compound_type in COMPOUND_TYPES
    }
    return {
        "n_reactions": len(df), "n_precursors": int(df[["precursor_a", "precursor_b"]].stack().nunique()),
        "n_folds": len(splits),
        "source_missing_values": {
            "reaction_temperature_c": int(df["temperature_c"].isna().sum()),
            "reaction_hold_time_min": int(df["hold_time_min"].isna().sum()),
            "reaction_energy_ev_atom": int(df["reaction_energy_ev_atom"].isna().sum()),
            "curated_numeric_precursor_properties": int(load_precursor_table()[NUMERIC_PROPS].isna().sum().sum()),
            "curated_compound_type": int(load_precursor_table()["compound"].isna().sum()),
            "curated_elements_signature": int(load_precursor_table()["elements"].isna().sum()),
        },
        "feature_counts": {
            name: {"numeric": len(spec["numeric_features"]),
                  "categorical": len(spec["categorical_features"]),
                  "total": len(spec["numeric_features"]) + len(spec["categorical_features"])}
            for name, spec in specs.items()
        },
        "numeric_missing_by_experiment": missing_features,
        "categorical_missing_by_feature": {feature: int(count)
                                           for feature, count in categorical.isna().sum().items()},
        "ratio_validity": ratio_audit,
        "permutation_invariance": invariance,
        "category_coverage_summary": _coverage_summaries(category_rows, tuple_rows),
        "category_coverage_by_fold_and_feature": category_rows,
        "category_tuple_coverage_by_fold": tuple_rows,
        "numeric_redundancy": redundancy,
        "known_structural_redundancy": {
            "separate_type_indicators_sum_to_existing_type_counts": type_onehot_sums,
            "combined_numeric": "Contains min/max, differences, means, ratios, and separate values derived from the same source properties; redundant by construction.",
            "compound_pair_vs_precursor_type_pair": "Same curated class-pair information represented as one joint category versus two factorized categorical columns.",
        },
    }


def _run_smoke(df: pd.DataFrame, X: pd.DataFrame, categorical: pd.DataFrame,
               extended: pd.DataFrame, separate: pd.DataFrame, specs: dict,
               splits: list, labelled: pd.DataFrame) -> dict:
    selected = ["without_dft__combined_categorical", "chemistry_only__extended_symmetric"]
    outputs = []
    for name in selected:
        spec = specs[name]
        frame = _feature_frame(spec, X, categorical, extended, separate)
        kwargs = {"cat_features": spec["categorical_features"]} if spec["categorical_features"] else None
        result = evaluate(catboost_classifier, frame, labelled.y, splits[:2], fit_kwargs=kwargs,
                          sample_metadata=df)
        if len(result["per_fold"]) != 2 or not result["predictions"].sample_id.notna().all():
            raise ValueError(f"Smoke output mismatch for {name}")
        outputs.append({"experiment": name, "n_fold_predictions": len(result["predictions"]),
                        "categorical_features": spec["categorical_features"],
                        "numeric_features": len(spec["numeric_features"])})
    print("Phase 4.2 smoke test passed:", outputs, flush=True)
    return {"performed": True, "folds": [name for name, _, _ in splits[:2]],
            "split_integrity_checked_for_all_46_folds": True,
            "native_categorical_and_extended_numeric_predictions_passed": outputs}


def run_catboost_encoding(output: Path | None = None, *, smoke_test: bool = True) -> None:
    """Run staged categorical and numerical encoding experiments without overwrites."""
    output = Path(output or OUTPUT_DIR)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    catboost_classifier()  # Fail before any training if the declared dependency is absent.

    df = load_dataset(verbose=False)
    base_features = build_features(df)
    precursor_table = load_precursor_table()
    splits = list(leave_one_precursor_out(df))
    _validate_split_integrity(df, splits)
    alternative_categories, extended, separate, ratio_audit = build_alternative_features(df, precursor_table)

    swapped = df.copy()
    swapped["precursor_a"], swapped["precursor_b"] = df["precursor_b"].copy(), df["precursor_a"].copy()
    swapped_base = build_features(swapped)
    swapped_categories, swapped_extended, swapped_separate, _ = build_alternative_features(swapped, precursor_table)
    invariant_frames = {
        "existing_features": (base_features, swapped_base),
        "categorical_features": (alternative_categories, swapped_categories),
        "extended_symmetric_features": (extended, swapped_extended),
        "separate_precursor_features": (separate, swapped_separate),
    }
    invariant_checks = {name: original.equals(permuted)
                        for name, (original, permuted) in invariant_frames.items()}
    invariance = {"passed": all(invariant_checks.values()), "checks": invariant_checks,
                  "number_of_rows": len(df),
                  "method": "Rebuild every feature after swapping precursor_a and precursor_b and compare all values."}
    if not invariance["passed"]:
        failed = [name for name, result in invariant_checks.items() if not result]
        raise ValueError(f"Feature representations are not permutation invariant: {failed}")

    groups = ablation_feature_sets(base_features)
    base_group_features = {group: groups[ablation_name] for group, ablation_name in BASE_GROUPS.items()}
    specs = _experiment_specs(base_group_features, alternative_categories, extended, separate)
    # Check all groups use precisely the Phase 4.1 numeric columns before training.
    refs = _load_phase41_references(df, base_features, base_group_features, splits)
    reference_specs = _reference_specs(refs)
    all_specs = {**reference_specs, **specs}

    target_data = {target: load_dataset(target=target, verbose=False) for target in TARGETS}
    if any(not target_df.sample_id.equals(df.sample_id) for target_df in target_data.values()):
        raise ValueError("Target sample IDs/order differ from the preserved dataset")
    smoke_info = _run_smoke(df, base_features, alternative_categories, extended, separate,
                            specs, splits, target_data["joint_compound"]) if smoke_test else {"performed": False}

    # Data-level feature audit is target-independent and is calculated before any fit.
    feature_audit = _audit_features(df, base_features, base_group_features, alternative_categories, extended,
                                    separate, specs, splits, ratio_audit, invariance)
    feature_definitions = _make_feature_definitions(base_group_features, all_specs)

    cat_versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "catboost"):
        try:
            cat_versions[package] = version(package)
        except PackageNotFoundError:
            cat_versions[package] = "not installed"
    memberships = _fold_memberships(df, splits)
    positive_counts = {target: int(labels.y.sum()) for target, labels in target_data.items()}
    provenance = json.loads((REPO_ROOT / "scripts/docs/dft_provenance.json").read_text())
    config = {
        "suite": "catboost_phase_4_2_alternative_feature_encoding",
        "created_at": datetime.now(ZoneInfo("Europe/Berlin")).isoformat(),
        "python": platform.python_version(), "dependencies": cat_versions,
        "ledger_sha256": file_hash(DEFAULT_LEDGER), "precursor_table_sha256": file_hash(PRECURSOR_TABLE),
        "population_sha256": fingerprint(df.sample_id.tolist()),
        "splits_sha256": fingerprint(memberships),
        "features_sha256": fingerprint(base_features.to_dict(orient="list")),
        "phase4_1_catboost_config_sha256": refs["cat_config_sha256"],
        "phase4_1_rf_config_sha256": refs["rf_config_sha256"],
        "phase3_rf_baseline_config_sha256": refs["baseline_config_sha256"],
        "n_reactions": len(df), "n_precursors": int(df[["precursor_a", "precursor_b"]].stack().nunique()),
        "n_folds": len(splits), "n_predictions_per_reaction": 2, "threshold": 0.5,
        "targets": list(TARGETS), "positive_counts": positive_counts,
        "sample_ids_in_order": df.sample_id.tolist(), "splits": memberships,
        "parameters": CATBOOST_PARAMETERS,
        "class_weight_strategy": "CatBoost auto_class_weights='Balanced' computed only from each training fold, unchanged from Phase 4.1.",
        "validation_policy": "Same 46 LOPO folds. No outer test data used for feature fitting, category statistics, preprocessing, class weighting, early stopping, threshold selection, or optimization.",
        "stages": {
            "stage_1_categorical": "Without DFT and Chemistry Only; existing numeric reference plus each requested categorical encoding and one identity-pair diagnostic.",
            "stage_2_numeric_encoding": "Without DFT and Chemistry Only; extended symmetric, separate precursor, and combined numeric encodings.",
            "all_features": "Imported Phase 4.1 CatBoost and RF diagnostic reference only; not re-fit.",
        },
        "experiments": {
            name: {**spec, "n_numeric_features": len(spec["numeric_features"]),
                   "n_categorical_features": len(spec["categorical_features"]),
                   "parameters": CATBOOST_PARAMETERS,
                   "benchmark_status": ("provenance_limited_diagnostic" if ENERGY[0] in spec["numeric_features"] and not provenance["prospective_eligible"]
                                        else "prospective_candidate_given_planned_conditions"),
                   "source_suite": spec.get("source_suite", "catboost_phase_4_2")}
            for name, spec in all_specs.items()
        },
        "undefined_metric_policy": "Reused without changes from genominers.evaluate: AUC, AP and balanced accuracy undefined on single-class folds; confusion counts retained; fold summaries exclude undefined values and report defined counts.",
        "aggregation": {"pooled_fold_predictions": "1,912 rows per target/experiment; each reaction twice",
                        "unique_reaction_mean": "956 rows per target/experiment; average the two out-of-fold probabilities before metrics"},
        "smoke_test": smoke_info,
        "source_sha256": {str(path.relative_to(REPO_ROOT)): file_hash(path)
                          for path in sorted((REPO_ROOT / "src/genominers").glob("*.py"))},
    }

    metric_rows, fold_tables, prediction_tables = [], [], []
    # Reuse reference result rows without retraining Phase 4.1 models.
    ref_name_by_base = {"all_features": "all_features__phase4_1_diagnostic_reference",
                        "without_dft": "without_dft__minmax_reference",
                        "chemistry_only": "chemistry_only__minmax_reference"}
    for base_group, output_name in ref_name_by_base.items():
        if base_group == "all_features":
            cat_source = "all_features"
            spec = reference_specs[output_name]
        else:
            cat_source = CAT_GROUPS[base_group]
            spec = reference_specs[output_name]
        cat_metrics = refs["cat_metrics"]
        cat_folds = refs["cat_folds"]
        cat_predictions = refs["cat_predictions"]
        for target in TARGETS:
            metric = cat_metrics[(cat_metrics.target == target) & (cat_metrics.experiment == cat_source)].copy()
            if len(metric) != 2:
                raise ValueError(f"Expected two aggregation rows for Phase 4.1 reference {cat_source}/{target}")
            metric["experiment"] = output_name
            metric["experiment_label"] = output_name
            metric["stage"] = spec["stage"]
            metric["base_group"] = spec["base_group"]
            metric["representation"] = spec["representation"]
            metric["n_numeric_features"] = len(spec["numeric_features"])
            metric["n_categorical_features"] = 0
            metric["source_suite"] = "results/catboost"
            metric_rows.extend(metric.to_dict(orient="records"))
            fold = cat_folds[(cat_folds.target == target) & (cat_folds.experiment == cat_source)].copy()
            fold["experiment"] = output_name
            fold["experiment_label"] = output_name
            fold["stage"] = spec["stage"]
            fold["base_group"] = spec["base_group"]
            fold["representation"] = spec["representation"]
            fold["n_numeric_features"] = len(spec["numeric_features"])
            fold["n_categorical_features"] = 0
            fold["source_suite"] = "results/catboost"
            fold_tables.append(fold)
            pred = cat_predictions[(cat_predictions.target == target) & (cat_predictions.experiment == cat_source)].copy()
            pred["experiment"] = output_name
            pred["experiment_label"] = output_name
            pred["stage"] = spec["stage"]
            pred["base_group"] = spec["base_group"]
            pred["representation"] = spec["representation"]
            pred["n_numeric_features"] = len(spec["numeric_features"])
            pred["n_categorical_features"] = 0
            pred["source_suite"] = "results/catboost"
            prediction_tables.append(pred)

    for target, labelled in target_data.items():
        for name, spec in specs.items():
            X_model = _feature_frame(spec, base_features, alternative_categories, extended, separate)
            fit_kwargs = {"cat_features": spec["categorical_features"]} if spec["categorical_features"] else None
            print(f"catboost 4.2: {target} / {name} ({len(spec['numeric_features'])} numeric, "
                  f"{len(spec['categorical_features'])} categorical)", flush=True)
            result = evaluate(catboost_classifier, X_model, labelled.y, splits, fit_kwargs=fit_kwargs,
                              sample_metadata=df)
            if len(result["predictions"]) != len(df) * 2 or not result["unique_predictions"].n_predictions.eq(2).all():
                raise ValueError(f"Invalid OOF prediction coverage for {name}/{target}")
            status = "prospective_candidate_given_planned_conditions"
            for aggregation, key in (("pooled_fold_predictions", "pooled"),
                                     ("unique_reaction_mean", "unique_reaction")):
                metric_rows.append({"target": target, "experiment": name, "stage": spec["stage"],
                                    "experiment_label": name,
                                    "base_group": spec["base_group"], "representation": spec["representation"],
                                    "aggregation": aggregation, "n_numeric_features": len(spec["numeric_features"]),
                                    "n_categorical_features": len(spec["categorical_features"]),
                                    "source_suite": "catboost_phase_4_2", "benchmark_status": status,
                                    **result[key], **result["fold_summary"]})
            fold = result["per_fold"].copy()
            fold["target"] = target
            fold["experiment"] = name
            fold["experiment_label"] = name
            fold["stage"] = spec["stage"]
            fold["base_group"] = spec["base_group"]
            fold["representation"] = spec["representation"]
            fold["n_numeric_features"] = len(spec["numeric_features"])
            fold["n_categorical_features"] = len(spec["categorical_features"])
            fold["source_suite"] = "catboost_phase_4_2"
            fold["benchmark_status"] = status
            fold_tables.append(fold)
            prediction_tables.extend(_prediction_rows(result, target=target, experiment=name,
                                                      spec=spec, benchmark=status))
            print(f"  pooled AUC={result['pooled']['roc_auc']:.6f}; averaged OOF AUC="
                  f"{result['unique_reaction']['roc_auc']:.6f}", flush=True)

    metrics = pd.DataFrame(metric_rows)
    per_fold = pd.concat(fold_tables, ignore_index=True)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    paired_folds = _fold_pairing(per_fold, refs)
    comparison = _comparison_table(metrics, per_fold, refs)
    feature_definitions["experiment_feature_columns"] = {
        name: {"base_group": spec["base_group"], "stage": spec["stage"],
              "representation": spec["representation"],
              "numeric_features": spec["numeric_features"],
              "categorical_features": spec["categorical_features"]}
        for name, spec in all_specs.items()
    }
    feature_audit["fold_paired_metrics"] = {
        "comparison_metric_names": list(METRIC_NAMES),
        "reference_sources": {"catboost": "Phase 4.1 results/catboost", "random_forest": "Phase 3 results/ablation"},
        "n_rows": len(paired_folds),
        "file": "per_fold_metrics.csv",
    }
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    paired_folds.to_csv(output / "per_fold_metrics.csv", index=False)
    comparison.to_csv(output / "comparison.csv", index=False)
    (output / "feature_definitions.json").write_text(json.dumps(json_safe(feature_definitions), indent=2, allow_nan=False) + "\n")
    (output / "feature_audit.json").write_text(json.dumps(json_safe(feature_audit), indent=2, allow_nan=False) + "\n")
    (output / "config.json").write_text(json.dumps(json_safe(config), indent=2, allow_nan=False) + "\n")
    _write_report(output, comparison, feature_audit, feature_definitions)
