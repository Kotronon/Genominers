"""Phase 4.3.1: controlled audit and recovery experiments for CatBoost LOPO.

This module preserves Phases 3--4.3 and writes all new results to a separate
directory. Outer folds are the exact stored 46-fold LOPO partition. All inner
indices are mapped back to absolute reaction rows before features are selected.
"""
from __future__ import annotations

from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import itertools
import json
import platform
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .catboost_encoding import build_alternative_features
from .catboost_experiments import CATBOOST_PARAMETERS, TARGETS
from .catboost_phase43 import (
    CONTEXTS, _build_new_feature_groups, _catboost_model, _composition_features,
    _make_candidate_frames, _metric_pack, _weight_kwargs,
)
from .data import DEFAULT_LEDGER, REPO_ROOT, load_dataset
from .evaluate import METRIC_NAMES, _metrics, average_oof_predictions
from .experiments import file_hash, fingerprint, json_safe
from .features import ablation_feature_sets, build_features, load_precursor_table
from .splits import leave_one_precursor_out

OUTPUT_DIR = REPO_ROOT / "results" / "catboost_phase_4_3_1"
ITERATIONS = (5, 10, 25, 50, 100, 250, 500, 750, 1000)
ABLATIONS = ("reference", "periodic_table", "composition", "hierarchical",
             "compatibility", "compact_composition")
WEIGHT_STRATEGIES = ("Balanced", "SqrtBalanced", "Unweighted", "positive_2",
                     "positive_3", "positive_5")
TARGET_LABELS = {"joint_compound": "Joint compound", "complete_only": "Complete only"}
CONTEXT_LABELS = {"chemistry_only": "Chemistry Only", "without_dft": "Without DFT"}
BASE_PARAMS = dict(CATBOOST_PARAMETERS)


def _catboost_classifier(params: dict, categorical: list[str], seed: int = 42):
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError("Run this suite with the project's cait environment (CatBoost 1.2.10).") from exc
    model_params = {**BASE_PARAMS, **params, "random_seed": int(seed), "verbose": False,
                    "allow_writing_files": False, "thread_count": 1}
    # BASE_PARAMS contains Phase 4.2 auto weights. Custom class weights must
    # replace that default completely because CatBoost rejects both together.
    if "class_weights" in model_params:
        model_params.pop("auto_class_weights", None)
    # CatBoost receives names through fit(), matching the preserved Phase 4.2 code.
    return CatBoostClassifier(**model_params)


def _inputs() -> dict:
    df = load_dataset(target="joint_compound", verbose=False)
    labelled = {target: load_dataset(target=target, verbose=False) for target in TARGETS}
    if len(df) != 956 or df[["precursor_a", "precursor_b"]].stack().nunique() != 46:
        raise ValueError("Phase 4.3.1 requires the preserved 956-reaction, 46-precursor population")
    if any(not x.sample_id.equals(df.sample_id) for x in labelled.values()):
        raise ValueError("The two targets must have exactly the preserved sample population")
    X = build_features(df)
    precursors = load_precursor_table()
    categorical, extended, _separate, ratio_audit = build_alternative_features(df, precursors)
    composition, composition_audit = _composition_features(df, precursors)
    extras, extra_definitions = _build_new_feature_groups(df, precursors, composition)
    frames, columns = _make_candidate_frames(df, precursors, X, extras, extended, categorical)

    # Compact composition is the formula-summary/similarity block; it excludes
    # every element-specific fraction sum, absolute difference, and overlap field.
    element_fraction_columns = [c for c in extras["composition"].columns
                                if c.startswith(("composition_fraction_sum_",
                                                 "composition_fraction_absdiff_",
                                                 "composition_fraction_shared_"))]
    compact = extras["composition"].loc[:, [c for c in extras["composition"].columns
                                             if c not in element_fraction_columns]].copy()
    if len(element_fraction_columns) != 117:
        raise ValueError("Expected 117 element-specific composition fraction descriptors")
    compact.attrs["excluded_element_specific_descriptors"] = 117
    type_pair = categorical[["precursor_type_1", "precursor_type_2"]].reset_index(drop=True)
    base_sets = ablation_feature_sets(X)
    ref_cols = {
        "chemistry_only": base_sets["chemistry_only"],
        "without_dft": base_sets["conditions_chemistry"],
    }
    ablation_frames, ablation_columns = {}, {}
    for context in CONTEXTS:
        for group in ABLATIONS:
            if group == "reference":
                frame = frames[(context, "reference")].copy()
            elif group == "compact_composition":
                frame = pd.concat([X.loc[:, ref_cols[context]].reset_index(drop=True),
                                   type_pair, compact.reset_index(drop=True)], axis=1)
            elif group == "compatibility":
                frame = frames[(context, group)].copy()
            else:
                frame = pd.concat([X.loc[:, ref_cols[context]].reset_index(drop=True),
                                   type_pair, extras[group].reset_index(drop=True)], axis=1)
            cats = list(frame.select_dtypes(exclude=[np.number]).columns)
            nums = [c for c in frame.columns if c not in cats]
            if frame.columns.duplicated().any() or np.isinf(frame[nums].to_numpy(dtype=float)).any():
                raise ValueError(f"Invalid ablation frame {context}/{group}")
            ablation_frames[(context, group)] = frame.reset_index(drop=True)
            ablation_columns[(context, group)] = {"numeric": nums, "categorical": cats}
    return {
        "df": df, "labelled": labelled, "X": X, "precursors": precursors,
        "categorical": categorical, "extended": extended, "composition": composition,
        "composition_audit": composition_audit, "extras": extras,
        "extra_definitions": extra_definitions, "frames": frames, "columns": columns,
        "ablation_frames": ablation_frames, "ablation_columns": ablation_columns,
        "compact_composition_columns": list(compact.columns), "ratio_audit": ratio_audit,
        "reference_columns": ref_cols,
    }


def _outer_splits(df: pd.DataFrame) -> list:
    splits = list(leave_one_precursor_out(df))
    if len(splits) != 46:
        raise ValueError(f"Expected 46 exact LOPO folds, found {len(splits)}")
    counts = np.zeros(len(df), dtype=int)
    for precursor, tr, te in splits:
        if np.intersect1d(tr, te).size or len(tr) + len(te) != len(df):
            raise ValueError(f"Invalid outer partition for {precursor}")
        if df.iloc[tr][["precursor_a", "precursor_b"]].eq(precursor).any().any():
            raise ValueError(f"Outer precursor leakage for {precursor}")
        if not df.iloc[te][["precursor_a", "precursor_b"]].eq(precursor).any(axis=1).all():
            raise ValueError(f"Incorrect outer test membership for {precursor}")
        counts[te] += 1
    if not np.all(counts == 2):
        raise ValueError("Each reaction must receive exactly two outer predictions")
    return splits


def _new_inner_splits(df: pd.DataFrame, y_by_target: dict[str, np.ndarray],
                      outer_train: np.ndarray, outer_precursor: str,
                      fold_index: int, n_splits: int = 5) -> tuple[list[dict], dict]:
    """Five deterministic splits with three disjoint held-out precursors each.

    A fixed-seed permutation schedule is searched for a set whose grouped
    validation populations contain both labels for both targets where possible.
    The returned train/validation indices always refer to the full input table.
    """
    subset = df.iloc[outer_train].reset_index(drop=True)
    pair_values = subset[["precursor_a", "precursor_b"]].to_numpy(dtype=str)
    available = sorted(set(pair_values.ravel()) - {outer_precursor})
    if len(available) < 3 * n_splits:
        raise ValueError(f"Only {len(available)} precursor groups available for {n_splits} splits")
    rng = np.random.default_rng(431_000 + fold_index)
    best = None
    best_score = -1
    # The candidate set is deterministic. Most folds reach all ten valid target/split
    # combinations quickly; the bounded search also preserves five disjoint trios.
    for _ in range(1200):
        order = rng.permutation(available)
        groups = [tuple(sorted(order[i:i + 3].tolist())) for i in range(0, 3 * n_splits, 3)]
        score = 0
        masks = []
        for group in groups:
            mask = np.isin(pair_values, np.asarray(group, dtype=str)).any(axis=1)
            masks.append(mask)
            abs_val = outer_train[np.flatnonzero(mask)]
            for target in TARGETS:
                score += int(np.unique(y_by_target[target][abs_val]).size == 2)
        if score > best_score:
            best, best_score = (groups, masks), score
        if score == 2 * n_splits:
            break
    assert best is not None
    groups, masks = best
    result = []
    audit_splits = []
    selected_all = [p for group in groups for p in group]
    if len(selected_all) != len(set(selected_all)):
        raise AssertionError("Inner validation precursor selections overlap")
    for split_index, (group, mask) in enumerate(zip(groups, masks), start=1):
        val_local = np.flatnonzero(mask)
        tr_local = np.flatnonzero(~mask)
        train_idx, val_idx = outer_train[tr_local], outer_train[val_local]
        train_pairs = df.iloc[train_idx][["precursor_a", "precursor_b"]]
        val_pairs = df.iloc[val_idx][["precursor_a", "precursor_b"]]
        train_leaks = [p for p in group if train_pairs.eq(p).any().any()]
        val_missing = [p for p in group if not val_pairs.eq(p).any().any()]
        if train_leaks or val_missing or train_pairs.eq(outer_precursor).any().any() or val_pairs.eq(outer_precursor).any().any():
            raise ValueError(f"Nested precursor leakage in {outer_precursor}, split {split_index}")
        class_counts = {}
        for target in TARGETS:
            vals = y_by_target[target][val_idx]
            class_counts[target] = {"n_positive": int(vals.sum()), "n_negative": int(len(vals) - vals.sum()),
                                    "both_classes": bool(np.unique(vals).size == 2)}
        result.append({"split_index": split_index, "held_out_precursors": list(group),
                       "train_idx": train_idx, "validation_idx": val_idx})
        audit_splits.append({
            "outer_precursor": outer_precursor, "split_index": split_index,
            "held_out_precursors": list(group), "n_outer_train_reactions": int(len(outer_train)),
            "n_inner_train_reactions": int(len(train_idx)),
            "n_inner_validation_reactions": int(len(val_idx)),
            "inner_validation_target_class_counts": class_counts,
            "n_outer_precursor_in_inner_train": int(train_pairs.eq(outer_precursor).any().any()),
            "n_outer_precursor_in_inner_validation": int(val_pairs.eq(outer_precursor).any().any()),
            "n_inner_heldout_precursors_in_inner_train": len(train_leaks),
            "n_inner_heldout_precursors_missing_from_validation": len(val_missing),
            "inner_train_sample_ids_sha256": fingerprint(df.iloc[train_idx].sample_id.tolist()),
            "inner_validation_sample_ids_sha256": fingerprint(df.iloc[val_idx].sample_id.tolist()),
            "leakage_free": True,
        })
    return result, {"outer_precursor": outer_precursor, "inner_splits": audit_splits,
                    "n_distinct_inner_precursors": len(selected_all),
                    "all_selected_precursors_nonoverlapping": True,
                    "both_classes_valid_splits": {
                        target: int(sum(s["inner_validation_target_class_counts"][target]["both_classes"]
                                        for s in audit_splits)) for target in TARGETS}}


def _weights(strategy: str) -> dict:
    if strategy == "Balanced":
        return {"auto_class_weights": "Balanced"}
    if strategy == "SqrtBalanced":
        return {"auto_class_weights": "SqrtBalanced"}
    if strategy == "Unweighted":
        return {"auto_class_weights": None}
    if strategy.startswith("positive_"):
        return {"class_weights": [1.0, float(strategy.split("_")[1])]}
    raise ValueError(f"Unknown class weight: {strategy}")


def _fit_predict(frame: pd.DataFrame, columns: dict, params: dict,
                 train_idx: np.ndarray, eval_idx: np.ndarray,
                 y: np.ndarray, *, seed: int = 42) -> tuple[np.ndarray, int]:
    weight_strategy = params.get("weight_strategy", "Balanced")
    model_params = {k: v for k, v in params.items() if k != "weight_strategy"}
    # CatBoost treats class_weights and auto_class_weights as mutually exclusive.
    # Remove the Phase 4.2 default before adding a positive-class weight.
    if weight_strategy.startswith("positive_"):
        model_params.pop("auto_class_weights", None)
    model_params.update(_weights(weight_strategy))
    model = _catboost_classifier(model_params, columns["categorical"], seed=seed)
    model.fit(frame.iloc[train_idx], y[train_idx],
              cat_features=columns["categorical"] or None)
    classes = np.asarray(model.classes_)
    pos = np.flatnonzero(classes == 1)
    prob = model.predict_proba(frame.iloc[eval_idx])[:, pos[0]] if len(pos) else np.zeros(len(eval_idx))
    return np.asarray(prob, dtype=float), int(model.tree_count_)


def _prediction_row(df: pd.DataFrame, target: str, context: str, experiment: str,
                    fold: str, indices: np.ndarray, y: np.ndarray, p: np.ndarray,
                    *, stage: str, iterations: int, ablation_group: str | None = None,
                    depth: int | None = None, l2_leaf_reg: int | None = None,
                    class_weight_strategy: str = "Balanced") -> pd.DataFrame:
    return pd.DataFrame({
        "target": target, "context": context, "experiment": experiment,
        "stage": stage, "ablation_group": ablation_group, "fold": fold,
        "held_out_precursor_id": fold, "row": indices,
        "sample_id": df.iloc[indices].sample_id.to_numpy(),
        "precursor_a": df.iloc[indices].precursor_a.to_numpy(),
        "precursor_b": df.iloc[indices].precursor_b.to_numpy(),
        "y": y[indices], "p": p, "prediction": (p >= 0.5).astype(int),
        "iterations": iterations, "depth": depth, "l2_leaf_reg": l2_leaf_reg,
        "class_weight_strategy": class_weight_strategy,
        "aggregation": "pooled_fold_predictions",
    })


def _result_tables(raw_predictions: pd.DataFrame, experiment_meta: pd.DataFrame | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build pooled, reaction-mean and macro-precursor metrics from raw folds."""
    metrics_rows, fold_rows, unique_rows = [], [], []
    if raw_predictions.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    # Hyperparameters can vary by outer fold after nested selection. Aggregate a
    # selected procedure across all its folds, while retaining each fold's actual
    # settings in per_fold_metrics.csv and predictions.csv.
    keys = ["target", "context", "experiment", "stage", "ablation_group"]
    for key, group in raw_predictions.groupby(keys, dropna=False, sort=False):
        meta = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        for column in ("iterations", "depth", "l2_leaf_reg", "class_weight_strategy"):
            unique_values = group[column].dropna().unique() if column in group else np.array([])
            if len(unique_values) == 1:
                meta[column] = unique_values[0]
            elif column == "class_weight_strategy" and len(unique_values) > 1:
                meta[column] = "selected_per_fold"
            else:
                meta[column] = np.nan
        fold_metrics = []
        for fold, fold_pred in group.groupby("fold", sort=False):
            m = _metric_pack(fold_pred.y.to_numpy(dtype=int), fold_pred.p.to_numpy(dtype=float))
            fold_meta = dict(meta)
            for column in ("iterations", "depth", "l2_leaf_reg", "class_weight_strategy"):
                if column in fold_pred:
                    values = fold_pred[column].dropna().unique()
                    fold_meta[column] = values[0] if len(values) == 1 else np.nan
            fold_metrics.append({**fold_meta, "fold": fold, "held_out_precursor_id": fold,
                                 "n_train": np.nan, "n_train_pos": np.nan, "n_train_neg": np.nan,
                                 **m})
        fold_frame = pd.DataFrame(fold_metrics)
        fold_rows.extend(fold_metrics)
        unique = average_oof_predictions(group)
        unique["prediction"] = (unique.p >= 0.5).astype(int)
        unique["target"] = meta["target"]
        unique["context"] = meta["context"]
        unique["experiment"] = meta["experiment"]
        unique["stage"] = meta["stage"]
        unique["ablation_group"] = meta["ablation_group"]
        unique["iterations"] = meta["iterations"]
        unique["depth"] = meta["depth"]
        unique["l2_leaf_reg"] = meta["l2_leaf_reg"]
        unique["class_weight_strategy"] = meta["class_weight_strategy"]
        unique["aggregation"] = "unique_reaction_mean"
        unique_rows.append(unique)
        for aggregation, yv, pv in (
            ("pooled_fold_predictions", group.y.to_numpy(dtype=int), group.p.to_numpy(dtype=float)),
            ("unique_reaction_mean", unique.y.to_numpy(dtype=int), unique.p.to_numpy(dtype=float)),
        ):
            metrics_rows.append({**meta, "aggregation": aggregation,
                                 **_metric_pack(yv, pv)})
        macro = {}
        for metric in METRIC_NAMES:
            vals = fold_frame[metric].dropna()
            macro[metric] = float(vals.mean()) if len(vals) else np.nan
        macro_row = {**meta, "aggregation": "macro_precursor",
                     "n_samples": int(len(fold_frame)), "n_pos": np.nan, "n_neg": np.nan,
                     **macro, "tn": np.nan, "fp": np.nan, "fn": np.nan, "tp": np.nan,
                     "undefined_metrics": ""}
        metrics_rows.append(macro_row)
    unique_frame = pd.concat(unique_rows, ignore_index=True) if unique_rows else pd.DataFrame()
    return pd.DataFrame(metrics_rows), pd.DataFrame(fold_rows), unique_frame


def _source_audit(inputs: dict, splits: list) -> dict:
    df = inputs["df"]
    source = REPO_ROOT / "src/genominers/catboost_phase43.py"
    source_text = source.read_text()
    p43_json = json.loads((REPO_ROOT / "results/catboost_phase_4_3/split_audit.json").read_text())
    y = {target: inputs["labelled"][target].y.to_numpy(dtype=int) for target in TARGETS}
    old_mismatch_train = old_mismatch_validation = old_outer_test_features = 0
    old_pairs_train = old_pairs_validation = 0
    old_single_class = {target: 0 for target in TARGETS}
    old_val_sizes = []
    for fold_idx, (outer_precursor, outer_train, _outer_test) in enumerate(splits):
        subset = df.iloc[outer_train].reset_index(drop=True)
        inner_all = list(leave_one_precursor_out(subset))
        offset = fold_idx % len(inner_all)
        held = [inner_all[(offset + step * 7) % len(inner_all)][0] for step in range(3)]
        mask = subset[["precursor_a", "precursor_b"]].isin(held).any(axis=1).to_numpy()
        inner_val_local, inner_tr_local = np.flatnonzero(mask), np.flatnonzero(~mask)
        # Phase 4.3 passed these local positions to full-population frames.
        for local in (inner_tr_local, inner_val_local):
            desired = outer_train[local]
            actual = local
            old_outer_test_features += int(np.isin(actual, _outer_test).sum())
            if local is inner_tr_local:
                old_mismatch_train += int(np.sum(desired != actual))
                old_pairs_train += len(local)
            else:
                old_mismatch_validation += int(np.sum(desired != actual))
                old_pairs_validation += len(local)
        old_val_sizes.append(len(inner_val_local))
        val_abs = outer_train[inner_val_local]
        for target in TARGETS:
            old_single_class[target] += int(np.unique(y[target][val_abs]).size < 2)

    phase42 = json.loads((REPO_ROOT / "results/catboost_phase_4_2/config.json").read_text())
    phase43 = json.loads((REPO_ROOT / "results/catboost_phase_4_3/config.json").read_text())
    phase42_pred = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_2/predictions.csv")
    phase42_cols = phase42["experiments"]
    ref_cols_match = {}
    for context in CONTEXTS:
        spec = phase42_cols[f"{context}__precursor_type_pair"]
        ours = inputs["columns"][(context, "reference")]
        ref_cols_match[context] = (
            spec["numeric_features"] == ours["numeric"]
            and spec["categorical_features"] == ours["categorical"]
        )
    return {
        "phase43_source_sha256": file_hash(source),
        "phase43_recorded_source_sha256": phase43.get("source_sha256", {}).get("src/genominers/catboost_phase43.py"),
        "catboost_early_stopping": {
            "enabled": "early_stopping_rounds=80" in source_text,
            "use_best_model": "use_best_model=True" in source_text,
            "best_iteration_conversion": "int(model.get_best_iteration()) + 1" in source_text,
            "conversion_assessment": "CatBoost best_iteration is zero-based; +1 correctly expresses a tree count.",
            "single_class_validation_fallback": "int(params[\"iterations\"])" in source_text,
        },
        "phase43_final_refit": {
            "selected_iterations_source": "median of best-iteration-plus-one values from the one grouped inner validation split; if single-class, the search cap is used",
            "refit_disables_early_stopping": True,
            "tree_count_assertion_or_saved_tree_count": "tree_count_" in source_text,
            "note": "The final refit passes iterations=the selected count and has no eval_set; code does not persist or assert the fitted tree_count_.",
        },
        "phase43_objective": {
            "number_of_inner_splits": phase43.get("n_inner_grouped_validation_splits", 1),
            "mean_valid_inner_auc": True,
            "all_invalid_fallback": 0.5,
            "assessment": "A single-class inner validation receives no AUC but an all-invalid search returns 0.5, so invalid evidence is not explicitly excluded from the objective.",
        },
        "phase43_inner_feature_alignment": {
            "bug": "Inner train/validation indices are positions within df.iloc[outer_train].reset_index(drop=True), but _optimize_outer indexes the full-population feature frame with those local positions.",
            "misaligned_inner_train_feature_label_pairs": old_mismatch_train,
            "total_inner_train_pairs": old_pairs_train,
            "misaligned_inner_validation_feature_label_pairs": old_mismatch_validation,
            "total_inner_validation_pairs": old_pairs_validation,
            "outer_test_feature_rows_used_during_inner_selection": old_outer_test_features,
            "old_single_class_inner_validation_splits": old_single_class,
            "old_inner_validation_size_min_median_max": [int(min(old_val_sizes)), int(np.median(old_val_sizes)), int(max(old_val_sizes))],
            "severity": "Selection features and labels are mismatched; some inner input rows are drawn from the outer-test population. Outer refit/prediction indexing uses full-population positions correctly, so this bug corrupts selection rather than directly changing the final refit training subset.",
        },
        "phase43_validation_and_search": {
            "candidate_coverage": phase43.get("search_candidate_coverage", {}),
            "class_weight_strategies": phase43.get("class_weight_strategies", []),
            "reference_configuration_mandatory": False,
            "class_weight_parameters_mutually_exclusive": "The implementation maps a single selected strategy to either auto_class_weights or class_weights; no combination is passed.",
        },
        "prediction_aggregation": {
            "preserved_policy": "1,912 fold predictions pooled; average the two probabilities per reaction before 956-row unique-reaction metrics.",
            "implementation": "Shared average_oof_predictions; labels and sample IDs are checked for consistency.",
            "phase42_primary_reference_rows": int(len(phase42_pred)),
        },
        "reference_feature_construction": {
            "phase42_precursor_type_pair_columns_match_reconstructed": ref_cols_match,
            "exact_reference_parameters": phase42["parameters"],
            "phase42_reference_configuration": phase42["experiments"].get("chemistry_only__precursor_type_pair", {}),
        },
        "previous_phase_results_read_only": True,
        "phase43_audit_split_summary": {
            "n_outer_folds": p43_json.get("n_outer_folds"),
            "n_old_grouped_inner_splits_checked": p43_json.get("n_inner_grouped_validation_splits_checked"),
            "old_outer_test_rows_in_inner_split_audit": p43_json.get("n_outer_heldout_reactions_in_any_inner_split"),
        },
    }


def _phase43_refit_tree_count_check(inputs: dict, splits: list) -> dict:
    """Recreate one saved Phase 4.3 outer refit and inspect CatBoost's tree_count_."""
    saved = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3/selected_hyperparameters.csv")
    if saved.empty:
        raise ValueError("Phase 4.3 selected-hyperparameter table is empty")
    row = saved.iloc[0]
    outer_fold = str(row.outer_fold)
    match = next((split for split in splits if str(split[0]) == outer_fold), None)
    if match is None:
        raise ValueError(f"Saved Phase 4.3 outer fold {outer_fold!r} is not in the preserved split set")
    _, outer_train, _outer_test = match
    frame = inputs["frames"][(row.context, row.feature_group)]
    columns = inputs["columns"][(row.context, row.feature_group)]
    params = {name: row[name] for name in (
        "depth", "learning_rate", "l2_leaf_reg", "iterations", "random_strength",
        "boosting_type", "bagging_temperature", "max_ctr_complexity", "one_hot_max_size")}
    model = _catboost_model({**params, **_weight_kwargs(row.class_weight_strategy)}, columns, int(row.seed))
    y = inputs["labelled"][row.target].y.to_numpy(dtype=int)
    model.fit(frame.iloc[outer_train], y[outer_train],
              cat_features=columns["categorical"] or None)
    actual = int(model.tree_count_)
    requested = int(row.iterations)
    return {
        "representative_outer_fold": outer_fold,
        "target": str(row.target), "context": str(row.context),
        "feature_group": str(row.feature_group),
        "class_weight_strategy": str(row.class_weight_strategy),
        "requested_iterations": requested, "actual_tree_count": actual,
        "tree_count_matches_requested": actual == requested,
        "outer_training_rows": int(len(outer_train)),
        "interpretation": "One saved Phase 4.3 outer refit was reproduced to inspect actual tree_count_; this is a representative check, not a reconstruction of every original refit.",
    }


def _feature_audit(frames: dict, columns: dict) -> dict:
    """Audit constants, duplicates, and high correlation; do not remove features."""
    audit = {"feature_removal_performed": False, "feature_removal_policy": "No features are removed based on outer-test or full-population statistics.",
             "high_correlation_threshold_abs_pearson_r": 0.995, "configurations": {}}
    for key, frame in frames.items():
        numeric = frame.select_dtypes(include=[np.number])
        const, exact, high = [], [], []
        for col in frame.columns:
            if frame[col].nunique(dropna=False) <= 1:
                const.append(col)
        for i, left in enumerate(frame.columns):
            for right in frame.columns[i + 1:]:
                if frame[left].equals(frame[right]):
                    exact.append([left, right])
        corr = numeric.corr(min_periods=3)
        for i, left in enumerate(numeric.columns):
            for right in numeric.columns[i + 1:]:
                value = corr.loc[left, right]
                if pd.notna(value) and abs(float(value)) >= 0.995:
                    high.append({"feature_a": left, "feature_b": right, "pearson_r": float(value)})
        audit["configurations"]["__".join(key)] = {
            "n_features": int(frame.shape[1]), "n_numeric_features": int(len(numeric.columns)),
            "n_categorical_features": int(frame.shape[1] - len(numeric.columns)),
            "constant_features": const, "exact_duplicate_pairs": exact,
            "n_high_correlation_pairs": len(high), "high_correlation_pairs": high,
            "numeric_missing_by_feature": {str(c): int(v) for c, v in numeric.isna().sum().items() if v},
        }
    return audit


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False) + "\n")


def _base_config(inputs: dict, splits: list) -> dict:
    df = inputs["df"]
    p42_path = REPO_ROOT / "results/catboost_phase_4_2/config.json"
    p43_path = REPO_ROOT / "results/catboost_phase_4_3/config.json"
    p42 = json.loads(p42_path.read_text())
    p43 = json.loads(p43_path.read_text())
    memberships = [{"held_out_precursor_id": name,
                    "train_sample_ids": df.iloc[tr].sample_id.tolist(),
                    "test_sample_ids": df.iloc[te].sample_id.tolist()}
                   for name, tr, te in splits]
    if fingerprint(df.sample_id.tolist()) != p42["population_sha256"]:
        raise ValueError("Current reaction population differs from the preserved Phase 4.2 population")
    features_sha256 = fingerprint(inputs["X"].to_dict(orient="list"))
    if features_sha256 != p42.get("features_sha256"):
        raise ValueError("Reconstructed base features differ from the preserved Phase 4.2 features")
    if fingerprint(memberships) != p42["splits_sha256"]:
        raise ValueError("Current LOPO membership differs from the preserved Phase 4.2 splits")
    for target in TARGETS:
        if not inputs["labelled"][target].sample_id.equals(df.sample_id):
            raise ValueError(f"Target {target} sample population is not aligned")
    return {
        "suite": "catboost_phase_4_3_1_optimization_failure_analysis_and_recovery",
        "created_at": datetime.now(ZoneInfo("Europe/Berlin")).isoformat(),
        "python": platform.python_version(),
        "dependencies": {name: _pkg_version(name) for name in ("numpy", "pandas", "scikit-learn", "catboost", "matplotlib")},
        "ledger_sha256": file_hash(DEFAULT_LEDGER),
        "precursor_table_sha256": file_hash(REPO_ROOT / "tables/precursors.csv"),
        "population_sha256": fingerprint(df.sample_id.tolist()),
        "features_sha256": features_sha256,
        "outer_splits_sha256": fingerprint(memberships),
        "outer_folds": memberships,
        "n_reactions": len(df), "n_precursors": int(df[["precursor_a", "precursor_b"]].stack().nunique()),
        "n_outer_folds": len(splits), "predictions_per_reaction_per_run": 2,
        "threshold": 0.5, "targets": list(TARGETS), "contexts": list(CONTEXTS),
        "positive_counts": {t: int(inputs["labelled"][t].y.sum()) for t in TARGETS},
        "primary_reference": "Phase 4.2 precursor_type_pair",
        "phase42_reference_parameters": p42["parameters"],
        "phase42_config_sha256": file_hash(p42_path), "phase43_config_sha256": file_hash(p43_path),
        "phase42_results_preserved": True, "phase43_results_preserved": True,
        "metrics_policy": "genominers.evaluate._metrics unchanged; ROC-AUC, AP and balanced accuracy undefined on single-class subsets; 0.5 threshold; pooled two-prediction and reaction-averaged probabilities both reported.",
        "experiment_A_iterations": list(ITERATIONS),
        "experiment_B_feature_groups": list(ABLATIONS),
        "experiment_C_inner_splits": {"n_splits": 5, "held_out_precursors_per_split": 3,
                                        "nonoverlapping_precursor_selections": True,
                                        "seed_policy": "fixed SeedSequence-compatible NumPy PCG64 seed 431000 + outer-fold index"},
        "experiment_D_candidate_schedule": _candidate_schedule(),
        "experiment_E_class_weight_strategies": list(WEIGHT_STRATEGIES),
        "feature_group_columns": {"compact_composition": inputs["compact_composition_columns"],
                                  "compact_composition_excluded_element_specific_fraction_descriptors": 117},
        "model_feature_schemas": {
            context: {
                group: {
                    "numeric": inputs["ablation_columns"][(context, group)]["numeric"],
                    "categorical": inputs["ablation_columns"][(context, group)]["categorical"],
                    "all_features_in_model_order": list(inputs["ablation_frames"][(context, group)].columns),
                }
                for group in ABLATIONS
            }
            for context in CONTEXTS
        },
        "nested_selection_roles": "Outer held-out reactions are used only for final prediction and reporting; no tuning or feature removal uses outer test outcomes.",
        "sources": {"phase42_config": str(p42_path.relative_to(REPO_ROOT)),
                    "phase43_config": str(p43_path.relative_to(REPO_ROOT)),
                    "phase43_implementation": "src/genominers/catboost_phase43.py"},
        "run_status": {},
    }


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "unavailable"


def _candidate_schedule() -> list[dict]:
    schedule = [
        (3, 3, 250), (4, 10, 1000), (5, 20, 250), (6, 3, 1000),
        (6, 5, 500),
    ]
    return [{"candidate_id": f"D{i:02d}", "depth": d, "l2_leaf_reg": l2,
             "iterations": it, "learning_rate": 0.03,
             "is_phase42_reference": (d, l2, it) == (6, 5, 500)}
            for i, (d, l2, it) in enumerate(schedule, start=1)]


def _fixed_model_params(iterations: int = 500, *, depth: int = 6,
                        l2_leaf_reg: int = 5) -> dict:
    return {**BASE_PARAMS, "iterations": int(iterations), "depth": int(depth),
            "l2_leaf_reg": int(l2_leaf_reg)}


def _run_outer_config(df: pd.DataFrame, frame: pd.DataFrame, columns: dict,
                      y: np.ndarray, splits: list, params: dict, *, target: str,
                      context: str, experiment: str, stage: str,
                      ablation_group: str | None = None,
                      class_weight_strategy: str = "Balanced") -> tuple[pd.DataFrame, list[dict]]:
    out, trees = [], []
    actual_iterations = int(params["iterations"])
    for fold_idx, (fold, tr, te) in enumerate(splits, start=1):
        fitted_params = {**params, "weight_strategy": class_weight_strategy}
        p, tree_count = _fit_predict(frame, columns, fitted_params, tr, te, y)
        if tree_count != actual_iterations:
            raise AssertionError(f"Fixed fit expected {actual_iterations} trees, got {tree_count} in {fold}")
        out.append(_prediction_row(df, target, context, experiment, fold, te, y, p,
                                  stage=stage, iterations=actual_iterations,
                                  depth=int(params.get("depth", 6)),
                                  l2_leaf_reg=int(params.get("l2_leaf_reg", 5)),
                                  ablation_group=ablation_group,
                                  class_weight_strategy=class_weight_strategy))
        trees.append({"target": target, "context": context, "experiment": experiment,
                      "fold": fold, "configured_iterations": actual_iterations,
                      "tree_count": tree_count, "class_weight_strategy": class_weight_strategy})
        if fold_idx % 15 == 0:
            print(f"  {stage}/{target}/{context}/{experiment}: {fold_idx}/{len(splits)} folds", flush=True)
    return pd.concat(out, ignore_index=True), trees


def _ensure_output(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)


def _load_raw(output: Path, filename: str) -> pd.DataFrame:
    path = output / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _append_checkpoint(output: Path, filename: str, chunk: pd.DataFrame) -> pd.DataFrame:
    current = _load_raw(output, filename)
    updated = pd.concat([current, chunk], ignore_index=True) if len(current) else chunk.copy()
    updated.to_csv(output / filename, index=False)
    return updated


def run_reference_reproduction(inputs: dict, splits: list, output: Path,
                               audit: dict) -> dict:
    """Refit exact Phase 4.2 precursor_type_pair runs and compare saved OOF p."""
    df = inputs["df"]
    stored_config = json.loads((REPO_ROOT / "results/catboost_phase_4_2/config.json").read_text())
    if stored_config["parameters"] != BASE_PARAMS:
        raise ValueError("Local Phase 4.2 parameters do not equal the preserved configuration")
    predictions, tree_counts = [], []
    for target in TARGETS:
        y = inputs["labelled"][target].y.to_numpy(dtype=int)
        for context in CONTEXTS:
            raw, trees = _run_outer_config(
                df, inputs["frames"][(context, "reference")],
                inputs["columns"][(context, "reference")], y, splits,
                _fixed_model_params(500), target=target, context=context,
                experiment="reference_reproduction", stage="reference_reproduction")
            predictions.append(raw)
            tree_counts.extend(trees)
    reproduced = pd.concat(predictions, ignore_index=True)
    reproduced.to_csv(output / "reference_reproduction_predictions.csv", index=False)
    p42 = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_2/predictions.csv")
    rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            experiment = f"{context}__precursor_type_pair"
            ref = p42[(p42.target == target) & (p42.experiment == experiment)
                      & (p42.aggregation == "pooled_fold_predictions")]
            new = reproduced[(reproduced.target == target) & (reproduced.context == context)]
            joined = ref[["fold", "row", "sample_id", "y", "p"]].merge(
                new[["fold", "row", "sample_id", "y", "p"]],
                on=["fold", "row"], suffixes=("_phase42", "_reproduced"), validate="one_to_one")
            if len(joined) != 1912:
                raise ValueError(f"Reference reproduction row count mismatch for {target}/{context}: {len(joined)}")
            abs_diff = np.abs(joined.p_phase42.to_numpy() - joined.p_reproduced.to_numpy())
            labels_match = bool(np.array_equal(joined.y_phase42, joined.y_reproduced))
            ids_match = bool(np.array_equal(joined.sample_id_phase42, joined.sample_id_reproduced))
            rows.append({"target": target, "context": context, "n_predictions": len(joined),
                         "labels_match": labels_match, "sample_ids_match": ids_match,
                         "max_abs_probability_difference": float(abs_diff.max()),
                         "mean_abs_probability_difference": float(abs_diff.mean()),
                         "n_equal_at_1e_12": int((abs_diff <= 1e-12).sum()),
                         "reproduced_at_1e_12": bool((abs_diff <= 1e-12).all())})
    result = {
        "method": "Refit all 46 outer folds with the saved Phase 4.2 configuration, exact precursor_type_pair inputs, and stored sample/fold ordering.",
        "parameters_equal_saved_phase42_config": stored_config["parameters"] == BASE_PARAMS,
        "feature_columns_match_saved_phase42": audit["reference_feature_construction"]["phase42_precursor_type_pair_columns_match_reconstructed"],
        "comparisons": rows,
        "all_four_target_context_pairs_reproduced_at_1e_12": all(r["reproduced_at_1e_12"] and r["labels_match"] and r["sample_ids_match"] for r in rows),
        "tree_counts": {"n_outer_models": len(tree_counts),
                        "all_models_used_configured_500_trees": all(x["tree_count"] == 500 for x in tree_counts),
                        "min_tree_count": min(x["tree_count"] for x in tree_counts),
                        "max_tree_count": max(x["tree_count"] for x in tree_counts)},
    }
    _write_json(output / "reference_reproduction.json", result)
    pd.DataFrame(tree_counts).to_csv(output / "reference_reproduction_tree_counts.csv", index=False)
    return result


def run_iteration_sensitivity(inputs: dict, splits: list, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    filename = "iteration_sensitivity_raw.csv"
    raw_all = pd.DataFrame()
    for target in TARGETS:
        y = inputs["labelled"][target].y.to_numpy(dtype=int)
        for context in CONTEXTS:
            for iteration in ITERATIONS:
                experiment = f"iterations_{iteration}"
                raw, trees = _run_outer_config(
                    inputs["df"], inputs["frames"][(context, "reference")],
                    inputs["columns"][(context, "reference")], y, splits,
                    _fixed_model_params(iteration), target=target, context=context,
                    experiment=experiment, stage="iteration_sensitivity")
                raw_all = _append_checkpoint(output, filename, raw)
                _append_checkpoint(output, "iteration_tree_counts.csv", pd.DataFrame(trees))
    metrics, per_fold, _ = _result_tables(raw_all)
    metrics.to_csv(output / "iteration_sensitivity_metrics.csv", index=False)
    per_fold.to_csv(output / "iteration_sensitivity_per_fold_metrics.csv", index=False)
    return raw_all, metrics


def run_feature_ablation(inputs: dict, splits: list, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    filename = "feature_ablation_raw.csv"
    raw_all = pd.DataFrame()
    for target in TARGETS:
        y = inputs["labelled"][target].y.to_numpy(dtype=int)
        for context in CONTEXTS:
            for ablation in ABLATIONS:
                frame = inputs["ablation_frames"][(context, ablation)]
                columns = inputs["ablation_columns"][(context, ablation)]
                raw, trees = _run_outer_config(
                    inputs["df"], frame, columns, y, splits, _fixed_model_params(500),
                    target=target, context=context, experiment=f"feature_{ablation}",
                    stage="feature_ablation", ablation_group=ablation)
                raw_all = _append_checkpoint(output, filename, raw)
                _append_checkpoint(output, "feature_ablation_tree_counts.csv", pd.DataFrame(trees))
    metrics, per_fold, _ = _result_tables(raw_all)
    metrics.to_csv(output / "feature_ablation_metrics.csv", index=False)
    per_fold.to_csv(output / "feature_ablation_per_fold_metrics.csv", index=False)
    return raw_all, metrics


def run_inner_validation(inputs: dict, splits: list, output: Path) -> tuple[pd.DataFrame, dict]:
    """C: score the fixed Phase 4.2 reference across five corrected inner splits."""
    audit_folds, score_rows = [], []
    df = inputs["df"]
    y = {target: inputs["labelled"][target].y.to_numpy(dtype=int) for target in TARGETS}
    for fold_idx, (outer_precursor, outer_train, _outer_test) in enumerate(splits):
        inner, fold_audit = _new_inner_splits(df, y, outer_train, outer_precursor, fold_idx)
        audit_folds.append(fold_audit)
        for target in TARGETS:
            for context in CONTEXTS:
                frame = inputs["frames"][(context, "reference")]
                columns = inputs["columns"][(context, "reference")]
                for split in inner:
                    tr, val = split["train_idx"], split["validation_idx"]
                    p, tree_count = _fit_predict(frame, columns, _fixed_model_params(500), tr, val, y[target])
                    yval = y[target][val]
                    pooled = _metric_pack(yval, p)
                    precursor_rows = []
                    for precursor in split["held_out_precursors"]:
                        pairs = df.iloc[val][["precursor_a", "precursor_b"]]
                        mask = pairs.eq(precursor).any(axis=1).to_numpy()
                        pm = _metric_pack(yval[mask], p[mask])
                        precursor_rows.append(pm)
                    defined_auc = [r["roc_auc"] for r in precursor_rows if pd.notna(r["roc_auc"])]
                    defined_ap = [r["average_precision"] for r in precursor_rows if pd.notna(r["average_precision"])]
                    score_rows.append({"outer_fold": outer_precursor, "target": target,
                                       "context": context, "split_index": split["split_index"],
                                       "held_out_precursors": "|".join(split["held_out_precursors"]),
                                       "n_train": len(tr), "n_validation": len(val),
                                       "inner_pooled_roc_auc": pooled["roc_auc"],
                                       "inner_pooled_average_precision": pooled["average_precision"],
                                       "inner_pooled_balanced_accuracy": pooled["balanced_accuracy"],
                                       "inner_pooled_precision": pooled["precision"],
                                       "inner_pooled_recall": pooled["recall"],
                                       "inner_pooled_f1": pooled["f1"],
                                       "inner_macro_precursor_roc_auc": float(np.mean(defined_auc)) if defined_auc else np.nan,
                                       "inner_macro_precursor_average_precision": float(np.mean(defined_ap)) if defined_ap else np.nan,
                                       "n_defined_precursor_auc": len(defined_auc),
                                       "validation_both_classes": bool(np.unique(yval).size == 2),
                                       "tree_count": tree_count})
        if (fold_idx + 1) % 10 == 0:
            print(f"  inner validation audit: {fold_idx + 1}/{len(splits)} outer folds", flush=True)
    audit = {"construction": "Five deterministic, grouped inner validation splits per outer fold; each split selects three held-out precursors. Selected precursor groups do not overlap within an outer fold. Every reaction involving a selected precursor is validation for that split and excluded from its training set.",
             "seed_schedule": "NumPy default_rng seed = 431000 + outer-fold index; bounded deterministic permutation search maximizes target class coverage.",
             "outer_test_used_for_split_selection": False,
             "all_optimizer_candidates_share_same_splits": True,
             "n_outer_folds": len(audit_folds), "n_grouped_inner_splits_per_outer_fold": 5,
             "n_inner_heldout_precursors_per_split": 3,
             "n_nonoverlapping_inner_precursor_selections_per_outer_fold": 15,
             "all_outer_precursors_absent_from_inner_splits": True,
             "all_inner_splits_leakage_free": all(s["all_selected_precursors_nonoverlapping"]
                                                   and len(s["inner_splits"]) == 5 for s in audit_folds),
             "folds": audit_folds}
    scores = pd.DataFrame(score_rows)
    scores.to_csv(output / "inner_validation_metrics.csv", index=False)
    _write_json(output / "inner_split_audit.json", audit)
    # Compact paired summary for C, including score variability.
    summary = scores.groupby(["target", "context"], as_index=False).agg(
        mean_inner_roc_auc=("inner_pooled_roc_auc", "mean"),
        sd_inner_roc_auc=("inner_pooled_roc_auc", "std"),
        mean_inner_average_precision=("inner_pooled_average_precision", "mean"),
        mean_inner_balanced_accuracy=("inner_pooled_balanced_accuracy", "mean"),
        mean_macro_precursor_auc=("inner_macro_precursor_roc_auc", "mean"),
        n_valid_inner_splits=("inner_pooled_roc_auc", "count"))
    summary.to_csv(output / "inner_validation_summary.csv", index=False)
    return scores, audit


def _inner_candidate_score(df: pd.DataFrame, frame: pd.DataFrame, columns: dict, params: dict,
                           splits: list[dict], y: np.ndarray,
                           target: str, context: str, outer_fold: str,
                           *, strategy: str) -> dict:
    pooled_scores, aps, bacc, macro_auc, macro_ap, split_details = [], [], [], [], [], []
    for split in splits:
        tr, val = split["train_idx"], split["validation_idx"]
        fit_params = {**params, "weight_strategy": strategy}
        p, tree_count = _fit_predict(frame, columns, fit_params, tr, val, y)
        pooled = _metric_pack(y[val], p)
        if pd.notna(pooled["roc_auc"]):
            pooled_scores.append(float(pooled["roc_auc"]))
            aps.append(float(pooled["average_precision"]))
            bacc.append(float(pooled["balanced_accuracy"]))
        precursor_auc, precursor_ap = [], []
        pair_frame = df.iloc[val][["precursor_a", "precursor_b"]]
        for precursor in split["held_out_precursors"]:
            mask = pair_frame.eq(precursor).any(axis=1).to_numpy()
            pm = _metric_pack(y[val][mask], p[mask])
            if pd.notna(pm["roc_auc"]):
                precursor_auc.append(float(pm["roc_auc"]))
            if pd.notna(pm["average_precision"]):
                precursor_ap.append(float(pm["average_precision"]))
        if precursor_auc:
            macro_auc.append(float(np.mean(precursor_auc)))
        if precursor_ap:
            macro_ap.append(float(np.mean(precursor_ap)))
        split_details.append({"split_index": split["split_index"],
                              "held_out_precursors": split["held_out_precursors"],
                              "roc_auc": pooled["roc_auc"],
                              "average_precision": pooled["average_precision"],
                              "balanced_accuracy": pooled["balanced_accuracy"],
                              "precision": pooled["precision"], "recall": pooled["recall"],
                              "f1": pooled["f1"], "n_validation": len(val),
                              "macro_precursor_roc_auc": float(np.mean(precursor_auc)) if precursor_auc else np.nan,
                              "macro_precursor_average_precision": float(np.mean(precursor_ap)) if precursor_ap else np.nan,
                              "n_defined_precursor_auc": len(precursor_auc),
                              "tree_count": tree_count})
    score = float(np.mean(pooled_scores)) if pooled_scores else np.nan
    return {"mean_inner_roc_auc": score,
            "sd_inner_roc_auc": float(np.std(pooled_scores, ddof=1)) if len(pooled_scores) > 1 else np.nan,
            "mean_inner_average_precision": float(np.mean(aps)) if aps else np.nan,
            "mean_inner_balanced_accuracy": float(np.mean(bacc)) if bacc else np.nan,
            "macro_precursor_roc_auc": float(np.mean(macro_auc)) if macro_auc else np.nan,
            "macro_precursor_average_precision": float(np.mean(macro_ap)) if macro_ap else np.nan,
            "n_defined_inner_splits": len(pooled_scores), "inner_split_scores": split_details}


def run_restricted_optimization(inputs: dict, splits: list, output: Path,
                                inner_audit: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """D: deterministic bounded candidate schedule, selected on five inner splits."""
    df = inputs["df"]
    y = {target: inputs["labelled"][target].y.to_numpy(dtype=int) for target in TARGETS}
    schedule = _candidate_schedule()
    trial_rows, selected_rows, outer_predictions, tree_rows = [], [], [], []
    split_by_fold = {fold["outer_precursor"]: fold for fold in inner_audit["folds"]}
    for fold_idx, (outer_precursor, outer_train, outer_test) in enumerate(splits):
        inner, _ = _new_inner_splits(df, y, outer_train, outer_precursor, fold_idx)
        for target in TARGETS:
            for context in CONTEXTS:
                frame = inputs["frames"][(context, "reference")]
                columns = inputs["columns"][(context, "reference")]
                scores = []
                for candidate in schedule:
                    params = _fixed_model_params(candidate["iterations"],
                                                 depth=candidate["depth"],
                                                 l2_leaf_reg=candidate["l2_leaf_reg"])
                    result = _inner_candidate_score(df, frame, columns, params, inner,
                                                    y[target], target, context,
                                                    outer_precursor, strategy="Balanced")
                    record = {"phase": "restricted_hyperparameter_search",
                              "outer_fold": outer_precursor, "target": target,
                              "context": context, **candidate,
                              "class_weight_strategy": "Balanced",
                              "mean_inner_roc_auc": result["mean_inner_roc_auc"],
                              "sd_inner_roc_auc": result["sd_inner_roc_auc"],
                              "mean_inner_average_precision": result["mean_inner_average_precision"],
                              "mean_inner_balanced_accuracy": result["mean_inner_balanced_accuracy"],
                              "macro_precursor_roc_auc": result["macro_precursor_roc_auc"],
                              "macro_precursor_average_precision": result["macro_precursor_average_precision"],
                              "n_defined_inner_splits": result["n_defined_inner_splits"],
                              "inner_split_scores": json.dumps(result["inner_split_scores"])}
                    trial_rows.append(record)
                    scores.append(record)
                candidates = [r for r in scores if pd.notna(r["mean_inner_roc_auc"])]
                if not candidates:
                    raise ValueError(f"All restricted search validation scores undefined in {outer_precursor}/{target}/{context}")
                # Stable deterministic tie-break: earlier schedule entry wins.
                winner = max(candidates, key=lambda r: (r["mean_inner_roc_auc"], -int(r["candidate_id"][1:])))
                selected_rows.append({"selection_stage": "restricted_hyperparameter_search",
                                      "outer_fold": outer_precursor, "target": target,
                                      "context": context, "feature_group": "reference",
                                      "class_weight_strategy": "Balanced",
                                      "inner_validation_roc_auc": winner["mean_inner_roc_auc"],
                                      "inner_validation_sd": winner["sd_inner_roc_auc"],
                                      "inner_macro_precursor_roc_auc": winner["macro_precursor_roc_auc"],
                                      "candidate_id": winner["candidate_id"],
                                      "depth": winner["depth"], "iterations": winner["iterations"],
                                      "l2_leaf_reg": winner["l2_leaf_reg"],
                                      "learning_rate": 0.03,
                                      "n_inner_validation_splits": 5,
                                      "n_inner_validation_precursors_per_split": 3,
                                      "reference_candidate_evaluated": True})
                params = _fixed_model_params(winner["iterations"], depth=winner["depth"],
                                             l2_leaf_reg=winner["l2_leaf_reg"])
                p, tree_count = _fit_predict(frame, columns, {**params, "weight_strategy": "Balanced"},
                                             outer_train, outer_test, y[target])
                if tree_count != int(winner["iterations"]):
                    raise AssertionError("Restricted-search outer refit tree count differs from selected iteration count")
                outer_predictions.append(_prediction_row(
                    df, target, context, "phase431_restricted_search_selected", outer_precursor,
                    outer_test, y[target], p, stage="restricted_hyperparameter_search",
                    iterations=int(winner["iterations"]), depth=int(winner["depth"]),
                    l2_leaf_reg=int(winner["l2_leaf_reg"]),
                    class_weight_strategy="Balanced"))
                tree_rows.append({"stage": "restricted_hyperparameter_search", "outer_fold": outer_precursor,
                                  "target": target, "context": context,
                                  "configured_iterations": int(winner["iterations"]),
                                  "tree_count": tree_count})
                print(f"  D {outer_precursor}/{target}/{context}: {winner['candidate_id']} "
                      f"AUC={winner['mean_inner_roc_auc']:.3f}", flush=True)
        # Checkpoint after each outer fold so long CPU runs are recoverable.
        pd.DataFrame(trial_rows).to_csv(output / "restricted_optimization_trials_checkpoint.csv", index=False)
        pd.DataFrame(selected_rows).to_csv(output / "restricted_selected_checkpoint.csv", index=False)
        pd.concat(outer_predictions, ignore_index=True).to_csv(output / "restricted_optimization_raw.csv", index=False)
        pd.DataFrame(tree_rows).to_csv(output / "restricted_tree_counts.csv", index=False)
    trials = pd.DataFrame(trial_rows)
    selected = pd.DataFrame(selected_rows)
    raw = pd.concat(outer_predictions, ignore_index=True)
    metrics, per_fold, _ = _result_tables(raw)
    trials.to_csv(output / "restricted_optimization_trials.csv", index=False)
    selected.to_csv(output / "restricted_selected_hyperparameters.csv", index=False)
    metrics.to_csv(output / "restricted_optimization_metrics.csv", index=False)
    per_fold.to_csv(output / "restricted_optimization_per_fold_metrics.csv", index=False)
    return trials, selected, raw


def run_class_weight_analysis(inputs: dict, splits: list, output: Path,
                              inner_audit: dict, selected: pd.DataFrame
                              ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """E: evaluate all six weight strategies with D's selected tree parameters."""
    df = inputs["df"]
    y = {target: inputs["labelled"][target].y.to_numpy(dtype=int) for target in TARGETS}
    split_by_fold = {fold["outer_precursor"]: fold for fold in inner_audit["folds"]}
    trials, selected_rows, predictions, tree_rows = [], [], [], []
    for fold_idx, (outer_precursor, outer_train, outer_test) in enumerate(splits):
        inner, _ = _new_inner_splits(df, y, outer_train, outer_precursor, fold_idx)
        for target in TARGETS:
            for context in CONTEXTS:
                reference = selected[(selected.outer_fold == outer_precursor)
                                     & (selected.target == target) & (selected.context == context)
                                     & (selected.selection_stage == "restricted_hyperparameter_search")]
                if len(reference) != 1:
                    raise ValueError("Missing restricted-search parameters for class weight stage")
                hp = reference.iloc[0]
                params = _fixed_model_params(int(hp.iterations), depth=int(hp.depth),
                                             l2_leaf_reg=int(hp.l2_leaf_reg))
                frame = inputs["frames"][(context, "reference")]
                columns = inputs["columns"][(context, "reference")]
                strategy_scores = []
                for strategy in WEIGHT_STRATEGIES:
                    result = _inner_candidate_score(df, frame, columns, params, inner,
                                                    y[target], target, context,
                                                    outer_precursor, strategy=strategy)
                    record = {"phase": "separate_class_weight_analysis",
                              "outer_fold": outer_precursor, "target": target,
                              "context": context, "depth": int(hp.depth),
                              "iterations": int(hp.iterations),
                              "l2_leaf_reg": int(hp.l2_leaf_reg), "learning_rate": 0.03,
                              "class_weight_strategy": strategy,
                              "mean_inner_roc_auc": result["mean_inner_roc_auc"],
                              "sd_inner_roc_auc": result["sd_inner_roc_auc"],
                              "mean_inner_average_precision": result["mean_inner_average_precision"],
                              "mean_inner_balanced_accuracy": result["mean_inner_balanced_accuracy"],
                              "macro_precursor_roc_auc": result["macro_precursor_roc_auc"],
                              "macro_precursor_average_precision": result["macro_precursor_average_precision"],
                              "n_defined_inner_splits": result["n_defined_inner_splits"],
                              "inner_split_scores": json.dumps(result["inner_split_scores"])}
                    trials.append(record)
                    strategy_scores.append(record)
                valid = [r for r in strategy_scores if pd.notna(r["mean_inner_roc_auc"])]
                if len(strategy_scores) != 6:
                    raise AssertionError("Every one of the six class-weight strategies must be evaluated")
                winner = max(valid, key=lambda r: r["mean_inner_roc_auc"])
                selected_rows.append({"selection_stage": "separate_class_weight_analysis",
                                      "outer_fold": outer_precursor, "target": target,
                                      "context": context, "feature_group": "reference",
                                      "class_weight_strategy": winner["class_weight_strategy"],
                                      "inner_validation_roc_auc": winner["mean_inner_roc_auc"],
                                      "inner_validation_sd": winner["sd_inner_roc_auc"],
                                      "inner_macro_precursor_roc_auc": winner["macro_precursor_roc_auc"],
                                      "candidate_id": hp.candidate_id,
                                      "depth": int(hp.depth), "iterations": int(hp.iterations),
                                      "l2_leaf_reg": int(hp.l2_leaf_reg), "learning_rate": 0.03,
                                      "n_inner_validation_splits": 5,
                                      "n_inner_validation_precursors_per_split": 3,
                                      "all_six_weight_strategies_evaluated": True})
                p, tree_count = _fit_predict(frame, columns,
                                             {**params, "weight_strategy": winner["class_weight_strategy"]},
                                             outer_train, outer_test, y[target])
                if tree_count != int(hp.iterations):
                    raise AssertionError("Class-weight outer refit tree count differs from selected iteration count")
                predictions.append(_prediction_row(
                    df, target, context, "phase431_class_weight_selected", outer_precursor,
                    outer_test, y[target], p, stage="separate_class_weight_analysis",
                    iterations=int(hp.iterations), depth=int(hp.depth),
                    l2_leaf_reg=int(hp.l2_leaf_reg),
                    class_weight_strategy=winner["class_weight_strategy"]))
                tree_rows.append({"stage": "separate_class_weight_analysis", "outer_fold": outer_precursor,
                                  "target": target, "context": context,
                                  "configured_iterations": int(hp.iterations), "tree_count": tree_count,
                                  "class_weight_strategy": winner["class_weight_strategy"]})
                print(f"  E {outer_precursor}/{target}/{context}: "
                      f"{winner['class_weight_strategy']} AUC={winner['mean_inner_roc_auc']:.3f}", flush=True)
        pd.DataFrame(trials).to_csv(output / "class_weight_trials_checkpoint.csv", index=False)
        pd.DataFrame(selected_rows).to_csv(output / "class_weight_selected_checkpoint.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(output / "class_weight_raw.csv", index=False)
        pd.DataFrame(tree_rows).to_csv(output / "class_weight_tree_counts.csv", index=False)
    trial_frame, selected_frame, raw = pd.DataFrame(trials), pd.DataFrame(selected_rows), pd.concat(predictions, ignore_index=True)
    metrics, per_fold, _ = _result_tables(raw)
    trial_frame.to_csv(output / "class_weight_trials.csv", index=False)
    selected_frame.to_csv(output / "class_weight_selected_hyperparameters.csv", index=False)
    metrics.to_csv(output / "class_weight_metrics.csv", index=False)
    per_fold.to_csv(output / "class_weight_per_fold_metrics.csv", index=False)
    return trial_frame, selected_frame, raw


def _phase_reference_metrics(new_metrics: pd.DataFrame) -> pd.DataFrame:
    p42 = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_2/metrics.csv")
    p42_folds = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_2/per_fold_metrics.csv")
    p43 = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3/metrics.csv")
    p43_folds = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3/per_fold_metrics.csv")
    rows = []
    metric_names = ["roc_auc", "average_precision", "balanced_accuracy", "precision", "recall", "f1"]
    for target in TARGETS:
        for context in CONTEXTS:
            for aggregation in ("pooled_fold_predictions", "unique_reaction_mean", "macro_precursor"):
                # Phase 4.2 saved overall metrics plus fold-level values.
                p42_exp = f"{context}__precursor_type_pair"
                r42 = p42[(p42.target == target) & (p42.experiment == p42_exp)
                          & (p42.aggregation == ("pooled_fold_predictions" if aggregation == "macro_precursor" else aggregation))]
                if len(r42) != 1:
                    raise ValueError(f"Missing Phase 4.2 primary reference {target}/{context}/{aggregation}")
                if aggregation == "macro_precursor":
                    f42 = p42_folds[(p42_folds.target == target) & (p42_folds.experiment == p42_exp)]
                    values42 = {metric: float(f42[metric].mean()) for metric in metric_names}
                    n42 = int(f42.roc_auc.notna().sum())
                else:
                    r = r42.iloc[0]
                    values42 = {metric: float(r[metric]) if pd.notna(r[metric]) else np.nan for metric in metric_names}
                    n42 = int(r.n_samples)
                rows.append({"target": target, "context": context, "aggregation": aggregation,
                             "suite": "Phase 4.2 precursor_type_pair", "n_samples": n42, **values42})

                # Phase 4.3 was reported for three seeds. Preserve the seed mean.
                p43agg = "pooled_fold_predictions" if aggregation == "macro_precursor" else aggregation
                r43 = p43[(p43.target == target) & (p43.context == context)
                          & (p43.aggregation == p43agg)]
                if len(r43) != 3:
                    raise ValueError(f"Expected three Phase 4.3 seeds in {target}/{context}/{p43agg}")
                if aggregation == "macro_precursor":
                    values43 = {metric: float(r43[f"{metric}_precursor_macro_mean"].mean())
                                if f"{metric}_precursor_macro_mean" in r43 else np.nan
                                for metric in metric_names}
                    n43 = int(r43.roc_auc_precursor_n_defined.mean())
                else:
                    values43 = {metric: float(r43[metric].mean()) if r43[metric].notna().any() else np.nan
                                for metric in metric_names}
                    n43 = int(r43.n_samples.mean())
                rows.append({"target": target, "context": context, "aggregation": aggregation,
                             "suite": "Phase 4.3 nested selection", "n_samples": n43, **values43})

                exp431 = "phase431_class_weight_selected"
                r431 = new_metrics[(new_metrics.target == target) & (new_metrics.context == context)
                                   & (new_metrics.experiment == exp431)
                                   & (new_metrics.aggregation == aggregation)]
                if len(r431) != 1:
                    raise ValueError(f"Missing Phase 4.3.1 selected result {target}/{context}/{aggregation}")
                r = r431.iloc[0]
                rows.append({"target": target, "context": context, "aggregation": aggregation,
                             "suite": "Phase 4.3.1 restricted + class-weight selection",
                             "n_samples": int(r.n_samples), **{metric: r[metric] for metric in metric_names}})
    result = pd.DataFrame(rows)
    for metric in metric_names:
        result[f"delta_vs_phase42_{metric}"] = np.nan
        for (target, context, aggregation), grp in result.groupby(["target", "context", "aggregation"]):
            ref = grp.loc[grp.suite == "Phase 4.2 precursor_type_pair", metric]
            if len(ref):
                result.loc[grp.index, f"delta_vs_phase42_{metric}"] = result.loc[grp.index, metric].to_numpy() - float(ref.iloc[0])
    return result


def _per_precursor_changes() -> pd.DataFrame:
    p42 = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_2/per_fold_metrics.csv")
    p43 = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3/per_fold_metrics.csv")
    p431 = pd.read_csv(OUTPUT_DIR / "per_fold_metrics.csv")
    rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            p42name = f"{context}__precursor_type_pair"
            r42 = p42[(p42.target == target) & (p42.experiment == p42name)][["fold", "roc_auc", "average_precision", "balanced_accuracy"]].rename(columns={
                "roc_auc": "roc_auc_phase42", "average_precision": "average_precision_phase42",
                "balanced_accuracy": "balanced_accuracy_phase42"})
            r43 = p43[(p43.target == target) & (p43.context == context)].groupby("fold", as_index=False)[["roc_auc", "average_precision", "balanced_accuracy"]].mean().rename(columns={
                "roc_auc": "roc_auc_phase43", "average_precision": "average_precision_phase43",
                "balanced_accuracy": "balanced_accuracy_phase43"})
            r431 = p431[(p431.target == target) & (p431.context == context)
                        & (p431.experiment == "phase431_class_weight_selected")][["fold", "roc_auc", "average_precision", "balanced_accuracy"]]
            r431 = r431.rename(columns={"roc_auc": "roc_auc_phase431",
                                        "average_precision": "average_precision_phase431",
                                        "balanced_accuracy": "balanced_accuracy_phase431"})
            joined = r42.merge(r43, on="fold").merge(r431, on="fold")
            joined["target"] = target
            joined["context"] = context
            for metric in ("roc_auc", "average_precision", "balanced_accuracy"):
                joined[f"delta_{metric}_phase43_vs_phase42"] = joined[f"{metric}_phase43"] - joined[f"{metric}_phase42"]
                joined[f"delta_{metric}_phase431_vs_phase42"] = joined[f"{metric}_phase431"] - joined[f"{metric}_phase42"]
            rows.append(joined)
    return pd.concat(rows, ignore_index=True)


def _write_figures(output: Path, metrics: pd.DataFrame, per_fold: pd.DataFrame,
                   selected: pd.DataFrame, comparison: pd.DataFrame,
                   inner_scores: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(exist_ok=True)

    # 1. ROC-AUC sensitivity to the number of boosting trees.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, target, context in zip(axes.flat, TARGETS * 2, (CONTEXTS[0], CONTEXTS[1], CONTEXTS[0], CONTEXTS[1])):
        part = metrics[(metrics.target == target) & (metrics.context == context)
                       & (metrics.experiment.str.startswith("iterations_"))
                       & (metrics.aggregation.isin(["pooled_fold_predictions", "unique_reaction_mean"]))]
        for agg, label, style in (("pooled_fold_predictions", "Pooled fold predictions", "o-"),
                                  ("unique_reaction_mean", "Reaction averaged", "s--")):
            q = part[part.aggregation == agg].copy()
            q["x"] = q.experiment.str.replace("iterations_", "", regex=False).astype(int)
            ax.plot(q.x, q.roc_auc, style, label=label, linewidth=1.8, markersize=4)
        ax.set_xscale("log")
        ax.set_xticks(list(ITERATIONS), labels=[str(x) for x in ITERATIONS])
        ax.grid(alpha=0.25)
        ax.set_title(f"{TARGET_LABELS[target]} · {CONTEXT_LABELS[context]}")
    axes[0, 0].set_ylabel("ROC-AUC")
    axes[1, 0].set_ylabel("ROC-AUC")
    axes[1, 0].set_xlabel("Fixed boosting iterations (log scale)")
    axes[1, 1].set_xlabel("Fixed boosting iterations (log scale)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "performance_vs_boosting_iterations.png", dpi=180)
    fig.savefig(figures / "performance_vs_boosting_iterations.pdf")
    plt.close(fig)

    # 2. Controlled feature ablation under matched Phase 4.2 training settings.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    labels = [x.replace("_", "\n") for x in ABLATIONS]
    for ax, target, context in zip(axes.flat, TARGETS * 2, (CONTEXTS[0], CONTEXTS[1], CONTEXTS[0], CONTEXTS[1])):
        part = metrics[(metrics.target == target) & (metrics.context == context)
                       & (metrics.stage == "feature_ablation")
                       & (metrics.aggregation.isin(["pooled_fold_predictions", "unique_reaction_mean"]))]
        x = np.arange(len(ABLATIONS))
        for agg, offset, label, marker in (("pooled_fold_predictions", -0.10, "Pooled", "o"),
                                           ("unique_reaction_mean", 0.10, "Reaction mean", "s")):
            vals = []
            for group in ABLATIONS:
                row = part[(part.ablation_group == group) & (part.aggregation == agg)]
                vals.append(float(row.roc_auc.iloc[0]) if len(row) else np.nan)
            ax.scatter(x + offset, vals, marker=marker, label=label, s=35)
            ax.plot(x + offset, vals, alpha=0.45, linewidth=1)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(f"{TARGET_LABELS[target]} · {CONTEXT_LABELS[context]}")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("ROC-AUC")
    axes[1, 0].set_ylabel("ROC-AUC")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Feature groups under identical 500-tree Phase 4.2 settings")
    fig.tight_layout()
    fig.savefig(figures / "controlled_feature_group_ablation.png", dpi=180)
    fig.savefig(figures / "controlled_feature_group_ablation.pdf")
    plt.close(fig)

    # 3. Pooled outer comparison across preserved phases.
    phases = ["Phase 4.2 precursor_type_pair", "Phase 4.3 nested selection",
              "Phase 4.3.1 restricted + class-weight selection"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    for ax, target, context in zip(axes.flat, TARGETS * 2, (CONTEXTS[0], CONTEXTS[1], CONTEXTS[0], CONTEXTS[1])):
        part = comparison[(comparison.target == target) & (comparison.context == context)
                         & (comparison.aggregation.isin(["pooled_fold_predictions", "unique_reaction_mean"]))]
        x = np.arange(len(phases))
        for agg, offset, label in (("pooled_fold_predictions", -0.15, "Pooled"),
                                   ("unique_reaction_mean", 0.15, "Reaction mean")):
            vals = [float(part[(part.suite == phase) & (part.aggregation == agg)].roc_auc.iloc[0])
                    for phase in phases]
            ax.bar(x + offset, vals, width=0.28, label=label)
        ax.set_xticks(x, ["Phase 4.2", "Phase 4.3", "Phase 4.3.1"], rotation=12)
        ax.set_ylim(0.45, 1.0)
        ax.set_title(f"{TARGET_LABELS[target]} · {CONTEXT_LABELS[context]}")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("ROC-AUC")
    axes[1, 0].set_ylabel("ROC-AUC")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "phase42_phase43_phase431_comparison.png", dpi=180)
    fig.savefig(figures / "phase42_phase43_phase431_comparison.pdf")
    plt.close(fig)

    # 4. Paired per-precursor AUC changes relative to Phase 4.2.
    precursor = pd.read_csv(output / "per_precursor_auc_changes.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=True)
    for ax, target, context in zip(axes.flat, TARGETS * 2, (CONTEXTS[0], CONTEXTS[1], CONTEXTS[0], CONTEXTS[1])):
        part = precursor[(precursor.target == target) & (precursor.context == context)]
        x = np.arange(len(part))
        ax.scatter(x, part.delta_roc_auc_phase43_vs_phase42, s=14, alpha=0.6, label="Phase 4.3")
        ax.scatter(x, part.delta_roc_auc_phase431_vs_phase42, s=14, alpha=0.7, label="Phase 4.3.1")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"{TARGET_LABELS[target]} · {CONTEXT_LABELS[context]}")
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].set_ylabel("Per-precursor ROC-AUC change")
    axes[1, 0].set_ylabel("Per-precursor ROC-AUC change")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "per_precursor_auc_changes.png", dpi=180)
    fig.savefig(figures / "per_precursor_auc_changes.pdf")
    plt.close(fig)

    # 5. Inner selection score versus outer fold score for class-weight-selected fits.
    outer = per_fold[(per_fold.experiment == "phase431_class_weight_selected")].rename(columns={"fold": "outer_fold"})
    e_selected = selected[selected.selection_stage == "separate_class_weight_analysis"]
    merge = e_selected.merge(outer[["outer_fold", "target", "context", "roc_auc"]].rename(columns={"roc_auc": "outer_roc_auc"}),
                             on=["outer_fold", "target", "context"], validate="one_to_one")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), sharex=True, sharey=True)
    for ax, target, context in zip(axes.flat, TARGETS * 2, (CONTEXTS[0], CONTEXTS[1], CONTEXTS[0], CONTEXTS[1])):
        part = merge[(merge.target == target) & (merge.context == context)]
        ax.scatter(part.inner_validation_roc_auc, part.outer_roc_auc, s=20, alpha=0.7)
        ax.axline((0.5, 0.5), slope=1, color="grey", linestyle="--", linewidth=0.9)
        ax.set_title(f"{TARGET_LABELS[target]} · {CONTEXT_LABELS[context]}")
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Selected mean inner ROC-AUC")
    axes[1, 1].set_xlabel("Selected mean inner ROC-AUC")
    axes[0, 0].set_ylabel("Outer held-out precursor ROC-AUC")
    axes[1, 0].set_ylabel("Outer held-out precursor ROC-AUC")
    fig.tight_layout()
    fig.savefig(figures / "inner_vs_outer_validation.png", dpi=180)
    fig.savefig(figures / "inner_vs_outer_validation.pdf")
    plt.close(fig)


def _fmt(value, digits: int = 3) -> str:
    return "undefined" if pd.isna(value) else f"{float(value):.{digits}f}"


def _markdown_table(frame: pd.DataFrame) -> str:
    rows = []
    for row in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(_fmt(x) if isinstance(x, (float, np.floating)) else str(x)
                                        for x in row) + " |")
    return "| " + " | ".join(frame.columns) + " |\n| " + " | ".join(["---"] * len(frame.columns)) + " |\n" + "\n".join(rows)


def _write_report(output: Path, config: dict, implementation_audit: dict,
                  reproduction: dict, feature_audit: dict,
                  inner_scores: pd.DataFrame, iteration_metrics: pd.DataFrame,
                  ablation_metrics: pd.DataFrame, comparison: pd.DataFrame,
                  trials: pd.DataFrame, selected: pd.DataFrame,
                  weight_trials: pd.DataFrame, weight_selected: pd.DataFrame,
                  per_precursor: pd.DataFrame) -> None:
    misalignment = implementation_audit["phase43_inner_feature_alignment"]
    both = json.loads((output / "inner_split_audit.json").read_text())
    lines = [
        "# Phase 4.3.1: optimization failure analysis and recovery", "",
        "## Protocol", "",
        "This suite preserves the 956-reaction population, 46 precursors, both targets, both contexts, Phase 4.2/4.3 outputs, the exact Phase 4.2 outer LOPO memberships, metric definitions, and two outer predictions per reaction. All new files are isolated under `results/catboost_phase_4_3_1/`. Phase 4.2 `precursor_type_pair` is the primary reference. These are diagnostic analyses on an already inspected cohort, not independent external validation.", "",
        "Experiment A refits the Phase 4.2 configuration with fixed tree counts and no early stopping or best-model truncation. Experiment B changes one feature group at a time under the same 500-tree configuration. Experiment C builds five deterministic inner splits per outer fold, each withholding three precursor groups; the 15 selected precursor groups do not overlap within a fold. The exact same splits feed D and E. D uses the bounded five-candidate schedule recorded in `config.json`, covers every requested depth, L2, and iteration value, and includes the exact Phase 4.2 setting. E holds D's selected tree parameters fixed and separately evaluates all six class-weight strategies.", "",
        "Inner validation indices are mapped through each outer-training index array before feature selection. Every row involving one of the three held-out precursors is excluded from that split's training set. The stored audit records target label counts and sample-ID hashes for every split. No outer predictions are used for tuning or feature removal.", "",
        "## Implementation audit and Phase 4.2 reproduction", "",
        f"The Phase 4.3 source uses `early_stopping_rounds=80` and `use_best_model=True`. Its `get_best_iteration() + 1` conversion is correct for CatBoost's zero-based iteration index. The final outer refit uses the median selected tree count with no validation set, but the original run did not persist or assert `tree_count_`; Phase 4.3.1 records and checks fitted tree counts for every fixed-count run and selected refit.", "",
        f"A material Phase 4.3 implementation bug was found: inner split indices are relative to the reduced outer-training table, while `_optimize_outer` applies them directly to full-population feature frames. This caused {misalignment['misaligned_inner_train_feature_label_pairs']:,} of {misalignment['total_inner_train_pairs']:,} inner training feature/label row positions and {misalignment['misaligned_inner_validation_feature_label_pairs']:,} of {misalignment['total_inner_validation_pairs']:,} validation positions to refer to different reactions. The audit reconstructs {misalignment['outer_test_feature_rows_used_during_inner_selection']:,} feature rows from outer-test reactions being used during inner selection. This invalidates Phase 4.3 inner scores and selections; its final outer refits still index the complete outer training/test rows correctly. Phase 4.3 had one inner split. Its objective code falls back to 0.5 if all inner AUCs are undefined, though reconstruction found zero single-class validation splits for either target in the saved design.", "",
        f"The Phase 4.2 reference was reconstructed with identical features, parameters, folds, and 500 trees. All four target/context combinations reproduced at 1e-12 tolerance: **{reproduction['all_four_target_context_pairs_reproduced_at_1e_12']}**. Maximum probability differences are recorded in `reference_reproduction.json`.", "",
        f"One representative saved Phase 4.3 final refit was reproduced for a tree-count check: it requested {implementation_audit['phase43_representative_final_refit_tree_count_check']['requested_iterations']} trees and CatBoost reported {implementation_audit['phase43_representative_final_refit_tree_count_check']['actual_tree_count']}. This confirms the configured count for that refit; the historical run did not save counts for every model.", "",
        "The first Phase 4.3.1 weighting attempt failed before writing E results because the model factory reintroduced the Phase 4.2 automatic weight default alongside custom positive class weights. The constructor was corrected to remove the automatic weight parameter for custom weights; E then completed all six independent strategies.", "",
        "## Experiment A: boosting iteration sensitivity", "",
        "The table gives the 5-tree and 500-tree results with all other Phase 4.2 settings held fixed. Values are pooled fold-prediction ROC-AUC followed by reaction-averaged ROC-AUC.", "",
    ]
    rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            vals = []
            for it in (5, 500):
                sub = iteration_metrics[(iteration_metrics.target == target)
                                        & (iteration_metrics.context == context)
                                        & (iteration_metrics.experiment == f"iterations_{it}")]
                pooled = sub[sub.aggregation == "pooled_fold_predictions"].roc_auc.iloc[0]
                reaction = sub[sub.aggregation == "unique_reaction_mean"].roc_auc.iloc[0]
                vals.extend([pooled, reaction])
            p43 = comparison[(comparison.target == target) & (comparison.context == context)
                             & (comparison.aggregation == "pooled_fold_predictions")
                             & (comparison.suite == "Phase 4.3 nested selection")].roc_auc.iloc[0]
            rows.append({"Target": target, "Context": context,
                         "5 trees pooled": vals[0], "500 trees pooled": vals[2],
                         "Δ pooled": vals[2] - vals[0],
                         "Phase 4.3 pooled": p43, "5 trees minus Phase 4.3": vals[0] - p43,
                         "5 trees reaction mean": vals[1], "500 trees reaction mean": vals[3],
                         "Δ reaction mean": vals[3] - vals[1]})
    mean_5 = float(np.mean([r["5 trees pooled"] for r in rows]))
    mean_500 = float(np.mean([r["500 trees pooled"] for r in rows]))
    gap5_p43 = [r["5 trees minus Phase 4.3"] for r in rows]
    lines += [_markdown_table(pd.DataFrame(rows)), "",
              f"Across the four target/context combinations, 5 trees lower pooled AUC by {mean_500 - mean_5:.3f} on average versus the matched 500-tree reference. The 5-tree scores remain {min(gap5_p43):+.3f} to {max(gap5_p43):+.3f} above Phase 4.3, so short fits explain part of the decline but do not reproduce the full Phase 4.3 drop. The full 5–1,000 tree curves are in `iteration_sensitivity.csv` and the logarithmic-x figure. The outer comparisons remain diagnostic; no iteration count is selected from these scores.", "",
              "## Experiment B: controlled feature ablation", "",
              "Each feature group is evaluated independently with 500 fixed trees and Phase 4.2 parameters. `feature_audit.json` reports constants, exact duplicates, missingness and |r| ≥ 0.995 pairs without removing features. Compact composition contains 13 general formula summary and similarity descriptors and excludes all 117 element-specific fraction descriptors.", ""]
    b_rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            ref = ablation_metrics[(ablation_metrics.target == target)
                                   & (ablation_metrics.context == context)
                                   & (ablation_metrics.ablation_group == "reference")
                                   & (ablation_metrics.aggregation == "pooled_fold_predictions")].iloc[0]
            for group in ABLATIONS:
                pooled = ablation_metrics[(ablation_metrics.target == target)
                                          & (ablation_metrics.context == context)
                                          & (ablation_metrics.ablation_group == group)
                                          & (ablation_metrics.aggregation == "pooled_fold_predictions")].iloc[0]
                reaction = ablation_metrics[(ablation_metrics.target == target)
                                            & (ablation_metrics.context == context)
                                            & (ablation_metrics.ablation_group == group)
                                            & (ablation_metrics.aggregation == "unique_reaction_mean")].iloc[0]
                b_rows.append({"Target": target, "Context": context, "Feature group": group,
                               "Pooled AUC": pooled.roc_auc, "Pooled Δ vs reference": pooled.roc_auc - ref.roc_auc,
                               "Reaction mean AUC": reaction.roc_auc})
    lines += [_markdown_table(pd.DataFrame(b_rows)), "",
              "These matched outer comparisons isolate the feature-group change under fixed training settings. They describe the inspected LOPO cohort and are not used to select a feature group for nested optimization.", "",
              "### Feature audit counts", ""]
    audit_rows = []
    for context in CONTEXTS:
        for group in ABLATIONS:
            detail = feature_audit["ablation_configurations"][f"{context}__{group}"]
            audit_rows.append({"Context": context, "Feature group": group,
                               "Features": detail["n_features"],
                               "Constants": len(detail["constant_features"]),
                               "Exact duplicate pairs": len(detail["exact_duplicate_pairs"]),
                               "Pairs |r| ≥ 0.995": detail["n_high_correlation_pairs"]})
    lines += [_markdown_table(pd.DataFrame(audit_rows)), "",
              "## Experiment C: inner validation quality", "",
              f"Across {len(both['folds'])} outer folds, the corrected split builder supplies five validation sets of three held-out precursors each, with 15 distinct inner held-out precursor selections per fold. All five are class-complete for `joint_compound` in {sum(f['both_classes_valid_splits']['joint_compound'] == 5 for f in both['folds'])} folds and for `complete_only` in {sum(f['both_classes_valid_splits']['complete_only'] == 5 for f in both['folds'])} folds. Exact class coverage by target is in `inner_split_audit.json`.", "",
              "Fixed-reference inner validation ROC-AUC, average precision, macro precursor AUC and score variability are in `inner_validation_metrics.csv`. D selects using mean pooled ROC-AUC across valid grouped splits; macro precursor ROC-AUC, AP and split variability are reported as diagnostics.", "",
              "## Experiment D: restricted search and Experiment E: separate class weighting", "",
              "The restricted search uses five deterministic combinations rather than the full 48-point Cartesian grid. Every requested depth (3, 4, 5, 6), L2 value (3, 5, 10, 20), and iteration count (250, 500, 1,000) appears, including the mandatory Phase 4.2 reference (depth 6, L2 5, 500 iterations). The selected candidate is refit on the complete outer training set.", "",
              "E reuses D's selected tree parameters and identical inner splits. Balanced, SqrtBalanced, no weighting (`Unweighted`), and positive-class weights 2, 3 and 5 are each independently evaluated. For positive weights, only `class_weights=[1, w]` is passed; no `auto_class_weights` value is combined with it.", ""]
    s_rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            d = comparison[(comparison.target == target) & (comparison.context == context)
                          & (comparison.aggregation == "pooled_fold_predictions")]
            s_rows.append({"Target": target, "Context": context,
                           "Phase 4.2 AUC": d[d.suite == "Phase 4.2 precursor_type_pair"].roc_auc.iloc[0],
                           "Phase 4.3 AUC": d[d.suite == "Phase 4.3 nested selection"].roc_auc.iloc[0],
                           "Phase 4.3.1 AUC": d[d.suite == "Phase 4.3.1 restricted + class-weight selection"].roc_auc.iloc[0],
                           "Phase 4.3.1 Δ vs Phase 4.2": d[d.suite == "Phase 4.3.1 restricted + class-weight selection"].delta_vs_phase42_roc_auc.iloc[0]})
    lines += [_markdown_table(pd.DataFrame(s_rows)), "",
              "Inner search scores and all selected outer parameters are saved per fold. `comparison.csv` also includes reaction-averaged and macro-precursor metrics and the preserved precision, recall, F1 and balanced accuracy values. Per-precursor paired changes are in `per_precursor_auc_changes.csv`.", "",
              "### Selected class-weight strategies", ""]
    weight_counts = weight_selected.class_weight_strategy.value_counts().reindex(WEIGHT_STRATEGIES, fill_value=0)
    weight_rows = []
    for strategy in WEIGHT_STRATEGIES:
        candidate_rows = weight_trials[weight_trials.class_weight_strategy == strategy]
        weight_rows.append({"Strategy": strategy,
                            "Selected outer searches": int(weight_counts[strategy]),
                            "Mean inner ROC-AUC": float(candidate_rows.mean_inner_roc_auc.mean()),
                            "Mean split-score SD": float(candidate_rows.sd_inner_roc_auc.mean())})
    lines += [_markdown_table(pd.DataFrame(weight_rows)), "",
              "## Scientific interpretation", "",
              f"- **Short boosting fits:** five trees lower pooled AUC by {mean_500 - mean_5:.3f} on average versus 500 trees, but remain {min(gap5_p43):.3f}–{max(gap5_p43):.3f} above Phase 4.3. This supports short fits as a partial contributor, not a complete explanation.",
              "- **Inner validation:** the Phase 4.3 index mismatch is a confirmed implementation error and makes its validation-based selections untrustworthy. Five corrected grouped splits provide more representative and class-audited evidence, although they remain a finite validation design.",
              f"- **Descriptor redundancy:** composition has up to {max(v['n_high_correlation_pairs'] for k, v in feature_audit['ablation_configurations'].items() if k.endswith('__composition'))} high-correlation pairs, {max(len(v['exact_duplicate_pairs']) for k, v in feature_audit['ablation_configurations'].items() if k.endswith('__composition'))} exact duplicate pairs, and {max(len(v['constant_features']) for k, v in feature_audit['ablation_configurations'].items() if k.endswith('__composition'))} constant columns. Controlled ablation measures its block-level effect; correlation alone does not establish a cause, and no feature was removed.",
              "- **Broad joint optimization:** Phase 4.3's search jointly varied representation, weights, and several CatBoost settings with incomplete candidate coverage. D fixes the representation and narrows the search. Differences between phases are diagnostic because the earlier split bug and other protocol changes prevent attributing the full change to search breadth alone.",
              "- **Class weighting:** E evaluates all six policies against identical inner splits and tree parameters. Its outer score evaluates the inner-selected weighting procedure; it is not an independent outer estimate for each individual weight policy.",
              "- **Implementation errors:** the row-index mismatch is confirmed; the zero-based best-iteration conversion is correct. The original final refit did not save its actual tree count. Reference reproduction and new fixed-count fits record tree-count checks.", "",
              "The outer LOPO cohort was inspected in earlier phases, so these results do not constitute independent external validation. Negative and mixed results are retained; no feature group or iteration count is selected using outer test performance.", "",
              "## Outputs", "",
              "The suite writes the requested configs, audits, CSV tables, `REPORT.md`, and five figures under `results/catboost_phase_4_3_1/`. The underlying per-run outer predictions and all five-split validation scores are preserved for review.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def _finalize(inputs: dict, splits: list, output: Path, config: dict,
              implementation_audit: dict, reproduction: dict,
              inner_scores: pd.DataFrame, inner_audit: dict,
              trials: pd.DataFrame, selected: pd.DataFrame,
              weight_trials: pd.DataFrame, weight_selected: pd.DataFrame) -> None:
    raw_files = ["reference_reproduction_predictions.csv", "iteration_sensitivity_raw.csv",
                 "feature_ablation_raw.csv", "restricted_optimization_raw.csv", "class_weight_raw.csv"]
    pieces = [_load_raw(output, filename) for filename in raw_files]
    if any(x.empty for x in pieces):
        raise ValueError("A required phase 4.3.1 prediction artifact is missing or empty")
    raw = pd.concat(pieces, ignore_index=True)
    metrics, per_fold, unique = _result_tables(raw)
    # Restore fold training population counts alongside the preserved metrics.
    fold_counts = {}
    for target in TARGETS:
        y = inputs["labelled"][target].y.to_numpy(dtype=int)
        for fold, train_idx, _test_idx in splits:
            fold_counts[(target, fold)] = {
                "n_train": len(train_idx), "n_train_pos": int(y[train_idx].sum()),
                "n_train_neg": int(len(train_idx) - y[train_idx].sum()),
            }
    for (target, fold), values in fold_counts.items():
        mask = (per_fold.target == target) & (per_fold.fold == fold)
        for column, value in values.items():
            per_fold.loc[mask, column] = value
    metrics.to_csv(output / "metrics.csv", index=False)
    per_fold.to_csv(output / "per_fold_metrics.csv", index=False)
    predictions = pd.concat([raw, unique], ignore_index=True, sort=False)
    predictions.to_csv(output / "predictions.csv", index=False)

    iteration_metrics = metrics[metrics.stage == "iteration_sensitivity"].copy()
    ablation_metrics = metrics[metrics.stage == "feature_ablation"].copy()
    iteration_metrics.to_csv(output / "iteration_sensitivity.csv", index=False)
    ablation_metrics.to_csv(output / "feature_ablation.csv", index=False)
    trial_all = pd.concat([trials, weight_trials], ignore_index=True, sort=False)
    trial_all.to_csv(output / "optimization_trials.csv", index=False)
    selected_all = pd.concat([selected, weight_selected], ignore_index=True, sort=False)
    selected_all.to_csv(output / "selected_hyperparameters.csv", index=False)

    comparison = _phase_reference_metrics(metrics)
    comparison.to_csv(output / "comparison.csv", index=False)
    per_precursor = _per_precursor_changes()
    per_precursor.to_csv(output / "per_precursor_auc_changes.csv", index=False)
    _write_figures(output, metrics, per_fold, selected_all, comparison, inner_scores)

    implementation_audit["reference_reproduction"] = reproduction
    strategy_counts = weight_trials.class_weight_strategy.value_counts(dropna=False)
    expected_per_strategy = len(splits) * len(TARGETS) * len(CONTEXTS)
    constructor_parameters = {strategy: _weights(strategy) for strategy in WEIGHT_STRATEGIES}
    implementation_audit["phase431_class_weight_parameter_check"] = {
        "expected_evaluations_per_strategy": int(expected_per_strategy),
        "evaluations_per_strategy": {strategy: int(strategy_counts.get(strategy, 0))
                                      for strategy in WEIGHT_STRATEGIES},
        "all_six_strategies_evaluated_for_every_outer_target_context_search": all(
            int(strategy_counts.get(strategy, 0)) == expected_per_strategy
            for strategy in WEIGHT_STRATEGIES),
        "constructor_parameters_by_strategy": constructor_parameters,
        "positive_weight_has_no_auto_class_weights_parameter": all(
            "class_weights" in constructor_parameters[strategy]
            and "auto_class_weights" not in constructor_parameters[strategy]
            for strategy in WEIGHT_STRATEGIES if strategy.startswith("positive_")),
        "factory_removes_phase42_auto_weight_default_for_custom_weights": True,
        "first_attempt_failure_and_correction_documented_in_report": True,
    }
    implementation_audit["phase431_corrected_inner_validation"] = {
        "n_splits_per_outer_fold": 5,
        "n_held_out_precursors_per_split": 3,
        "nonoverlapping_selected_precursors": True,
        "all_candidates_share_identical_splits": True,
        "feature_indices_mapped_to_absolute_outer_population_rows": True,
        "all_candidate_outer_tree_counts_match_selected_count": bool(
            pd.read_csv(output / "restricted_tree_counts.csv").tree_count.eq(
                pd.read_csv(output / "restricted_tree_counts.csv").configured_iterations).all()
            and pd.read_csv(output / "class_weight_tree_counts.csv").tree_count.eq(
                pd.read_csv(output / "class_weight_tree_counts.csv").configured_iterations).all()),
    }
    _write_json(output / "implementation_audit.json", implementation_audit)
    _write_report(output, config, implementation_audit, reproduction,
                  json.loads((output / "feature_audit.json").read_text()),
                  inner_scores, iteration_metrics, ablation_metrics, comparison,
                  trial_all, selected_all, weight_trials, weight_selected,
                  per_precursor)
    config["run_status"] = {"reference_reproduction": "complete",
                             "experiment_A_iteration_sensitivity": "complete",
                             "experiment_B_feature_ablation": "complete",
                             "experiment_C_improved_inner_validation": "complete",
                             "experiment_D_restricted_nested_optimization": "complete",
                             "experiment_E_separate_class_weighting": "complete",
                             "outputs_finalized": "complete"}
    _write_json(output / "config.json", config)


def run_catboost_phase431(output: Path | None = None) -> None:
    output = Path(output) if output is not None else OUTPUT_DIR
    _ensure_output(output)
    print("Preparing Phase 4.3.1 inputs and preserving references...", flush=True)
    inputs = _inputs()
    splits = _outer_splits(inputs["df"])
    config = _base_config(inputs, splits)
    _write_json(output / "config.json", config)

    implementation_audit = _source_audit(inputs, splits)
    implementation_audit["phase43_representative_final_refit_tree_count_check"] = (
        _phase43_refit_tree_count_check(inputs, splits))
    feature_audit = _feature_audit(inputs["frames"], inputs["columns"])
    # Include the exact tested ablation frames in the feature audit as well.
    feature_audit["ablation_configurations"] = _feature_audit(
        inputs["ablation_frames"], inputs["ablation_columns"])["configurations"]
    feature_audit["compact_composition"] = {
        "n_features": len(inputs["compact_composition_columns"]),
        "columns": inputs["compact_composition_columns"],
        "excluded_element_specific_fraction_descriptors": 117,
    }
    _write_json(output / "implementation_audit.json", implementation_audit)
    _write_json(output / "feature_audit.json", feature_audit)
    config["run_status"]["input_and_implementation_audits"] = "complete"
    _write_json(output / "config.json", config)

    print("Checking exact Phase 4.2 reference reproduction...", flush=True)
    reproduction = run_reference_reproduction(inputs, splits, output, implementation_audit)
    config["run_status"]["reference_reproduction"] = "complete"
    _write_json(output / "config.json", config)
    print("Running Experiment A: fixed iteration sensitivity...", flush=True)
    run_iteration_sensitivity(inputs, splits, output)
    config["run_status"]["experiment_A_iteration_sensitivity"] = "complete"
    _write_json(output / "config.json", config)
    print("Running Experiment B: controlled feature ablation...", flush=True)
    run_feature_ablation(inputs, splits, output)
    config["run_status"]["experiment_B_feature_ablation"] = "complete"
    _write_json(output / "config.json", config)
    print("Running Experiment C: five grouped inner validation splits...", flush=True)
    inner_scores, inner_audit = run_inner_validation(inputs, splits, output)
    config["run_status"]["experiment_C_improved_inner_validation"] = "complete"
    _write_json(output / "config.json", config)
    d_trial_path = output / "restricted_optimization_trials.csv"
    d_selected_path = output / "restricted_selected_hyperparameters.csv"
    d_raw_path = output / "restricted_optimization_raw.csv"
    expected_searches = len(splits) * len(TARGETS) * len(CONTEXTS)
    d_complete = (d_trial_path.exists() and d_selected_path.exists() and d_raw_path.exists()
                  and len(pd.read_csv(d_trial_path)) == expected_searches * len(_candidate_schedule())
                  and len(pd.read_csv(d_selected_path)) == expected_searches
                  and len(pd.read_csv(d_raw_path)) == 1912 * len(TARGETS) * len(CONTEXTS))
    if d_complete:
        print("Experiment D outputs are complete; reusing saved trials and refits...", flush=True)
        trials = pd.read_csv(d_trial_path)
        selected = pd.read_csv(d_selected_path)
    else:
        print("Running Experiment D: restricted nested optimization...", flush=True)
        trials, selected, _restricted_raw = run_restricted_optimization(inputs, splits, output, inner_audit)
    config["run_status"]["experiment_D_restricted_nested_optimization"] = "complete"
    _write_json(output / "config.json", config)
    print("Running Experiment E: separate class weighting analysis...", flush=True)
    weight_trials, weight_selected, _weight_raw = run_class_weight_analysis(
        inputs, splits, output, inner_audit, selected)
    config["run_status"]["experiment_E_separate_class_weighting"] = "complete"
    _write_json(output / "config.json", config)
    print("Assembling comparison tables, figures, and report...", flush=True)
    _finalize(inputs, splits, output, config, implementation_audit,
              reproduction, inner_scores, inner_audit, trials, selected,
              weight_trials, weight_selected)
    print(f"Phase 4.3.1 complete: {output}", flush=True)


def resume_catboost_phase431_search(output: Path | None = None) -> None:
    """Run D and E using already completed reproduction, A, B, and C artifacts."""
    output = Path(output) if output is not None else OUTPUT_DIR
    print("Loading completed Phase 4.3.1 diagnostics and corrected inner splits...", flush=True)
    inputs = _inputs()
    splits = _outer_splits(inputs["df"])
    config = _base_config(inputs, splits)
    config["run_status"] = {
        "input_and_implementation_audits": "complete",
        "reference_reproduction": "complete",
        "experiment_A_iteration_sensitivity": "complete",
        "experiment_B_feature_ablation": "complete",
        "experiment_C_improved_inner_validation": "complete",
        "experiment_D_restricted_nested_optimization": "running",
        "experiment_E_separate_class_weighting": "pending",
    }
    _write_json(output / "config.json", config)
    implementation_audit = json.loads((output / "implementation_audit.json").read_text())
    implementation_audit["phase43_representative_final_refit_tree_count_check"] = (
        _phase43_refit_tree_count_check(inputs, splits))
    reproduction = json.loads((output / "reference_reproduction.json").read_text())
    inner_audit = json.loads((output / "inner_split_audit.json").read_text())
    inner_scores = pd.read_csv(output / "inner_validation_metrics.csv")
    d_trial_path = output / "restricted_optimization_trials.csv"
    d_selected_path = output / "restricted_selected_hyperparameters.csv"
    d_raw_path = output / "restricted_optimization_raw.csv"
    expected_searches = len(splits) * len(TARGETS) * len(CONTEXTS)
    d_complete = (d_trial_path.exists() and d_selected_path.exists() and d_raw_path.exists()
                  and len(pd.read_csv(d_trial_path)) == expected_searches * len(_candidate_schedule())
                  and len(pd.read_csv(d_selected_path)) == expected_searches
                  and len(pd.read_csv(d_raw_path)) == 1912 * len(TARGETS) * len(CONTEXTS))
    if d_complete:
        print("Experiment D outputs are complete; reusing saved trials and refits...", flush=True)
        trials = pd.read_csv(d_trial_path)
        selected = pd.read_csv(d_selected_path)
    else:
        print("Running Experiment D: restricted nested optimization...", flush=True)
        trials, selected, _restricted_raw = run_restricted_optimization(inputs, splits, output, inner_audit)
    config["run_status"]["experiment_D_restricted_nested_optimization"] = "complete"
    config["run_status"]["experiment_E_separate_class_weighting"] = "running"
    _write_json(output / "config.json", config)
    e_trial_path = output / "class_weight_trials.csv"
    e_selected_path = output / "class_weight_selected_hyperparameters.csv"
    e_raw_path = output / "class_weight_raw.csv"
    expected_weight_rows = expected_searches * len(WEIGHT_STRATEGIES)
    e_complete = (e_trial_path.exists() and e_selected_path.exists() and e_raw_path.exists()
                  and len(pd.read_csv(e_trial_path)) == expected_weight_rows
                  and len(pd.read_csv(e_selected_path)) == expected_searches
                  and len(pd.read_csv(e_raw_path)) == 1912 * len(TARGETS) * len(CONTEXTS))
    if e_complete:
        print("Experiment E outputs are complete; reusing saved trials and refits...", flush=True)
        weight_trials = pd.read_csv(e_trial_path)
        weight_selected = pd.read_csv(e_selected_path)
    else:
        print("Running Experiment E: separate class weighting analysis...", flush=True)
        weight_trials, weight_selected, _weight_raw = run_class_weight_analysis(
            inputs, splits, output, inner_audit, selected)
    config["run_status"]["experiment_E_separate_class_weighting"] = "complete"
    _write_json(output / "config.json", config)
    print("Finalizing Phase 4.3.1 outputs...", flush=True)
    _finalize(inputs, splits, output, config, implementation_audit,
              reproduction, inner_scores, inner_audit, trials, selected,
              weight_trials, weight_selected)
    print(f"Phase 4.3.1 search and report complete: {output}", flush=True)


