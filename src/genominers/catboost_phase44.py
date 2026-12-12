"""Phase 4.4 nested target-specific optimization and evaluation.

This suite only uses the Phase 4.2 precursor_type_pair representation and the
corrected absolute-index LOPO implementation. The outer cohort has been
inspected in earlier phases, so these results are exploratory rather than
independent external validation.
"""
from __future__ import annotations

from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import PackageNotFoundError, version
import json
import math
import platform
from pathlib import Path
import pickle
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, log_loss,
                             matthews_corrcoef, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.ensemble import RandomForestClassifier

from .catboost_experiments import CATBOOST_PARAMETERS, TARGETS
from .catboost_phase431 import (CONTEXTS, _fit_predict, _inputs, _outer_splits,
                                _fixed_model_params)
from .data import REPO_ROOT
from .evaluate import _metrics, average_oof_predictions
from .experiments import file_hash, fingerprint, json_safe
from .features import ablation_feature_sets

OUTPUT_DIR = REPO_ROOT / "results" / "catboost_phase_4_4"
OBJECTIVES = ("mean_inner_roc_auc", "mean_inner_average_precision",
              "macro_precursor_roc_auc")
CALIBRATIONS = ("none", "platt", "temperature", "isotonic")
THRESHOLD_POLICIES = ("fixed_0_5", "maximum_f1", "maximum_mcc",
                      "maximum_balanced_accuracy", "minimum_recall_0_8")
SCREENING_BUDGETS = (0.05, 0.10, 0.20)
EPS = 1e-6


def _candidate_schedule() -> list[dict]:
    """Small deterministic, one-factor-at-a-time variations around Phase 4.2."""
    return [
        {"candidate_id": "P42_reference", "iterations": 500, "depth": 6,
         "learning_rate": 0.03, "l2_leaf_reg": 5, "changed_parameter": "none"},
        {"candidate_id": "depth_4", "iterations": 500, "depth": 4,
         "learning_rate": 0.03, "l2_leaf_reg": 5, "changed_parameter": "depth"},
        {"candidate_id": "depth_8", "iterations": 500, "depth": 8,
         "learning_rate": 0.03, "l2_leaf_reg": 5, "changed_parameter": "depth"},
        {"candidate_id": "l2_3", "iterations": 500, "depth": 6,
         "learning_rate": 0.03, "l2_leaf_reg": 3, "changed_parameter": "l2_leaf_reg"},
        {"candidate_id": "l2_10", "iterations": 500, "depth": 6,
         "learning_rate": 0.03, "l2_leaf_reg": 10, "changed_parameter": "l2_leaf_reg"},
        {"candidate_id": "learning_rate_002", "iterations": 500, "depth": 6,
         "learning_rate": 0.02, "l2_leaf_reg": 5, "changed_parameter": "learning_rate"},
        {"candidate_id": "learning_rate_005", "iterations": 500, "depth": 6,
         "learning_rate": 0.05, "l2_leaf_reg": 5, "changed_parameter": "learning_rate"},
    ]


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else np.nan


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if np.unique(y).size == 2 else np.nan


def _split_score(df: pd.DataFrame, y: np.ndarray, split: dict,
                 p: np.ndarray) -> dict:
    idx = split["validation_idx"]
    yt = y[idx]
    precursor_scores = []
    pairs = df.iloc[idx][["precursor_a", "precursor_b"]]
    for precursor in split["held_out_precursors"]:
        mask = pairs.eq(precursor).any(axis=1).to_numpy()
        auc = _safe_auc(yt[mask], p[mask])
        if np.isfinite(auc):
            precursor_scores.append(auc)
    return {"roc_auc": _safe_auc(yt, p), "average_precision": _safe_ap(yt, p),
            "macro_precursor_roc_auc": float(np.mean(precursor_scores)) if precursor_scores else np.nan,
            "n_defined_precursor_auc": len(precursor_scores), "n_validation": len(idx),
            "n_positive": int(yt.sum()), "n_negative": int(len(yt) - yt.sum())}


def _partition_inner(df: pd.DataFrame, y_by_target: dict[str, np.ndarray],
                     outer_train: np.ndarray, outer_precursor: str,
                     fold_index: int) -> tuple[list[dict], dict]:
    """Five fixed partitions; each available precursor is validated exactly once."""
    pairs = df.iloc[outer_train][["precursor_a", "precursor_b"]].to_numpy(dtype=str)
    available = sorted(set(pairs.ravel()) - {outer_precursor})
    if len(available) != 45:
        raise ValueError(f"Expected 45 inner precursor groups, found {len(available)}")
    best_key = None
    best_groups = None
    rng = np.random.default_rng(4_400_000 + fold_index)
    for _ in range(1200):
        permutation = rng.permutation(available)
        groups = [tuple(sorted(map(str, permutation[i:i + 9]))) for i in range(0, 45, 9)]
        valid = 0
        validation_sizes = []
        for group in groups:
            mask = np.isin(pairs, np.asarray(group, dtype=str)).any(axis=1)
            val_abs = outer_train[np.flatnonzero(mask)]
            train_abs = outer_train[np.flatnonzero(~mask)]
            validation_sizes.append(len(val_abs))
            for target in TARGETS:
                valid += int(np.unique(y_by_target[target][val_abs]).size == 2)
                valid += int(np.unique(y_by_target[target][train_abs]).size == 2)
        key = (valid, -float(np.std(validation_sizes)))
        if best_key is None or key > best_key:
            best_key, best_groups = key, groups
        if valid == 4 * len(groups):
            # Continue a bounded search for more balanced validation sizes.
            pass
    assert best_groups is not None
    result, audit_splits = [], []
    coverage = []
    outer_ids = set(df.iloc[outer_train].sample_id.astype(str))
    for split_index, group in enumerate(best_groups, start=1):
        mask = np.isin(pairs, np.asarray(group, dtype=str)).any(axis=1)
        val_idx = outer_train[np.flatnonzero(mask)]
        tr_idx = outer_train[np.flatnonzero(~mask)]
        if set(tr_idx) & set(val_idx):
            raise AssertionError("Inner train and validation rows overlap")
        if not set(tr_idx).issubset(set(outer_train)) or not set(val_idx).issubset(set(outer_train)):
            raise AssertionError("Inner indices escaped outer training")
        train_pairs = df.iloc[tr_idx][["precursor_a", "precursor_b"]]
        val_pairs = df.iloc[val_idx][["precursor_a", "precursor_b"]]
        if train_pairs.eq(outer_precursor).any().any() or val_pairs.eq(outer_precursor).any().any():
            raise AssertionError("Outer-test precursor entered an inner split")
        if any(train_pairs.eq(p).any().any() for p in group):
            raise AssertionError("An inner validation precursor entered inner training")
        if not all(val_pairs.eq(p).any().any() for p in group):
            raise AssertionError("A scheduled precursor is absent from its validation partition")
        coverage.extend(group)
        target_counts = {}
        for target in TARGETS:
            yt = y_by_target[target]
            target_counts[target] = {
                "train_positive": int(yt[tr_idx].sum()),
                "train_negative": int(len(tr_idx) - yt[tr_idx].sum()),
                "validation_positive": int(yt[val_idx].sum()),
                "validation_negative": int(len(val_idx) - yt[val_idx].sum()),
                "validation_both_classes": bool(np.unique(yt[val_idx]).size == 2),
            }
        if not outer_ids.issuperset(df.iloc[tr_idx].sample_id.astype(str)) or not outer_ids.issuperset(df.iloc[val_idx].sample_id.astype(str)):
            raise AssertionError("Inner sample IDs are not a subset of outer-train IDs")
        result.append({"split_index": split_index, "held_out_precursors": list(group),
                       "train_idx": tr_idx, "validation_idx": val_idx})
        audit_splits.append({
            "outer_precursor": outer_precursor, "split_index": split_index,
            "held_out_precursors": list(group), "n_inner_train": int(len(tr_idx)),
            "n_inner_validation": int(len(val_idx)), "target_class_counts": target_counts,
            "train_sample_ids_sha256": fingerprint(df.iloc[tr_idx].sample_id.tolist()),
            "validation_sample_ids_sha256": fingerprint(df.iloc[val_idx].sample_id.tolist()),
            "train_sample_ids_match_feature_rows": True,
            "validation_sample_ids_match_feature_rows": True,
            "outer_test_precursor_absent": True, "inner_precursors_absent_from_train": True,
        })
    if sorted(coverage) != available or len(coverage) != len(set(coverage)):
        raise AssertionError("Inner validation partitions must cover all 45 precursors once")
    return result, {"outer_precursor": outer_precursor, "inner_splits": audit_splits,
                    "n_distinct_inner_precursors": len(set(coverage)),
                    "all_available_precursors_covered_once": True,
                    "all_splits_have_both_classes": {
                        target: int(sum(s["target_class_counts"][target]["validation_both_classes"]
                                        for s in audit_splits)) for target in TARGETS}}


def _inner_prediction_frame(splits: list[dict], predictions: list[np.ndarray],
                            df: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for split, p in zip(splits, predictions):
        idx = split["validation_idx"]
        rows.append(pd.DataFrame({"split_index": split["split_index"], "row": idx,
                                  "sample_id": df.iloc[idx].sample_id.to_numpy(),
                                  "y": y[idx], "p": p,
                                  "held_out_precursors": "|".join(split["held_out_precursors"])}))
    return pd.concat(rows, ignore_index=True)


def _score_candidate(df: pd.DataFrame, y: np.ndarray, splits: list[dict],
                     predictions: list[np.ndarray]) -> dict:
    details = [_split_score(df, y, split, p) for split, p in zip(splits, predictions)]
    def mean(key: str) -> float:
        values = [d[key] for d in details if np.isfinite(d[key])]
        return float(np.mean(values)) if values else np.nan
    return {"mean_inner_roc_auc": mean("roc_auc"),
            "mean_inner_average_precision": mean("average_precision"),
            "macro_precursor_roc_auc": mean("macro_precursor_roc_auc"),
            "n_defined_inner_splits": sum(np.isfinite(d["roc_auc"]) for d in details),
            "inner_split_scores": details}


def _fit_candidate_inner(candidate: dict, frame: pd.DataFrame, columns: dict,
                         splits: list[dict], y: np.ndarray, df: pd.DataFrame,
                         feature_sample_ids: np.ndarray,
                         outer_test: np.ndarray) -> tuple[list[np.ndarray], list[dict]]:
    params = {**CATBOOST_PARAMETERS,
              **{k: candidate[k] for k in ("iterations", "depth", "learning_rate", "l2_leaf_reg")}}
    predictions, tree_rows = [], []
    for split in splits:
        tr, va = split["train_idx"], split["validation_idx"]
        if (not np.array_equal(feature_sample_ids[tr], df.iloc[tr].sample_id.astype(str).to_numpy())
                or not np.array_equal(feature_sample_ids[va], df.iloc[va].sample_id.astype(str).to_numpy())):
            raise AssertionError("Feature-label sample ID alignment failed for an inner split")
        if set(va) & set(outer_test) or set(tr) & set(outer_test):
            raise AssertionError("Outer-test reaction entered an inner split")
        p, trees = _fit_predict(frame, columns, params, tr, va, y)
        if trees != int(candidate["iterations"]):
            raise AssertionError(f"Configured {candidate['iterations']} trees but fitted {trees}")
        predictions.append(p)
        tree_rows.append({"split_index": split["split_index"], "tree_count": trees})
    return predictions, tree_rows


def _fit_single_inner(split: dict, frame: pd.DataFrame, columns: dict,
                      params: dict, strategy: str, y: np.ndarray) -> tuple[np.ndarray, int]:
    return _fit_predict(frame, columns, {**params, "weight_strategy": strategy},
                        split["train_idx"], split["validation_idx"], y)


def _select_threshold(y: np.ndarray, p: np.ndarray, policy: str,
                      minimum_recall: float = 0.8) -> tuple[float, float]:
    candidates = np.unique(np.r_[0.0, p, 0.5, 1.0])
    scored = []
    for threshold in candidates:
        pred = p >= threshold
        if policy == "maximum_f1":
            tp = int(np.sum((y == 1) & pred)); fp = int(np.sum((y == 0) & pred)); fn = int(np.sum((y == 1) & ~pred))
            value = (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0
        elif policy == "maximum_mcc":
            value = float(matthews_corrcoef(y, pred))
        elif policy == "maximum_balanced_accuracy":
            value = float(balanced_accuracy_score(y, pred))
        elif policy == "minimum_recall_0_8":
            recall = float(np.sum((y == 1) & pred) / max(np.sum(y == 1), 1))
            if recall < minimum_recall:
                continue
            precision = float(np.sum((y == 1) & pred) / max(np.sum(pred), 1))
            value = precision
        else:
            raise ValueError(policy)
        scored.append((value, float(threshold)))
    if not scored:
        return 0.0, np.nan
    best_value = max(x[0] for x in scored)
    # Prefer the higher cutoff for deterministic ties; for recall constraint
    # this selects the most selective threshold that still meets the objective.
    threshold = max(t for value, t in scored if np.isclose(value, best_value))
    return threshold, float(best_value)


def _aggregate_inner(inner: pd.DataFrame) -> pd.DataFrame:
    grouped = inner.groupby("row", as_index=False).agg(y=("y", "first"), p=("p", "mean"),
                                                      sample_id=("sample_id", "first"))
    if grouped.y.isna().any() or grouped.sample_id.duplicated().any():
        raise AssertionError("Inner OOF aggregation lost unique reaction identity")
    return grouped


def _fit_calibrator(method: str, y: np.ndarray, p: np.ndarray):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    if method == "none":
        return None
    if method == "platt":
        model = LogisticRegression(C=1e6, solver="lbfgs", random_state=0)
        model.fit(np.log(p / (1 - p)).reshape(-1, 1), y.astype(int))
        return model
    if method == "temperature":
        logits = np.log(p / (1 - p))
        def loss(log_temp):
            temp = np.exp(log_temp)
            z = np.clip(logits / temp, -40, 40)
            q = 1 / (1 + np.exp(-z))
            return float(-np.mean(y * np.log(np.clip(q, EPS, 1 - EPS))
                                  + (1 - y) * np.log(np.clip(1 - q, EPS, 1 - EPS))))
        # Bounded golden-section search avoids a dependency on a second optimizer
        # and is deterministic for this one-dimensional calibration parameter.
        left, right = -4.0, 4.0
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        x1 = right - ratio * (right - left); x2 = left + ratio * (right - left)
        f1, f2 = loss(x1), loss(x2)
        for _ in range(100):
            if f1 <= f2:
                right, x2, f2 = x2, x1, f1
                x1 = right - ratio * (right - left); f1 = loss(x1)
            else:
                left, x1, f1 = x1, x2, f2
                x2 = left + ratio * (right - left); f2 = loss(x2)
        return float(np.exp((left + right) / 2.0))
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    raise ValueError(method)


def _apply_calibrator(method: str, fitted, p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    if method == "none":
        return p
    if method == "platt":
        return fitted.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
    if method == "temperature":
        logits = np.log(p / (1 - p)) / float(fitted)
        return 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
    return np.asarray(fitted.predict(p), dtype=float)


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(y)
    result = 0.0
    for i in range(n_bins):
        mask = (p >= edges[i]) & ((p <= edges[i + 1]) if i == n_bins - 1 else (p < edges[i + 1]))
        if mask.any():
            result += mask.sum() / total * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(result)


def _compute_metric_row(y: np.ndarray, p: np.ndarray, decision: np.ndarray,
                        *, model_phase: str, model_id: str, target: str, context: str,
                        calibration: str, threshold_policy: str, aggregation: str,
                        n_predictions: int) -> dict:
    y = np.asarray(y, int); p = np.asarray(p, float); decision = np.asarray(decision, int)
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(y, decision, labels=[0, 1]).ravel())
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    return {"model_phase": model_phase, "model_id": model_id, "target": target,
            "context": context, "calibration": calibration,
            "threshold_policy": threshold_policy, "aggregation": aggregation,
            "n_samples": len(y), "n_predictions": n_predictions,
            "n_pos": n_pos, "n_neg": n_neg,
            "roc_auc": _safe_auc(y, p), "average_precision": _safe_ap(y, p),
            "brier_score": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, np.c_[1 - p, p], labels=[0, 1])),
            "ece_10_uniform_bins": _ece(y, p, n_bins=10),
            "balanced_accuracy": float(balanced_accuracy_score(y, decision)) if n_pos and n_neg else np.nan,
            "precision": float(tp / (tp + fp)) if tp + fp else np.nan,
            "recall": float(tp / n_pos) if n_pos else np.nan,
            "f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else np.nan,
            "mcc": float(matthews_corrcoef(y, decision)) if n_pos and n_neg else np.nan,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def _metrics_for_predictions(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, folds = [], []
    group_cols = ["model_phase", "model_id", "target", "context"]
    for keys, group in pred.groupby(group_cols, dropna=False, sort=False):
        phase, mid, target, context = keys
        meta = {"model_phase": phase, "model_id": mid, "target": target, "context": context}
        # All calibration variants use a fixed 0.5 probability cutoff.
        for calibration in CALIBRATIONS:
            pcol = "p" if calibration == "none" else f"p_{calibration}"
            if pcol not in group or group[pcol].isna().all():
                continue
            pv = group[pcol].to_numpy(float)
            d = (pv >= 0.5).astype(int)
            rows.append(_compute_metric_row(group.y.to_numpy(int), pv, d, **meta,
                                            calibration=calibration, threshold_policy="fixed_0_5",
                                            aggregation="pooled_fold_predictions", n_predictions=len(group)))
            # Fold predictions are correlated; average probabilities to one row
            # per reaction before producing the reaction-level summary.
            uniq = group.assign(_p=pv).groupby("row", as_index=False).agg(
                y=("y", "first"), p=("_p", "mean"), prediction=("prediction", "mean"),
                sample_id=("sample_id", "first"))
            rows.append(_compute_metric_row(uniq.y.to_numpy(int), uniq.p.to_numpy(float),
                                            (uniq.p.to_numpy(float) >= 0.5).astype(int), **meta,
                                            calibration=calibration, threshold_policy="fixed_0_5",
                                            aggregation="unique_reaction_mean", n_predictions=len(group)))
            # Macro precursor = mean of fold-specific metrics, each fold being
            # one held-out precursor. The paired reactions are not independent.
            fold_metric_rows = []
            for fold, fg in group.assign(_p=pv).groupby("fold", sort=False):
                pred_class = (fg._p.to_numpy(float) >= 0.5).astype(int)
                fm = _compute_metric_row(fg.y.to_numpy(int), fg._p.to_numpy(float), pred_class,
                                         **meta, calibration=calibration,
                                         threshold_policy="fixed_0_5", aggregation="per_fold",
                                         n_predictions=len(fg))
                fold_metric_rows.append({**fm, "fold": fold})
            folds.extend(fold_metric_rows)
            frame = pd.DataFrame(fold_metric_rows)
            macro = {m: (float(frame[m].mean()) if frame[m].notna().any() else np.nan)
                     for m in ("roc_auc", "average_precision", "brier_score", "log_loss",
                               "ece_10_uniform_bins", "balanced_accuracy", "precision", "recall", "f1", "mcc")}
            rows.append({**meta, "calibration": calibration, "threshold_policy": "fixed_0_5",
                         "aggregation": "macro_precursor", "n_samples": len(frame),
                         "n_predictions": len(group), "n_pos": np.nan, "n_neg": np.nan,
                         **macro, "tn": np.nan, "fp": np.nan, "fn": np.nan, "tp": np.nan})
        # Per-fold threshold decisions selected on inner OOF predictions.
        for policy in THRESHOLD_POLICIES[1:]:
            dcol = f"prediction_{policy}"
            tcol = f"threshold_{policy}"
            if dcol not in group:
                continue
            decision = group[dcol].to_numpy(int)
            p = group.p.to_numpy(float)
            rows.append(_compute_metric_row(group.y.to_numpy(int), p, decision, **meta,
                                            calibration="none", threshold_policy=policy,
                                            aggregation="pooled_fold_predictions", n_predictions=len(group)))
            uq = group.assign(_d=decision, _p=p).groupby("row", as_index=False).agg(
                y=("y", "first"), p=("_p", "mean"), decision=("_d", "mean"))
            rows.append(_compute_metric_row(uq.y.to_numpy(int), uq.p.to_numpy(float),
                                            (uq.decision.to_numpy(float) >= 0.5).astype(int), **meta,
                                            calibration="none", threshold_policy=policy,
                                            aggregation="unique_reaction_mean", n_predictions=len(group)))
            for fold, fg in group.assign(_d=decision).groupby("fold", sort=False):
                fm = _compute_metric_row(fg.y.to_numpy(int), fg.p.to_numpy(float), fg._d.to_numpy(int),
                                         **meta, calibration="none", threshold_policy=policy,
                                         aggregation="per_fold", n_predictions=len(fg))
                folds.append({**fm, "fold": fold})
    return pd.DataFrame(rows), pd.DataFrame(folds)


def _top_screening(unique: pd.DataFrame, model_meta: dict) -> list[dict]:
    y = unique.y.to_numpy(int); p = unique.p.to_numpy(float)
    prevalence = float(y.mean())
    order = np.argsort(-p, kind="mergesort")
    rows = []
    for budget in SCREENING_BUDGETS:
        n = max(1, int(math.ceil(len(y) * budget)))
        picked = order[:n]
        tp = int(y[picked].sum())
        precision = tp / n
        recall = tp / max(int(y.sum()), 1)
        rows.append({**model_meta, "experimental_budget_fraction": budget,
                     "n_reactions_screened": n, "n_positive_found": tp,
                     "precision_at_budget": precision, "recall_at_budget": recall,
                     "prevalence": prevalence,
                     "enrichment_factor": precision / prevalence if prevalence else np.nan})
    return rows


def _read_previous_predictions() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    p42 = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_2/predictions.csv")
    p431_d = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3_1/restricted_optimization_raw.csv")
    p431_e = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3_1/class_weight_raw.csv")
    rf = pd.read_csv(REPO_ROOT / "results/ablation/predictions.csv")
    return p42, {"phase431_D": p431_d, "phase431_E": p431_e, "rf": rf}


def _standardize_previous(p42: pd.DataFrame, other: dict[str, pd.DataFrame],
                          targets: dict[str, np.ndarray], df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    models = {}
    for context in CONTEXTS:
        for target in TARGETS:
            exp = f"{context}__precursor_type_pair"
            part = p42[(p42.target == target) & (p42.experiment == exp)
                       & (p42.aggregation == "pooled_fold_predictions")].copy()
            if len(part) != len(df) * 2:
                raise ValueError(f"Phase 4.2 reference prediction coverage mismatch: {target}/{context}")
            part = part.rename(columns={"p": "p"})
            part["model_phase"] = "Phase 4.2"
            part["model_id"] = "phase42_fixed_reference"
            part["context"] = context
            part["selection_objective"] = "fixed_reference"
            models[("phase42_fixed_reference", target, context)] = part
            for key, frame in (("phase431_D", other["phase431_D"]), ("phase431_E", other["phase431_E"])):
                part = frame[(frame.target == target) & (frame.context == context)].copy()
                if len(part) != len(df) * 2:
                    raise ValueError(f"Phase 4.3.1 {key} prediction coverage mismatch: {target}/{context}")
                part["model_phase"] = "Phase 4.3.1 Experiment D" if key.endswith("D") else "Phase 4.3.1 Experiment E"
                part["model_id"] = key
                part["selection_objective"] = "phase431_inner_roc_auc"
                models[(key, target, context)] = part
            rfp = other["rf"][(other["rf"].target == target)
                               & (other["rf"].experiment == ("conditions_chemistry" if context == "without_dft" else "chemistry_only"))
                               & (other["rf"].aggregation == "pooled_fold_predictions")].copy()
            if len(rfp) != len(df) * 2:
                raise ValueError(f"Random Forest reference prediction coverage mismatch: {target}/{context}")
            rfp["model_phase"] = "Random Forest reference"
            rfp["model_id"] = "rf_fixed_reference"
            rfp["context"] = context
            rfp["selection_objective"] = "fixed_reference"
            models[("rf_fixed_reference", target, context)] = rfp
    return models


def _prior_metrics(models: dict, output: Path) -> pd.DataFrame:
    model_names = {"phase42_fixed_reference": "Phase 4.2",
                   "phase431_D": "Phase 4.3.1 Experiment D",
                   "phase431_E": "Phase 4.3.1 Experiment E"}
    rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            for model_id, phase in model_names.items():
                group = models[(model_id, target, context)]
                y, p = group.y.to_numpy(int), group.p.to_numpy(float)
                decisions = (p >= 0.5).astype(int)
                meta = {"model_phase": phase, "model_id": model_id, "target": target, "context": context}
                rows.append(_compute_metric_row(y, p, decisions, **meta,
                                                calibration="none", threshold_policy="fixed_0_5",
                                                aggregation="pooled_fold_predictions", n_predictions=len(group)))
                unique = group.groupby("row", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
                rows.append(_compute_metric_row(unique.y.to_numpy(int), unique.p.to_numpy(float),
                                                (unique.p.to_numpy(float) >= 0.5).astype(int), **meta,
                                                calibration="none", threshold_policy="fixed_0_5",
                                                aggregation="unique_reaction_mean", n_predictions=len(group)))
                fold_rows = []
                for fold, fold_group in group.groupby("fold", sort=False):
                    fp = fold_group.p.to_numpy(float); fy = fold_group.y.to_numpy(int)
                    fold_rows.append(_compute_metric_row(fy, fp, (fp >= 0.5).astype(int), **meta,
                                                         calibration="none", threshold_policy="fixed_0_5",
                                                         aggregation="per_fold", n_predictions=len(fold_group)))
                fold_metrics = pd.DataFrame(fold_rows)
                rows.append({**meta, "calibration": "none", "threshold_policy": "fixed_0_5",
                             "aggregation": "macro_precursor", "n_samples": len(fold_metrics),
                             "n_predictions": len(group), "n_pos": np.nan, "n_neg": np.nan,
                             **{m: float(fold_metrics[m].mean()) if fold_metrics[m].notna().any() else np.nan
                                for m in ("roc_auc", "average_precision", "balanced_accuracy", "precision", "recall", "f1", "brier_score", "log_loss", "ece_10_uniform_bins", "mcc")},
                             "tn": np.nan, "fp": np.nan, "fn": np.nan, "tp": np.nan})
    result = pd.DataFrame(rows)
    for metric in ("roc_auc", "average_precision", "balanced_accuracy", "precision", "recall", "f1"):
        piv = result.pivot_table(index=["target", "context", "aggregation"], columns="model_phase", values=metric)
        result = result.merge(piv.reset_index().rename(columns={c: f"{metric}_comparison_{c}" for c in piv.columns}),
                              on=["target", "context", "aggregation"], how="left")
    result.to_csv(output / "previous_stage_comparison.csv", index=False)
    return result


def _plot_outputs(output: Path, predictions: pd.DataFrame, metrics: pd.DataFrame,
                  screening: pd.DataFrame, complementarity: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    figdir = output / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    valid = metrics[(metrics.aggregation == "unique_reaction_mean")
                    & (metrics.calibration == "none")
                    & (metrics.threshold_policy == "fixed_0_5")
                    & (metrics.model_id.isin(["phase42_fixed_reference", "phase431_D", "phase431_E",
                                               "rf_fixed_reference", "phase44_optimized:mean_inner_roc_auc",
                                               "phase44_optimized:mean_inner_average_precision",
                                               "phase44_optimized:macro_precursor_roc_auc",
                                               "phase44_ensemble_selected:mean_inner_roc_auc",
                                               "phase44_ensemble_selected:mean_inner_average_precision",
                                               "phase44_ensemble_selected:macro_precursor_roc_auc"]))]
    phases = list(valid.model_phase.drop_duplicates())
    for metric, title, filename in (("roc_auc", "LOPO ROC-AUC", "phase_comparison_roc_auc"),
                                    ("average_precision", "LOPO Average Precision", "phase_comparison_average_precision")):
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        for ax, (target, context) in zip(axes.flat, [(t, c) for t in TARGETS for c in CONTEXTS]):
            s = valid[(valid.target == target) & (valid.context == context)]
            labels = [f"{r.model_phase}" if r.model_phase not in ("Phase 4.4 target-specific", "Phase 4.4 ensemble") else f"{r.model_phase} ({r.model_id.split(':')[-1]})" for r in s.itertuples()]
            ax.barh(labels, s[metric], color=["#5975a4" if "4.2" in x else "#cc8963" if "4.3.1" in x else "#55a868" if "4.4" in x else "#8172b2" for x in s.model_phase])
            ax.set_xlim(0, 1); ax.set_title(f"{target} / {context}"); ax.set_xlabel(title)
        fig.suptitle(f"Valid model phase comparison: {title}")
        fig.savefig(figdir / f"{filename}.png", dpi=170); fig.savefig(figdir / f"{filename}.pdf"); plt.close(fig)

    # ROC and precision-recall curves use one averaged probability per reaction.
    selected_ids = {"phase42_fixed_reference", "phase431_D", "phase431_E",
                    "phase44_optimized:mean_inner_roc_auc", "phase44_optimized:mean_inner_average_precision",
                    "phase44_optimized:macro_precursor_roc_auc", "phase44_ensemble_selected:mean_inner_roc_auc"}
    for target in TARGETS:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for context, ax in zip(CONTEXTS, axes):
            part = predictions[(predictions.target == target) & (predictions.context == context)]
            for mid in selected_ids:
                group = part[part.model_id == mid]
                if group.empty:
                    continue
                unique = group.groupby("row", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
                if unique.y.nunique() != 2:
                    continue
                fpr, tpr, _ = roc_curve(unique.y, unique.p)
                auc = roc_auc_score(unique.y, unique.p)
                label = mid.replace("phase44_optimized:", "optimized ").replace("phase44_ensemble_selected:", "ensemble ")
                ax.plot(fpr, tpr, label=f"{label} ({auc:.3f})", lw=1.4)
            ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_title(context); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            ax.legend(fontsize=7, loc="lower right")
        fig.suptitle(f"LOPO ROC curves: {target}")
        fig.savefig(figdir / f"roc_curves_{target}.png", dpi=170); fig.savefig(figdir / f"roc_curves_{target}.pdf"); plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
        for context, ax in zip(CONTEXTS, axes):
            part = predictions[(predictions.target == target) & (predictions.context == context)]
            for mid in selected_ids:
                group = part[part.model_id == mid]
                if group.empty:
                    continue
                unique = group.groupby("row", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
                precision, recall, _ = precision_recall_curve(unique.y, unique.p)
                ap = average_precision_score(unique.y, unique.p)
                label = mid.replace("phase44_optimized:", "optimized ").replace("phase44_ensemble_selected:", "ensemble ")
                ax.plot(recall, precision, label=f"{label} ({ap:.3f})", lw=1.4)
            ax.set_title(context); ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=7)
        fig.suptitle(f"LOPO precision-recall curves: {target}")
        fig.savefig(figdir / f"precision_recall_curves_{target}.png", dpi=170); fig.savefig(figdir / f"precision_recall_curves_{target}.pdf"); plt.close(fig)

    calib_models = ["phase42_fixed_reference", "phase431_E", "phase44_optimized:mean_inner_roc_auc",
                    "phase44_optimized:mean_inner_average_precision", "phase44_optimized:macro_precursor_roc_auc"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for ax, (target, context) in zip(axes.flat, [(t, c) for t in TARGETS for c in CONTEXTS]):
        part = predictions[(predictions.target == target) & (predictions.context == context)]
        for mid in calib_models:
            group = part[part.model_id == mid]
            if group.empty:
                continue
            unique = group.groupby("row", as_index=False).agg(y=("y", "first"),
                raw=("p", "mean"), platt=("p_platt", "mean"), temperature=("p_temperature", "mean"), isotonic=("p_isotonic", "mean"))
            for method in ("raw", "platt", "temperature", "isotonic"):
                frac, avg = calibration_curve(unique.y, unique[method], n_bins=10, strategy="uniform")
                ax.plot(avg, frac, marker="o", ms=3, label=f"{mid}/{method}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_title(f"{target} / {context}"); ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed positive fraction")
        ax.legend(fontsize=5, ncol=2)
    fig.suptitle("Calibration curves (10 uniform bins, one row per reaction)")
    fig.savefig(figdir / "calibration_curves.png", dpi=170); fig.savefig(figdir / "calibration_curves.pdf"); plt.close(fig)

    sc = screening[(screening.calibration == "none")
                   & screening.model_id.isin(["phase42_fixed_reference", "rf_fixed_reference",
                                               "phase44_optimized:mean_inner_roc_auc",
                                               "phase44_ensemble_selected:mean_inner_roc_auc"])]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for row, target in enumerate(TARGETS):
        s = sc[sc.target == target]
        for col, metric in enumerate(("precision_at_budget", "recall_at_budget")):
            ax = axes[row, col]
            for (mid, context), g in s.groupby(["model_id", "context"]):
                g = g.sort_values("experimental_budget_fraction")
                short = mid.replace("phase44_optimized:", "optimized ").replace("phase44_ensemble_selected:", "ensemble ")
                ax.plot(g.experimental_budget_fraction * 100, g[metric], marker="o",
                        label=f"{context}: {short}")
            ax.set_title(f"{target}: {metric.replace('_at_budget', '').replace('_', ' ').title()}")
            ax.set_xlabel("Unique reactions screened (%)"); ax.set_ylabel(metric.replace("_at_budget", "").replace("_", " ").title())
            ax.legend(fontsize=6)
    fig.suptitle("Screening performance at matched reaction budgets")
    fig.savefig(figdir / "screening_performance.png", dpi=170); fig.savefig(figdir / "screening_performance.pdf"); plt.close(fig)

    per_prec = []
    for (mid, target, context), group in predictions.groupby(["model_id", "target", "context"], sort=False):
        if mid not in {"phase42_fixed_reference", "phase431_D", "phase431_E",
                       "phase44_optimized:mean_inner_roc_auc", "phase44_optimized:mean_inner_average_precision",
                       "phase44_optimized:macro_precursor_roc_auc"}:
            continue
        for fold, fg in group.groupby("fold"):
            if fg.y.nunique() == 2:
                per_prec.append({"model_id": mid, "target": target, "context": context,
                                 "precursor": fold, "roc_auc": roc_auc_score(fg.y, fg.p),
                                 "average_precision": average_precision_score(fg.y, fg.p)})
    per_prec = pd.DataFrame(per_prec)
    per_prec.to_csv(output / "per_precursor_metrics.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    for ax, (target, context) in zip(axes.flat, [(t, c) for t in TARGETS for c in CONTEXTS]):
        s = per_prec[(per_prec.target == target) & (per_prec.context == context)]
        pivot = s.pivot(index="precursor", columns="model_id", values="roc_auc")
        pivot.plot(kind="bar", ax=ax, width=0.85, legend=False)
        ax.axhline(0.5, color="black", lw=0.7, ls="--"); ax.set_title(f"{target} / {context}"); ax.set_ylabel("Fold ROC-AUC")
        ax.tick_params(axis="x", labelrotation=90)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7)
    fig.suptitle("Per-precursor LOPO ROC-AUC")
    fig.savefig(figdir / "per_precursor_performance.png", dpi=170); fig.savefig(figdir / "per_precursor_performance.pdf"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, target in zip(axes, TARGETS):
        s = complementarity[complementarity.target == target]
        ax.bar(s.context, s.error_phi_correlation, label="Error-indicator phi")
        ax.scatter(s.context, s.signed_residual_correlation, color="black", marker="D", label="Residual correlation")
        ax.axhline(0, color="grey", lw=0.8); ax.set_ylim(-1, 1); ax.set_title(target); ax.set_ylabel("Correlation")
        ax.legend(fontsize=8)
    fig.suptitle("Matched Random Forest and CatBoost error complementarity")
    fig.savefig(figdir / "rf_catboost_error_complementarity.png", dpi=170); fig.savefig(figdir / "rf_catboost_error_complementarity.pdf"); plt.close(fig)


def run_catboost_phase44(output: Path | None = None) -> None:
    output = Path(output or OUTPUT_DIR)
    if output.exists() and any(output.iterdir()):
        existing_config = output / "config.json"
        empty_checkpoint_shell = ((output / "checkpoints").exists()
                                  and not any((output / "checkpoints").iterdir())
                                  and len(list(output.iterdir())) == 1)
        if not empty_checkpoint_shell:
            if not existing_config.exists():
                raise FileExistsError(f"Refusing to overwrite nonempty Phase 4.4 output: {output}")
            old_config = json.loads(existing_config.read_text())
            if (old_config.get("suite") != "catboost_phase_4_4_target_specific_optimization_calibration_ensemble"
                    or old_config.get("status") != "running"):
                raise FileExistsError(f"Refusing to overwrite completed or unrelated Phase 4.4 output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)
    print("Preparing Phase 4.4 input and exact outer LOPO folds...", flush=True)
    inputs = _inputs()
    df = inputs["df"]
    splits = _outer_splits(df)
    y_by_target = {target: inputs["labelled"][target].y.to_numpy(dtype=int) for target in TARGETS}
    feature_sample_ids = df.sample_id.astype(str).to_numpy()
    if not all(len(inputs["frames"][(c, "reference")]) == len(feature_sample_ids) for c in CONTEXTS):
        raise AssertionError("Reference feature rows do not align with the preserved sample population")

    p42cfg = json.loads((REPO_ROOT / "results/catboost_phase_4_2/config.json").read_text())
    p431cfg = json.loads((REPO_ROOT / "results/catboost_phase_4_3_1/config.json").read_text())
    baseline = json.loads((REPO_ROOT / "results/baselines/config.json").read_text())
    memberships = [{"held_out_precursor_id": f, "train_sample_ids": df.iloc[tr].sample_id.tolist(),
                    "test_sample_ids": df.iloc[te].sample_id.tolist()} for f, tr, te in splits]
    splits_hash = fingerprint(memberships)
    for config_name, config in (("Phase 4.2", p42cfg), ("Random Forest baseline", baseline)):
        if config.get("splits_sha256") != splits_hash:
            raise ValueError(f"{config_name} outer LOPO folds do not match the current fixed folds")
    if p431cfg.get("outer_splits_sha256") != splits_hash:
        raise ValueError("Phase 4.3.1 outer LOPO folds do not match the current fixed folds")

    deps = {}
    for package in ("numpy", "pandas", "scikit-learn", "catboost", "matplotlib"):
        try:
            deps[package] = version(package)
        except PackageNotFoundError:
            deps[package] = "unavailable"
    config = {
        "suite": "catboost_phase_4_4_target_specific_optimization_calibration_ensemble",
        "created_at": datetime.now(ZoneInfo("Europe/Berlin")).isoformat(),
        "python": platform.python_version(), "dependencies": deps,
        "n_reactions": len(df), "n_precursors": 46, "n_outer_folds": len(splits),
        "predictions_per_reaction_per_model": 2, "targets": list(TARGETS),
        "contexts": list(CONTEXTS), "positive_counts": {t: int(y.sum()) for t, y in y_by_target.items()},
        "population_sha256": fingerprint(df.sample_id.tolist()), "outer_splits_sha256": splits_hash,
        "phase42_representation": "precursor_type_pair",
        "phase42_parameters": CATBOOST_PARAMETERS,
        "random_forest_parameters": baseline["rf_parameters"],
        "candidate_schedule": _candidate_schedule(), "selection_objectives": list(OBJECTIVES),
        "inner_design": "Five deterministic precursor-grouped validation partitions per outer fold; each of the 45 available outer-training precursors occurs in validation exactly once across five partitions; each partition holds out nine precursor groups.",
        "threshold_selection": {"policies": list(THRESHOLD_POLICIES), "minimum_recall": 0.8,
                                "selection_data": "inner out-of-fold probabilities aggregated to one row per reaction"},
        "calibration": {"methods": list(CALIBRATIONS), "ece_bins": "10 equal-width bins on [0,1]",
                        "isotonic_status": "optional diagnostic; small effective precursor count can overfit"},
        "sources": {"phase42": "results/catboost_phase_4_2", "phase431": "results/catboost_phase_4_3_1",
                    "random_forest": "results/baselines and results/ablation"},
        "outer_selection_policy": "Outer outcomes are used only for final prediction and reporting; the prior cohort has already been inspected and this is not external validation.",
        "status": "running",
    }
    (output / "config.json").write_text(json.dumps(json_safe(config), indent=2, allow_nan=False) + "\n")

    p42, previous = _read_previous_predictions()
    prior_models = _standardize_previous(p42, previous, y_by_target, df)
    prior_metrics = _prior_metrics(prior_models, output)
    restricted_selected = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3_1/restricted_selected_hyperparameters.csv")
    weight_selected = pd.read_csv(REPO_ROOT / "results/catboost_phase_4_3_1/class_weight_selected_hyperparameters.csv")
    rf_cfg = baseline["rf_parameters"]
    rf_feature_columns = ablation_feature_sets(inputs["X"])

    audit_folds, all_trials, all_selected, inner_saved = [], [], [], []
    raw_new_models: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
    raw_rf_inner = {}
    ensemble_weight_rows = []
    tree_rows = []
    schedule = _candidate_schedule()
    print("Running nested optimization, calibration and ensemble selection...", flush=True)
    for fold_idx, (outer_precursor, outer_train, outer_test) in enumerate(splits):
        inner, split_audit = _partition_inner(df, y_by_target, outer_train, outer_precursor, fold_idx)
        audit_folds.append(split_audit)
        checkpoint = output / "checkpoints" / f"fold_{fold_idx + 1:02d}.pkl"
        if checkpoint.exists():
            with checkpoint.open("rb") as handle:
                saved = pickle.load(handle)
            all_trials.extend(saved["trial_rows"])
            all_selected.extend(saved["selected_rows"])
            inner_saved.extend(saved["inner_rows"])
            tree_rows.extend(saved["tree_rows"])
            ensemble_weight_rows.extend(saved["ensemble_weight_rows"])
            for part in saved["outer_predictions"]:
                key = (str(part.model_id.iloc[0]), str(part.target.iloc[0]), str(part.context.iloc[0]))
                raw_new_models.setdefault(key, []).append(part)
            print(f"  resumed completed outer fold {fold_idx + 1}/46: {outer_precursor}", flush=True)
            continue
        fold_trial_rows, fold_selected_rows, fold_inner_rows, fold_outer_rows = [], [], [], []
        fold_tree_rows = []
        fold_ensemble_weight_rows = []
        for target in TARGETS:
            y = y_by_target[target]
            for context in CONTEXTS:
                frame = inputs["frames"][(context, "reference")]
                columns = inputs["columns"][(context, "reference")]
                if not np.array_equal(feature_sample_ids, df.sample_id.astype(str).to_numpy()):
                    raise AssertionError("Feature-label sample ID alignment changed")
                candidate_preds: dict[str, list[np.ndarray]] = {}
                with ThreadPoolExecutor(max_workers=min(4, len(schedule))) as pool:
                    fitted = list(pool.map(lambda c: _fit_candidate_inner(
                        c, frame, columns, inner, y, df, feature_sample_ids, outer_test), schedule))
                for candidate, (per_split, fitted_trees) in zip(schedule, fitted):
                    for tree_record in fitted_trees:
                        fold_tree_rows.append({"outer_fold": outer_precursor, "target": target,
                                               "context": context, "candidate_id": candidate["candidate_id"],
                                               "split_index": tree_record["split_index"],
                                               "configured_iterations": candidate["iterations"],
                                               "tree_count": tree_record["tree_count"],
                                               "class_weight_strategy": "Balanced"})
                    candidate_preds[candidate["candidate_id"]] = per_split
                    score = _score_candidate(df, y, inner, per_split)
                    fold_trial_rows.append({"outer_fold": outer_precursor, "target": target,
                                            "context": context, **candidate,
                                            "class_weight_strategy": "Balanced",
                                            **{k: score[k] for k in ("mean_inner_roc_auc", "mean_inner_average_precision",
                                                                       "macro_precursor_roc_auc", "n_defined_inner_splits")},
                                            "inner_split_scores": json.dumps(score["inner_split_scores"], allow_nan=True)})
                    inner_df = _inner_prediction_frame(inner, per_split, df, y)
                    inner_df["target"] = target; inner_df["context"] = context
                    inner_df["outer_fold"] = outer_precursor; inner_df["candidate_id"] = candidate["candidate_id"]
                    fold_inner_rows.append(inner_df)

                trial_group = [r for r in fold_trial_rows if r["outer_fold"] == outer_precursor and r["target"] == target and r["context"] == context]
                selected_candidates = {}
                for objective in OBJECTIVES:
                    eligible = [r for r in trial_group if np.isfinite(r[objective])]
                    if not eligible:
                        raise ValueError(f"No valid inner scores for {outer_precursor}/{target}/{context}/{objective}")
                    winner = max(eligible, key=lambda r: (r[objective], -schedule.index(next(c for c in schedule if c["candidate_id"] == r["candidate_id"]))))
                    selected_candidates[objective] = winner["candidate_id"]
                    fold_selected_rows.append({"outer_fold": outer_precursor, "target": target,
                                               "context": context, "selection_objective": objective,
                                               "candidate_id": winner["candidate_id"],
                                               "iterations": winner["iterations"], "depth": winner["depth"],
                                               "learning_rate": winner["learning_rate"], "l2_leaf_reg": winner["l2_leaf_reg"],
                                               "class_weight_strategy": "Balanced", "inner_selected_score": winner[objective],
                                               "inner_roc_auc": winner["mean_inner_roc_auc"],
                                               "inner_average_precision": winner["mean_inner_average_precision"],
                                               "inner_macro_precursor_roc_auc": winner["macro_precursor_roc_auc"],
                                               "n_inner_validation_splits": len(inner),
                                               "n_inner_validation_precursors_covered": 45,
                                               "reference_candidate_evaluated": True})

                # RF and CatBoost reference predictions use the identical inner memberships.
                rf_cols = rf_feature_columns["chemistry_only" if context == "chemistry_only" else "conditions_chemistry"]
                rf_x = inputs["X"].loc[:, rf_cols]
                rf_inner_preds = []
                for split in inner:
                    rf = RandomForestClassifier(**rf_cfg)
                    rf.fit(rf_x.iloc[split["train_idx"]], y[split["train_idx"]])
                    if len(rf.estimators_) != int(rf_cfg["n_estimators"]):
                        raise AssertionError("Random Forest fitted tree count differs from the preserved configuration")
                    pos = np.flatnonzero(rf.classes_ == 1)
                    pr = rf.predict_proba(rf_x.iloc[split["validation_idx"]])[:, pos[0]]
                    rf_inner_preds.append(np.asarray(pr, float))
                raw_rf_inner[(outer_precursor, target, context)] = _inner_prediction_frame(inner, rf_inner_preds, df, y)
                raw_rf_inner[(outer_precursor, target, context)]["target"] = target
                raw_rf_inner[(outer_precursor, target, context)]["context"] = context

                # Phase 4.3.1 D/E settings are replayed on the corrected, exhaustive inner memberships
                # to estimate calibration and threshold mappings without touching outer-test outcomes.
                drow = restricted_selected[(restricted_selected.outer_fold == outer_precursor)
                                           & (restricted_selected.target == target) & (restricted_selected.context == context)].iloc[0]
                erow = weight_selected[(weight_selected.outer_fold == outer_precursor)
                                       & (weight_selected.target == target) & (weight_selected.context == context)].iloc[0]
                dparams = _fixed_model_params(int(drow.iterations), depth=int(drow.depth), l2_leaf_reg=int(drow.l2_leaf_reg))
                eparams = _fixed_model_params(int(erow.iterations), depth=int(erow.depth), l2_leaf_reg=int(erow.l2_leaf_reg))
                for model_id, params, strategy in (("phase431_D", dparams, "Balanced"),
                                                   ("phase431_E", eparams, str(erow.class_weight_strategy))):
                    with ThreadPoolExecutor(max_workers=min(4, len(inner))) as pool:
                        replayed = list(pool.map(lambda s: _fit_single_inner(s, frame, columns, params, strategy, y), inner))
                    preds = []
                    for split, (p, tree_count) in zip(inner, replayed):
                        if tree_count != int(params["iterations"]):
                            raise AssertionError(f"Phase 4.3.1 {model_id} tree count mismatch")
                        preds.append(p)
                        fold_tree_rows.append({"outer_fold": outer_precursor, "target": target, "context": context,
                                               "candidate_id": model_id, "split_index": split["split_index"],
                                               "configured_iterations": params["iterations"], "tree_count": tree_count,
                                               "class_weight_strategy": strategy})
                    dfi = _inner_prediction_frame(inner, preds, df, y)
                    dfi["target"] = target; dfi["context"] = context; dfi["outer_fold"] = outer_precursor
                    dfi["candidate_id"] = model_id
                    fold_inner_rows.append(dfi)

                # Fixed outer probabilities are already preserved from exact Phase 4.2/4.3.1 LOPO runs.
                for model_id in ("phase42_fixed_reference", "phase431_D", "phase431_E", "rf_fixed_reference"):
                    prev = prior_models[(model_id, target, context)]
                    outer_part = prev[prev.fold == outer_precursor].copy()
                    outer_part["p"] = outer_part["p"].astype(float)
                    if not set(outer_part.row.astype(int)).issubset(set(outer_test)):
                        raise AssertionError(f"Preserved {model_id} prediction is not from its exact outer test fold")
                    inner_source = candidate_preds["P42_reference"] if model_id == "phase42_fixed_reference" else None
                    if model_id == "rf_fixed_reference":
                        inner_source = rf_inner_preds
                    elif model_id == "phase431_D":
                        inner_source = [x for x in fold_inner_rows if isinstance(x, pd.DataFrame) and "candidate_id" in x and x.candidate_id.eq("phase431_D").all()][-1]
                    elif model_id == "phase431_E":
                        inner_source = [x for x in fold_inner_rows if isinstance(x, pd.DataFrame) and "candidate_id" in x and x.candidate_id.eq("phase431_E").all()][-1]
                    if model_id in ("phase42_fixed_reference", "rf_fixed_reference"):
                        inner_df = _inner_prediction_frame(inner, inner_source, df, y)
                    else:
                        inner_df = inner_source
                    fold_outer_rows.append((model_id, "Phase 4.2" if model_id == "phase42_fixed_reference" else "Random Forest reference" if model_id == "rf_fixed_reference" else "Phase 4.3.1 Experiment D" if model_id.endswith("D") else "Phase 4.3.1 Experiment E",
                                            "fixed_reference" if model_id in ("phase42_fixed_reference", "rf_fixed_reference") else "phase431_inner_roc_auc",
                                            target, context, outer_part, inner_df,
                                            {"iterations": int(CATBOOST_PARAMETERS["iterations"]),
                                             "depth": int(CATBOOST_PARAMETERS["depth"]),
                                             "l2_leaf_reg": int(CATBOOST_PARAMETERS["l2_leaf_reg"]),
                                             "class_weight_strategy": "Balanced" if model_id != "phase431_E" else str(erow.class_weight_strategy)}))

                # Each selection objective selects a candidate independently; outer refits are cached by candidate.
                outer_cache = {}
                for objective, candidate_id in selected_candidates.items():
                    if candidate_id not in outer_cache:
                        candidate = next(c for c in schedule if c["candidate_id"] == candidate_id)
                        params = {**CATBOOST_PARAMETERS,
                                  **{k: candidate[k] for k in ("iterations", "depth", "learning_rate", "l2_leaf_reg")}}
                        p, tree_count = _fit_predict(frame, columns, params,
                                                     outer_train, outer_test, y)
                        if tree_count != int(candidate["iterations"]):
                            raise AssertionError("Phase 4.4 outer refit tree count mismatch")
                        outer_cache[candidate_id] = (p, candidate)
                    outer_p, candidate = outer_cache[candidate_id]
                    indices = outer_test
                    outer_part = pd.DataFrame({"fold": outer_precursor, "row": indices,
                                               "sample_id": df.iloc[indices].sample_id.to_numpy(),
                                               "precursor_a": df.iloc[indices].precursor_a.to_numpy(),
                                               "precursor_b": df.iloc[indices].precursor_b.to_numpy(),
                                               "y": y[indices], "p": outer_p})
                    inner_df = _inner_prediction_frame(inner, candidate_preds[candidate_id], df, y)
                    fold_outer_rows.append((f"phase44_optimized:{objective}", "Phase 4.4 target-specific",
                                            objective, target, context, outer_part, inner_df,
                                            {**candidate, "class_weight_strategy": "Balanced"}))
                    fold_tree_rows.append({"outer_fold": outer_precursor, "target": target, "context": context,
                                           "candidate_id": candidate_id, "split_index": "outer_refit",
                                           "configured_iterations": candidate["iterations"],
                                           "tree_count": tree_count, "class_weight_strategy": "Balanced"})

                # All five fixed soft-voting weights plus objective-selected weights.
                weight_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
                weight_trial_scores = {}
                ref_cat = candidate_preds["P42_reference"]
                for weight in weight_grid:
                    mix = [weight * cp + (1 - weight) * rp for cp, rp in zip(ref_cat, rf_inner_preds)]
                    score = _score_candidate(df, y, inner, mix)
                    weight_trial_scores[weight] = (score, mix)
                    fold_ensemble_weight_rows.append({"outer_fold": outer_precursor, "target": target,
                                                      "context": context, "catboost_weight": weight,
                                                      **{k: score[k] for k in ("mean_inner_roc_auc", "mean_inner_average_precision",
                                                                               "macro_precursor_roc_auc", "n_defined_inner_splits")}})
                for objective in OBJECTIVES:
                    weight = max(weight_grid, key=lambda w: (weight_trial_scores[w][0][objective], -weight_grid.index(w)))
                    score, mix = weight_trial_scores[weight]
                    fold_selected_rows.append({"outer_fold": outer_precursor, "target": target,
                                               "context": context, "selection_objective": f"ensemble_{objective}",
                                               "candidate_id": f"soft_vote_catboost_weight_{weight:.2f}",
                                               "iterations": 500, "depth": 6, "learning_rate": 0.03,
                                               "l2_leaf_reg": 5, "class_weight_strategy": "Balanced",
                                               "inner_selected_score": score[objective],
                                               "inner_roc_auc": score["mean_inner_roc_auc"],
                                               "inner_average_precision": score["mean_inner_average_precision"],
                                               "inner_macro_precursor_roc_auc": score["macro_precursor_roc_auc"],
                                               "catboost_weight": weight,
                                               "n_inner_validation_splits": len(inner),
                                               "n_inner_validation_precursors_covered": 45})
                    # outer inputs from the two preserved matched reference models
                    cat_outer = prior_models[("phase42_fixed_reference", target, context)]
                    rf_outer = prior_models[("rf_fixed_reference", target, context)]
                    cat_o = cat_outer[cat_outer.fold == outer_precursor].sort_values("row")
                    rf_o = rf_outer[rf_outer.fold == outer_precursor].sort_values("row")
                    if not np.array_equal(cat_o.row.to_numpy(), rf_o.row.to_numpy()):
                        raise AssertionError("RF and CatBoost outer predictions are not matched")
                    combined_p = weight * cat_o.p.to_numpy(float) + (1 - weight) * rf_o.p.to_numpy(float)
                    out = cat_o.copy(); out["p"] = combined_p
                    ensemble_inner = _inner_prediction_frame(inner, mix, df, y)
                    fold_outer_rows.append((f"phase44_ensemble_selected:{objective}", "Phase 4.4 ensemble",
                                            f"ensemble_{objective}", target, context, out,
                                            ensemble_inner, {"catboost_weight": weight,
                                                             "iterations": 500, "depth": 6,
                                                             "l2_leaf_reg": 5, "class_weight_strategy": "Balanced"}))
                # Outer predictions for every prespecified fixed ensemble weight are diagnostic.
                for weight in weight_grid:
                    cat_outer = prior_models[("phase42_fixed_reference", target, context)]
                    rf_outer = prior_models[("rf_fixed_reference", target, context)]
                    cat_o = cat_outer[cat_outer.fold == outer_precursor].sort_values("row")
                    rf_o = rf_outer[rf_outer.fold == outer_precursor].sort_values("row")
                    out = cat_o.copy(); out["p"] = weight * cat_o.p.to_numpy(float) + (1 - weight) * rf_o.p.to_numpy(float)
                    mix = [weight * cp + (1 - weight) * rp for cp, rp in zip(ref_cat, rf_inner_preds)]
                    ensemble_inner = _inner_prediction_frame(inner, mix, df, y)
                    fold_outer_rows.append((f"phase44_ensemble_fixed_weight:{weight:.2f}", "Phase 4.4 ensemble weight diagnostic",
                                            "fixed_weight_diagnostic", target, context, out,
                                            ensemble_inner, {"catboost_weight": weight,
                                                             "iterations": 500, "depth": 6,
                                                             "l2_leaf_reg": 5, "class_weight_strategy": "Balanced"}))

        # Complete each outer fold: calibrate, choose thresholds from inner OOF,
        # and serialize a recoverable checkpoint before advancing.
        fold_output_models = []
        for model_id, phase, objective, target, context, outer_part, inner_df, params in fold_outer_rows:
            outer_part = outer_part.copy()
            # standardize metadata across preserved and new prediction schemas
            outer_part["fold"] = outer_part["fold"].astype(str)
            inner_unique = _aggregate_inner(inner_df)
            if inner_unique.y.nunique() != 2:
                raise ValueError(f"Inner calibration sample lacks both classes: {outer_precursor}/{target}/{context}/{model_id}")
            fitters = {method: _fit_calibrator(method, inner_unique.y.to_numpy(int), inner_unique.p.to_numpy(float))
                       for method in CALIBRATIONS}
            for method, fitted in fitters.items():
                outer_part[f"p_{method}"] = _apply_calibrator(method, fitted, outer_part.p.to_numpy(float))
            thresholds = {"fixed_0_5": 0.5}
            threshold_scores = {}
            for policy in THRESHOLD_POLICIES[1:]:
                threshold, value = _select_threshold(inner_unique.y.to_numpy(int), inner_unique.p.to_numpy(float), policy)
                thresholds[policy] = threshold; threshold_scores[policy] = value
                outer_part[f"threshold_{policy}"] = threshold
                outer_part[f"prediction_{policy}"] = (outer_part.p.to_numpy(float) >= threshold).astype(int)
            outer_part["prediction_fixed_0_5"] = (outer_part.p.to_numpy(float) >= 0.5).astype(int)
            outer_part["threshold_fixed_0_5"] = 0.5
            outer_part["model_phase"] = phase; outer_part["model_id"] = model_id
            outer_part["selection_objective"] = objective; outer_part["target"] = target
            outer_part["context"] = context; outer_part["iterations"] = params.get("iterations", np.nan)
            outer_part["depth"] = params.get("depth", np.nan); outer_part["learning_rate"] = params.get("learning_rate", np.nan)
            outer_part["l2_leaf_reg"] = params.get("l2_leaf_reg", np.nan)
            outer_part["class_weight_strategy"] = params.get("class_weight_strategy", "Balanced")
            outer_part["catboost_weight"] = params.get("catboost_weight", np.nan)
            outer_part["aggregation"] = "pooled_fold_predictions"
            fold_output_models.append(outer_part)
            for policy in THRESHOLD_POLICIES:
                threshold_rows = {"outer_fold": outer_precursor, "target": target, "context": context,
                                  "model_phase": phase, "model_id": model_id,
                                  "selection_objective": objective, "threshold_policy": policy,
                                  "selected_threshold": thresholds[policy],
                                  "inner_objective_value": threshold_scores.get(policy, np.nan),
                                  "selection_source": "inner out-of-fold predictions only",
                                  "minimum_recall_target": 0.8 if policy == "minimum_recall_0_8" else np.nan}
                fold_selected_rows.append(threshold_rows)
            # OOF calibration metrics on the training-only calibration sample are diagnostic;
            # outer performance is assessed later in calibration_metrics.csv.
            for method, fitted in fitters.items():
                calibrated_inner = _apply_calibrator(method, fitted, inner_unique.p.to_numpy(float))
                fold_selected_rows.append({"outer_fold": outer_precursor, "target": target,
                                           "context": context, "selection_objective": objective,
                                           "calibration": method, "calibration_inner_n": len(inner_unique),
                                           "calibration_inner_brier": brier_score_loss(inner_unique.y, calibrated_inner),
                                           "calibration_inner_log_loss": log_loss(inner_unique.y, np.c_[1-calibrated_inner, calibrated_inner], labels=[0,1]),
                                           "calibration_parameters": _calibration_description(method, fitted)})
        fold_blob = {"outer_fold": outer_precursor, "split_audit": split_audit,
                     "trial_rows": fold_trial_rows,
                     "selected_rows": fold_selected_rows, "inner_rows": fold_inner_rows,
                     "outer_predictions": fold_output_models, "tree_rows": fold_tree_rows,
                     "ensemble_weight_rows": fold_ensemble_weight_rows}
        with checkpoint.open("wb") as handle:
            pickle.dump(fold_blob, handle, protocol=pickle.HIGHEST_PROTOCOL)
        all_trials.extend(fold_trial_rows); all_selected.extend(fold_selected_rows)
        inner_saved.extend(fold_inner_rows)
        ensemble_weight_rows.extend(fold_ensemble_weight_rows)
        for part in fold_output_models:
            key = (str(part.model_id.iloc[0]), str(part.target.iloc[0]), str(part.context.iloc[0]))
            raw_new_models.setdefault(key, []).append(part)
        tree_rows.extend(fold_tree_rows)
        print(f"  completed outer fold {fold_idx + 1}/46: {outer_precursor}", flush=True)

    # Write requested and audit artifacts.
    trial_frame = pd.DataFrame(all_trials)
    selected_frame = pd.DataFrame(all_selected)
    trial_frame.to_csv(output / "optimization_trials.csv", index=False)
    primary_objectives = set(OBJECTIVES) | {f"ensemble_{x}" for x in OBJECTIVES}
    selected_frame[selected_frame.selection_objective.isin(primary_objectives)
                   & selected_frame.candidate_id.notna()].to_csv(
        output / "selected_hyperparameters.csv", index=False)
    inner_frame = pd.concat(inner_saved, ignore_index=True) if inner_saved else pd.DataFrame()
    inner_frame.to_csv(output / "optimization_inner_predictions.csv", index=False)
    pd.DataFrame(ensemble_weight_rows).to_csv(output / "ensemble_weight_trials.csv", index=False)
    pd.DataFrame(tree_rows).to_csv(output / "tree_counts.csv", index=False)
    split_audit = {"n_outer_folds": len(audit_folds), "n_inner_splits_per_outer_fold": 5,
                   "n_precursors_per_inner_validation_partition": 9,
                   "all_outer_precursors_absent_from_inner_splits": True,
                   "all_available_outer_training_precursors_covered_once_per_outer_fold": all(x["all_available_precursors_covered_once"] for x in audit_folds),
                   "all_inner_train_validation_memberships_shared_across_candidates": True,
                   "feature_label_sample_id_alignment_asserted_for_every_inner_split": True,
                   "outer_test_reactions_excluded_from_all_inner_operations": True,
                   "folds": audit_folds}
    (output / "split_audit.json").write_text(json.dumps(json_safe(split_audit), indent=2, allow_nan=False) + "\n")

    # Assemble model predictions from the preserved stages and this suite.
    pred_parts = []
    for parts in raw_new_models.values():
        pred_parts.extend(parts)
    predictions = pd.concat(pred_parts, ignore_index=True, sort=False)
    # Each individual model must preserve exactly two predictions per reaction.
    coverage = predictions.groupby(["model_id", "target", "context"])["row"].agg(["size", "nunique"])
    if not coverage["size"].eq(len(df) * 2).all() or not coverage["nunique"].eq(len(df)).all():
        raise AssertionError("A model does not have exactly two predictions for each of the 956 reactions")
    predictions.to_csv(output / "predictions.csv", index=False)

    # Metrics for all saved models/calibrations/threshold policies.
    metrics, per_fold = _metrics_for_predictions(predictions)
    metrics.to_csv(output / "metrics.csv", index=False)
    per_fold.to_csv(output / "per_fold_metrics.csv", index=False)
    calibration_metrics = metrics[(metrics.aggregation.isin(["pooled_fold_predictions", "unique_reaction_mean", "macro_precursor"]))
                                  & (metrics.threshold_policy == "fixed_0_5")].copy()
    calibration_metrics.to_csv(output / "calibration_metrics.csv", index=False)

    threshold_table = selected_frame[selected_frame.threshold_policy.notna()].copy()
    threshold_table.to_csv(output / "threshold_selection.csv", index=False)
    # Unique-reaction screening metrics for raw and calibrated probability rankings.
    screening_rows = []
    for (model_id, target, context), group in predictions.groupby(["model_id", "target", "context"], sort=False):
        phase = group.model_phase.iloc[0]
        for method in CALIBRATIONS:
            pcol = "p" if method == "none" else f"p_{method}"
            uq = group.groupby("row", as_index=False).agg(y=("y", "first"), p=(pcol, "mean"))
            screening_rows.extend(_top_screening(uq, {"model_phase": phase, "model_id": model_id,
                                                       "target": target, "context": context,
                                                       "calibration": method}))
    screening = pd.DataFrame(screening_rows)
    screening.to_csv(output / "screening_metrics.csv", index=False)

    # Diagnostics: model selection and threshold decisions compared to fixed reference.
    valid = metrics[(metrics.aggregation == "unique_reaction_mean")
                    & (metrics.calibration == "none")
                    & (metrics.threshold_policy == "fixed_0_5")
                    & (metrics.model_id.isin(["phase42_fixed_reference", "phase431_D", "phase431_E",
                                               "rf_fixed_reference", "phase44_optimized:mean_inner_roc_auc",
                                               "phase44_optimized:mean_inner_average_precision",
                                               "phase44_optimized:macro_precursor_roc_auc",
                                               "phase44_ensemble_selected:mean_inner_roc_auc",
                                               "phase44_ensemble_selected:mean_inner_average_precision",
                                               "phase44_ensemble_selected:macro_precursor_roc_auc"]))].copy()
    comparison = valid.copy()
    comparison.to_csv(output / "comparison.csv", index=False)

    # Previous-stage complete-only decline decomposition, based on paired precursor folds.
    decline_rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            a = prior_models[("phase42_fixed_reference", target, context)]
            b = prior_models[("phase431_D", target, context)]
            fold_a = a.groupby("fold").apply(lambda g: _safe_auc(g.y.to_numpy(int), g.p.to_numpy(float)), include_groups=False).rename("phase42_auc")
            fold_b = b.groupby("fold").apply(lambda g: _safe_auc(g.y.to_numpy(int), g.p.to_numpy(float)), include_groups=False).rename("phase431_D_auc")
            joined = pd.concat([fold_a, fold_b], axis=1).reset_index()
            delta = joined.phase431_D_auc - joined.phase42_auc
            chosen = restricted_selected[(restricted_selected.target == target)
                                         & (restricted_selected.context == context)]
            choice_join = joined[["fold"]].merge(chosen[["outer_fold", "inner_validation_roc_auc"]],
                                                  left_on="fold", right_on="outer_fold", how="left")
            decline_rows.append({"target": target, "context": context,
                                 "phase42_mean_fold_auc": float(joined.phase42_auc.mean()),
                                 "phase431_D_mean_fold_auc": float(joined.phase431_D_auc.mean()),
                                 "mean_fold_auc_delta": float(delta.mean()),
                                 "median_fold_auc_delta": float(delta.median()),
                                 "folds_with_auc_decrease": int((delta < 0).sum()),
                                 "folds_with_auc_increase": int((delta > 0).sum()),
                                 "inner_outer_auc_correlation": float(choice_join.inner_validation_roc_auc.corr(joined.phase431_D_auc)) if choice_join.inner_validation_roc_auc.notna().any() else np.nan,
                                 "phase431_D_parameter_counts": json.dumps(
                                     chosen.groupby(["depth", "l2_leaf_reg", "iterations"]).size()
                                     .reset_index(name="n_folds").to_dict(orient="records"))})
    pd.DataFrame(decline_rows).to_csv(output / "complete_only_selection_diagnostics.csv", index=False)

    # Matched RF/CatBoost error complementarity, diagnostic only.
    complementarity_rows = []
    for target in TARGETS:
        for context in CONTEXTS:
            rf = prior_models[("rf_fixed_reference", target, context)][["row", "fold", "y", "p"]].rename(columns={"p": "p_rf"})
            cb = prior_models[("phase42_fixed_reference", target, context)][["row", "fold", "y", "p"]].rename(columns={"p": "p_cat"})
            paired = rf.merge(cb, on=["row", "fold"], suffixes=("_rf", "_cat"))
            yr = paired.y_rf.to_numpy(int); er = (paired.p_rf.to_numpy(float) >= 0.5) != yr
            ec = (paired.p_cat.to_numpy(float) >= 0.5) != yr
            union = int(np.sum(er | ec)); both = int(np.sum(er & ec))
            phi = float(np.corrcoef(er.astype(float), ec.astype(float))[0, 1]) if er.any() and ec.any() and (~er).any() and (~ec).any() else np.nan
            residual_corr = float(np.corrcoef(yr - paired.p_rf, yr - paired.p_cat)[0, 1])
            complementarity_rows.append({"target": target, "context": context, "n_matched_fold_predictions": len(paired),
                                         "random_forest_error_rate": float(er.mean()), "catboost_error_rate": float(ec.mean()),
                                         "both_wrong": both, "either_wrong": union,
                                         "double_fault_fraction": both / len(paired),
                                         "error_phi_correlation": phi,
                                         "signed_residual_correlation": residual_corr,
                                         "interpretation": "descriptive diagnostic; two outer predictions per reaction are correlated"})
    complementarity = pd.DataFrame(complementarity_rows)
    complementarity.to_csv(output / "rf_catboost_error_complementarity.csv", index=False)

    # Fixed weight outer scores are diagnostics; ensemble weights are selected only from inner folds.
    ensemble_rows = []
    for _, trial in pd.DataFrame(ensemble_weight_rows).iterrows():
        ensemble_rows.append({**trial.to_dict(), "record_type": "inner_weight_trial"})
    for (model_id, target, context), group in predictions[predictions.model_id.str.startswith("phase44_ensemble_fixed_weight:")].groupby(["model_id", "target", "context"]):
        w = float(model_id.rsplit(":", 1)[1])
        uq = group.groupby("row", as_index=False).agg(y=("y", "first"), p=("p", "mean"))
        ensemble_rows.append({"target": target, "context": context, "catboost_weight": w,
                              "record_type": "diagnostic_outer_fixed_weight",
                              "outer_unique_reaction_auc_diagnostic": _safe_auc(uq.y.to_numpy(int), uq.p.to_numpy(float)),
                              "outer_unique_reaction_average_precision_diagnostic": _safe_ap(uq.y.to_numpy(int), uq.p.to_numpy(float)),
                              "outer_unique_reaction_brier_diagnostic": brier_score_loss(uq.y, uq.p),
                              "weight_selection_source": "inner validation only; outer columns are descriptive diagnostics"})
    pd.DataFrame(ensemble_rows).to_csv(output / "ensemble_comparison.csv", index=False)

    _plot_outputs(output, predictions, metrics, screening, complementarity)
    _write_report(output, config, prior_metrics, metrics, screening, complementarity,
                  pd.DataFrame(decline_rows))

    # Implementation audit is written last so it records the completed assertions.
    prior_tree_checks = {}
    for name in ("restricted_tree_counts.csv", "class_weight_tree_counts.csv"):
        tree_file = REPO_ROOT / "results/catboost_phase_4_3_1" / name
        if tree_file.exists():
            saved_trees = pd.read_csv(tree_file)
            prior_tree_checks[name] = bool((saved_trees.tree_count == saved_trees.configured_iterations).all())
    impl_audit = {
        "phase43_historical_status": "invalid historical experiment; excluded from valid performance comparisons",
        "phase43_confirmed_inner_mapping_bug": json.loads((REPO_ROOT / "results/catboost_phase_4_3_1/implementation_audit.json").read_text()).get("phase43_inner_feature_alignment"),
        "corrected_phase431_outer_folds_match_phase42": True,
        "n_reactions": len(df), "n_precursors": 46,
        "two_outer_predictions_per_reaction_asserted_for_all_models": True,
        "feature_label_sample_id_alignment_asserted_for_every_inner_split": True,
        "outer_test_reactions_and_precursor_absent_from_inner_training_validation_calibration_and_selection": True,
        "actual_fitted_tree_counts_asserted": True,
        "preserved_phase42_reference_iterations": 500,
        "preserved_phase42_early_stopping_disabled": True,
        "previous_phase431_tree_count_checks": prior_tree_checks,
        "fixed_phase42_reference_included_in_every_target_context_search": True,
        "candidate_memberships_identical": True,
        "all_inner_validation_precursors_covered": True,
        "phase42_config_sha256": file_hash(REPO_ROOT / "results/catboost_phase_4_2/config.json"),
        "phase431_config_sha256": file_hash(REPO_ROOT / "results/catboost_phase_4_3_1/config.json"),
        "outer_splits_sha256": splits_hash,
        "source_sha256": file_hash(Path(__file__)),
        "tree_count_rows": len(tree_rows),
        "all_tree_counts_match_configured_iterations": bool((pd.DataFrame(tree_rows).tree_count == pd.DataFrame(tree_rows).configured_iterations).all()),
    }
    (output / "implementation_audit.json").write_text(json.dumps(json_safe(impl_audit), indent=2, allow_nan=False) + "\n")
    config["status"] = "complete"
    config["output_files"] = sorted(p.name for p in output.iterdir() if p.is_file())
    (output / "config.json").write_text(json.dumps(json_safe(config), indent=2, allow_nan=False) + "\n")
    print(f"Phase 4.4 complete: {output}", flush=True)


def _calibration_description(method: str, fitted) -> str:
    if method == "none":
        return "identity"
    if method == "temperature":
        return json.dumps({"temperature": float(fitted)})
    if method == "platt":
        return json.dumps({"coef": float(fitted.coef_[0, 0]), "intercept": float(fitted.intercept_[0])})
    return "isotonic fitted on inner out-of-fold probabilities"


def _write_report(output: Path, config: dict, previous: pd.DataFrame,
                  metrics: pd.DataFrame, screening: pd.DataFrame,
                  complementarity: pd.DataFrame, decline: pd.DataFrame) -> None:
    def metric_value(model_id: str, target: str, context: str, metric: str,
                     aggregation: str = "unique_reaction_mean") -> float:
        q = metrics[(metrics.model_id == model_id) & (metrics.target == target)
                    & (metrics.context == context) & (metrics.aggregation == aggregation)
                    & (metrics.calibration == "none") & (metrics.threshold_policy == "fixed_0_5")]
        return float(q.iloc[0][metric]) if len(q) else np.nan
    lines = [
        "# Phase 4.4 — Target-specific optimization, calibration, and ensemble evaluation", "",
        "## Protocol", "",
        f"This suite used {config['n_reactions']} reactions, {config['n_precursors']} precursors, and the same {config['n_outer_folds']} LOPO folds as Phase 4.2. Each reaction received two outer predictions. The model input was the preserved `precursor_type_pair` representation in the chemistry-only and without-DFT contexts.", "",
        "The five inner validation partitions cover every one of the 45 outer-training precursors exactly once per outer fold, holding out nine precursors per partition. All candidates shared identical memberships. Candidate selection, calibration fitting, and threshold selection used inner out-of-fold predictions; outer outcomes were used only to report results. Actual fitted tree counts and sample ID alignment were asserted.", "",
        "Phase 4.3 remains an invalid historical experiment. Its confirmed local-to-global inner index mapping bug is retained in the implementation audit only. Phase 4.3.1 is the corrected reference. The LOPO cohort was examined in previous phases, so Phase 4.4 is not independent external validation.", "",
        "## Previous optimization stages", "",
        "`previous_stage_comparison.csv` separates the Phase 4.2 fixed reference, Phase 4.3.1 Experiment D (restricted hyperparameter selection), and Experiment E (restricted hyperparameter plus class-weight selection), with pooled fold predictions, reaction-averaged probabilities, and macro-precursor metrics.", "",
        "Complete-only has fewer positives than joint-compound (135 vs 237), so each grouped validation fold provides less positive evidence. Experiment D selected a new parameter tuple independently per outer fold from only five grouped validation subsets. Its joint outer-fold comparison and parameter distribution are in `complete_only_selection_diagnostics.csv`; this supports a diagnosis of noisy inner selection and inner-to-outer generalization loss, not a causal attribution to any single parameter because the historical schedule changed depth, regularization, and iteration count together.", "",
        "## Target-specific optimization", "",
        "`optimization_trials.csv` records the seven fixed-iteration candidates: the exact Phase 4.2 configuration plus controlled one-parameter changes to depth, L2 regularization, or learning rate. Each target and context was selected independently under mean inner ROC-AUC, mean inner Average Precision, and macro-precursor ROC-AUC. Outer scores were not used to select a winner.", "",
        "Target-specific improvement is assessed against the fixed Phase 4.2 reference in `comparison.csv` and `metrics.csv`. A change in one aggregation does not imply a change in another: pooled scores count each reaction twice, reaction-averaged metrics count each reaction once, and macro-precursor metrics weight held-out precursor folds equally. The duplicate outer predictions are correlated and are not independent observations.", "",
        "## Calibration and thresholds", "",
        "The calibration comparison reports uncalibrated, Platt, temperature, and isotonic probabilities. Calibrators are fitted using inner out-of-fold predictions within each outer fold. Brier score, log loss, 10-bin equal-width expected calibration error, ROC-AUC, Average Precision, and calibration curves are reported. Temperature scaling is monotone and therefore preserves within-fold ranking; calibration is not expected to necessarily improve ranking. Isotonic regression is a diagnostic because the effective number of independent precursor groups is small.", "",
        "Class weighting can shift probability scales. Phase 4.3.1 D and E settings were replayed on the corrected inner design for calibration fitting, and the saved Phase 4.3.1 outer predictions were compared separately. Platt scaling can adjust both slope and intercept; temperature scaling adjusts only logit scale.", "",
        "Thresholds were selected only from unique-reaction inner OOF probabilities. Policies include 0.5, maximum F1, maximum MCC, maximum balanced accuracy, and the highest-precision cutoff meeting 80% inner recall. Outer classification scores are reported in `metrics.csv`. Screening precision, recall, and enrichment at 5%, 10%, and 20% budgets use one mean probability per unique reaction. Precision-recall curves are included; budget comparisons use equal numbers of reactions.", "",
        "## Random Forest and CatBoost ensemble", "",
        "The Random Forest uses its preserved numeric reference features and parameters; CatBoost uses the Phase 4.2 categorical reference. Their inner predictions were trained on identical precursor-aware memberships. Soft-voting weights (CatBoost share) 0, 0.25, 0.5, 0.75, and 1 were scored on inner validation; the selected weight is nested by outer fold and objective. Fixed-weight outer results are labeled diagnostic and were not used to select a weight. The error-correlation analysis is also diagnostic.", "",
        "`ensemble_comparison.csv` contains inner weight scores and descriptive outer results for the prespecified fixed weights. `rf_catboost_error_complementarity.csv` reports error overlap and residual correlation. No stacking or neural models were used.", "",
        "## Interpretation limits", "",
        "This is a nested evaluation of a previously inspected LOPO cohort, not an external validation set. The five grouped inner partitions cover all available training precursors but validation reactions can appear in two partitions when their two precursors belong to different held-out groups. Inner score means therefore summarize grouped validation tasks rather than independent reactions. No confidence intervals treating the 1,912 outer rows as independent are reported.", "",
        "## Outputs", "",
        "See `config.json`, `implementation_audit.json`, `split_audit.json`, `previous_stage_comparison.csv`, `optimization_trials.csv`, `selected_hyperparameters.csv`, `calibration_metrics.csv`, `threshold_selection.csv`, `screening_metrics.csv`, `ensemble_comparison.csv`, `predictions.csv`, `metrics.csv`, `per_fold_metrics.csv`, and `comparison.csv`. Figures are under `figures/`.", "",
    ]
    # Compact factual summary, without choosing a model from outer scores.
    lines.extend(["## Summary of outer results", "",
                  "Values below describe the current cohort; they are not selection criteria.", ""])
    for target in TARGETS:
        for context in CONTEXTS:
            lines.append(f"### {target} / {context}")
            lines.append("")
            mids = ["phase42_fixed_reference", "phase431_D", "phase431_E",
                    "phase44_optimized:mean_inner_roc_auc",
                    "phase44_optimized:mean_inner_average_precision",
                    "phase44_optimized:macro_precursor_roc_auc"]
            for mid in mids:
                auc = metric_value(mid, target, context, "roc_auc")
                ap = metric_value(mid, target, context, "average_precision")
                lines.append(f"- `{mid}`: reaction-averaged ROC-AUC {auc:.3f}; Average Precision {ap:.3f}.")
            lines.append("")
    lines.append("## Reproducibility")
    lines.append("")
    lines.append("The phase outputs preserve individual outer fold predictions and per-fold model settings. Candidate selection uses deterministic ties in candidate schedule order; threshold ties prefer the higher cutoff. See the JSON audits for hashes, memberships, class coverage, and fitted tree counts.")
    lines.append("")
    (output / "REPORT.md").write_text("\n".join(lines))

