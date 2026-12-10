"""LOPO evaluation with explicit undefined metrics and both OOF aggregations."""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .splits import Split

METRIC_NAMES = ("roc_auc", "balanced_accuracy", "average_precision", "precision", "recall", "f1")


def _metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    """Use NaN for undefined denominators; AUC, AP and BA require both classes.

    AP on an all-positive fold is formally 1, but is uninformative for ranking;
    it is intentionally marked undefined under this two-class reporting policy.
    """
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Expected nonempty, equally sized one-dimensional labels and probabilities")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1]")
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    n_pos, n_neg = tp + fn, tn + fp
    both = n_pos > 0 and n_neg > 0
    result = {
        "n_samples": len(y), "n_pos": n_pos, "n_neg": n_neg,
        "roc_auc": float(roc_auc_score(y, p)) if both else np.nan,
        "balanced_accuracy": 0.5 * (tp / n_pos + tn / n_neg) if both else np.nan,
        "average_precision": float(average_precision_score(y, p)) if both else np.nan,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / n_pos if n_pos else np.nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    result["undefined_metrics"] = ",".join(name for name in METRIC_NAMES if np.isnan(result[name]))
    return result


def average_oof_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Average probabilities before thresholding, keeping one row per reaction."""
    if predictions.groupby("row")["y"].nunique().gt(1).any():
        raise ValueError("Inconsistent labels for the same reaction")
    aggregations = {"y": ("y", "first"), "p": ("p", "mean"), "n_predictions": ("p", "size")}
    for col in ("sample_id", "precursor_a", "precursor_b"):
        if col in predictions:
            if predictions.groupby("row")[col].nunique().gt(1).any():
                raise ValueError(f"Inconsistent {col} for the same reaction")
            aggregations[col] = (col, "first")
    aggregations["held_out_precursor_ids"] = ("fold", lambda values: "|".join(sorted(values)))
    return predictions.groupby("row", as_index=False).agg(**aggregations)


def fold_summary(per_fold: pd.DataFrame) -> dict:
    """Summarize each metric over its defined folds, retaining valid counts."""
    result = {}
    for metric in METRIC_NAMES:
        values = per_fold[metric].dropna()
        for suffix, value in (("median", values.median()), ("q25", values.quantile(0.25)),
                              ("q75", values.quantile(0.75)),
                              ("iqr", values.quantile(0.75) - values.quantile(0.25))):
            result[f"{metric}_fold_{suffix}"] = value
        result[f"{metric}_fold_n_defined"] = len(values)
        result[f"{metric}_fold_n_undefined"] = len(per_fold) - len(values)
    return result


def evaluate(make_model: Callable[[], object], X: pd.DataFrame, y: pd.Series | np.ndarray,
             splits: Iterable[Split], fit_kwargs: dict | None = None, *,
             sample_metadata: pd.DataFrame | None = None, threshold: float = 0.5) -> dict:
    """Fit fresh models on positional splits; preserve fold and averaged OOF rows.

    `pooled` retains the historical fold-prediction interpretation. Metadata is
    copied only to outputs and never passed to the estimator.
    """
    y = np.asarray(y)
    if len(X) != len(y) or (sample_metadata is not None and len(sample_metadata) != len(y)):
        raise ValueError("Features, labels and metadata must have matching lengths")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    _metrics(y, np.zeros(len(y)), threshold)
    preds, folds = [], []
    for name, tr, te in splits:
        tr, te = np.asarray(tr), np.asarray(te)
        if not len(tr) or not len(te) or np.intersect1d(tr, te).size:
            raise ValueError(f"Empty or overlapping train/test fold: {name}")
        if len(np.unique(tr)) != len(tr) or len(np.unique(te)) != len(te):
            raise ValueError(f"Duplicate indices in fold: {name}")
        if min(tr.min(), te.min()) < 0 or max(tr.max(), te.max()) >= len(y):
            raise ValueError(f"Out-of-range index in fold: {name}")
        model = make_model()
        model.fit(X.iloc[tr], y[tr], **(fit_kwargs or {}))
        probabilities = model.predict_proba(X.iloc[te])
        positive = np.flatnonzero(np.asarray(model.classes_) == 1)
        p = probabilities[:, positive[0]] if len(positive) else np.zeros(len(te))
        fold_predictions = pd.DataFrame({"fold": name, "held_out_precursor_id": name,
                                         "row": te, "y": y[te], "p": p,
                                         "prediction": (p >= threshold).astype(int)})
        if sample_metadata is not None:
            for col in ("sample_id", "precursor_a", "precursor_b"):
                fold_predictions[col] = sample_metadata.iloc[te][col].to_numpy()
        preds.append(fold_predictions)
        folds.append({"fold": name, "held_out_precursor_id": name, "n_train": len(tr),
                      "n_train_pos": int(y[tr].sum()), "n_train_neg": int(len(tr) - y[tr].sum()),
                      "n_test": len(te), **_metrics(y[te], p, threshold)})
    if not preds:
        raise ValueError("No evaluation folds provided")
    predictions = pd.concat(preds, ignore_index=True)
    unique = average_oof_predictions(predictions)
    unique["prediction"] = (unique["p"] >= threshold).astype(int)
    per_fold = pd.DataFrame(folds)
    return {"pooled": _metrics(predictions.y.to_numpy(), predictions.p.to_numpy(), threshold),
            "unique_reaction": _metrics(unique.y.to_numpy(), unique.p.to_numpy(), threshold),
            "per_fold": per_fold, "fold_summary": fold_summary(per_fold),
            "predictions": predictions, "unique_predictions": unique}


def summarise(results: dict[str, dict]) -> pd.DataFrame:
    """Keep the original compact console summary for existing callers."""
    return pd.DataFrame([{"model": name, **r["pooled"], **r["fold_summary"]}
                         for name, r in results.items()]).set_index("model").round(3)


def always_no() -> DummyClassifier:
    """Predict no reaction for every sample."""
    return DummyClassifier(strategy="constant", constant=0)


def logistic_on_one_feature() -> object:
    """Preserved baseline: train-fold scaling and balanced logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
