"""Step 4: one evaluation function for every model, plus the baselines.

Every model goes through evaluate(): it is trained once per fold on the
training reactions and predicts the held-out ones. We report

  roc_auc             how well reacting pairs are ranked above
                      non-reacting ones (0.5 = guessing, 1 = perfect)
  balanced_accuracy   mean of the hit rate on "yes" and on "no"
                      (0.5 for always "no"), threshold 0.5

both pooled over all test predictions and per fold (median and the
spread across folds, as promised at the kick-off: "report the spread
across precursors, not just a mean").

A model is passed as a function that returns a fresh, untrained model with
fit(X, y) and predict_proba(X), e.g.
    lambda: RandomForestClassifier(class_weight="balanced")
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .splits import Split


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Both metrics need "yes" and "no" cases; a fold with only one class
    (e.g. a precursor that never reacts completely) gets NaN and is skipped
    in the per-fold median."""
    if len(np.unique(y)) < 2:
        return {"roc_auc": np.nan, "balanced_accuracy": np.nan}
    return {"roc_auc": roc_auc_score(y, p),
            "balanced_accuracy": balanced_accuracy_score(y, p >= 0.5)}


def evaluate(make_model: Callable[[], object], X: pd.DataFrame, y: pd.Series | np.ndarray,
             splits: Iterable[Split], fit_kwargs: dict | None = None) -> dict:
    """Train and test one model on every fold.

    Returns a dict with
      pooled       metrics over all test predictions
      per_fold     DataFrame with one row per fold (name, n_test, n_pos, metrics)
      predictions  DataFrame (fold, row, y, p) for failure analysis
    """
    y = np.asarray(y)
    fit_kwargs = fit_kwargs or {}
    preds, folds = [], []
    for name, tr, te in splits:
        model = make_model()
        model.fit(X.iloc[tr], y[tr], **fit_kwargs)
        p = model.predict_proba(X.iloc[te])[:, 1]
        preds.append(pd.DataFrame({"fold": name, "row": te, "y": y[te], "p": p}))
        folds.append({"fold": name, "n_test": len(te), "n_pos": int(y[te].sum()),
                      **_metrics(y[te], p)})
    predictions = pd.concat(preds, ignore_index=True)
    return {
        "pooled": _metrics(predictions["y"].to_numpy(), predictions["p"].to_numpy()),
        "per_fold": pd.DataFrame(folds),
        "predictions": predictions,
    }


def summarise(results: dict[str, dict]) -> pd.DataFrame:
    """Table with one row per model: pooled metrics and per-fold spread."""
    rows = []
    for name, r in results.items():
        pf = r["per_fold"]
        rows.append({
            "model": name,
            "roc_auc": r["pooled"]["roc_auc"],
            "balanced_accuracy": r["pooled"]["balanced_accuracy"],
            "roc_auc_fold_median": pf["roc_auc"].median(),
            "roc_auc_fold_iqr": pf["roc_auc"].quantile(0.75) - pf["roc_auc"].quantile(0.25),
            "folds_skipped": int(pf["roc_auc"].isna().sum()),
        })
    return pd.DataFrame(rows).set_index("model").round(3)


# --- baselines -------------------------------------------------------------

def always_no() -> DummyClassifier:
    """Predicts "no reaction" for every pair (75% accuracy, but useless)."""
    return DummyClassifier(strategy="constant", constant=0)


def logistic_on_one_feature() -> object:
    """Balanced logistic regression; use it on one column such as the
    reaction energy ("thermodynamics alone") or the temperature."""
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))
