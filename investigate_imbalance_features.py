"""Class imbalance and feature investigation on leave-one-precursor-out CV.

Usage:
    /opt/anaconda3/bin/python scripts/investigate_imbalance_features.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.data import load_dataset  # noqa: E402
from genominers.evaluate import evaluate, summarise  # noqa: E402
from genominers.features import build_features, feature_sets  # noqa: E402
from genominers.splits import leave_one_precursor_out  # noqa: E402


class ResampledRF(BaseEstimator, ClassifierMixin):
    """Random Forest with random over- or undersampling inside each fold."""

    def __init__(self, mode: str = "oversample", seed: int = 0):
        self.mode = mode
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        y_arr = np.asarray(y)
        idx_pos = np.where(y_arr == 1)[0]
        idx_neg = np.where(y_arr == 0)[0]

        if self.mode == "oversample":
            extra = rng.choice(idx_pos, size=len(idx_neg) - len(idx_pos), replace=True)
            keep = np.concatenate([idx_neg, idx_pos, extra])
        elif self.mode == "undersample":
            sub = rng.choice(idx_neg, size=len(idx_pos), replace=False)
            keep = np.concatenate([sub, idx_pos])
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        rng.shuffle(keep)
        self.rf_ = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight=None,
            random_state=self.seed,
            n_jobs=-1,
        )
        self.rf_.fit(X.iloc[keep], y_arr[keep])
        return self

    def predict_proba(self, X):
        return self.rf_.predict_proba(X)


def make_rf(class_weight):
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight=class_weight,
        random_state=0,
        n_jobs=-1,
    )


def run_for_target(target: str) -> None:
    print(f"\n==================== TARGET: {target} ====================")
    df = load_dataset(target=target)
    X = build_features(df)
    y = df["y"]
    splits = list(leave_one_precursor_out(df))

    n_pos = int(y.sum())
    print(f"Samples: {len(y)} | Positive (y=1): {n_pos} ({100 * n_pos / len(y):.1f}%)")

    fsets = feature_sets(X)
    all_cols = fsets["energy + conditions + chemistry"]
    num_cols = [c for c in all_cols if pd.api.types.is_numeric_dtype(X[c])]

    # 1) Class imbalance comparison
    imbalance_runs = {
        "RF: no balancing (class_weight=None)": (lambda: make_rf(None), all_cols),
        "RF: class_weight='balanced'": (lambda: make_rf("balanced"), all_cols),
        "RF: class_weight='balanced_subsample'": (
            lambda: make_rf("balanced_subsample"),
            all_cols,
        ),
        "RF: train random oversampling": (
            lambda: ResampledRF("oversample", seed=0),
            all_cols,
        ),
        "RF: train random undersampling": (
            lambda: ResampledRF("undersample", seed=0),
            all_cols,
        ),
    }
    imb_results = {
        name: evaluate(fn, X[cols], y, splits)
        for name, (fn, cols) in imbalance_runs.items()
    }
    print("\n--- 1. Class Imbalance Comparison ---")
    print(summarise(imb_results).to_string())

    # 2) Redundant numeric feature pairs (Spearman |r| >= 0.85)
    corr = X[num_cols].corr(method="spearman").abs()
    high_pairs = []
    for i, c1 in enumerate(num_cols):
        for c2 in num_cols[i + 1 :]:
            val = corr.loc[c1, c2]
            if val >= 0.85:
                high_pairs.append((c1, c2, round(float(val), 3)))
    high_pairs.sort(key=lambda t: t[2], reverse=True)
    print("\n--- 2a. Highly Correlated Feature Pairs (Spearman |r| >= 0.85) ---")
    if high_pairs:
        for c1, c2, r in high_pairs:
            print(f"  {c1:28s} <-> {c2:28s} |r| = {r:.3f}")
    else:
        print("  None >= 0.85")

    # 2b) Validation permutation importance (ROC-AUC drop) across folds
    imp_rows = []
    for _, tr, te in splits:
        if len(np.unique(y.iloc[te])) < 2:
            continue
        model = make_rf("balanced")
        model.fit(X[num_cols].iloc[tr], y.iloc[tr])
        pi = permutation_importance(
            model,
            X[num_cols].iloc[te],
            y.iloc[te],
            scoring=lambda est, Xv, yv: roc_auc_score(yv, est.predict_proba(Xv)[:, 1]),
            n_repeats=5,
            random_state=0,
        )
        imp_rows.append(pd.Series(pi.importances_mean, index=num_cols))

    imp_df = pd.DataFrame(imp_rows)
    ranking = imp_df.mean().sort_values(ascending=False)
    print("\n--- 2b. Mean Validation Permutation Importance (ROC-AUC drop) ---")
    print(ranking.round(4).to_string())

    # 2c) Feature subsets & pruning test
    top_half = list(ranking.index[: max(3, len(ranking) // 2)])
    positive_only = [c for c, v in ranking.items() if v > 0]
    subset_runs = {
        "all numeric inputs": num_cols,
        "positive perm-importance only": positive_only or top_half,
        "top 50% features": top_half,
    }
    for group_name, cols in fsets.items():
        g_num = [c for c in cols if pd.api.types.is_numeric_dtype(X[c])]
        if g_num:
            subset_runs[f"group: {group_name}"] = g_num

    sub_results = {
        name: evaluate(lambda: make_rf("balanced"), X[cols], y, splits)
        for name, cols in subset_runs.items()
    }
    print("\n--- 2c. Feature Set & Pruning Comparison ---")
    print(summarise(sub_results).to_string())


def main() -> None:
    for target in ["joint_compound", "complete_only"]:
        run_for_target(target)


if __name__ == "__main__":
    main()