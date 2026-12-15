"""Class imbalance, feature pruning, and threshold tuning on leave-one-precursor-out CV.

Usage:
    /opt/anaconda3/bin/python scripts/investigate_imbalance_features.py
"""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.data import load_dataset
from genominers.evaluate import evaluate, summarise
from genominers.features import build_features, feature_sets
from genominers.splits import leave_one_precursor_out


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


def best_threshold_on_train(X_tr: pd.DataFrame, y_tr: pd.Series) -> float:
    """Learn decision threshold maximizing balanced_accuracy via inner CV on train fold."""
    oof_probs = np.zeros(len(y_tr))
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for itr, iva in inner_cv.split(X_tr, y_tr):
        rf = make_rf(None)
        rf.fit(X_tr.iloc[itr], y_tr.iloc[itr])
        oof_probs[iva] = rf.predict_proba(X_tr.iloc[iva])[:, 1]

    thresholds = np.linspace(0.10, 0.60, 51)
    scores = [balanced_accuracy_score(y_tr, (oof_probs >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def eval_with_decision_rule(
    X: pd.DataFrame, y: pd.Series, splits: list, strategy: str
) -> dict:
    """Evaluate pooled LOPO metrics for either class_weight='balanced' or inner-CV threshold."""
    y_true_all, y_prob_all, y_pred_all, chosen_ts = [], [], [], []

    for _, tr, te in splits:
        cw = "balanced" if strategy == "balanced_0.5" else None
        rf = make_rf(cw)
        rf.fit(X.iloc[tr], y.iloc[tr])
        probs = rf.predict_proba(X.iloc[te])[:, 1]

        t = best_threshold_on_train(X.iloc[tr], y.iloc[tr]) if strategy == "auto_threshold" else 0.50
        chosen_ts.append(t)
        y_true_all.append(y.iloc[te].to_numpy())
        y_prob_all.append(probs)
        y_pred_all.append((probs >= t).astype(int))

    yt = np.concatenate(y_true_all)
    yp = np.concatenate(y_prob_all)
    yhat = np.concatenate(y_pred_all)

    return {
        "n_features": X.shape[1],
        "threshold": f"{np.mean(chosen_ts):.2f} (auto)" if strategy == "auto_threshold" else "0.50",
        "roc_auc": round(float(roc_auc_score(yt, yp)), 3),
        "balanced_acc": round(float(balanced_accuracy_score(yt, yhat)), 3),
        "recall_pos": round(float(recall_score(yt, yhat, zero_division=0)), 3),
        "precision_pos": round(float(precision_score(yt, yhat, zero_division=0)), 3),
        "f1_pos": round(float(f1_score(yt, yhat, zero_division=0)), 3),
    }


def run_for_target(target: str, out_dir: Path) -> None:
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

    # 1) Class imbalance comparison (standard project evaluator)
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
    imb_summary = summarise(imb_results)
    print("\n--- 1. Class Imbalance Comparison ---")
    print(imb_summary.to_string())

    # 2a) Redundant numeric feature pairs (Spearman |r| >= 0.85)
    corr = X[num_cols].corr(method="spearman").abs()
    high_pairs = []
    exact_redundant = set()
    for i, c1 in enumerate(num_cols):
        for c2 in num_cols[i + 1 :]:
            val = corr.loc[c1, c2]
            if val >= 0.85:
                high_pairs.append((c1, c2, round(float(val), 3)))
            if val >= 0.98:
                exact_redundant.add(c2)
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
    pruned_cols = [c for c, v in ranking.items() if v > 0 and c not in exact_redundant]
    dropped_cols = [c for c in num_cols if c not in pruned_cols]
    print(f"\nPruned features kept ({len(pruned_cols)}/{len(num_cols)}): {pruned_cols}")
    print(f"Features dropped ({len(dropped_cols)}): {dropped_cols}")

    subset_runs = {
        "all numeric inputs": num_cols,
        "pruned (no redundant & PI > 0)": pruned_cols or top_half,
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
    sub_summary = summarise(sub_results)
    print("\n--- 2c. Feature Set & Pruning Comparison ---")
    print(sub_summary.to_string())

    # 3) Direct 2x2 Comparison: All vs. Pruned Features x Balanced vs. Auto-Threshold
    combined_rows = {
        "All features + class_weight='balanced' (t=0.50)": eval_with_decision_rule(
            X[num_cols], y, splits, "balanced_0.5"
        ),
        "All features + unweighted + auto-threshold": eval_with_decision_rule(
            X[num_cols], y, splits, "auto_threshold"
        ),
        "Pruned features + class_weight='balanced' (t=0.50)": eval_with_decision_rule(
            X[pruned_cols], y, splits, "balanced_0.5"
        ),
        "Pruned features + unweighted + auto-threshold": eval_with_decision_rule(
            X[pruned_cols], y, splits, "auto_threshold"
        ),
    }
    combined_df = pd.DataFrame.from_dict(combined_rows, orient="index")
    print("\n--- 3. Combined Comparison: Feature Pruning x Threshold Tuning ---")
    print(combined_df.to_string())

    # Save tables and plot for presentation
    imb_summary.to_csv(out_dir / f"{target}_imbalance.csv")
    ranking.rename("roc_auc_drop").to_csv(out_dir / f"{target}_feature_importance.csv")
    sub_summary.to_csv(out_dir / f"{target}_feature_subsets.csv")
    combined_df.to_csv(out_dir / f"{target}_pruning_and_threshold_comparison.csv")

    ax = ranking.sort_values().plot(kind="barh", figsize=(7, 6))
    ax.set_xlabel("Mean ROC-AUC drop on permutation")
    ax.set_title(f"Feature Importance ({target})")
    plt.tight_layout()
    plt.savefig(out_dir / f"{target}_feature_importance.png", dpi=200)
    plt.close()


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    for target in ["joint_compound", "complete_only"]:
        run_for_target(target, out_dir)
    print(f"\nAll CSVs and PNGs saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()