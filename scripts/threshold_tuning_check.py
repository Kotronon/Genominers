"""Compare fixed and fold-tuned probability thresholds without class weighting.

Usage:
    /opt/anaconda3/bin/python scripts/threshold_tuning_check.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.data import load_dataset  
from genominers.features import build_features, feature_sets  
from genominers.splits import leave_one_precursor_out  


def best_threshold_on_train(X_tr: pd.DataFrame, y_tr: pd.Series) -> float:
    """Find threshold maximizing balanced_accuracy via inner CV on train fold only."""
    oof_probs = np.zeros(len(y_tr))
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    for itr, iva in inner_cv.split(X_tr, y_tr):
        rf = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight=None, random_state=0, n_jobs=-1
        )
        rf.fit(X_tr.iloc[itr], y_tr.iloc[itr])
        oof_probs[iva] = rf.predict_proba(X_tr.iloc[iva])[:, 1]

    thresholds = np.linspace(0.10, 0.60, 51)
    scores = [balanced_accuracy_score(y_tr, (oof_probs >= t).astype(int)) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def eval_threshold_strategy(
    X: pd.DataFrame, y: pd.Series, splits: list, mode: str, fixed_t: float = 0.5
) -> dict:
    y_true_all, y_prob_all, y_pred_all, chosen_ts = [], [], [], []

    for _, tr, te in splits:
        cw = "balanced" if mode == "balanced_0.5" else None
        rf = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight=cw, random_state=0, n_jobs=-1
        )
        rf.fit(X.iloc[tr], y.iloc[tr])
        probs = rf.predict_proba(X.iloc[te])[:, 1]

        if mode == "auto_train_tuned":
            t = best_threshold_on_train(X.iloc[tr], y.iloc[tr])
        else:
            t = fixed_t

        chosen_ts.append(t)
        y_true_all.append(y.iloc[te].to_numpy())
        y_prob_all.append(probs)
        y_pred_all.append((probs >= t).astype(int))

    yt = np.concatenate(y_true_all)
    yp = np.concatenate(y_prob_all)
    yhat = np.concatenate(y_pred_all)

    return {
        "threshold": f"{np.mean(chosen_ts):.2f} (auto)" if mode == "auto_train_tuned" else f"{fixed_t:.2f}",
        "roc_auc": round(float(roc_auc_score(yt, yp)), 3),
        "balanced_acc": round(float(balanced_accuracy_score(yt, yhat)), 3),
        "recall_pos": round(float(recall_score(yt, yhat, zero_division=0)), 3),
        "precision_pos": round(float(precision_score(yt, yhat, zero_division=0)), 3),
        "f1_pos": round(float(f1_score(yt, yhat, zero_division=0)), 3),
    }


def main() -> None:
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)

    for target in ["joint_compound", "complete_only"]:
        print(f"\n==================== TARGET: {target} ====================")
        df = load_dataset(target=target)
        X = build_features(df)
        y = df["y"]
        splits = list(leave_one_precursor_out(df))
        cols = feature_sets(X)["energy + conditions + chemistry"]

        rows = {
            "1. Unweighted (default p >= 0.50)": eval_threshold_strategy(X[cols], y, splits, "fixed", 0.50),
            "2. Unweighted (p >= 0.30)": eval_threshold_strategy(X[cols], y, splits, "fixed", 0.30),
            "3. Unweighted (p >= 0.25)": eval_threshold_strategy(X[cols], y, splits, "fixed", 0.25),
            "4. Unweighted (p >= 0.20)": eval_threshold_strategy(X[cols], y, splits, "fixed", 0.20),
            "5. Unweighted (p >= 0.15)": eval_threshold_strategy(X[cols], y, splits, "fixed", 0.15),
            "6. Unweighted (auto-tuned on train)": eval_threshold_strategy(X[cols], y, splits, "auto_train_tuned"),
            "7. class_weight='balanced' (p >= 0.50)": eval_threshold_strategy(X[cols], y, splits, "balanced_0.5", 0.50),
        }
        res_df = pd.DataFrame.from_dict(rows, orient="index")
        print(res_df.to_string())
        res_df.to_csv(out_dir / f"{target}_threshold_comparison.csv")


if __name__ == "__main__":
    main()