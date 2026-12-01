"""Smoke test of the whole pipeline: data -> features -> split -> evaluation.

Runs the baselines with leave one precursor out, for both target
versions (joint compound, and the stricter complete reaction only), plus one example model
(random forest on all inputs) to show how a model plugs in. The real model
work (CatBoost, comparing inputs) starts in the week of 8 December.

Usage:
    python scripts/download_data.py      # once
    python scripts/run_baselines.py
"""
from pathlib import Path
import sys

from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.data import load_dataset  # noqa: E402
from genominers.evaluate import (always_no, evaluate,  # noqa: E402
                                 logistic_on_one_feature, summarise)
from genominers.features import build_features, feature_sets  # noqa: E402
from genominers.splits import leave_one_precursor_out  # noqa: E402


def main() -> None:
    for target in ["joint_compound", "complete_only"]:
        run(target)


def run(target: str) -> None:
    print(f"\n=== Target: {target} ===")
    df = load_dataset(target=target)
    X = build_features(df)
    y = df["y"]
    all_inputs = feature_sets(X)["energy + conditions + chemistry"]

    runs = {
        "always no": (always_no, ["reaction_energy_ev_atom"]),
        "reaction energy only": (logistic_on_one_feature, ["reaction_energy_ev_atom"]),
        "temperature only": (logistic_on_one_feature, ["temperature_c"]),
        "example: random forest, all inputs": (
            lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                           class_weight="balanced", random_state=0),
            all_inputs),
    }
    results = {}
    for name, (make_model, cols) in runs.items():
        results[name] = evaluate(make_model, X[cols], y, leave_one_precursor_out(df))
    print("Leave one precursor out (46 folds); pooled metrics and per-fold spread:")
    print(summarise(results).to_string())


if __name__ == "__main__":
    main()
