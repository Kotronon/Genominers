"""Shared, reproducible baseline and fixed-configuration ablation runners."""
from __future__ import annotations

from datetime import datetime
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .data import DEFAULT_LEDGER, REPO_ROOT, load_dataset
from .evaluate import METRIC_NAMES, always_no, evaluate, logistic_on_one_feature
from .features import ENERGY, PRECURSOR_TABLE, ablation_feature_sets, build_features, feature_sets
from .splits import leave_one_precursor_out

TARGETS = ("joint_compound", "complete_only")
RF_PARAMETERS = {"n_estimators": 300, "min_samples_leaf": 3, "class_weight": "balanced", "random_state": 0}
EXPECTED_AUC = {"joint_compound": [0.500, 0.561, 0.693, 0.850], "complete_only": [0.500, 0.473, 0.710, 0.817]}
LABELS = {"always_no": "Always no", "energy_only": "DFT energy only", "temperature_only": "Heating temperature only",
          "random_forest_all": "Random Forest, all inputs", "conditions_only": "Conditions only",
          "chemistry_only": "Chemistry only", "energy_conditions": "Energy + conditions",
          "energy_chemistry": "Energy + chemistry", "conditions_chemistry": "Conditions + chemistry",
          "all_features": "All features", "melting_point_only": "Melting point only",
          "without_temperature": "Without heating temperature", "without_melting_point": "Without melting point",
          "without_temperature_and_melting_point": "Without temperature and melting point"}


def random_forest() -> RandomForestClassifier:
    """Keep every baseline RF setting, including sklearn defaults, unchanged."""
    return RandomForestClassifier(**RF_PARAMETERS)


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def experiment_config(kind: str, df: pd.DataFrame, X: pd.DataFrame, splits: list, runs: dict) -> dict:
    versions = {}
    for name in ("numpy", "pandas", "scikit-learn", "matplotlib", "mendeleev", "pytest"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    memberships = [{"held_out_precursor_id": name, "train_sample_ids": df.iloc[tr].sample_id.tolist(),
                    "test_sample_ids": df.iloc[te].sample_id.tolist()} for name, tr, te in splits]
    provenance = json.loads((REPO_ROOT / "scripts/docs/dft_provenance.json").read_text())
    return {"suite": kind, "created_at": datetime.now(ZoneInfo("Europe/Berlin")).isoformat(),
            "python": platform.python_version(), "dependencies": versions,
            "ledger_sha256": file_hash(DEFAULT_LEDGER), "precursor_table_sha256": file_hash(PRECURSOR_TABLE),
            "population_sha256": fingerprint(df.sample_id.tolist()), "splits_sha256": fingerprint(memberships),
            "features_sha256": fingerprint(X.to_dict(orient="list")), "n_reactions": len(df), "n_folds": len(splits),
            "n_predictions_per_reaction": 2, "threshold": 0.5, "targets": list(TARGETS),
            "sample_ids_in_order": df.sample_id.tolist(), "splits": memberships,
            "rf_parameters": random_forest().get_params(), "dft_provenance": provenance,
            "experiments": {name: {"features": cols, "estimator": type(factory()).__name__,
                                   "parameters": factory().get_params(deep=True),
                                   "benchmark_status": benchmark_status(cols, provenance)}
                            for name, (factory, cols) in runs.items()},
            "undefined_metric_policy": "NaN in CSV; AUC, AP and balanced accuracy undefined on single-class folds. Precision, recall and F1 use their explicit denominators. Fold summaries exclude only undefined metric values and report counts.",
            "aggregation": {"pooled_fold_predictions": "1912 predictions; each reaction twice, once per held-out precursor",
                            "unique_reaction_mean": "956 reactions; average the two OOF probabilities before computing metrics"},
            "source_sha256": {str(path.relative_to(REPO_ROOT)): file_hash(path)
                              for path in sorted((REPO_ROOT / "src/genominers").glob("*.py"))}}


def benchmark_status(columns: list[str], provenance: dict) -> str:
    return "provenance_limited_diagnostic" if set(ENERGY).intersection(columns) and not provenance["prospective_eligible"] else "prospective_candidate_given_planned_conditions"


def check_reproduction(target: str, name: str, result: dict, index: int) -> None:
    observed = result["pooled"]["roc_auc"]
    if round(observed, 3) != EXPECTED_AUC[target][index]:
        raise ValueError(f"Baseline drift: {target}/{name} ROC-AUC={observed}; data/labels were not adjusted")
    legacy_path = REPO_ROOT / "results/baselines/legacy_reproduction.json"
    if legacy_path.exists():
        legacy = json.loads(legacy_path.read_text())[target][name]
        for metric in (*METRIC_NAMES, "tn", "fp", "fn", "tp"):
            if not np.isclose(result["pooled"][metric], legacy[metric], atol=1e-12, rtol=0, equal_nan=True):
                raise ValueError(f"Baseline metric drift: {target}/{name}/{metric}")


def run_suite(kind: str, output: Path | None = None) -> None:
    """Run both targets on identical populations, features, seeds and LOPO folds."""
    if kind not in ("baselines", "ablation"):
        raise ValueError(kind)
    output = output or REPO_ROOT / "results" / kind
    output.mkdir(parents=True, exist_ok=True)
    df = load_dataset(verbose=False)
    X = build_features(df)
    splits = list(leave_one_precursor_out(df))
    if kind == "baselines":
        runs = {"always_no": (always_no, ENERGY), "energy_only": (logistic_on_one_feature, ENERGY),
                "temperature_only": (logistic_on_one_feature, ["temperature_c"]),
                "random_forest_all": (random_forest, feature_sets(X)["energy + conditions + chemistry"])}
    else:
        runs = {name: (random_forest, cols) for name, cols in ablation_feature_sets(X).items()}
    config = experiment_config(kind, df, X, splits, runs)
    if kind == "ablation":
        baseline_dir = REPO_ROOT / "results/baselines"
        if not (baseline_dir / "config.json").exists():
            raise ValueError("Run scripts/run_baselines.py successfully before ablations")
        baseline = json.loads((baseline_dir / "config.json").read_text())
        if not baseline.get("baseline_reproduction_passed"):
            raise ValueError("Baseline reproduction has not passed")
        for key in ("ledger_sha256", "precursor_table_sha256", "population_sha256", "splits_sha256", "features_sha256", "rf_parameters", "dependencies"):
            if config[key] != baseline[key]:
                raise ValueError(f"Ablation does not match preserved baseline: {key}")
        config["baseline_config_sha256"] = file_hash(baseline_dir / "config.json")
    metrics, per_fold, predictions, paired = [], [], [], []
    for target in TARGETS:
        labelled = load_dataset(target=target, verbose=False)
        if not labelled.sample_id.equals(df.sample_id):
            raise ValueError("Targets must use the identical sample population and order")
        target_results = {}
        for index, (name, (factory, columns)) in enumerate(runs.items()):
            print(f"{kind}: {target} / {name} ({len(columns)} features)", flush=True)
            result = evaluate(factory, X[columns], labelled.y, splits, sample_metadata=df)
            if not result["unique_predictions"].n_predictions.eq(2).all():
                raise ValueError("Each reaction must have exactly two predictions")
            if kind == "baselines":
                check_reproduction(target, name, result, index)
            elif name == "all_features":
                saved = pd.read_csv(REPO_ROOT / "results/baselines/predictions.csv")
                old = saved[(saved.target == target) & (saved.experiment == "random_forest_all") &
                            (saved.aggregation == "pooled_fold_predictions")]
                if not np.allclose(old.p, result["predictions"].p, atol=1e-15, rtol=0):
                    raise ValueError("Full-feature ablation differs from the preserved baseline")
            target_results[name] = result
            status = config["experiments"][name]["benchmark_status"]
            for aggregation, key in (("pooled_fold_predictions", "pooled"), ("unique_reaction_mean", "unique_reaction")):
                metrics.append({"target": target, "experiment": name, "aggregation": aggregation,
                                "benchmark_status": status, **result[key], **result["fold_summary"]})
            per_fold.append(result["per_fold"].assign(target=target, experiment=name, benchmark_status=status))
            for aggregation, key in (("pooled_fold_predictions", "predictions"), ("unique_reaction_mean", "unique_predictions")):
                table = result[key].copy()
                if key == "predictions":
                    table["n_predictions"] = 1
                    table["held_out_precursor_ids"] = table.fold
                predictions.append(table.assign(target=target, experiment=name, aggregation=aggregation, benchmark_status=status))
            print(f"  pooled AUC={result['pooled']['roc_auc']:.6f}; averaged OOF AUC={result['unique_reaction']['roc_auc']:.6f}", flush=True)
        if kind == "ablation":
            full = target_results["all_features"]["per_fold"].set_index("fold")
            for name, result in target_results.items():
                current = result["per_fold"].set_index("fold")
                delta = current[list(METRIC_NAMES)] - full[list(METRIC_NAMES)]
                delta.columns = [f"{name}_difference" for name in METRIC_NAMES]
                paired.append(delta.reset_index().assign(target=target, experiment=name))
    config["baseline_reproduction_passed"] = True
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    pd.concat(per_fold, ignore_index=True).to_csv(output / "per_fold_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv", index=False)
    if paired:
        pd.concat(paired, ignore_index=True).to_csv(output / "paired_fold_differences.csv", index=False)
    (output / "config.json").write_text(json.dumps(json_safe(config), indent=2, allow_nan=False) + "\n")
    from .reporting import write_report
    write_report(output)
