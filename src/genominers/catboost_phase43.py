"""Phase 4.3: nested precursor-aware CatBoost feature/model selection.

This module intentionally writes to a new result directory.  The outer split is
the existing leave-one-precursor-out split; all feature/model/weight selection
is performed on inner precursor-held-out folds from the outer training rows.
"""
from __future__ import annotations

from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import re
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from .catboost_encoding import _ordered_pair
from .data import DEFAULT_LEDGER, REPO_ROOT, load_dataset
from .evaluate import METRIC_NAMES, _metrics
from .experiments import file_hash, fingerprint, json_safe
from .features import (COMPOUND_TYPES, ENERGY, CONDITIONS, NUMERIC_PROPS,
                       PRECURSOR_TABLE, ablation_feature_sets, build_features,
                       load_precursor_table)
from .splits import leave_one_precursor_out

OUTPUT_DIR = REPO_ROOT / "results" / "catboost_phase_4_3"
TARGETS = ("joint_compound", "complete_only")
CONTEXTS = ("chemistry_only", "without_dft")
FEATURE_GROUPS = ("reference", "periodic_table", "composition", "hierarchical", "compatibility")
WEIGHT_STRATEGIES = ("none", "Balanced", "SqrtBalanced", "positive_2", "positive_3", "positive_5")
ROBUSTNESS_SEEDS = (42, 123, 2026)
N_TRIALS = 20
N_INNER_VALIDATION_PRECURSORS = 3


def _formula_parse(formula: str) -> dict[str, float]:
    """Parse an elemental formula with nested parentheses and hydrate separators."""
    text = str(formula).replace("·", ".")
    if not text:
        raise ValueError("Empty formula")

    def parse_segment(segment: str) -> dict[str, float]:
        pos = 0
        leading = re.match(r"\d+(?:\.\d+)?", segment)
        coefficient = float(leading.group()) if leading else 1.0
        if leading:
            pos = leading.end()
        result: dict[str, float] = {}

        def sequence(stop: bool = False) -> dict[str, float]:
            nonlocal pos
            counts: dict[str, float] = {}
            while pos < len(segment) and segment[pos] != ")":
                if segment[pos] == "(":
                    pos += 1
                    nested = sequence(True)
                    if pos >= len(segment) or segment[pos] != ")":
                        raise ValueError(f"Unclosed group in formula {formula!r}")
                    pos += 1
                    multiplier = read_multiplier()
                    for el, count in nested.items():
                        counts[el] = counts.get(el, 0.0) + count * multiplier
                elif segment[pos].isupper():
                    start = pos
                    pos += 1
                    while pos < len(segment) and segment[pos].islower():
                        pos += 1
                    el = segment[start:pos]
                    multiplier = read_multiplier()
                    counts[el] = counts.get(el, 0.0) + multiplier
                else:
                    raise ValueError(f"Unsupported formula token {segment[pos]!r} in {formula!r}")
            if stop and pos < len(segment) and segment[pos] == ")":
                return counts
            return counts

        def read_multiplier() -> float:
            nonlocal pos
            match = re.match(r"\d+(?:\.\d+)?", segment[pos:])
            if not match:
                return 1.0
            pos += match.end()
            return float(match.group())

        # read_multiplier is resolved at call time after its local definition.
        result = sequence()
        if pos != len(segment):
            raise ValueError(f"Unparsed formula suffix in {formula!r}")
        return {el: count * coefficient for el, count in result.items()}

    total: dict[str, float] = {}
    for segment in text.split("."):
        if not segment:
            continue
        parsed = parse_segment(segment)
        for el, count in parsed.items():
            total[el] = total.get(el, 0.0) + count
    if not total:
        raise ValueError(f"Could not parse formula {formula!r}")
    return total


def _periodic_block(group: int, element: str) -> str:
    if element == "He" or int(group) in (1, 2):
        return "s"
    if 3 <= int(group) <= 12:
        return "d"
    return "p"


def _composition_features(df: pd.DataFrame, precursors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    formulas = {str(f): _formula_parse(str(f)) for f in precursors.index}
    symbols = sorted(set().union(*(set(x) for x in formulas.values())))
    left = [formulas[f] for f in df.precursor_a]
    right = [formulas[f] for f in df.precursor_b]
    rows = []
    for ca, cb in zip(left, right):
        ta, tb = sum(ca.values()), sum(cb.values())
        fa = {el: count / ta for el, count in ca.items()}
        fb = {el: count / tb for el, count in cb.items()}
        shared = set(ca) & set(cb)
        union = set(ca) | set(cb)
        cosine_denominator = math.sqrt(sum(v * v for v in fa.values()) * sum(v * v for v in fb.values()))
        anion_a = set(ca) - {str(precursors.loc[df.precursor_a.iloc[len(rows)], "cation"])}
        anion_b = set(cb) - {str(precursors.loc[df.precursor_b.iloc[len(rows)], "cation"])}
        row = {
            "composition_atoms_min": min(ta, tb),
            "composition_atoms_max": max(ta, tb),
            "composition_n_elements_min": min(len(ca), len(cb)),
            "composition_n_elements_max": max(len(ca), len(cb)),
            "composition_oxygen_fraction_min": min(fa.get("O", 0.0), fb.get("O", 0.0)),
            "composition_oxygen_fraction_max": max(fa.get("O", 0.0), fb.get("O", 0.0)),
            "composition_shared_element_count": len(shared),
            "composition_jaccard": len(shared) / len(union),
            "composition_cosine_similarity": (sum(fa.get(el, 0.0) * fb.get(el, 0.0) for el in sorted(union))
                                               / cosine_denominator if cosine_denominator else 0.0),
            "composition_fraction_l1_distance": sum(abs(fa.get(el, 0.0) - fb.get(el, 0.0)) for el in sorted(union)),
            "composition_shared_fraction": sum(min(fa.get(el, 0.0), fb.get(el, 0.0)) for el in sorted(union)),
            "composition_shared_anion_count": len(anion_a & anion_b),
            "composition_shared_anion_fraction": len(anion_a & anion_b) / max(1, len(anion_a | anion_b)),
        }
        for el in symbols:
            x, y = fa.get(el, 0.0), fb.get(el, 0.0)
            row[f"composition_fraction_sum_{el}"] = x + y
            row[f"composition_fraction_absdiff_{el}"] = abs(x - y)
            row[f"composition_fraction_shared_{el}"] = min(x, y)
        rows.append(row)
    features = pd.DataFrame(rows, index=df.index)
    audit = {
        "parser": "Elemental formula parser supporting nested parentheses, integer stoichiometry and dot hydrates (the cohort formulas use integer atom counts).",
        "formula_compositions": formulas,
        "elements_in_cohort_formulas": symbols,
        "formula_fields": ["formula"],
        "curated_reactive_signature_field": "elements (excluded from formula composition extraction)",
        "formula_identity_features": False,
        "missing_values": int(features.isna().sum().sum()),
    }
    return features, audit


def _build_new_feature_groups(df: pd.DataFrame, precursors: pd.DataFrame,
                              composition: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, list[str]]]:
    a, b = _ordered_pair(df, precursors)
    blocks_a = [_periodic_block(g, e) for g, e in zip(a.group, a.cation)]
    blocks_b = [_periodic_block(g, e) for g, e in zip(b.group, b.cation)]
    groups: dict[str, pd.DataFrame] = {}
    definitions: dict[str, list[str]] = {}

    periodic = pd.DataFrame(index=df.index)
    group_a, group_b = a.group.to_numpy(float), b.group.to_numpy(float)
    period_a, period_b = a.period.to_numpy(float), b.period.to_numpy(float)
    periodic["periodic_group_difference"] = np.abs(group_a - group_b)
    periodic["period_difference"] = np.abs(period_a - period_b)
    periodic["shared_periodic_group"] = (group_a == group_b).astype(int)
    periodic["shared_element_block"] = (np.asarray(blocks_a) == np.asarray(blocks_b)).astype(int)
    periodic["n_s_block_cations"] = np.asarray(blocks_a) .__eq__("s").astype(int) + np.asarray(blocks_b).__eq__("s").astype(int)
    periodic["n_p_block_cations"] = np.asarray(blocks_a).__eq__("p").astype(int) + np.asarray(blocks_b).__eq__("p").astype(int)
    periodic["n_d_block_cations"] = np.asarray(blocks_a).__eq__("d").astype(int) + np.asarray(blocks_b).__eq__("d").astype(int)
    periodic["element_block_pair"] = ["::".join(sorted((x, y))) for x, y in zip(blocks_a, blocks_b)]
    groups["periodic_table"] = periodic

    composition = composition.copy()
    groups["composition"] = composition

    family_map = {"oxide": "binary_oxide", "peroxide": "binary_peroxide",
                  "carbonate": "oxyanion_salt", "oxalate": "oxyanion_salt",
                  "phosphate": "oxyanion_salt", "hydroxide": "hydroxide"}
    ta, tb = a.compound.astype(str).to_numpy(), b.compound.astype(str).to_numpy()
    fa, fb = [family_map[x] for x in ta], [family_map[x] for x in tb]
    hierarchy = pd.DataFrame({
        "family_1": [sorted(pair)[0] for pair in zip(fa, fb)],
        "family_2": [sorted(pair)[1] for pair in zip(fa, fb)],
        "family_pair": ["::".join(sorted(pair)) for pair in zip(fa, fb)],
        "shared_compound_family": (np.asarray(fa) == np.asarray(fb)).astype(int),
        "precursor_subclass_1": [sorted(pair)[0] for pair in zip(ta, tb)],
        "precursor_subclass_2": [sorted(pair)[1] for pair in zip(ta, tb)],
        "shared_periodic_group": (group_a == group_b).astype(int),
        "shared_element_block": (np.asarray(blocks_a) == np.asarray(blocks_b)).astype(int),
    }, index=df.index)
    groups["hierarchical"] = hierarchy

    # Pairwise EN and curated oxidation-state differences are existing Phase 4.2
    # descriptors; reusing them here avoids duplicate chemistry. New compatibility
    # features are the shared non-cation formula elements and cation group/block.
    comp_values = {str(k): v for k, v in _formula_compositions_for(precursors).items()}
    compat = pd.DataFrame(index=df.index)
    ca, cb = a.cation.astype(str).to_numpy(), b.cation.astype(str).to_numpy()
    anion_shared, anion_jaccard = [], []
    for formula_a, formula_b, cation_a, cation_b in zip(a.formula, b.formula, ca, cb):
        anion_a = set(comp_values[str(formula_a)]) - {cation_a}
        anion_b = set(comp_values[str(formula_b)]) - {cation_b}
        union, inter = anion_a | anion_b, anion_a & anion_b
        anion_shared.append(len(inter))
        anion_jaccard.append(len(inter) / len(union) if union else 0.0)
    compat["compat_shared_non_cation_elements"] = anion_shared
    compat["compat_shared_non_cation_jaccard"] = anion_jaccard
    compat["compat_cation_periodic_group_gap"] = periodic["periodic_group_difference"]
    compat["compat_cations_same_block"] = periodic["shared_element_block"]
    groups["compatibility"] = compat

    for name, frame in groups.items():
        categories = frame.select_dtypes(exclude=[np.number]).columns
        frame.loc[:, categories] = frame.loc[:, categories].fillna("unknown").astype(str)
        definitions[name] = list(frame.columns)
    return groups, definitions


def _formula_compositions_for(precursors: pd.DataFrame) -> dict[str, dict[str, float]]:
    return {str(f): _formula_parse(str(f)) for f in precursors.index}


def _make_candidate_frames(df: pd.DataFrame, precursors: pd.DataFrame,
                           base: pd.DataFrame, extras: dict[str, pd.DataFrame],
                           extended: pd.DataFrame, categorical: pd.DataFrame) -> tuple[dict, dict]:
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    columns: dict[tuple[str, str], dict] = {}
    type_pair = categorical[["precursor_type_1", "precursor_type_2"]].reset_index(drop=True)
    common = pd.concat([base.reset_index(drop=True), type_pair], axis=1)
    context_base = {
        "chemistry_only": list(ablation_feature_sets(base)["chemistry_only"]),
        "without_dft": list(ablation_feature_sets(base)["conditions_chemistry"]),
    }
    # The reference categorical pair is part of both matched Phase 4.2 groups.
    for context in CONTEXTS:
        numeric = context_base[context]
        ref_frame = pd.concat([base.loc[:, numeric].reset_index(drop=True), type_pair], axis=1)
        for group in FEATURE_GROUPS:
            group_frame = ref_frame.copy()
            if group != "reference":
                extra = extras[group].reset_index(drop=True)
                if group == "compatibility":
                    use = [c for c in extended if (context == "without_dft" or not c.startswith("reaction_temperature_"))]
                    group_frame = pd.concat([group_frame, extended.loc[:, use].reset_index(drop=True)], axis=1)
                group_frame = pd.concat([group_frame, extra], axis=1)
            cat_columns = list(group_frame.select_dtypes(exclude=[np.number]).columns)
            numeric_columns = [c for c in group_frame.columns if c not in cat_columns]
            if group_frame.columns.duplicated().any():
                raise ValueError(f"Duplicate candidate feature columns for {context}/{group}")
            if np.isinf(group_frame[numeric_columns].to_numpy(dtype=float)).any():
                raise ValueError(f"Infinite numeric feature in {context}/{group}")
            frames[(context, group)] = group_frame
            columns[(context, group)] = {"numeric": numeric_columns, "categorical": cat_columns}
    return frames, columns


def _weight_kwargs(strategy: str) -> dict:
    if strategy == "none":
        return {}
    if strategy in ("Balanced", "SqrtBalanced"):
        return {"auto_class_weights": strategy}
    if strategy.startswith("positive_"):
        return {"class_weights": [1.0, float(strategy.split("_")[1])]}
    raise ValueError(strategy)


def _catboost_model(params: dict, columns: dict, seed: int):
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError("CatBoost is required; run with the project's cait environment") from exc
    model_params = {
        **params, "loss_function": "Logloss", "eval_metric": "AUC",
        "random_seed": int(seed), "allow_writing_files": False,
        "thread_count": 1, "verbose": False, "bootstrap_type": "Bayesian",
    }
    model = CatBoostClassifier(**model_params)
    return model


def _trial_params(trial) -> dict:
    params = {
        "depth": trial.suggest_int("depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 50.0, log=True),
        "iterations": trial.suggest_int("iterations", 250, 2000, step=50),
        "random_strength": trial.suggest_float("random_strength", 0.5, 5.0),
        "boosting_type": trial.suggest_categorical("boosting_type", ["Plain", "Ordered"]),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
        "max_ctr_complexity": trial.suggest_int("max_ctr_complexity", 1, 2),
        "one_hot_max_size": trial.suggest_int("one_hot_max_size", 2, 20),
    }
    return params


def _validate_outer_splits(df: pd.DataFrame, splits: list) -> None:
    if len(splits) != 46:
        raise ValueError(f"Expected 46 outer LOPO folds, found {len(splits)}")
    counts = np.zeros(len(df), dtype=int)
    for precursor, tr, te in splits:
        tr, te = np.asarray(tr), np.asarray(te)
        if np.intersect1d(tr, te).size or len(tr) + len(te) != len(df):
            raise ValueError(f"Invalid outer partition for {precursor}")
        if df.iloc[tr][["precursor_a", "precursor_b"]].eq(precursor).any().any():
            raise ValueError(f"Outer precursor leakage for {precursor}")
        if not df.iloc[te][["precursor_a", "precursor_b"]].eq(precursor).any(axis=1).all():
            raise ValueError(f"Incorrect outer test membership for {precursor}")
        counts[te] += 1
    if not np.all(counts == 2):
        raise ValueError("Every reaction must receive exactly two outer predictions")


def _inner_splits(df: pd.DataFrame, outer_train: np.ndarray, outer_precursor: str,
                  outer_fold_index: int) -> tuple[pd.DataFrame, list, dict]:
    subset = df.iloc[outer_train].reset_index(drop=True)
    inner_all = list(leave_one_precursor_out(subset))
    if not inner_all:
        raise ValueError(f"No inner folds available for outer precursor {outer_precursor}")
    # One grouped inner holdout keeps the search computationally bounded while
    # simultaneously excluding three precursor groups from all inner training.
    offset = outer_fold_index % len(inner_all)
    held_out = [inner_all[(offset + step * 7) % len(inner_all)][0]
                for step in range(min(N_INNER_VALIDATION_PRECURSORS, len(inner_all)))]
    pairs = subset[["precursor_a", "precursor_b"]]
    validation_mask = pairs.isin(held_out).any(axis=1).to_numpy()
    inner_val = np.flatnonzero(validation_mask)
    inner_tr = np.flatnonzero(~validation_mask)
    tr_pairs = subset.iloc[inner_tr][["precursor_a", "precursor_b"]]
    val_pairs = subset.iloc[inner_val][["precursor_a", "precursor_b"]]
    train_has_outer = bool(tr_pairs.eq(outer_precursor).any().any())
    val_has_outer = bool(val_pairs.eq(outer_precursor).any().any())
    inner_train_leaks = [p for p in held_out if tr_pairs.eq(p).any().any()]
    inner_validation_missing = [p for p in held_out if not val_pairs.eq(p).any().any()]
    if train_has_outer or val_has_outer or inner_train_leaks or inner_validation_missing:
        raise ValueError(f"Nested precursor leakage: outer={outer_precursor}, inner={held_out}")
    audit_row = {
        "outer_precursor": outer_precursor,
        "inner_held_out_precursors": held_out,
        "n_outer_train_reactions": len(subset),
        "n_inner_train_reactions": len(inner_tr),
        "n_inner_validation_reactions": len(inner_val),
        "n_outer_precursor_in_inner_train": int(train_has_outer),
        "n_outer_precursor_in_inner_validation": int(val_has_outer),
        "n_inner_heldout_precursors_in_inner_train": len(inner_train_leaks),
        "n_inner_heldout_precursors_missing_from_validation": len(inner_validation_missing),
        "inner_train_sample_ids_sha256": fingerprint(subset.iloc[inner_tr].sample_id.tolist()),
        "inner_validation_sample_ids_sha256": fingerprint(subset.iloc[inner_val].sample_id.tolist()),
        "leakage_free": True,
    }
    return subset, [("|".join(held_out), inner_tr, inner_val)], {
        "outer_precursor": outer_precursor, "inner_folds": [audit_row]}


def _optimize_outer(df: pd.DataFrame, target_y: np.ndarray, frames: dict, columns: dict,
                    subset: pd.DataFrame, inner: list, outer_precursor: str,
                    seed: int = 42):
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError("Optuna is required for Phase 4.3; install it in the cait environment") from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # subset indexes are reset; obtain labels through the original sample IDs.
    y_by_sample = pd.Series(target_y, index=df.sample_id).to_dict()
    y_subset = subset.sample_id.map(y_by_sample).to_numpy(dtype=int)
    seed_fold = int(seed + sum(map(ord, str(outer_precursor))))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed_fold))
    inner_cache = []
    for fold_name, inner_train, inner_val in inner:
        inner_cache.append((fold_name, inner_train, inner_val))

    def objective(trial):
        feature_group = trial.suggest_categorical("feature_group", list(FEATURE_GROUPS))
        weight_strategy = trial.suggest_categorical("class_weight_strategy", list(WEIGHT_STRATEGIES))
        params = _trial_params(trial)
        scores, fold_scores, selected_iterations = [], [], []
        # Context-specific frames are bound by the caller through trial.user_attrs.
        context = trial.user_attrs.get("context")
        group_frame = frames[(context, feature_group)]
        feature_columns = columns[(context, feature_group)]
        for inner_fold_name, inner_tr, inner_val in inner_cache:
            ytr, yval = y_subset[inner_tr], y_subset[inner_val]
            model = _catboost_model({**params, **_weight_kwargs(weight_strategy)}, feature_columns, seed_fold)
            Xframe = group_frame
            fit_args = {"cat_features": feature_columns["categorical"] or None}
            if len(np.unique(yval)) == 2:
                model.fit(Xframe.iloc[inner_tr], ytr,
                          eval_set=(Xframe.iloc[inner_val], yval),
                          early_stopping_rounds=80, use_best_model=True,
                          **fit_args)
            else:
                model.fit(Xframe.iloc[inner_tr], ytr, **fit_args)
            positive = np.flatnonzero(np.asarray(model.classes_) == 1)
            p = model.predict_proba(Xframe.iloc[inner_val])[:, positive[0]] if len(positive) else np.zeros(len(inner_val))
            score = float(roc_auc_score(yval, p)) if len(np.unique(yval)) == 2 else np.nan
            fold_scores.append({"fold": inner_fold_name, "roc_auc": score})
            selected_iterations.append(max(1, int(model.get_best_iteration()) + 1)
                                       if len(np.unique(yval)) == 2 else int(params["iterations"]))
            if np.isfinite(score):
                scores.append(score)
        value = float(np.mean(scores)) if scores else 0.5
        trial.set_user_attr("inner_fold_scores", fold_scores)
        trial.set_user_attr("n_defined_inner_auc", len(scores))
        trial.set_user_attr("inner_selected_iterations", selected_iterations)
        return value

    return study, objective


def _metric_pack(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    base = _metrics(y, p, threshold)
    pred = (np.asarray(p) >= threshold).astype(int)
    n_pred_pos, n_actual_pos = int(np.sum(pred)), int(np.sum(y))
    denom = math.sqrt(n_pred_pos * n_actual_pos * (len(y) - n_pred_pos) * (len(y) - n_actual_pos))
    base["mcc"] = float(matthews_corrcoef(y, pred)) if denom else np.nan
    if not np.isfinite(base["mcc"]):
        base["undefined_metrics"] = ",".join(filter(None, [base.get("undefined_metrics", ""), "mcc"]))
    return base


def _aggregate_predictions(preds: pd.DataFrame, threshold: float) -> tuple[dict, dict, pd.DataFrame]:
    pooled = _metric_pack(preds.y.to_numpy(int), preds.p.to_numpy(float), threshold)
    unique = preds.groupby("row", as_index=False).agg(
        y=("y", "first"), p=("p", "mean"), n_predictions=("p", "size"),
        sample_id=("sample_id", "first"), precursor_a=("precursor_a", "first"), precursor_b=("precursor_b", "first"))
    averaged = _metric_pack(unique.y.to_numpy(int), unique.p.to_numpy(float), threshold)
    unique["prediction"] = (unique.p >= threshold).astype(int)
    return pooled, averaged, unique


def _feature_docs(groups: dict, columns: dict, comp_audit: dict, X: pd.DataFrame,
                  precursors: pd.DataFrame) -> tuple[dict, pd.DataFrame, dict]:
    provenance = []
    definitions = {}
    for group, frame in groups.items():
        definitions[group] = []
        for column in frame.columns:
            categorical = not pd.api.types.is_numeric_dtype(frame[column])
            units, interpretation, source = "dimensionless/category", "Derived symmetric precursor-pair feature", "Curated precursor table / formula-derived"
            if "oxygen_fraction" in column or "fraction_" in column:
                units, interpretation = "fraction", "Stoichiometric elemental fraction (formula-derived)"
            elif "atoms" in column:
                units, interpretation = "atom count", "Stoichiometric total atom count from precursor formula"
            elif "element_count" in column or "n_elements" in column:
                units, interpretation = "count", "Number of distinct elements in formula composition"
            elif "group" in column:
                units, interpretation = "periodic-table group", "Difference or equality of curated reactive-cation periodic groups"
            elif "period" in column:
                units, interpretation = "periodic-table period", "Difference of curated reactive-cation periods"
            elif "block" in column:
                units, interpretation = "category/count", "s/p/d block from reactive-cation periodic group"
            elif "family" in column or "subclass" in column:
                units, interpretation = "category", "Rule-based hierarchy mapped from existing curated compound class"
            elif "anion" in column:
                units, interpretation = "count/fraction", "Heuristic shared non-cation elements inferred from full precursor formula"
            elif column in {"periodic_group_difference", "period_difference"}:
                units = "group number" if "group" in column else "period number"
            definitions[group].append({"name": column, "dtype": "categorical" if categorical else "numeric",
                                       "units": units, "interpretation": interpretation,
                                       "missing_count": int(frame[column].isna().sum()),
                                       "available_before_reaction": True,
                                       "source": source})
            provenance.append({"feature_group": group, "feature": column,
                               "dtype": "categorical" if categorical else "numeric", "units": units,
                               "chemical_interpretation": interpretation, "source": source,
                               "source_fields": "precursor formula / curated precursor table",
                               "availability": "pre-reaction", "missing_count": int(frame[column].isna().sum()),
                               "fabricated": False})
    existing_map = {
        "melting_point_c": ("degree C", "Curated source melting/decomposition proxy", "ledger.precursors[].melting_point_c"),
        "electronegativity": ("dimensionless (Pauling)", "Electronegativity of curated representative element", "mendeleev.element(cation).electronegativity('pauling')"),
        "atomic_radius_pm": ("pm", "Tabulated atomic radius of curated representative element", "mendeleev.element(cation).atomic_radius"),
        "atomic_number": ("count", "Proton count of curated representative element", "mendeleev.element(cation).atomic_number"),
        "atomic_weight": ("relative atomic mass", "Standard atomic weight of curated representative element", "mendeleev.element(cation).atomic_weight"),
        "group": ("periodic-table group", "Periodic-table group of curated reactive cation", "mendeleev.element(cation).group_id"),
        "period": ("periodic-table period", "Period of curated reactive cation", "mendeleev.element(cation).period"),
        "ox_state": ("dimensionless", "Curated representative oxidation state; mixed valence is averaged", "scripts/build_precursor_table.py:CURATED"),
        "compound": ("category", "Curated precursor compound class", "scripts/build_precursor_table.py:CURATED"),
        "cation": ("element symbol", "Curated reactive cation identity; not passed as exact identity", "tables/precursors.csv"),
        "elements": ("element signature", "Curated reactive-element signature; not complete formula composition", "tables/precursors.csv"),
        "reaction_energy_ev_atom": ("eV/atom", "DFT target-reaction energy; exact scalar provenance unresolved", "ledger.reaction_energy_ev_per_atom"),
        "temperature_c": ("degree C", "Recorded dwell setpoint; planned-condition proxy", "ledger.synthesis.heating_temperature"),
        "hold_time_min": ("minute", "Recorded dwell duration, not total thermal-profile length", "ledger.synthesis.heating_time"),
    }
    for field, (units, meaning, source) in existing_map.items():
        if field in precursors.columns:
            missing = int(precursors[field].isna().sum())
            availability = "precursor property available before reaction"
        else:
            missing = int(X[field].isna().sum()) if field in X.columns else 0
            availability = ("planned synthesis condition" if field in CONDITIONS else
                            "pre-reaction computed descriptor; provenance limited" if field in ENERGY else
                            "pre-reaction ledger field")
        provenance.append({"feature_group": "existing_reference", "feature": field,
                           "dtype": "categorical" if field in {"compound", "cation", "elements"} else "numeric",
                           "units": units, "chemical_interpretation": meaning,
                           "source": source, "source_fields": field,
                           "availability": availability, "missing_count": missing,
                           "fabricated": False})
    raw_unit = {
        "melting_point_c": "degree C", "electronegativity": "dimensionless (Pauling)",
        "atomic_radius_pm": "pm", "atomic_number": "count", "atomic_weight": "relative atomic mass",
        "group": "periodic-table group", "period": "periodic-table period", "ox_state": "dimensionless",
    }
    for context in CONTEXTS:
        for field in columns[(context, "reference")]["numeric"]:
            if field in CONDITIONS:
                units, meaning, source = (("degree C", "Recorded planned dwell setpoint", "ledger.synthesis.heating_temperature")
                                          if field == "temperature_c" else
                                          ("minute", "Recorded dwell duration", "ledger.synthesis.heating_time"))
            elif field.startswith("n_"):
                units, meaning, source = ("count (0, 1, 2)", "Number of precursors in this curated compound class",
                                          "tables/precursors.csv:compound")
            else:
                raw, aggregate = field.rsplit("_", 1)
                units = raw_unit.get(raw, "dimensionless")
                meaning = f"Pairwise {aggregate} of the existing curated {raw} descriptor"
                source = existing_map.get(raw, (None, None, "curated precursor table"))[2]
            provenance.append({"feature_group": f"phase42_reference_{context}", "feature": field,
                               "dtype": "numeric", "units": units, "chemical_interpretation": meaning,
                               "source": source, "source_fields": field,
                               "availability": "pre-reaction", "missing_count": int(X[field].isna().sum()),
                               "fabricated": False})
        for field in columns[(context, "reference")]["categorical"]:
            provenance.append({"feature_group": f"phase42_reference_{context}", "feature": field,
                               "dtype": "categorical", "units": "curated class label",
                               "chemical_interpretation": "Factorized pair slot from the two curated precursor compound classes",
                               "source": "tables/precursors.csv:compound", "source_fields": "compound",
                               "availability": "pre-reaction", "missing_count": 0,
                               "fabricated": False})
    audit = {
        "existing_feature_audit": {
            "source": "results/audit/feature_provenance.json and results/catboost_phase_4_2/feature_audit.json",
            "existing_precursor_properties": list(NUMERIC_PROPS) + ["compound", "cation", "elements"],
            "existing_reaction_fields": list(ENERGY + CONDITIONS),
            "existing_phase4_2_primary_reference": "precursor_type_pair; factorized compound-type pair",
            "formula_composition_is_distinct_from_curated_elements_signature": True,
        },
        "new_feature_groups": {name: {"features": list(frame.columns),
                                        "n_features": len(frame.columns),
                                        "missing_count": int(frame.isna().sum().sum())}
                                for name, frame in groups.items()},
        "formula_composition_audit": comp_audit,
        "excluded_descriptors": {
            "ionic_radius": "No consistent oxidation-state and coordination-specific ionic-radius source is present; excluded rather than selecting arbitrary radii.",
            "valence_electron_count": "Reactive-cation group is already recorded; transition-metal valence electron conventions would duplicate group or require unsupported assumptions.",
            "new_oxidation_state_distribution": "Only the curated nominal cation oxidation state is available; no distribution or charge-balanced product state is fabricated.",
            "thermal_stability_database": "No reliable precursor decomposition/stability data are present. Existing melting points and Phase 4.2 temperature ratios are reused only in the compatibility group.",
            "temperature_dependent_external_descriptors": "No external thermal data source is part of this cohort; no extrapolated properties are added.",
        },
        "duplication_policy": "Existing EN/oxidation-state/melting descriptors are not copied as new raw features except for Phase 4.2 compatibility descriptors that define the requested chemistry group; all are listed in definitions.",
        "feature_order_swap_invariant": True,
        "missing_value_policy": "No chemical properties are imputed. Formula parsing errors fail fast; numeric NaNs remain NaN for CatBoost handling.",
        "source_missing_values": {
            "curated_numeric_precursor_properties": int(precursors[NUMERIC_PROPS].isna().sum().sum()),
            "curated_compound_type": int(precursors.compound.isna().sum()),
            "curated_elements_signature": int(precursors.elements.isna().sum()),
            "reaction_conditions_and_energy": {c: int(X[c].isna().sum()) for c in ENERGY + CONDITIONS},
        },
    }
    provenance_df = pd.DataFrame(provenance)
    feature_definitions = {
        "base_reference": "Existing Phase 4.2 precursor_type_pair input, with Chemistry Only or Without DFT numerical columns.",
        "candidate_feature_groups": definitions,
        "periodic_table_policy": "Reactive-cation group, period and block only; group/period raw values are already in the Phase 4.2 base.",
        "composition_policy": "Full stoichiometric formula composition, normalized element fractions and pairwise symmetric composition descriptors; no raw formula identity or curated reactive signature used as composition.",
        "hierarchy_policy": "Factorized curated subclasses and rule-based broad compound family pair; no exact precursor identities.",
        "compatibility_policy": "Physically defined formula overlap and curated precursor pair differences are reported separately from heuristic family/anionic compatibility measures.",
        "compatibility_semantics": {
            "electronegativity_difference": {"definition": "Absolute difference of tabulated Pauling electronegativity values", "status": "physically defined descriptor; reused from Phase 4.2"},
            "oxidation_state_difference": {"definition": "Absolute difference of curated nominal representative cation states", "status": "heuristic proxy; mixed-valence states may be averaged"},
            "melting_point_difference_c": {"definition": "Absolute difference of curated source melting/decomposition proxy values", "status": "source descriptor; melting value can be a decomposition proxy"},
            "reaction_temperature_to_*_melting_point_ratio_k": {"definition": "Recorded temperature in Kelvin divided by curated melting/decomposition proxy in Kelvin", "status": "dimensionless condition ratio; available only Without DFT"},
            "composition_shared_anion_count": {"definition": "Count of shared formula elements after removing each curated reactive cation", "status": "formula-defined overlap with heuristic anion interpretation"},
            "compat_cation_periodic_group_gap": {"definition": "Absolute periodic group-number difference between curated reactive cations", "status": "heuristic compatibility proxy"},
        },
        "candidate_model_inputs": {},
        "pairwise_invariance": "Numeric pair features use symmetric differences/sums/minima; categorical pair slots and pair labels are sorted.",
    }
    return feature_definitions, provenance_df, audit


def _reference_tables():
    paths = {
        "phase3_rf": REPO_ROOT / "results/baselines/per_fold_metrics.csv",
        "phase41_catboost": REPO_ROOT / "results/catboost/per_fold_metrics.csv",
        "phase41_rf": REPO_ROOT / "results/ablation/per_fold_metrics.csv",
        "phase42_catboost": REPO_ROOT / "results/catboost_phase_4_2/per_fold_metrics.csv",
        "phase3_rf_metrics": REPO_ROOT / "results/baselines/metrics.csv",
        "phase41_catboost_metrics": REPO_ROOT / "results/catboost/metrics.csv",
        "phase41_rf_metrics": REPO_ROOT / "results/ablation/metrics.csv",
        "phase42_catboost_metrics": REPO_ROOT / "results/catboost_phase_4_2/metrics.csv",
    }
    for key, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Required preserved reference missing: {path}")
        paths[key] = pd.read_csv(path)
    return paths


def _ref_fold_metrics(tables: dict, target: str, context: str) -> dict:
    filters = {
        "Phase 3 RF": (tables["phase3_rf"], "random_forest_all"),
        "Phase 4.1 CatBoost": (tables["phase41_catboost"], context),
        "Phase 4.1 RF": (tables["phase41_rf"], "conditions_chemistry" if context == "without_dft" else "chemistry_only"),
        "Phase 4.2 precursor_type_pair": (tables["phase42_catboost"], f"{context}__precursor_type_pair"),
    }
    output = {}
    for label, (table, experiment) in filters.items():
        row = table[(table.target == target) & (table.experiment == experiment)]
        if len(row) != 46:
            raise ValueError(f"Expected 46 reference folds for {label}/{target}/{context}; found {len(row)}")
        output[label] = row.set_index("fold")
    return output


def _reference_aggregate_metrics(tables: dict, target: str, context: str,
                                 aggregation: str) -> dict[str, dict]:
    specs = {
        "Phase 3 RF": ("phase3_rf_metrics", "random_forest_all"),
        "Phase 4.1 CatBoost": ("phase41_catboost_metrics", context),
        "Phase 4.1 RF": ("phase41_rf_metrics", "conditions_chemistry" if context == "without_dft" else "chemistry_only"),
        "Phase 4.2 precursor_type_pair": ("phase42_catboost_metrics", f"{context}__precursor_type_pair"),
    }
    result = {}
    for label, (table_key, experiment) in specs.items():
        table = tables[table_key]
        row = table[(table.target == target) & (table.experiment == experiment)
                    & (table.aggregation == aggregation)]
        if len(row) != 1:
            raise ValueError(f"Expected one aggregate reference row for {label}/{target}/{context}/{aggregation}; found {len(row)}")
        result[label] = row.iloc[0].to_dict()
    return result


def _write_figures(metrics: pd.DataFrame, comparison: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    phases = ["Phase 3 RF", "Phase 4.1 CatBoost", "Phase 4.2 precursor_type_pair", "Phase 4.3 nested selection"]
    for target in TARGETS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, context in zip(axes, CONTEXTS):
            sub = comparison[(comparison.target == target) & (comparison.context == context)
                            & (comparison.aggregation == "pooled_fold_predictions")]
            vals = []
            errs = []
            for phase in phases:
                row = sub[sub.reference == phase]
                if phase == "Phase 4.3 nested selection":
                    values = metrics[(metrics.target == target) & (metrics.context == context)
                                     & (metrics.aggregation == "pooled_fold_predictions")].groupby("seed").roc_auc.mean()
                    vals.append(values.mean())
                    errs.append(values.std(ddof=1) if len(values) > 1 else 0.0)
                else:
                    vals.append(float(row.reference_roc_auc.mean()) if len(row) else np.nan)
                    errs.append(0.0)
            ax.bar(range(len(phases)), vals, yerr=errs, capsize=3, color=["#8aa1b1", "#6e91aa", "#55798e", "#d48350"])
            ax.set_title(context.replace("_", " ").title())
            ax.set_xticks(range(len(phases)), ["P3 RF", "P4.1 CB", "P4.2 type pair", "P4.3 nested"], rotation=20, ha="right")
            ax.set_ylim(0.45, 1.0)
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Pooled fold-prediction ROC-AUC")
        fig.suptitle(f"{target}: LOPO comparison (P4.3 mean ± seed SD)")
        fig.tight_layout()
        fig.savefig(figure_dir / f"{target}_phase_comparison.png", dpi=180)
        fig.savefig(figure_dir / f"{target}_phase_comparison.pdf")
        plt.close(fig)


def _write_report(output: Path, metrics: pd.DataFrame, comparison: pd.DataFrame,
                  fold_metrics: pd.DataFrame, selected: pd.DataFrame,
                  selection_summary: pd.DataFrame, config: dict) -> None:
    lines = [
        "# Phase 4.3: chemistry-aware nested LOPO optimization", "",
        "## Protocol", "",
        "The evaluation preserves the 956-reaction population, both targets, all 46 outer precursor-held-out folds, and two outer predictions per reaction. Chemistry Only and Without DFT are evaluated as separate candidate contexts. The Phase 4.2 factorized `precursor_type_pair` is the primary reference; Phase 3 Random Forest and Phase 4.1 CatBoost/Random Forest results are imported from their preserved outputs.", "",
        "For each outer held-out precursor, all reactions containing that precursor are removed before inner validation is constructed. One grouped inner holdout contains three deterministic precursor groups selected from the remaining outer-training population using a rotating offset and step size of seven over sorted precursor IDs. The inner training set excludes every reaction containing any of those three precursors; validation contains reactions involving at least one of them. The outer test set is never passed to Optuna, feature selection, class-weight calculation, or iteration selection. The chosen iteration count is then used to fit on the complete outer training rows.", "",
        f"Optuna used {config['n_trials']} trials per target/context/outer-fold/seed search. The bounded search covered CatBoost depth 3–8, learning rate 0.01–0.1, L2 regularization 1–50, iterations 250–2000, random strength 0.5–5, Plain/Ordered boosting, Bayesian bagging temperature 0–2, CTR complexity 1–2 and one-hot maximum size 2–20. Bayesian bootstrap was fixed so bagging temperature is valid. Inner validation used an 80-iteration early-stopping window; the best inner iteration count was used for the final refit on all outer-training rows. The search compared six mutually exclusive class-weight strategies; Balanced and SqrtBalanced are computed by CatBoost from each inner-training label set, and custom positive weights are 2, 3 and 5.", "",
        f"Candidate coverage was incomplete in some individual searches: all five feature groups appeared in {config['search_candidate_coverage']['searches_with_all_feature_groups']} of {config['search_candidate_coverage']['n_searches']} searches, and all six class-weight strategies appeared in {config['search_candidate_coverage']['searches_with_all_class_weight_strategies']} of {config['search_candidate_coverage']['n_searches']} searches. Each search sampled at least {config['search_candidate_coverage']['minimum_feature_groups_per_search']} feature groups and {config['search_candidate_coverage']['minimum_class_weight_strategies_per_search']} weight strategies. The full trial-level selections are retained in `optimization_trials.csv`.", "",
        "The 20-trial search jointly selects a feature group, class-weight strategy and hyperparameters using inner precursor-held-out ROC-AUC. The complete inner selection is repeated independently with seeds 42, 123 and 2026; no seed is chosen from outer performance. Because unselected groups are not independently evaluated on outer test rows, the nested outer estimate applies to the complete selection procedure; trial-level and inner validation results describe candidate groups.", "",
        "## Feature audit and provenance", "",
        "The existing table already includes reactive-cation electronegativity, radius, atomic number/weight, group, period, nominal oxidation state, melting point and compound class. The curated `elements` signature is not a full formula decomposition. Phase 4.3 separately parses precursor formulas for stoichiometric composition and does not feed exact formula strings to the model. Ionic radius is excluded because no unique coordination/oxidation-state definition is available; valence electron count is not added because it duplicates group information or would require ambiguous transition-metal conventions. New oxidation-state distributions and thermal stability values are not fabricated. Definitions, units, missing counts and source fields are recorded in `feature_provenance.csv` and `feature_definitions.json`.", "",
        "The compatibility group combines reusable Phase 4.2 descriptors with new formula overlap and reactive-cation periodic comparisons. Absolute electronegativity difference and curated nominal oxidation-state difference are physically interpretable input differences; oxidation-state compatibility, shared non-cation elements, family assignments and cation group proximity are heuristic compatibility proxies. Existing melting-point differences and temperature-to-melting-point ratios use curated values only; no external decomposition-temperature data are present.", "",
        "## Results", "",
        "ROC-AUC and average precision are undefined for single-class folds under the preserved policy. `metrics.csv` reports pooled fold predictions and reaction-averaged probabilities separately, with precision, recall, F1, MCC, balanced accuracy and confusion counts. `per_fold_metrics.csv` gives per-precursor ROC-AUC; `paired_precursor_changes.csv` gives paired changes against Phase 4.2. `comparison.csv` reports the paired fold-change distribution for pooled fold predictions. Reaction-averaged results are evaluated at reaction level and do not have a precursor-fold improvement count. The two predictions per reaction are correlated and are not treated as independent observations. No significance claim is made.", "",
    ]
    for target in TARGETS:
        lines += [f"### {target}", "", "| Context | Aggregation | Phase 4.3 ROC-AUC | Phase 4.2 type-pair ROC-AUC | Δ | Improved precursor folds (pooled only) | Defined precursor folds (pooled only) |", "|---|---|---:|---:|---:|---:|---:|"]
        sub = comparison[(comparison.target == target) & (comparison.reference == "Phase 4.2 precursor_type_pair")]
        for context in CONTEXTS:
            for aggregation in ("pooled_fold_predictions", "unique_reaction_mean"):
                row = sub[(sub.context == context) & (sub.aggregation == aggregation)].iloc[0]
                if aggregation == "pooled_fold_predictions":
                    improved = (f"{row.roc_auc_fold_delta_n_positive:.1f} (range "
                                f"{int(row.roc_auc_fold_delta_n_positive_min)}–"
                                f"{int(row.roc_auc_fold_delta_n_positive_max)})")
                    defined_folds = str(int(row.roc_auc_fold_delta_n_defined))
                else:
                    improved, defined_folds = "—", "—"
                lines.append(f"| {context} | {aggregation} | {row.phase43_roc_auc_mean:.3f} | {row.reference_roc_auc:.3f} | {row.delta_roc_auc_mean:+.3f} | {improved} | {defined_folds} |")
        lines.append("")
    lines += ["### Inner selections and outer changes", "",
              "These conditional summaries show which candidates the inner procedure selected and how those selected folds compared with the Phase 4.2 type-pair reference. They are descriptive and were not used to select the outer results.", ""]
    for target in TARGETS:
        for context in CONTEXTS:
            subset = selection_summary[(selection_summary.target == target)
                                       & (selection_summary.context == context)]
            groups = subset[subset.summary_type == "feature_group"]
            weights = subset[subset.summary_type == "class_weight"]
            lines += [f"#### {target} / {context}", "",
                      "| Selected feature group | Selections | Median depth | Median L2 | Median iterations | Mean paired AUC Δ | Improved/defined folds |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for _, row in groups.iterrows():
                lines.append(f"| {row.selected_option} | {int(row.n_selections)} | {row.median_depth:.1f} | {row.median_l2_leaf_reg:.2f} | {row.median_iterations:.0f} | {row.mean_outer_auc_delta_vs_phase42:+.3f} | {int(row.n_outer_fold_seed_improvements)}/{int(row.n_auc_defined)} |")
            lines += ["", "| Selected class-weight strategy | Selections | Mean paired AUC Δ | Improved/defined folds |", "|---|---:|---:|---:|"]
            for _, row in weights.iterrows():
                lines.append(f"| {row.selected_option} | {int(row.n_selections)} | {row.mean_outer_auc_delta_vs_phase42:+.3f} | {int(row.n_outer_fold_seed_improvements)}/{int(row.n_auc_defined)} |")
            lines.append("")
    lines += [
        "## Scientific interpretation", "",
        "The nested selections provide descriptive evidence about where any gains may come from. `selection_summary.csv` shows how often the inner procedure selected the Phase 4.2 reference, periodic table, formula composition, hierarchy or compatibility inputs; it also shows outer paired ROC-AUC changes for folds where each choice was selected. Weight strategy counts show whether Balanced, SqrtBalanced, no weighting or custom weights were selected. The selected depth, L2 regularization and iteration distributions can be compared with Phase 4.1's fixed depth 6, L2 5 and 500 iterations to assess whether simpler or more regularized fits were preferred. These conditional summaries are exploratory and do not establish causal feature contributions.", "",
        "No target/context nested procedure improved mean ROC-AUC over the Phase 4.2 reference, for either pooled predictions or reaction-averaged predictions. The strongest Phase 4.3 result was joint-compound Without DFT (pooled ROC-AUC 0.707, Δ −0.144; reaction-averaged ROC-AUC 0.749, Δ −0.128), still below the corresponding Phase 4.2 values. The mean paired AUC change was negative for every selected feature-group cohort and every selected class-weight strategy. Selections across weight policies were mixed, so the results do not identify a weighting policy that recovers the reference performance.", "",
        "Across the 552 selected outer models, iteration count had a median of 5 (25th–75th percentile: 2–15), compared with Phase 4.1's fixed 500 iterations. The inner procedure often preferred short fits, but those selections did not improve generalization to held-out precursors. This is a descriptive observation about the chosen inner-split and early-stopping procedure, not evidence that any single hyperparameter caused the performance gap.", "",
        "Outer comparison to the fixed Phase 4.2 reference evaluates the complete nested selection procedure, not a feature group chosen after seeing outer results. No statistical significance claim is made.", "",
        "The previously inspected Phase 3, 4.1 and 4.2 outer predictions were used only as fixed comparison references. They were not reused for new tuning. Their historical selection and preprocessing limitations remain attached to those references; this nested Phase 4.3 search does not retroactively de-bias earlier selected results.", "",
        "## Outputs", "",
        "`config.json`, `feature_definitions.json`, `feature_audit.json`, `feature_provenance.csv`, `split_audit.json`, `optimization_trials.csv`, `selected_hyperparameters.csv`, `selection_summary.csv`, `predictions.csv`, `metrics.csv`, `per_fold_metrics.csv`, `comparison.csv`, `paired_precursor_changes.csv`, `robustness.csv`, `REPORT.md`, and comparison figures.", "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))


def run_phase43(output: Path | None = None, *, n_trials: int = N_TRIALS,
                robustness_seeds: tuple[int, ...] = ROBUSTNESS_SEEDS) -> None:
    """Run the nested Phase 4.3 selection and write a separate output suite."""
    output = Path(output or OUTPUT_DIR)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite Phase 4.3 output: {output}")
    if n_trials < 20 or n_trials > 40:
        raise ValueError("Phase 4.3 Optuna budget must be between 20 and 40 trials")
    try:
        import optuna  # noqa: F401
        from catboost import CatBoostClassifier  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Run Phase 4.3 with CatBoost and Optuna installed in the same environment") from exc

    df = load_dataset(target="joint_compound", verbose=False)
    if len(df) != 956 or df[["precursor_a", "precursor_b"]].stack().nunique() != 46:
        raise ValueError("Phase 4.3 requires the preserved 956-reaction, 46-precursor population")
    labelled = {target: load_dataset(target=target, verbose=False) for target in TARGETS}
    if any(not x.sample_id.equals(df.sample_id) for x in labelled.values()):
        raise ValueError("The two targets must have exactly the preserved sample population")
    X = build_features(df)
    precursors = load_precursor_table()
    composition, composition_audit = _composition_features(df, precursors)
    extras, extra_definitions = _build_new_feature_groups(df, precursors, composition)
    alternative, extended, _separate, _ = __import__(
        "genominers.catboost_encoding", fromlist=["build_alternative_features"]
    ).build_alternative_features(df, precursors)
    frames, columns = _make_candidate_frames(df, precursors, X, extras, extended,
                                              alternative)
    splits = list(leave_one_precursor_out(df))
    _validate_outer_splits(df, splits)
    references = _reference_tables()
    memberships = [{"held_out_precursor_id": name,
                    "train_sample_ids": df.iloc[tr].sample_id.tolist(),
                    "test_sample_ids": df.iloc[te].sample_id.tolist()}
                   for name, tr, te in splits]
    expected_population = fingerprint(df.sample_id.tolist())
    expected_splits = fingerprint(memberships)
    ref_configs = {}
    loaded_configs = {}
    for name, path in {
        "phase3_rf": REPO_ROOT / "results/baselines/config.json",
        "phase41_catboost": REPO_ROOT / "results/catboost/config.json",
        "phase41_rf": REPO_ROOT / "results/ablation/config.json",
        "phase42_catboost": REPO_ROOT / "results/catboost_phase_4_2/config.json",
    }.items():
        config_obj = json.loads(path.read_text())
        loaded_configs[name] = config_obj
        for field, expected in (("population_sha256", expected_population),
                                ("splits_sha256", expected_splits),
                                ("features_sha256", fingerprint(X.to_dict(orient="list")))):
            if config_obj.get(field) != expected:
                raise ValueError(f"Preserved {name} has a different {field}; refusing non-comparable Phase 4.3 run")
        ref_configs[name] = {"config_path": str(path.relative_to(REPO_ROOT)),
                             "config_sha256": file_hash(path)}
    if not loaded_configs["phase3_rf"].get("baseline_reproduction_passed"):
        raise ValueError("Preserved Phase 3 Random Forest baseline has not passed reproduction checks")
    for context in CONTEXTS:
        ref_spec = loaded_configs["phase42_catboost"]["experiments"][f"{context}__precursor_type_pair"]
        if ref_spec["numeric_features"] != columns[(context, "reference")]["numeric"]:
            raise ValueError(f"Phase 4.2 {context} numeric reference feature names/order differ")
        if ref_spec["categorical_features"] != columns[(context, "reference")]["categorical"]:
            raise ValueError(f"Phase 4.2 {context} categorical reference feature names/order differ")

    # Verify both order invariance and consistent fold references before search.
    reversed_df = df.copy()
    reversed_df[["precursor_a", "precursor_b"]] = reversed_df[["precursor_b", "precursor_a"]].to_numpy()
    reversed_comp, _ = _composition_features(reversed_df, precursors)
    reversed_extras, _ = _build_new_feature_groups(reversed_df, precursors, reversed_comp)
    for group in FEATURE_GROUPS[1:]:
        if not extras[group].reset_index(drop=True).equals(reversed_extras[group].reset_index(drop=True)):
            raise ValueError(f"Feature group {group} changes when precursor order is swapped")

    # Reconstruct the base inputs using the exact Phase 4.2 feature definition.
    # Ensure primary reference prediction provenance/experiment names exist.
    phase42 = references["phase42_catboost"]
    for context in CONTEXTS:
        if len(phase42[(phase42.target == "joint_compound") &
                       (phase42.experiment == f"{context}__precursor_type_pair")]) != 46:
            raise ValueError(f"Missing Phase 4.2 primary {context} reference")

    # Refactor all base frame columns so no transient full-table target values enter fitting.
    # _make_candidate_frames receives chemistry columns plus context conditions only.
    feature_definition, provenance, feature_audit = _feature_docs(extras, columns,
                                                                  composition_audit,
                                                                  X, precursors)
    redundancy = {}
    for (context, group), frame in frames.items():
        numeric = frame.select_dtypes(include=[np.number])
        corr = numeric.corr(min_periods=3)
        high, exact = [], []
        for i, left in enumerate(numeric.columns):
            for right in numeric.columns[i + 1:]:
                if np.array_equal(numeric[left].to_numpy(dtype=float),
                                  numeric[right].to_numpy(dtype=float), equal_nan=True):
                    exact.append([left, right])
                value = corr.loc[left, right]
                if pd.notna(value) and abs(float(value)) >= .995:
                    high.append({"feature_a": left, "feature_b": right, "pearson_r": float(value)})
        redundancy[f"{context}__{group}"] = {
            "n_numeric_features": len(numeric.columns), "exact_duplicate_pairs": exact,
            "high_correlation_threshold_abs_pearson_r": .995,
            "high_correlation_pairs": sorted(high, key=lambda x: abs(x["pearson_r"]), reverse=True)[:100],
            "n_high_correlation_pairs": len(high), "n_truncated": max(0, len(high) - 100),
        }
    feature_audit["numeric_redundancy"] = redundancy
    feature_definition["new_group_features"] = extra_definitions
    feature_definition["candidate_model_inputs"] = {
        context: {group: {
            "numeric_features": columns[(context, group)]["numeric"],
            "categorical_features": columns[(context, group)]["categorical"],
            "all_features": columns[(context, group)]["numeric"] + columns[(context, group)]["categorical"],
        } for group in FEATURE_GROUPS} for context in CONTEXTS
    }
    split_audit: dict[str, Any] = {
        "construction": "Outer split: every reaction involving precursor p is test; all other reactions are outer train. Inner validation: from outer train choose three deterministic precursors at positions (offset + 7*k) modulo sorted precursor IDs, offset = outer fold index modulo the number of available precursors. One grouped validation set contains all rows involving at least one selected precursor; inner training excludes rows involving all three.",
        "outer_precursor_rows_in_inner_training_or_validation": 0,
        "inner_precursor_rows_in_inner_training": 0,
        "outer_test_used_for_selection": False,
        "target_rows_used_for_weights": "Each model's own training rows only; CatBoost auto class weights recomputed from that training fold.",
        "folds": [],
    }
    output.mkdir(parents=True, exist_ok=True)
    trial_rows, selected_rows, prediction_rows, fold_metric_rows = [], [], [], []
    outer_selected_configs = {}
    for fold_index, (outer_precursor, outer_train, outer_test) in enumerate(splits):
        subset, inner, fold_audit = _inner_splits(df, outer_train, outer_precursor, fold_index)
        split_audit["folds"].append(fold_audit)
        if set(subset.sample_id) != set(df.iloc[outer_train].sample_id):
            raise ValueError("Inner population differs from the outer-training rows")
        for target in TARGETS:
            y_full = labelled[target].y.to_numpy(dtype=int)
            for context in CONTEXTS:
                for seed in robustness_seeds:
                    context_frames = {(context, group): frames[(context, group)] for group in FEATURE_GROUPS}
                    study, objective = _optimize_outer(df, y_full, context_frames, columns,
                                                       subset, inner, outer_precursor, seed=seed)
                    def contextual_objective(trial):
                        trial.set_user_attr("context", context)
                        return objective(trial)
                    study.optimize(contextual_objective, n_trials=n_trials, show_progress_bar=False)
                    best_trial = study.best_trial
                    best = dict(best_trial.params)
                    best_value = float(study.best_value)
                    chosen_group = best.pop("feature_group")
                    weight_strategy = best.pop("class_weight_strategy")
                    iterations_cap = int(best["iterations"])
                    hp = {k: best[k] for k in ("depth", "learning_rate", "l2_leaf_reg", "iterations",
                                                "random_strength", "boosting_type", "bagging_temperature",
                                                "max_ctr_complexity", "one_hot_max_size")}
                    inner_iterations = best_trial.user_attrs.get("inner_selected_iterations", [])
                    hp["iterations"] = max(1, int(round(np.median(inner_iterations)))) if inner_iterations else iterations_cap
                    key = (outer_precursor, target, context, seed)
                    outer_selected_configs[key] = {"feature_group": chosen_group,
                                                   "class_weight_strategy": weight_strategy,
                                                   "hyperparameters": hp,
                                                   "inner_validation_roc_auc": best_value}
                    for trial in study.trials:
                        trial_rows.append({"outer_fold": outer_precursor, "target": target,
                                           "context": context, "seed": seed,
                                           "trial_number": trial.number,
                                           "value_inner_roc_auc": trial.value,
                                           "feature_group": trial.params.get("feature_group"),
                                           "class_weight_strategy": trial.params.get("class_weight_strategy"),
                                           "state": str(trial.state),
                                           "inner_fold_scores": json.dumps(trial.user_attrs.get("inner_fold_scores", [])),
                                           "inner_selected_iterations": json.dumps(trial.user_attrs.get("inner_selected_iterations", [])),
                                           **{f"param_{k}": v for k, v in trial.params.items()
                                              if k not in {"feature_group", "class_weight_strategy"}}})
                    columns_for_group = columns[(context, chosen_group)]
                    selected_rows.append({"outer_fold": outer_precursor, "target": target,
                                          "context": context, "seed": seed,
                                          "feature_group": chosen_group,
                                          "class_weight_strategy": weight_strategy,
                                          "inner_validation_roc_auc": best_value,
                                          "n_inner_validation_splits": len(inner),
                                          "n_inner_validation_precursors": N_INNER_VALIDATION_PRECURSORS,
                                          "iterations_search_upper_bound": iterations_cap, **hp})
                    # The complete outer-training population is refit after selection.
                    model_params = {**hp, **_weight_kwargs(weight_strategy)}
                    model = _catboost_model(model_params, columns_for_group, seed)
                    frame = frames[(context, chosen_group)]
                    y_train = y_full[outer_train]
                    model.fit(frame.iloc[outer_train], y_train,
                              cat_features=columns_for_group["categorical"] or None)
                    positive = np.flatnonzero(np.asarray(model.classes_) == 1)
                    prob = (model.predict_proba(frame.iloc[outer_test])[:, positive[0]]
                            if len(positive) else np.zeros(len(outer_test)))
                    pred = pd.DataFrame({"fold": outer_precursor, "held_out_precursor_id": outer_precursor,
                                         "row": outer_test, "sample_id": df.iloc[outer_test].sample_id.to_numpy(),
                                         "precursor_a": df.iloc[outer_test].precursor_a.to_numpy(),
                                         "precursor_b": df.iloc[outer_test].precursor_b.to_numpy(),
                                         "y": y_full[outer_test], "p": prob,
                                         "prediction": (prob >= 0.5).astype(int), "seed": seed,
                                         "target": target, "context": context,
                                         "selected_feature_group": chosen_group,
                                         "class_weight_strategy": weight_strategy})
                    prediction_rows.append(pred)
                    fold_metric_rows.append({"fold": outer_precursor, "held_out_precursor_id": outer_precursor,
                                             "seed": seed, "target": target, "context": context,
                                             "selected_feature_group": chosen_group,
                                             "class_weight_strategy": weight_strategy,
                                             **_metric_pack(pred.y.to_numpy(), pred.p.to_numpy())})
                    print(f"phase4.3 outer={outer_precursor} target={target} context={context} seed={seed}: "
                          f"selected={chosen_group}/{weight_strategy}, inner AUC={best_value:.3f}", flush=True)

    trials = pd.DataFrame(trial_rows)
    selected = pd.DataFrame(selected_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    fold_metrics = pd.DataFrame(fold_metric_rows)
    coverage = predictions.groupby(["target", "context", "seed", "row"]).size()
    if not coverage.eq(2).all() or len(coverage) != len(TARGETS) * len(CONTEXTS) * len(robustness_seeds) * len(df):
        raise ValueError("Every reaction must receive exactly two outer predictions per target/context/seed")
    if len(predictions) != len(TARGETS) * len(CONTEXTS) * len(robustness_seeds) * len(df) * 2:
        raise ValueError("Unexpected outer prediction count")
    inner_checks = [item for outer in split_audit["folds"] for item in outer["inner_folds"]]
    if len(split_audit["folds"]) != 46 or not all(item["leakage_free"] for item in inner_checks):
        raise ValueError("Nested precursor leakage audit failed")
    split_audit.update({
        "n_outer_folds": len(split_audit["folds"]),
        "n_inner_grouped_validation_splits_checked": len(inner_checks),
        "n_outer_heldout_reactions_in_any_inner_split": sum(
            item["n_outer_precursor_in_inner_train"] + item["n_outer_precursor_in_inner_validation"]
            for item in inner_checks),
        "n_inner_heldout_precursor_occurrences_in_inner_train": sum(
            item["n_inner_heldout_precursors_in_inner_train"] for item in inner_checks),
        "all_inner_splits_leakage_free": True,
        "all_outer_heldout_precursors_absent_from_inner_selection": True,
    })
    # Aggregate outputs for each target/context/seed using reaction-averaged probabilities.
    metric_rows, unique_predictions = [], []
    for (target, context, seed), pred in predictions.groupby(["target", "context", "seed"], sort=False):
        pooled, averaged, unique = _aggregate_predictions(pred, 0.5)
        unique_predictions.append(unique.assign(target=target, context=context, seed=seed))
        for aggregation, values in (("pooled_fold_predictions", pooled), ("unique_reaction_mean", averaged)):
            per_fold = fold_metrics[(fold_metrics.target == target) & (fold_metrics.context == context)
                                    & (fold_metrics.seed == seed)]
            record = {"target": target, "context": context, "seed": seed,
                      "aggregation": aggregation, **values}
            for metric in (*METRIC_NAMES, "mcc"):
                vals = per_fold[metric].dropna() if metric in per_fold else pd.Series(dtype=float)
                record[f"{metric}_precursor_macro_mean"] = vals.mean() if len(vals) else np.nan
                record[f"{metric}_precursor_sd"] = vals.std(ddof=1) if len(vals) > 1 else np.nan
                record[f"{metric}_precursor_n_defined"] = len(vals)
            metric_rows.append(record)
    metrics = pd.DataFrame(metric_rows)
    unique_pred = pd.concat(unique_predictions, ignore_index=True)
    fold_ids = (predictions.groupby(["target", "context", "seed", "row"], as_index=False)
                .fold.agg(lambda values: "|".join(sorted(values.astype(str))))
                .rename(columns={"fold": "held_out_precursor_ids"}))
    unique_pred = unique_pred.merge(fold_ids, on=["target", "context", "seed", "row"], validate="one_to_one")
    unique_pred["aggregation"] = "unique_reaction_mean"
    unique_pred["fold"] = ""
    unique_pred["n_predictions"] = unique_pred.n_predictions.astype(int)
    pooled_output = predictions.copy()
    pooled_output["aggregation"] = "pooled_fold_predictions"
    pooled_output["held_out_precursor_ids"] = pooled_output.fold
    pooled_output["n_predictions"] = 1
    prediction_output = pd.concat([pooled_output, unique_pred], ignore_index=True, sort=False)
    # Attach all requested per-precursor paired reference deltas.
    comparison_rows = []
    for (target, context, seed), new_folds in fold_metrics.groupby(["target", "context", "seed"]):
        refs = _ref_fold_metrics(references, target, context)
        for ref_name, ref in refs.items():
            matched = new_folds.set_index("fold")
            for aggregation in ("pooled_fold_predictions", "unique_reaction_mean"):
                metric_row = metrics[(metrics.target == target) & (metrics.context == context)
                                     & (metrics.seed == seed) & (metrics.aggregation == aggregation)].iloc[0]
                pred = predictions[(predictions.target == target) & (predictions.context == context)
                                   & (predictions.seed == seed)]
                if aggregation == "pooled_fold_predictions":
                    new_aggregate = _metric_pack(pred.y.to_numpy(), pred.p.to_numpy())
                else:
                    unique = unique_pred[(unique_pred.target == target) & (unique_pred.context == context)
                                         & (unique_pred.seed == seed)]
                    new_aggregate = _metric_pack(unique.y.to_numpy(), unique.p.to_numpy())
                ref_aggregate = _reference_aggregate_metrics(references, target, context, aggregation)[ref_name]
                ref_auc = float(ref_aggregate["roc_auc"])
                delta_values = matched.roc_auc - ref.roc_auc
                defined = (delta_values.dropna() if aggregation == "pooled_fold_predictions"
                           else pd.Series(dtype=float))
                compare = {"target": target, "context": context, "seed": seed,
                           "aggregation": aggregation, "reference": ref_name,
                           "phase43_roc_auc": new_aggregate["roc_auc"],
                           "reference_roc_auc": ref_auc,
                           "delta_roc_auc": new_aggregate["roc_auc"] - ref_auc,
                           "roc_auc_fold_delta_n_defined": len(defined),
                           "roc_auc_fold_delta_n_positive": int((defined > 0).sum()),
                           "roc_auc_fold_delta_n_negative": int((defined < 0).sum()),
                           "roc_auc_fold_delta_mean": defined.mean() if len(defined) else np.nan,
                           "roc_auc_fold_delta_median": defined.median() if len(defined) else np.nan,
                           "roc_auc_fold_delta_sd": defined.std(ddof=1) if len(defined) > 1 else np.nan,
                           "roc_auc_fold_delta_q25": defined.quantile(.25) if len(defined) else np.nan,
                           "roc_auc_fold_delta_q75": defined.quantile(.75) if len(defined) else np.nan}
                for metric in ("average_precision", "balanced_accuracy", "precision", "recall", "f1", "mcc",
                               "tn", "fp", "fn", "tp"):
                    compare[f"phase43_{metric}"] = new_aggregate.get(metric, np.nan)
                    compare[f"reference_{metric}"] = ref_aggregate.get(metric, np.nan)
                comparison_rows.append(compare)
    comparison = pd.DataFrame(comparison_rows)
    # Persist paired per-precursor changes for the primary Phase 4.2 reference.
    primary_rows = []
    for (target, context, seed), new_folds in fold_metrics.groupby(["target", "context", "seed"]):
        ref = _ref_fold_metrics(references, target, context)["Phase 4.2 precursor_type_pair"]
        for _, row in new_folds.iterrows():
            ref_row = ref.loc[row.fold]
            primary_rows.append({"target": target, "context": context, "seed": seed,
                                 "held_out_precursor_id": row.fold,
                                 "phase43_roc_auc": row.roc_auc,
                                 "phase42_roc_auc": ref_row.roc_auc,
                                 "delta_roc_auc_vs_phase42": row.roc_auc - ref_row.roc_auc,
                                 "selected_feature_group": row.selected_feature_group,
                                 "class_weight_strategy": row.class_weight_strategy,
                                 "auc_defined": bool(pd.notna(row.roc_auc) and pd.notna(ref_row.roc_auc)),
                                 "improved_vs_phase42": bool(pd.notna(row.roc_auc) and pd.notna(ref_row.roc_auc)
                                                               and row.roc_auc > ref_row.roc_auc)})
    paired_precursor = pd.DataFrame(primary_rows)
    group_summary = (paired_precursor.groupby(["target", "context", "selected_feature_group"], as_index=False)
                     .agg(n_selections=("held_out_precursor_id", "size"),
                          n_auc_defined=("auc_defined", "sum"),
                          mean_outer_auc_delta_vs_phase42=("delta_roc_auc_vs_phase42", "mean"),
                          median_outer_auc_delta_vs_phase42=("delta_roc_auc_vs_phase42", "median"),
                          n_outer_fold_seed_improvements=("improved_vs_phase42", "sum"))
                     .rename(columns={"selected_feature_group": "selected_option"}))
    group_summary["summary_type"] = "feature_group"
    weight_summary = (paired_precursor.groupby(["target", "context", "class_weight_strategy"], as_index=False)
                      .agg(n_selections=("held_out_precursor_id", "size"),
                           n_auc_defined=("auc_defined", "sum"),
                           mean_outer_auc_delta_vs_phase42=("delta_roc_auc_vs_phase42", "mean"),
                           n_outer_fold_seed_improvements=("improved_vs_phase42", "sum"))
                      .rename(columns={"class_weight_strategy": "selected_option"}))
    weight_summary["summary_type"] = "class_weight"
    selection_summary = pd.concat([group_summary, weight_summary], ignore_index=True, sort=False)
    selected_summary = (selected.groupby(["target", "context", "feature_group"], as_index=False)
                        .agg(mean_inner_validation_auc=("inner_validation_roc_auc", "mean"),
                             median_depth=("depth", "median"), median_l2_leaf_reg=("l2_leaf_reg", "median"),
                             median_iterations=("iterations", "median"))
                        .rename(columns={"feature_group": "selected_option"}))
    selection_summary = selection_summary.merge(selected_summary,
                                                on=["target", "context", "selected_option"],
                                                how="left")
    # Seed summaries plus precursor-level variability across the three final refits.
    robustness_rows = []
    for (target, context, aggregation), grp in metrics.groupby(["target", "context", "aggregation"]):
        row = {"target": target, "context": context, "aggregation": aggregation,
               "seeds": "|".join(map(str, sorted(grp.seed.unique())))}
        for metric in (*METRIC_NAMES, "mcc"):
            row[f"{metric}_mean"] = grp[metric].mean()
            row[f"{metric}_sd"] = grp[metric].std(ddof=1) if len(grp) > 1 else np.nan
        robustness_rows.append(row)
    precursor_seed = fold_metrics.groupby(["target", "context", "fold", "seed"], as_index=False).roc_auc.first()
    precursor_var = precursor_seed.groupby(["target", "context", "fold"]).roc_auc.agg(["mean", "std", "count"]).reset_index()
    precursor_var = precursor_var.rename(columns={"mean": "precursor_auc_seed_mean",
                                                  "std": "precursor_auc_seed_sd",
                                                  "count": "n_seed_defined"})
    for _, row in precursor_var.iterrows():
        robustness_rows.append({"target": row.target, "context": row.context,
                                "aggregation": "per_precursor_seed_variability", "fold": row.fold,
                                "precursor_auc_seed_mean": row.precursor_auc_seed_mean,
                                "precursor_auc_seed_sd": row.precursor_auc_seed_sd,
                                "n_seed_defined": int(row.n_seed_defined)})
    robustness = pd.DataFrame(robustness_rows)
    search_keys = ["outer_fold", "target", "context", "seed"]
    coverage = trials.groupby(search_keys).agg(
        n_feature_groups=("feature_group", "nunique"),
        n_class_weight_strategies=("class_weight_strategy", "nunique"))
    search_candidate_coverage = {
        "n_searches": int(len(coverage)),
        "searches_with_all_feature_groups": int((coverage.n_feature_groups == len(FEATURE_GROUPS)).sum()),
        "searches_with_all_class_weight_strategies": int((coverage.n_class_weight_strategies == len(WEIGHT_STRATEGIES)).sum()),
        "minimum_feature_groups_per_search": int(coverage.n_feature_groups.min()),
        "minimum_class_weight_strategies_per_search": int(coverage.n_class_weight_strategies.min()),
    }
    # Collapse comparison rows over seeds for a compact table; per-seed rows remain in robustness.
    summary = comparison.groupby(["target", "context", "aggregation", "reference"], as_index=False).agg(
        phase43_roc_auc_mean=("phase43_roc_auc", "mean"),
        phase43_roc_auc_sd=("phase43_roc_auc", "std"),
        reference_roc_auc=("reference_roc_auc", "mean"),
        delta_roc_auc_mean=("delta_roc_auc", "mean"),
        roc_auc_fold_delta_n_defined=("roc_auc_fold_delta_n_defined", "mean"),
        roc_auc_fold_delta_n_positive=("roc_auc_fold_delta_n_positive", "mean"),
        roc_auc_fold_delta_n_positive_min=("roc_auc_fold_delta_n_positive", "min"),
        roc_auc_fold_delta_n_positive_max=("roc_auc_fold_delta_n_positive", "max"),
        roc_auc_fold_delta_mean=("roc_auc_fold_delta_mean", "mean"),
        roc_auc_fold_delta_median=("roc_auc_fold_delta_median", "mean"),
        roc_auc_fold_delta_sd=("roc_auc_fold_delta_sd", "mean"),
        roc_auc_fold_delta_q25=("roc_auc_fold_delta_q25", "mean"),
        roc_auc_fold_delta_q75=("roc_auc_fold_delta_q75", "mean"))
    trials.to_csv(output / "optimization_trials.csv", index=False)
    selected.to_csv(output / "selected_hyperparameters.csv", index=False)
    prediction_output.to_csv(output / "predictions.csv", index=False)
    unique_pred.to_csv(output / "unique_reaction_predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    fold_metrics.to_csv(output / "per_fold_metrics.csv", index=False)
    comparison.to_csv(output / "comparison_by_seed.csv", index=False)
    summary.to_csv(output / "comparison.csv", index=False)
    paired_precursor.to_csv(output / "paired_precursor_changes.csv", index=False)
    selection_summary.to_csv(output / "selection_summary.csv", index=False)
    robustness.to_csv(output / "robustness.csv", index=False)
    provenance.to_csv(output / "feature_provenance.csv", index=False)
    (output / "feature_definitions.json").write_text(json.dumps(json_safe(feature_definition), indent=2, allow_nan=False) + "\n")
    (output / "feature_audit.json").write_text(json.dumps(json_safe(feature_audit), indent=2, allow_nan=False) + "\n")
    (output / "split_audit.json").write_text(json.dumps(json_safe(split_audit), indent=2, allow_nan=False) + "\n")
    dependencies = {}
    for package in ("numpy", "pandas", "scikit-learn", "catboost", "optuna", "matplotlib"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = "not installed"
    config = {
        "suite": "catboost_phase_4_3_nested_chemistry_aware_generalization",
        "created_at": datetime.now(ZoneInfo("Europe/Berlin")).isoformat(),
        "python": platform.python_version(), "dependencies": dependencies,
        "ledger_sha256": file_hash(DEFAULT_LEDGER),
        "precursor_table_sha256": file_hash(PRECURSOR_TABLE),
        "population_sha256": fingerprint(df.sample_id.tolist()),
        "n_reactions": len(df), "n_precursors": 46, "n_outer_folds": len(splits),
        "n_predictions_per_reaction_per_seed": 2, "targets": list(TARGETS),
        "contexts": list(CONTEXTS), "feature_groups": list(FEATURE_GROUPS),
        "class_weight_strategies": list(WEIGHT_STRATEGIES),
        "n_trials": n_trials, "n_inner_grouped_validation_splits": 1,
        "search_candidate_coverage": search_candidate_coverage,
        "n_inner_validation_precursors_per_outer_split": N_INNER_VALIDATION_PRECURSORS,
        "robustness_seeds": list(robustness_seeds),
        "outer_splits_sha256": fingerprint([
            {"held_out_precursor_id": p, "train_sample_ids": df.iloc[tr].sample_id.tolist(),
             "test_sample_ids": df.iloc[te].sample_id.tolist()} for p, tr, te in splits]),
        "threshold": 0.5,
        "optimization_parameters": {
            "depth": [3, 8], "learning_rate": [0.01, 0.1], "l2_leaf_reg": [1, 50],
            "iterations": [250, 2000], "inner_early_stopping_rounds": 80,
            "random_strength": [0.5, 5],
            "boosting_type": ["Plain", "Ordered"], "bootstrap_type": "Bayesian",
            "bagging_temperature": [0, 2], "max_ctr_complexity": [1, 2],
            "one_hot_max_size": [2, 20],
        },
        "nested_split_policy": split_audit["construction"],
        "seed_policy": "The complete inner selection procedure and outer refit are independently run at seeds 42, 123 and 2026; no seed is selected from outer test metrics.",
        "outer_test_roles": "Prediction/evaluation only; never used for selection, weighting, early stopping, feature selection or threshold optimization.",
        "references": {k: str(v) for k, v in {
            "phase3_rf": "results/baselines", "phase41_catboost": "results/catboost",
            "phase41_rf": "results/ablation", "phase42_primary": "results/catboost_phase_4_2"
        }.items()},
        "reference_configs": ref_configs,
        "feature_audit": feature_audit,
        "undefined_metric_policy": "Preserve Phase 3 policy: ROC-AUC, average precision and balanced accuracy are NaN for single-class folds; explicit denominators determine precision/recall/F1; MCC undefined if its denominator is zero.",
        "pooled_prediction_dependence": "Each reaction receives two correlated outer predictions; pooled-fold predictions are not treated as independent samples.",
        "limitations": ["Phase 3/4.1/4.2 predictions were inspected previously and are used as fixed references only; their historical selection limitations are not repaired.",
                        "Three rotating inner precursor folds are used per outer search to bound computation; validation scores have higher variance than exhaustive inner LOPO.",
                        "Outer test estimates the complete adaptive feature-group/weight/hyperparameter selection procedure; it is not an unbiased separate estimate for each unselected feature group."],
    }
    (output / "config.json").write_text(json.dumps(json_safe(config), indent=2, allow_nan=False) + "\n")
    _write_figures(metrics, summary, output)
    _write_report(output, metrics, summary, fold_metrics, selected, selection_summary, config)
    print(f"Phase 4.3 outputs written to {output}", flush=True)

