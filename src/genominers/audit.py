"""Read-only methodological checks of the frozen reaction population."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .data import CATEGORIES, build_reaction_table, filter_and_label
from .features import build_features
from .splits import leave_one_precursor_out

FEATURE_PROVENANCE = {
    "reaction_energy_ev_atom": ("ledger.reaction_energy_ev_per_atom", "eV/atom", "DFT target-reaction energy; exact scalar provenance unresolved"),
    "temperature_c": ("ledger.synthesis.heating_temperature", "degree C", "Recorded dwell setpoint; planned-condition proxy under source protocol"),
    "hold_time_min": ("ledger.synthesis.heating_time", "minute", "Recorded dwell duration, not total thermal-profile length"),
    "melting_point_c": ("ledger.precursors[].melting_point_c", "degree C", "Source melting/decomposition proxy; two sorted values per pair"),
    "electronegativity": ("mendeleev.element(cation).electronegativity('pauling')", "dimensionless", "Pauling electronegativity of curated representative element"),
    "atomic_radius_pm": ("mendeleev.element(cation).atomic_radius", "pm", "Tabulated atomic radius of representative element"),
    "atomic_number": ("mendeleev.element(cation).atomic_number", "dimensionless", "Proton count"),
    "atomic_weight": ("mendeleev.element(cation).atomic_weight", "relative atomic mass", "Standard atomic weight, rounded to three decimals"),
    "group": ("mendeleev.element(cation).group_id", "dimensionless", "Periodic-table group"),
    "period": ("mendeleev.element(cation).period", "dimensionless", "Periodic-table period"),
    "ox_state": ("scripts/build_precursor_table.py:CURATED", "dimensionless", "Formal representative-element oxidation state; mixed valence averaged and rounded"),
    "n_compound_type": ("scripts/build_precursor_table.py:CURATED", "count (0, 1, 2)", "Counts for oxide/peroxide/carbonate/hydroxide/phosphate/oxalate"),
    "compound_pair": ("sorted curated compound types", "categorical", "Text pair; excluded from Random Forest and logistic models"),
}


def audit_dataset(samples: list[dict], precursors: pd.DataFrame) -> dict:
    """Validate data without repairing labels, identifiers, units or missing values."""
    raw = build_reaction_table(samples)
    joint = filter_and_label(raw, verbose=False)
    complete = filter_and_label(raw, target="complete_only", verbose=False)
    expected = (1035, 956, 46, 237, 135)
    ids = set(joint.precursor_a) | set(joint.precursor_b)
    actual = (len(raw), len(joint), len(ids), int(joint.y.sum()), int(complete.y.sum()))
    if actual != expected:
        raise ValueError(f"Frozen population differs: observed {actual}, expected {expected}; do not relabel to match")
    if set(joint.category) != CATEGORIES or set(precursors.index) != ids:
        raise ValueError("Category or precursor inventory mismatch")
    if not raw.sample_id.is_unique or (joint.precursor_a == joint.precursor_b).any():
        raise ValueError("Duplicate sample IDs or self-pairs")
    if not joint.sample_id.equals(complete.sample_id):
        raise ValueError("Target populations differ")
    observed, cas = defaultdict(set), defaultdict(set)
    for sample in samples:
        for precursor in sample["precursors"]:
            observed[precursor["formula"]].add(precursor.get("melting_point_c"))
            cas[precursor["formula"]].add(precursor.get("cas_number"))
    consistency = []
    for formula in sorted(observed):
        values = observed[formula]
        if len(values) != 1 or None in values or next(iter(values)) != precursors.loc[formula, "melting_point_c"]:
            raise ValueError(f"Inconsistent ledger/table melting point: {formula}: {values}")
        if len(cas[formula]) != 1 or None in cas[formula]:
            raise ValueError(f"Inconsistent CAS identifier: {formula}")
        consistency.append({"formula": formula, "cas_number": next(iter(cas[formula])),
                            "melting_point_c": next(iter(values)), "n_distinct_values": len(values)})
    X = build_features(joint, precursors)
    swapped = joint.copy()
    swapped[["precursor_a", "precursor_b"]] = joint[["precursor_b", "precursor_a"]].to_numpy()
    pd.testing.assert_frame_equal(X, build_features(swapped, precursors), check_exact=True)
    perturbed = joint.copy()
    perturbed["y"], perturbed["category"] = 1 - joint.y, "unused_outcome"
    pd.testing.assert_frame_equal(X, build_features(perturbed, precursors), check_exact=True)
    if (joint.temperature_c < 0).any() or (joint.hold_time_min <= 0).any():
        raise ValueError("Implausible temperature or duration")
    counts = np.zeros(len(joint), dtype=int)
    for precursor, tr, te in leave_one_precursor_out(joint):
        if ((joint.iloc[tr].precursor_a == precursor) | (joint.iloc[tr].precursor_b == precursor)).any():
            raise ValueError("Held-out precursor appears in training")
        counts[te] += 1
    if not (counts == 2).all():
        raise ValueError("LOPO must evaluate each distinct-precursor reaction twice")
    relationship = joint[["sample_id", "temperature_c", "hold_time_min"]].copy()
    relationship["melting_point_min_c"] = X.melting_point_c_min
    relationship["melting_point_max_c"] = X.melting_point_c_max
    # Reproduce the source's Celsius-based scheduling formula, not a universal physical law.
    relationship["source_rule_temperature_c"] = (100 * np.floor((2 / 3) * X.melting_point_c_min / 100)).clip(200, 1100)
    relationship["rule_residual_c"] = joint.temperature_c - relationship.source_rule_temperature_c
    relationship["temperature_minus_mp_min_c"] = joint.temperature_c - X.melting_point_c_min
    relationship["temperature_minus_mp_max_c"] = joint.temperature_c - X.melting_point_c_max
    quality = []
    for sample in samples:
        if sample["sample_id"] not in set(joint.sample_id):
            continue
        xrd = (sample.get("characterization") or {}).get("xrd") or {}
        scans = xrd.get("scans") or []
        active = sample.get("active_scan_index")
        scan = scans[active] if active is not None and 0 <= active < len(scans) else {}
        cases = scan.get("refinement_cases") or []
        idx = scan.get("active_case_index")
        case = cases[idx] if idx is not None and 0 <= idx < len(cases) else {}
        quality.append({"sample_id": sample["sample_id"], "active_scan_status": scan.get("status"),
                        "human_quality_score": (case.get("verification") or {}).get("human_quality_score")})
    summary = {"original": len(raw), "filtered": len(joint), "precursors": len(ids),
               "folds": len(ids), "joint_positive": int(joint.y.sum()), "complete_positive": int(complete.y.sum()),
               "numeric_features": len(X.columns) - 1, "missing_feature_values": int(X.isna().sum().sum()),
               "rule_exact_matches": int(relationship.rule_residual_c.eq(0).sum()),
               "temperature_min_mp_pearson": float(joint.temperature_c.corr(X.melting_point_c_min)),
               "temperature_min_mp_spearman": float(joint.temperature_c.corr(X.melting_point_c_min, method="spearman")),
               "duplicate_unordered_pairs": int(joint.apply(lambda row: tuple(sorted((row.precursor_a, row.precursor_b))), axis=1).duplicated().sum()),
               "hold_time_counts": {str(k): int(v) for k, v in joint.hold_time_min.value_counts().items()}}
    categories = pd.DataFrame({"category": sorted(CATEGORIES)})
    categories["raw_count"] = categories.category.map(raw.category.value_counts()).fillna(0).astype(int)
    categories["filtered_count"] = categories.category.map(joint.category.value_counts()).fillna(0).astype(int)
    categories["joint_label"] = categories.category.isin(["partially_reacted", "completely_reacted"]).astype(int)
    categories["complete_label"] = categories.category.eq("completely_reacted").astype(int)
    return {"summary": summary, "categories": categories, "relationship": relationship,
            "precursor_consistency": pd.DataFrame(consistency), "quality": pd.DataFrame(quality),
            "missing": X.isna().sum().rename_axis("feature").reset_index(name="n_missing"),
            "ranges": X.select_dtypes("number").agg(["min", "max"]).T.rename_axis("feature").reset_index()}
