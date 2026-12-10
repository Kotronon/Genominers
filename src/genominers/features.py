"""Step 2: build the feature table, one row per reaction.

Per precursor (from tables/precursors.csv): melting point, cation
electronegativity, atomic radius, atomic number, atomic weight, group,
period, oxidation state, compound type.

Order independence: the pair (A, B) must give the same row as (B, A).
For every numeric precursor property we therefore use the smaller and the
larger of the two values ("_min", "_max") instead of "A" and "B".
Compound types become counts (how many of the two precursors are a
carbonate, an oxide, ...) plus one sorted text label for CatBoost.

Per reaction: heating temperature, hold time, DFT reaction energy.

Feature groups (for comparing inputs, Objective 2):
  energy      reaction energy only
  conditions  temperature and hold time
  chemistry   all precursor properties
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import REPO_ROOT

PRECURSOR_TABLE = REPO_ROOT / "tables" / "precursors.csv"

NUMERIC_PROPS = ["melting_point_c", "electronegativity", "atomic_radius_pm",
                 "atomic_number", "atomic_weight", "group", "period", "ox_state"]
COMPOUND_TYPES = ["oxide", "peroxide", "carbonate", "hydroxide", "phosphate", "oxalate"]

ENERGY = ["reaction_energy_ev_atom"]
CONDITIONS = ["temperature_c", "hold_time_min"]


def load_precursor_table(path: str | Path = PRECURSOR_TABLE) -> pd.DataFrame:
    table = pd.read_csv(path).set_index("formula")
    validate_precursors(table)
    return table


def validate_precursors(precursors: pd.DataFrame) -> None:
    """Reject ambiguous identifiers, missing properties and unknown families."""
    if not precursors.index.is_unique or precursors.index.isna().any():
        raise ValueError("Precursor formulas must be present and unique")
    if not np.isfinite(precursors[NUMERIC_PROPS].to_numpy(dtype=float)).all():
        raise ValueError("Precursor properties must be finite; no implicit imputation")
    if not precursors["compound"].isin(COMPOUND_TYPES).all():
        raise ValueError("Unknown precursor compound type")


def build_features(df: pd.DataFrame, precursors: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the feature table (same row order as df)."""
    if precursors is None:
        precursors = load_precursor_table()
    else:
        validate_precursors(precursors)
    missing = (set(df["precursor_a"]) | set(df["precursor_b"])) - set(precursors.index)
    if missing:
        raise ValueError(f"Unknown precursor identifiers: {sorted(missing)}")
    a = precursors.loc[df["precursor_a"]].reset_index(drop=True)
    b = precursors.loc[df["precursor_b"]].reset_index(drop=True)

    X = pd.DataFrame(index=df.index)
    for prop in NUMERIC_PROPS:
        va, vb = a[prop].to_numpy(), b[prop].to_numpy()
        X[f"{prop}_min"] = np.minimum(va, vb)
        X[f"{prop}_max"] = np.maximum(va, vb)
    for ctype in COMPOUND_TYPES:
        X[f"n_{ctype}"] = ((a["compound"] == ctype).astype(int)
                           + (b["compound"] == ctype).astype(int)).to_numpy()
    X["compound_pair"] = ["+".join(sorted(p)) for p in zip(a["compound"], b["compound"])]

    for col in ENERGY + CONDITIONS:
        X[col] = df[col].to_numpy()
    if not np.isfinite(X.drop(columns="compound_pair").to_numpy(dtype=float)).all():
        raise ValueError("Non-finite model features; no implicit imputation")
    return X


def chemistry_columns(X: pd.DataFrame, categorical: bool = False) -> list[str]:
    cols = [f"{prop}_{agg}" for prop in NUMERIC_PROPS for agg in ("min", "max")]
    cols += [f"n_{ctype}" for ctype in COMPOUND_TYPES]
    return cols + (["compound_pair"] if categorical else [])


def feature_sets(X: pd.DataFrame, categorical: bool = False) -> dict[str, list[str]]:
    """The input sets for the step-by-step comparison on the methodology slide.

    categorical=True adds the text column compound_pair (for CatBoost);
    leave it False for scikit-learn models.
    """
    chem = chemistry_columns(X, categorical)
    return {
        "energy": ENERGY,
        "energy + conditions": ENERGY + CONDITIONS,
        "energy + conditions + chemistry": ENERGY + CONDITIONS + chem,
    }


def ablation_feature_sets(X: pd.DataFrame) -> dict[str, list[str]]:
    """Return all predefined Random Forest feature sets."""

    energy = list(ENERGY)
    conditions = list(CONDITIONS)
    chemistry = chemistry_columns(X, categorical=False)

    all_features = energy + conditions + chemistry

    melting = [col for col in chemistry if col.startswith("melting_point_c_")]

    feature_groups = {
        # Seven main combinations
        "energy_only": energy,
        "conditions_only": conditions,
        "chemistry_only": chemistry,
        "energy_conditions": energy + conditions,
        "energy_chemistry": energy + chemistry,
        "conditions_chemistry": conditions + chemistry,
        "all_features": all_features,
        # Additional targeted experiments
        "temperature_only": ["temperature_c"],
        "melting_point_only": melting,
        "without_temperature": [col for col in all_features if col != "temperature_c"],
        "without_melting_point": [col for col in all_features if col not in melting],
        "without_temperature_and_melting_point": [col for col in all_features if col != "temperature_c" and col not in melting],
    }

    for name, columns in feature_groups.items():
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"Empty or duplicate feature set: {name}")
        missing = set(columns) - set(X.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {missing}")

    return feature_groups
