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

import pandas as pd

from .data import REPO_ROOT

PRECURSOR_TABLE = REPO_ROOT / "tables" / "precursors.csv"

NUMERIC_PROPS = ["melting_point_c", "electronegativity", "atomic_radius_pm",
                 "atomic_number", "atomic_weight", "group", "period", "ox_state"]
COMPOUND_TYPES = ["oxide", "peroxide", "carbonate", "hydroxide", "phosphate", "oxalate"]

ENERGY = ["reaction_energy_ev_atom"]
CONDITIONS = ["temperature_c", "hold_time_min"]


def load_precursor_table(path: str | Path = PRECURSOR_TABLE) -> pd.DataFrame:
    return pd.read_csv(path).set_index("formula")


def build_features(df: pd.DataFrame, precursors: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return the feature table (same row order as df)."""
    if precursors is None:
        precursors = load_precursor_table()
    a = precursors.loc[df["precursor_a"]].reset_index(drop=True)
    b = precursors.loc[df["precursor_b"]].reset_index(drop=True)

    X = pd.DataFrame(index=df.index)
    for prop in NUMERIC_PROPS:
        va, vb = a[prop].to_numpy(), b[prop].to_numpy()
        X[f"{prop}_min"] = pd.Series(va).combine(pd.Series(vb), min).to_numpy()
        X[f"{prop}_max"] = pd.Series(va).combine(pd.Series(vb), max).to_numpy()
    for ctype in COMPOUND_TYPES:
        X[f"n_{ctype}"] = ((a["compound"] == ctype).astype(int)
                           + (b["compound"] == ctype).astype(int)).to_numpy()
    X["compound_pair"] = ["+".join(sorted(p)) for p in zip(a["compound"], b["compound"])]

    for col in ENERGY + CONDITIONS:
        X[col] = df[col].to_numpy()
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
