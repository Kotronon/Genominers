"""Step 1: load the ledger, build one row per reaction, filter, set the target.

Filtering (as presented at the kick-off): 1,035 reactions
  - 26 physical failures (flagged in the ledger)
  - 53 without a recorded heating temperature (no synthesis record)
  = 956 reactions.

Target y, two versions (the dataset authors recommend reporting both):
  "joint_compound" (default): 1 if both precursors ended up in one new
      compound, i.e. "partially_reacted" or "completely_reacted"
  "complete_only": 1 only for "completely_reacted"
In both, "unreacted" and "transformed" (one precursor changed on its own)
are 0.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = REPO_ROOT / "data" / "raw" / "ledger_precursor_genome.json"

TARGETS = {
    "joint_compound": {"partially_reacted", "completely_reacted"},
    "complete_only": {"completely_reacted"},
}
CATEGORIES = {"unreacted", "transformed", "partially_reacted", "completely_reacted"}


def load_ledger(path: str | Path = DEFAULT_LEDGER) -> list[dict]:
    """Return the list of sample records from the ledger JSON."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first.")
    with open(path) as f:
        samples = json.load(f)["samples"]
    return list(samples.values()) if isinstance(samples, dict) else samples


def build_reaction_table(samples: list[dict]) -> pd.DataFrame:
    """One row per reaction (all 1,035), no filtering yet."""
    rows = []
    for s in samples:
        syn = s.get("synthesis") or {}
        xrd = (s.get("characterization") or {}).get("xrd") or {}
        outcome = xrd.get("outcome") or {}
        sample_category = (s.get("outcome") or {}).get("reaction_category")
        if sample_category is not None and sample_category != outcome.get("reaction_category"):
            raise ValueError(f"Outcome locations disagree for {s['sample_id']}; audit the ledger version")
        if len(s.get("precursors") or []) != 2:
            raise ValueError(f"Expected two precursors for {s['sample_id']}")
        a, b = s["precursors"][0], s["precursors"][1]
        rows.append({
            "sample_id": s["sample_id"],
            "precursor_a": a["formula"],
            "precursor_b": b["formula"],
            "temperature_c": syn.get("heating_temperature"),
            "hold_time_min": syn.get("heating_time"),
            "reaction_energy_ev_atom": s.get("reaction_energy_ev_per_atom"),
            "category": outcome.get("reaction_category"),
            "physical_failure": s.get("physical_failure") is not None,
        })
    return pd.DataFrame(rows)


def filter_and_label(df: pd.DataFrame, target: str = "joint_compound",
                     verbose: bool = True) -> pd.DataFrame:
    """Apply the kick-off filtering and add the binary target y.

    target: "joint_compound" (default) or "complete_only", see module docstring.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {list(TARGETS)}")
    n0 = len(df)
    df = df[~df["physical_failure"]]
    n1 = len(df)
    df = df[df["temperature_c"].notna()]
    n2 = len(df)
    if df["category"].isna().any():
        raise ValueError("Unexpected: reactions without a category after filtering")
    unknown = set(df["category"]) - CATEGORIES
    if unknown:
        raise ValueError(f"Unknown reaction categories: {sorted(unknown)}")
    if df["sample_id"].isna().any() or not df["sample_id"].is_unique:
        raise ValueError("Sample identifiers must be present and unique")
    df = df.copy()
    df["y"] = df["category"].isin(TARGETS[target]).astype(int)
    if verbose:
        print(f"{n0} reactions, minus {n0 - n1} physical failures, "
              f"minus {n1 - n2} without temperature, leaves {n2}; "
              f"target '{target}': {df['y'].sum()} positives ({df['y'].mean():.0%})")
    return df.reset_index(drop=True)


def load_dataset(path: str | Path = DEFAULT_LEDGER, target: str = "joint_compound",
                 verbose: bool = True) -> pd.DataFrame:
    """Convenience: ledger -> filtered, labelled table (956 rows)."""
    return filter_and_label(build_reaction_table(load_ledger(path)), target=target,
                            verbose=verbose)
