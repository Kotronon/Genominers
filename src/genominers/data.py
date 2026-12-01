"""Step 1: load the ledger, build one row per reaction, filter, set the target.

Filtering (as presented at the kick-off): 1,035 reactions
  - 26 physical failures (flagged in the ledger)
  - 53 without a recorded heating temperature (no synthesis record)
  = 956 reactions.

Target y: 1 if both precursors ended up in one new compound
("partially_reacted" or "completely_reacted"), else 0
("unreacted" or "transformed", where one precursor changed on its own).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = REPO_ROOT / "data" / "raw" / "ledger_precursor_genome.json"

POSITIVE = {"partially_reacted", "completely_reacted"}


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
        outcome = (s.get("characterization") or {}).get("xrd", {}).get("outcome") or {}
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


def filter_and_label(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply the kick-off filtering and add the binary target y."""
    n0 = len(df)
    df = df[~df["physical_failure"]]
    n1 = len(df)
    df = df[df["temperature_c"].notna()]
    n2 = len(df)
    if df["category"].isna().any():
        raise ValueError("Unexpected: reactions without a category after filtering")
    df = df.copy()
    df["y"] = df["category"].isin(POSITIVE).astype(int)
    if verbose:
        print(f"{n0} reactions, minus {n0 - n1} physical failures, "
              f"minus {n1 - n2} without temperature, leaves {n2}; "
              f"{df['y'].sum()} positives ({df['y'].mean():.0%})")
    return df.reset_index(drop=True)


def load_dataset(path: str | Path = DEFAULT_LEDGER, verbose: bool = True) -> pd.DataFrame:
    """Convenience: ledger -> filtered, labelled table (956 rows)."""
    return filter_and_label(build_reaction_table(load_ledger(path)), verbose=verbose)
