"""Checks that the foundation does what the kick-off slides promise.

Run with:  pytest -q
(needs data/raw/ledger_precursor_genome.json, see scripts/download_data.py)
"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.data import load_dataset  # noqa: E402
from genominers.features import build_features, load_precursor_table  # noqa: E402
from genominers.splits import leave_one_element_out, leave_one_precursor_out  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return load_dataset(verbose=False)


def test_filtering_matches_kickoff(df):
    assert len(df) == 956
    assert df["y"].sum() == 237
    assert df["temperature_c"].notna().all()
    assert (df["hold_time_min"] == 240).sum() == 206


def test_features_are_order_independent(df):
    X = build_features(df)
    swapped = df.rename(columns={"precursor_a": "precursor_b", "precursor_b": "precursor_a"})
    X_swapped = build_features(swapped)
    assert X.equals(X_swapped)
    numeric = X.drop(columns="compound_pair")
    assert not numeric.isna().any().any(), "missing values in features"


def test_leave_one_precursor_out_has_no_leakage(df):
    folds = list(leave_one_precursor_out(df))
    assert len(folds) == 46
    for p, tr, te in folds:
        train = df.iloc[tr]
        test = df.iloc[te]
        assert not ((train["precursor_a"] == p) | (train["precursor_b"] == p)).any()
        assert ((test["precursor_a"] == p) | (test["precursor_b"] == p)).all()
        assert len(np.intersect1d(tr, te)) == 0
        assert len(tr) + len(te) == len(df)
    # every reaction is tested exactly twice (once per precursor)
    counts = np.bincount(np.concatenate([te for _, _, te in folds]), minlength=len(df))
    assert (counts == 2).all()


def test_leave_one_element_out_has_no_leakage(df):
    prec = load_precursor_table()
    elements = {f: set(e.split()) for f, e in prec["elements"].items()}
    for el, tr, te in leave_one_element_out(df, prec):
        train = df.iloc[tr]
        assert not any(el in elements[a] or el in elements[b]
                       for a, b in zip(train["precursor_a"], train["precursor_b"]))
        assert len(tr) + len(te) == len(df)


def test_feature_sets_have_no_duplicates(df):
    from genominers.features import feature_sets
    X = build_features(df)
    for name, cols in feature_sets(X, categorical=True).items():
        assert len(cols) == len(set(cols)), name
        assert set(cols) <= set(X.columns), name


def test_strict_target():
    strict = load_dataset(target="complete_only", verbose=False)
    assert len(strict) == 956
    assert strict["y"].sum() == 135
