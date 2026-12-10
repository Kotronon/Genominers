"""Audit invariants, both label definitions and ablation configuration safety."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.audit import audit_dataset
from genominers.data import CATEGORIES, build_reaction_table, filter_and_label, load_dataset, load_ledger
from genominers.experiments import RF_PARAMETERS, random_forest
from genominers.features import ablation_feature_sets, build_features, feature_sets, load_precursor_table


@pytest.fixture(scope="module")
def ledger():
    return load_ledger()


def test_read_only_audit_and_ledger_table_consistency(ledger):
    audit = audit_dataset(ledger, load_precursor_table())
    assert audit["summary"]["rule_exact_matches"] == 755
    assert audit["summary"]["missing_feature_values"] == 0
    assert len(audit["precursor_consistency"]) == 46
    assert audit["precursor_consistency"].n_distinct_values.eq(1).all()
    assert len(audit["quality"]) == 956


@pytest.mark.parametrize("target,positive", [("joint_compound", {"partially_reacted", "completely_reacted"}),
                                            ("complete_only", {"completely_reacted"})])
def test_every_category_maps_explicitly(target, positive):
    df = load_dataset(target=target, verbose=False)
    assert set(df.category) == CATEGORIES
    for category in CATEGORIES:
        assert df.loc[df.category == category, "y"].eq(int(category in positive)).all()


def test_unknown_categories_and_duplicate_ids_fail_instead_of_becoming_negative(ledger):
    raw = build_reaction_table(ledger)
    raw.loc[raw.temperature_c.notna() & ~raw.physical_failure, "category"] = "unexpected"
    with pytest.raises(ValueError, match="Unknown reaction categories"):
        filter_and_label(raw, verbose=False)
    df = load_dataset(verbose=False)
    df.loc[1, "sample_id"] = df.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="unique"):
        filter_and_label(df, verbose=False)


def test_conflicting_outcome_locations_fail(ledger):
    import copy
    sample = copy.deepcopy(ledger[0])
    sample["outcome"]["reaction_category"] = "unexpected"
    with pytest.raises(ValueError, match="Outcome locations disagree"):
        build_reaction_table([sample])


def test_all_ablation_sets_preserve_baseline_and_exact_removals():
    X = build_features(load_dataset(verbose=False))
    groups = ablation_feature_sets(X)
    assert len(groups) == 12
    assert groups["all_features"] == feature_sets(X)["energy + conditions + chemistry"]
    assert len(groups["all_features"]) == 25
    assert groups["melting_point_only"] == ["melting_point_c_min", "melting_point_c_max"]
    full = set(groups["all_features"])
    assert set(groups["without_temperature"]) == full - {"temperature_c"}
    assert set(groups["without_melting_point"]) == full - set(groups["melting_point_only"])
    assert set(groups["without_temperature_and_melting_point"]) == full - {"temperature_c", *groups["melting_point_only"]}
    assert set(groups["conditions_chemistry"]) == set(groups["conditions_only"]) | set(groups["chemistry_only"])
    for columns in groups.values():
        assert len(columns) == len(set(columns))
        assert not {"y", "category", "sample_id", "compound_pair", "physical_failure"}.intersection(columns)
    for parameter, value in RF_PARAMETERS.items():
        assert random_forest().get_params()[parameter] == value


def test_missing_or_ambiguous_precursors_are_rejected():
    df, precursors = load_dataset(verbose=False), load_precursor_table()
    precursors.loc["Ag2O", "melting_point_c"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        build_features(df, precursors)
    precursors = load_precursor_table()
    with pytest.raises(ValueError, match="unique"):
        build_features(df, pd.concat([precursors, precursors.iloc[:1]]))
    df.loc[0, "precursor_a"] = "unknown"
    with pytest.raises(ValueError, match="Unknown precursor"):
        build_features(df)


def test_outcome_and_identifiers_never_enter_feature_values():
    df = load_dataset(verbose=False)
    X = build_features(df)
    changed = df.copy()
    changed["y"] = 1 - changed.y
    changed["category"] = "completely_reacted"
    changed["sample_id"] = "ignored_identifier"
    pd.testing.assert_frame_equal(X, build_features(changed), check_exact=True)
