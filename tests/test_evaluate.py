"""Metric definitions, undefined cases and both OOF aggregation contracts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from genominers.evaluate import METRIC_NAMES, _metrics, average_oof_predictions, evaluate, fold_summary


def test_known_binary_metrics():
    result = _metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.8, 0.4, 0.9]))
    assert result["roc_auc"] == 0.75
    assert result["average_precision"] == pytest.approx(5 / 6)
    assert [result[k] for k in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 1]
    for key in ("balanced_accuracy", "precision", "recall", "f1"):
        assert result[key] == 0.5
    assert result["undefined_metrics"] == ""


@pytest.mark.parametrize("labels,probabilities,undefined", [
    ([0, 0], [0, 0], set(METRIC_NAMES)),
    ([0, 0], [1, 0], {"roc_auc", "average_precision", "balanced_accuracy", "recall"}),
    ([1, 1], [0, 0], {"roc_auc", "average_precision", "balanced_accuracy", "precision"}),
    ([1, 1], [1, 1], {"roc_auc", "average_precision", "balanced_accuracy"}),
    ([0, 1], [0, 0], {"precision"}),
])
def test_explicit_undefined_policy(labels, probabilities, undefined):
    result = _metrics(np.array(labels), np.array(probabilities))
    assert set(filter(None, result["undefined_metrics"].split(","))) == undefined
    assert result["tn"] + result["fp"] + result["fn"] + result["tp"] == len(labels)
    for metric in METRIC_NAMES:
        assert np.isnan(result[metric]) == (metric in undefined)


def test_probability_averaging_precedes_threshold_and_ranking():
    predictions = pd.DataFrame({"row": [0, 1, 0, 1], "fold": ["A", "A", "B", "B"],
                                "sample_id": ["r0", "r1", "r0", "r1"], "y": [0, 1, 0, 1],
                                "p": [0.0, 0.4, 0.8, 0.6]})
    unique = average_oof_predictions(predictions)
    assert unique.p.tolist() == pytest.approx([0.4, 0.5])
    assert unique.n_predictions.tolist() == [2, 2]
    assert unique.held_out_precursor_ids.tolist() == ["A|B", "A|B"]
    assert _metrics(predictions.y, predictions.p)["roc_auc"] == 0.5
    assert _metrics(unique.y, unique.p)["roc_auc"] == 1
    assert _metrics(unique.y, unique.p)["tp"] == 1  # Inclusive probability >= 0.5.
    predictions.loc[2, "y"] = 1
    with pytest.raises(ValueError, match="Inconsistent labels"):
        average_oof_predictions(predictions)


def test_evaluation_retains_single_class_test_folds_and_sample_ids():
    X = pd.DataFrame({"x": [1, 2, 3, 4]}, index=[10, 11, 12, 13])
    y = pd.Series([0, 0, 1, 1], index=X.index)
    metadata = pd.DataFrame({"sample_id": ["a", "b", "c", "d"], "precursor_a": ["P"] * 4,
                             "precursor_b": ["Q"] * 4})
    splits = [("negative", np.array([2, 3]), np.array([0, 1])),
              ("positive", np.array([0, 1]), np.array([2, 3]))]
    result = evaluate(lambda: DummyClassifier(strategy="prior"), X, y, splits, sample_metadata=metadata)
    assert len(result["per_fold"]) == 2
    assert result["per_fold"].roc_auc.isna().all()
    assert result["predictions"].sample_id.tolist() == ["a", "b", "c", "d"]
    assert result["predictions"].p.tolist() == [1, 1, 0, 0]
    assert result["pooled"]["roc_auc"] == 0
    assert result["per_fold"].n_train.tolist() == [2, 2]
    assert result["fold_summary"]["roc_auc_fold_n_undefined"] == 2


def test_fold_summary_metric_specific_denominators():
    table = pd.DataFrame({key: [0.2, 0.4, 0.6, np.nan] for key in METRIC_NAMES})
    table["precision"] = [np.nan, np.nan, 0.8, 1.0]
    summary = fold_summary(table)
    assert summary["roc_auc_fold_median"] == 0.4
    assert summary["roc_auc_fold_iqr"] == pytest.approx(0.2)
    assert summary["roc_auc_fold_n_defined"] == 3
    assert summary["precision_fold_median"] == 0.9
    assert summary["precision_fold_n_undefined"] == 2


@pytest.mark.parametrize("y,p", [([], []), ([2], [0.5]), ([0], [np.nan]), ([0], [1.1]), ([0, 1], [0.2])])
def test_invalid_metric_inputs_are_rejected(y, p):
    with pytest.raises(ValueError):
        _metrics(np.array(y), np.array(p))


def test_empty_and_overlapping_folds_are_rejected():
    X, y = pd.DataFrame({"x": [1, 2]}), np.array([0, 1])
    factory = lambda: DummyClassifier(strategy="prior")
    with pytest.raises(ValueError, match="No evaluation folds"):
        evaluate(factory, X, y, [])
    with pytest.raises(ValueError, match="overlapping"):
        evaluate(factory, X, y, [("bad", np.array([0, 1]), np.array([1]))])
