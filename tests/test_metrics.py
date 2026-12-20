"""Tests for withoutml.metrics (numpy only, no sklearn)."""

import math

import numpy as np
import pytest

from withoutml.metrics import (
    binary_metrics,
    bootstrap_ci,
    confusion_counts,
    false_alarms_per_hour,
    latency_stats,
    precision_recall_curve_points,
)


# ---------------------------------------------------------------------------
# confusion_counts
# ---------------------------------------------------------------------------

def test_confusion_counts_known_matrix():
    c = confusion_counts([1, 1, 0, 0], [1, 0, 1, 0])
    assert c == {"tp": 1, "fp": 1, "fn": 1, "tn": 1}
    assert all(isinstance(v, int) for v in c.values())


def test_confusion_counts_accepts_bool_and_float_labels():
    assert confusion_counts([True, False, True], [1, 0, 0]) == {
        "tp": 1, "fp": 0, "fn": 1, "tn": 1,
    }
    assert confusion_counts([1.0, 0.0], [0.0, 0.0]) == {
        "tp": 0, "fp": 0, "fn": 1, "tn": 1,
    }
    assert confusion_counts(np.array([1, 0]), np.array([1, 1])) == {
        "tp": 1, "fp": 1, "fn": 0, "tn": 0,
    }


@pytest.mark.parametrize(
    "y_true,y_pred",
    [
        ([1, 0], [1]),            # length mismatch
        ([1, 0, 1], [1, 0]),      # length mismatch
        ([1, 2], [1, 0]),         # label outside {0, 1}
        ([1, -1], [1, 0]),
        ([1, 0.5], [1, 0]),
        ([1, 0], [1, 7]),
        ([1, float("nan")], [1, 0]),
    ],
)
def test_confusion_counts_rejects_bad_inputs(y_true, y_pred):
    with pytest.raises(ValueError):
        confusion_counts(y_true, y_pred)
    with pytest.raises(ValueError):
        binary_metrics(y_true, y_pred)


# ---------------------------------------------------------------------------
# binary_metrics
# ---------------------------------------------------------------------------

def test_binary_metrics_known_matrix():
    m = binary_metrics([1, 1, 0, 0], [1, 0, 1, 0])
    assert set(m) == {
        "accuracy", "precision", "recall", "f1",
        "fpr", "tpr", "specificity", "mcc",
    }
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)
    assert m["tpr"] == pytest.approx(0.5)
    assert m["fpr"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.5)
    assert m["mcc"] == pytest.approx(0.0)


def test_binary_metrics_perfect_predictions():
    m = binary_metrics([1, 1, 0, 0, 1, 0], [1, 1, 0, 0, 1, 0])
    for key in ("accuracy", "precision", "recall", "f1", "tpr", "specificity", "mcc"):
        assert m[key] == pytest.approx(1.0), key
    # A perfect classifier makes no false alarms, so FPR is 0 (not 1).
    assert m["fpr"] == pytest.approx(0.0)


def test_binary_metrics_all_negative_predictions_on_mixed_truth():
    m = binary_metrics([1, 1, 0, 0], [0, 0, 0, 0])
    assert m["precision"] == 0.0  # undefined ratio -> 0.0, not NaN
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert m["tpr"] == 0.0
    assert m["fpr"] == 0.0
    assert m["specificity"] == 1.0
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["mcc"] == 0.0


def test_binary_metrics_all_negative_truth_and_predictions():
    m = binary_metrics([0, 0, 0], [0, 0, 0])
    assert m["accuracy"] == 1.0
    assert m["recall"] == 0.0
    assert m["precision"] == 0.0
    assert m["specificity"] == 1.0
    assert m["fpr"] == 0.0


def test_binary_metrics_rates_and_mcc_hand_checked():
    # tp=1, fp=1, fn=0, tn=2
    m = binary_metrics([1, 0, 0, 0], [1, 1, 0, 0])
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(1 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["mcc"] == pytest.approx(2 / math.sqrt(12))


def test_binary_metrics_never_nan_or_inf():
    cases = [
        ([1, 1, 0, 0], [1, 0, 1, 0]),
        ([1, 1, 0, 0], [1, 1, 0, 0]),
        ([1, 1, 0, 0], [0, 0, 0, 0]),
        ([0, 0], [0, 0]),
        ([1, 1], [1, 1]),   # no negatives at all
        ([1, 1], [0, 0]),
        ([0, 0], [1, 1]),   # no positives, all false alarms
        ([], []),
    ]
    for y_true, y_pred in cases:
        for value in binary_metrics(y_true, y_pred).values():
            assert isinstance(value, float)
            assert math.isfinite(value)


# ---------------------------------------------------------------------------
# latency_stats
# ---------------------------------------------------------------------------

def test_latency_stats_percentiles():
    s = latency_stats([0.1 * i for i in range(1, 11)])  # 0.1 .. 1.0
    assert s["n"] == 10
    assert s["mean"] == pytest.approx(0.55)
    assert s["median"] == pytest.approx(0.55)
    # Linear interpolation: index (n-1)*0.90 = 8.1 -> 0.91;
    # index (n-1)*0.95 = 8.55 -> 0.955.
    assert s["p90"] == pytest.approx(0.91)
    assert s["p95"] == pytest.approx(0.955)
    assert s["max"] == pytest.approx(1.0)


def test_latency_stats_empty():
    assert latency_stats([]) == {
        "n": 0, "mean": None, "median": None, "p90": None, "p95": None, "max": None,
    }


def test_latency_stats_single_value():
    s = latency_stats([2.5])
    assert s["n"] == 1
    for key in ("mean", "median", "p90", "p95", "max"):
        assert s[key] == pytest.approx(2.5)


def test_latency_stats_rejects_non_finite():
    with pytest.raises(ValueError):
        latency_stats([0.1, float("nan")])
    with pytest.raises(ValueError):
        latency_stats([float("inf")])


# ---------------------------------------------------------------------------
# false_alarms_per_hour
# ---------------------------------------------------------------------------

def test_false_alarms_per_hour_arithmetic():
    assert false_alarms_per_hour(3, 2.0) == pytest.approx(1.5)
    assert false_alarms_per_hour(10, 4.0) == pytest.approx(2.5)
    assert false_alarms_per_hour(0, 2.0) == 0.0
    assert false_alarms_per_hour(1, 0.5) == pytest.approx(2.0)


def test_false_alarms_per_hour_documented_degenerate_choice():
    # Chosen contract: hours == 0 with no events -> 0.0; hours == 0 with
    # events -> ValueError (never inf); negative hours -> ValueError.
    assert false_alarms_per_hour(0, 0.0) == 0.0
    with pytest.raises(ValueError):
        false_alarms_per_hour(1, 0.0)
    with pytest.raises(ValueError):
        false_alarms_per_hour(0, -1.0)
    with pytest.raises(ValueError):
        false_alarms_per_hour(3, -0.5)
    with pytest.raises(ValueError):
        false_alarms_per_hour(-1, 2.0)


# ---------------------------------------------------------------------------
# bootstrap_ci
# ---------------------------------------------------------------------------

def test_bootstrap_ci_deterministic_same_seed():
    a = bootstrap_ci(list(range(1, 11)), n_boot=1000, seed=42)
    b = bootstrap_ci(list(range(1, 11)), n_boot=1000, seed=42)
    assert a == b
    assert a[0] < a[1]


def test_bootstrap_ci_different_seed_differs():
    a = bootstrap_ci(list(range(1, 11)), n_boot=1000, seed=42)
    b = bootstrap_ci(list(range(1, 11)), n_boot=1000, seed=7)
    assert a != b


def test_bootstrap_ci_brackets_mean():
    values = list(range(1, 11))  # mean 5.5
    lo, hi = bootstrap_ci(values, n_boot=1000, seed=42)
    assert lo <= float(np.mean(values)) <= hi
    # Tighter alpha -> wider interval.
    lo90, hi90 = bootstrap_ci(values, n_boot=1000, seed=42, alpha=0.10)
    assert lo90 >= lo and hi90 <= hi


def test_bootstrap_ci_constant_values():
    assert bootstrap_ci([4.0, 4.0, 4.0], n_boot=100, seed=42) == (4.0, 4.0)


def test_bootstrap_ci_rejects_bad_inputs():
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], alpha=1.0)


# ---------------------------------------------------------------------------
# precision_recall_curve_points
# ---------------------------------------------------------------------------

def test_pr_curve_endpoints_perfect_ranking():
    precisions, recalls, thresholds = precision_recall_curve_points(
        [1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]
    )
    # Unique thresholds, descending.
    assert list(thresholds) == pytest.approx([0.9, 0.8, 0.2, 0.1])
    # sklearn-style trailing point (precision=1, recall=0).
    assert len(precisions) == len(recalls) == len(thresholds) + 1
    assert list(recalls) == pytest.approx([0.5, 1.0, 1.0, 1.0, 0.0])
    assert list(precisions) == pytest.approx([1.0, 1.0, 2 / 3, 0.5, 1.0])
    # Endpoints: at the lowest threshold every positive is recovered;
    # the appended final point is (precision 1.0, recall 0.0).
    assert recalls[-2] == 1.0
    assert (precisions[-1], recalls[-1]) == (1.0, 0.0)
    assert np.all(np.diff(thresholds) < 0)


def test_pr_curve_tied_scores_collapse_to_one_threshold():
    precisions, recalls, thresholds = precision_recall_curve_points(
        [1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5]
    )
    assert list(thresholds) == pytest.approx([0.5])
    assert precisions[0] == pytest.approx(0.5)  # prevalence at the only threshold
    assert recalls[0] == pytest.approx(1.0)
    assert len(precisions) == len(recalls) == 2


def test_pr_curve_rejects_bad_inputs():
    with pytest.raises(ValueError):
        precision_recall_curve_points([1, 0], [0.5])          # length mismatch
    with pytest.raises(ValueError):
        precision_recall_curve_points([1, 2], [0.5, 0.4])     # non-binary label
    with pytest.raises(ValueError):
        precision_recall_curve_points([], [])                 # empty
    with pytest.raises(ValueError):
        precision_recall_curve_points([1, 0], [0.5, float("nan")])
