"""Binary-classification, latency, and resampling metrics.

Only numpy is used. Degenerate ratios in :func:`binary_metrics` return
``0.0`` instead of NaN/inf so downstream tables stay finite.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "confusion_counts",
    "binary_metrics",
    "latency_stats",
    "false_alarms_per_hour",
    "bootstrap_ci",
    "precision_recall_curve_points",
]


def _as_binary_array(values, name: str) -> np.ndarray:
    """Return ``values`` as a flat int64 array, requiring labels in {0, 1}."""
    try:
        arr = np.asarray(values)
    except Exception as exc:  # e.g. ragged sequences
        raise ValueError(f"{name} must be array-like of 0/1 labels") from exc

    arr = arr.ravel()

    if arr.dtype.kind == "b":
        return arr.astype(np.int64)

    if arr.dtype.kind not in "iuf":
        # Object / string / other dtypes: only accept values that convert
        # cleanly to floats (this still rejects labels such as 2 or "x").
        try:
            arr = np.asarray(values, dtype=float).ravel()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain only 0/1 labels") from exc

    if arr.dtype.kind == "f":
        if not np.all(np.isfinite(arr)) or not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"{name} must contain only 0/1 labels")
        return arr.astype(np.int64)

    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain only 0/1 labels")
    return arr.astype(np.int64)


def _paired_binary(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    yt = _as_binary_array(y_true, "y_true")
    yp = _as_binary_array(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length "
            f"(got {yt.size} and {yp.size})"
        )
    return yt, yp


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    """Return ``{"tp", "fp", "fn", "tn"}`` counts for binary 0/1 labels.

    Inputs may be array-like of 0/1 ints, 0.0/1.0 floats, or bools.
    Raises ``ValueError`` on length mismatch or labels outside {0, 1}.
    """
    yt, yp = _paired_binary(y_true, y_pred)
    tp = int(np.count_nonzero((yt == 1) & (yp == 1)))
    fp = int(np.count_nonzero((yt == 0) & (yp == 1)))
    fn = int(np.count_nonzero((yt == 1) & (yp == 0)))
    tn = int(np.count_nonzero((yt == 0) & (yp == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def binary_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy/precision/recall/F1/FPR/TPR/specificity/MCC.

    Keys: ``accuracy``, ``precision``, ``recall``, ``f1``, ``fpr``,
    ``tpr``, ``specificity``, ``mcc``. Any ratio with a zero denominator
    (e.g. precision when nothing is predicted positive, recall when there
    are no positives in truth, MCC on a single-class degenerate table)
    is defined as ``0.0`` -- never NaN or inf.
    """
    c = confusion_counts(y_true, y_pred)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    total = tp + fp + fn + tn

    def ratio(num: float, den: float) -> float:
        return float(num / den) if den > 0 else 0.0

    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    f1_denom = precision + recall
    f1 = float(2.0 * precision * recall / f1_denom) if f1_denom > 0 else 0.0

    mcc_denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = (
        float((tp * tn - fp * fn) / np.sqrt(mcc_denom_sq))
        if mcc_denom_sq > 0
        else 0.0
    )

    return {
        "accuracy": ratio(tp + tn, total),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": ratio(fp, fp + tn),
        "tpr": recall,
        "specificity": ratio(tn, tn + fp),
        "mcc": mcc,
    }


def latency_stats(latencies_s) -> dict:
    """Summary stats for latencies in seconds.

    Keys: ``n``, ``mean``, ``median``, ``p90``, ``p95``, ``max`` using
    numpy's linear-interpolation percentiles. Empty input returns
    ``n == 0`` and ``None`` for every other key. Non-finite values
    raise ``ValueError`` rather than silently producing NaN stats.
    """
    try:
        arr = np.asarray(latencies_s, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError("latencies_s must be array-like of numbers") from exc
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p95": None, "max": None}
    if not np.all(np.isfinite(arr)):
        raise ValueError("latencies_s must contain only finite values")
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.percentile(arr, 50, method="linear")),
        "p90": float(np.percentile(arr, 90, method="linear")),
        "p95": float(np.percentile(arr, 95, method="linear")),
        "max": float(np.max(arr)),
    }


def false_alarms_per_hour(n_false_events: int, total_noise_hours: float) -> float:
    """False alarms per hour: ``n_false_events / total_noise_hours``.

    Choice for degenerate durations: a negative duration, non-finite
    duration, negative event count always raises ``ValueError``;
    ``total_noise_hours == 0`` returns ``0.0`` when ``n_false_events == 0``
    and raises ``ValueError`` otherwise (0 hours of observation cannot
    support a positive event count). ``inf`` is never returned.
    """
    try:
        n = float(n_false_events)
    except (TypeError, ValueError) as exc:
        raise ValueError("n_false_events must be a non-negative integer") from exc
    if not np.isfinite(n) or n < 0 or not float(n).is_integer():
        raise ValueError("n_false_events must be a non-negative integer")

    try:
        hours = float(total_noise_hours)
    except (TypeError, ValueError) as exc:
        raise ValueError("total_noise_hours must be a non-negative number") from exc
    if not np.isfinite(hours) or hours < 0:
        raise ValueError("total_noise_hours must be a finite, non-negative number")
    if hours == 0:
        if n == 0:
            return 0.0
        raise ValueError(
            "total_noise_hours == 0 with positive n_false_events is undefined"
        )
    return float(n / hours)


def bootstrap_ci(values, n_boot: int = 1000, seed=42, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI ``(lo, hi)`` for the mean of ``values``.

    Resamples with replacement (size ``len(values)``) ``n_boot`` times
    using ``numpy.random.default_rng(seed)``, then takes the
    ``alpha/2`` and ``1 - alpha/2`` percentiles (linear interpolation)
    of the bootstrap means. Deterministic for a fixed ``seed``.
    Raises ``ValueError`` for empty/non-finite input, ``n_boot <= 0``,
    or ``alpha`` outside (0, 1).
    """
    try:
        arr = np.asarray(values, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError("values must be array-like of numbers") from exc
    if arr.size == 0:
        raise ValueError("bootstrap_ci requires at least one value")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite values")
    if isinstance(n_boot, bool) or int(n_boot) != n_boot or int(n_boot) <= 0:
        raise ValueError("n_boot must be a positive integer")
    if not (0.0 < float(alpha) < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")

    n_boot = int(n_boot)
    alpha = float(alpha)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, arr.size, size=arr.size)
        means[i] = arr[idx].mean()
    lo, hi = np.percentile(
        means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)], method="linear"
    )
    return (float(lo), float(hi))


def precision_recall_curve_points(y_true, scores):
    """Precision/recall points at each unique score threshold.

    Returns ``(precisions, recalls, thresholds)`` as float ndarrays.
    ``thresholds`` are the unique scores sorted descending; at threshold
    ``t`` a sample is predicted positive when ``score >= t``. Following
    the usual (e.g. scikit-learn) convention, ``precisions``/``recalls``
    have one extra trailing point ``(precision=1.0, recall=0.0)`` --
    the limit for a threshold above the maximum score -- so
    ``len(precisions) == len(recalls) == len(thresholds) + 1``.
    Undefined ratios (no positives predicted / no positives in truth)
    are ``0.0``. Raises ``ValueError`` on length mismatch, non-binary
    labels, empty input, or NaN scores.
    """
    yt = _as_binary_array(y_true, "y_true")
    try:
        sc = np.asarray(scores, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError("scores must be array-like of numbers") from exc
    if yt.shape != sc.shape:
        raise ValueError(
            f"y_true and scores must have the same length "
            f"(got {yt.size} and {sc.size})"
        )
    if yt.size == 0:
        raise ValueError("precision_recall_curve_points requires at least one sample")
    if np.any(np.isnan(sc)):
        raise ValueError("scores must not contain NaN")

    thresholds = np.unique(sc)[::-1]  # descending, ties collapsed
    n_pos = int(np.count_nonzero(yt == 1))

    precisions = np.empty(thresholds.size + 1, dtype=float)
    recalls = np.empty(thresholds.size + 1, dtype=float)
    for i, t in enumerate(thresholds):
        pred_pos = sc >= t
        tp = int(np.count_nonzero(pred_pos & (yt == 1)))
        fp = int(np.count_nonzero(pred_pos & (yt == 0)))
        precisions[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recalls[i] = tp / n_pos if n_pos > 0 else 0.0
    precisions[-1] = 1.0
    recalls[-1] = 0.0
    return precisions, recalls, thresholds.astype(float)
