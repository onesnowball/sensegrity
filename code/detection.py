"""
Detection: window residuals, run scoring, threshold calibration, metrics.

Two-stage percentile threshold (calibrated on clean val runs):

  Stage 1 — Window threshold (X):
    Pool all window residuals from all clean val runs.
    X = p99 of that pooled distribution.
    Interpretation: only ~1% of normal windows should exceed X.

  Stage 2 — Run threshold (Y):
    For each clean val run, compute fraction of its windows that exceed X.
    Y = p95 of those per-run fractions.
    Interpretation: only ~5% of normal runs should have more than Y fraction
    of their windows exceed X.

  Decision: flag a test run as attacked if
    fraction_of_windows_exceeding_X  >  Y

No attacked val scores are needed at calibration time.
"""

import numpy as np
import torch
from typing import Any, Dict, List, Tuple
from sklearn.metrics import roc_auc_score


# ============================================================================
# Window-level residuals
# ============================================================================

def compute_window_residuals_signal(
    model: torch.nn.Module,
    run_raw: Dict[str, np.ndarray],
    input_sensors: List[str],
    target_sensor: str,
    stats: Dict[str, Tuple[float, float]],
    window_size: int,
    stride: int,
    device: str,
) -> List[float]:
    """
    Per-window MSE residuals in normalised signal space.

    Input: 7-channel tensor [curr_sensors(n), prev_sensors(n), pos(1)]
    Previous window = zeros for the first window of each run.
    """
    model.eval()
    length    = len(run_raw[target_sensor])
    residuals = []

    if length < window_size:
        return residuals

    mu_t, sigma_t = stats[target_sensor]

    normed = {
        s: (np.asarray(run_raw[s], dtype=np.float32) - stats[s][0]) / stats[s][1]
        for s in input_sensors
    }

    starts = list(range(0, length - window_size + 1, stride))

    with torch.no_grad():
        for i, start in enumerate(starts):
            end         = start + window_size
            curr_inputs = np.stack([normed[s][start:end] for s in input_sensors])

            if i == 0:
                prev_inputs = np.zeros_like(curr_inputs)
            else:
                ps          = starts[i - 1]
                prev_inputs = np.stack(
                    [normed[s][ps:ps + window_size] for s in input_sensors])

            pos  = np.full((1, window_size),
                           fill_value=start / max(1, length - 1),
                           dtype=np.float32)
            x_np = np.concatenate([curr_inputs, prev_inputs, pos], axis=0)
            x    = torch.tensor(x_np, dtype=torch.float32).unsqueeze(0).to(device)

            y_pred   = model(x).squeeze(0).cpu().numpy()
            y_true   = (np.asarray(run_raw[target_sensor][start:end],
                                   dtype=np.float32) - mu_t) / sigma_t
            residuals.append(float(np.mean((y_pred - y_true) ** 2)))

    return residuals


def compute_run_residuals(
    model: torch.nn.Module,
    cache: Dict,
    run_ids: List[Any],
    input_sensors: List[str],
    target_sensor: str,
    stats: Dict[str, Tuple[float, float]],
    window_size: int,
    stride: int,
    device: str,
    **_kwargs,
) -> Dict[Any, List[float]]:
    """Per-run window residual lists."""
    return {
        rid: compute_window_residuals_signal(
            model, cache[rid]["raw"], input_sensors, target_sensor,
            stats, window_size, stride, device,
        )
        for rid in run_ids
    }


def compute_scores_clean(
    model: torch.nn.Module,
    cache: Dict,
    run_ids: List[Any],
    input_sensors: List[str],
    target_sensor: str,
    stats: Dict[str, Tuple[float, float]],
    window_size: int,
    stride: int,
    device: str,
    **_kwargs,
) -> np.ndarray:
    """Flat array of window residuals for all clean runs (for window AUROC)."""
    scores = []
    for rid in run_ids:
        scores.extend(
            compute_window_residuals_signal(
                model, cache[rid]["raw"], input_sensors, target_sensor,
                stats, window_size, stride, device,
            )
        )
    return np.asarray(scores, dtype=float)


# ============================================================================
# Run-level scoring
# ============================================================================

def compute_run_scores(
    run_residuals: Dict[Any, List[float]],
) -> Dict[Any, float]:
    """Per-run score = mean of window residuals (kept for backward compat)."""
    return {
        rid: float(np.mean(residuals)) if residuals else 0.0
        for rid, residuals in run_residuals.items()
    }


def compute_run_fraction_scores(
    run_residuals: Dict[Any, List[float]],
    window_tau: float,
) -> Dict[Any, float]:
    """
    Per-run score = fraction of windows whose residual exceeds window_tau (X).
    This is the score used with the two-stage threshold.
    """
    scores = {}
    for rid, residuals in run_residuals.items():
        if residuals:
            arr = np.array(residuals, dtype=float)
            scores[rid] = float(np.mean(arr > window_tau))
        else:
            scores[rid] = 0.0
    return scores


# ============================================================================
# Threshold — two-stage percentile on clean val runs
# ============================================================================

def select_threshold(
    clean_val_run_residuals: Dict[Any, List[float]],
    attacked_val_run_residuals: Dict[Any, List[float]] = None,  # ignored, kept for API compat
    fpr: float = 0.05,
    window_pct: float = 99.0,
    run_pct: float = 95.0,
) -> Tuple[float, Dict]:
    """
    Two-stage percentile threshold calibrated on clean val runs.

    Stage 1 — Window threshold X:
        Pool all window residuals across all clean val runs.
        X = p{window_pct} of the pooled distribution (~p99 by default).
        Only ~(100-window_pct)% of normal windows should exceed X.

    Stage 2 — Run threshold Y:
        For each clean val run compute frac = fraction of windows > X.
        Y = p{run_pct} of those per-run fractions (~p95 by default).
        Only ~(100-run_pct)% of normal runs should have fraction > Y.

    Decision at test time:
        fraction_of_windows_exceeding_X  >  Y  →  flag as attacked.

    Returns:
        threshold : float — Y (the run-level fraction threshold, stored as
                    run_thresholds[sensor] for backward compat)
        info      : dict  — includes window_tau (X), run_tau (Y), and stats
    """
    # Pool all window residuals
    all_windows = []
    for r in clean_val_run_residuals.values():
        all_windows.extend(r)

    if len(all_windows) == 0:
        return 0.0, {'method': 'failed_empty'}

    all_windows = np.array(all_windows, dtype=float)
    window_tau  = float(np.percentile(all_windows, window_pct))

    # Per-run violation fractions
    fractions = []
    for r in clean_val_run_residuals.values():
        if r:
            arr = np.array(r, dtype=float)
            fractions.append(float(np.mean(arr > window_tau)))

    if len(fractions) == 0:
        return 0.0, {'method': 'failed_no_runs'}

    fractions = np.array(fractions)
    run_tau   = float(np.percentile(fractions, run_pct))

    # Guard: if run_tau == 0 (all clean val runs have zero anomalous windows,
    # which happens when the reconstructor is very accurate — e.g. LVDT, AE),
    # a naive threshold of 0 would flag any run with even one anomalous window.
    # Set run_tau to 1/n_windows so a run needs at least TWO anomalous windows
    # before being flagged. This is a conservative but principled lower bound:
    # one window blip is noise; two consecutive blips is a signal.
    if run_tau == 0.0 and len(all_windows) > 0 and len(fractions) > 0:
        # Estimate typical windows-per-run from the calibration data
        n_windows_per_run = len(all_windows) / len(fractions)
        run_tau = 1.0 / max(n_windows_per_run, 1.0)   # = 1/n → needs >=2 hits to exceed

    info = {
        'method':             'two_stage_percentile',
        'window_tau':         window_tau,
        'run_tau':            run_tau,
        'window_pct':         window_pct,
        'run_pct':            run_pct,
        'n_clean_val':        len(fractions),
        'n_windows_total':    len(all_windows),
        'mean_fraction_clean': float(fractions.mean()),
        'max_fraction_clean':  float(fractions.max()),
        'std_fraction_clean':  float(fractions.std()),
        # legacy keys so existing print statements don't crash
        'threshold':          run_tau,
        'fpr_target':         fpr,
        'median_clean':       float(np.median(all_windows)),
        'max_clean':          float(all_windows.max()),
        'mean_clean':         float(all_windows.mean()),
        'std_clean':          float(all_windows.std()),
    }
    return run_tau, info


def bootstrap_threshold_ci(
    clean_val_run_residuals:    Dict[Any, List[float]],
    attacked_val_run_residuals: Dict[Any, List[float]] = None,
    fpr: float = 0.05,
    n_bootstrap: int = 1000,
    random_state: int = 42,
    window_pct: float = 99.0,
    run_pct: float = 95.0,
) -> Dict[str, float]:
    """Bootstrap CI on the two-stage threshold — resamples clean val runs."""
    rng        = np.random.RandomState(random_state)
    clean_vals = list(clean_val_run_residuals.values())
    n_clean    = len(clean_vals)
    thresholds = []

    for _ in range(n_bootstrap):
        cr = {i: clean_vals[k]
              for i, k in enumerate(rng.choice(n_clean, n_clean, replace=True))}
        t, _ = select_threshold(cr, None, fpr, window_pct, run_pct)
        thresholds.append(t)

    thresholds = np.array(thresholds)
    return {
        'threshold': float(np.median(thresholds)),
        'mean':      float(np.mean(thresholds)),
        'std':       float(np.std(thresholds)),
        'ci_lower':  float(np.percentile(thresholds, 2.5)),
        'ci_upper':  float(np.percentile(thresholds, 97.5)),
    }


# ============================================================================
# Window-level metrics
# ============================================================================

def compute_window_metrics(
    clean_scores:  np.ndarray,
    attack_scores: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    """Window-level AUROC, F1, Type I/II errors."""
    y = np.concatenate([np.zeros_like(clean_scores, dtype=int),
                        np.ones_like(attack_scores, dtype=int)])
    s = np.concatenate([clean_scores, attack_scores])

    auroc = float(roc_auc_score(y, s)) \
            if (len(clean_scores) and len(attack_scores)) else 0.5
    pred  = (s >= threshold).astype(int)

    TP = int(((pred == 1) & (y == 1)).sum())
    TN = int(((pred == 0) & (y == 0)).sum())
    FP = int(((pred == 1) & (y == 0)).sum())
    FN = int(((pred == 0) & (y == 1)).sum())

    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall    = TP / (TP + FN) if (TP + FN) else 0.0
    f1        = 2 * precision * recall / (precision + recall + 1e-12)

    return {
        "auroc":         auroc,
        "threshold":     float(threshold),
        "f1":            float(f1),
        "type_I_error":  FP / (FP + TN) if (FP + TN) else 0.0,
        "type_II_error": FN / (FN + TP) if (FN + TP) else 0.0,
        "precision":     float(precision),
        "recall":        float(recall),
        "accuracy":      float((TP + TN) / max(1, len(y))),
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
    }


# ============================================================================
# Run-level metrics
# ============================================================================

def compute_run_metrics_score(
    clean_run_residuals:  Dict[Any, List[float]],
    attack_run_residuals: Dict[Any, List[float]],
    run_threshold,  # float (run_tau Y) OR dict with 'window_tau' and 'run_tau'
) -> Dict[str, Any]:
    """
    Run-level detection metrics using two-stage percentile threshold.

    run_threshold may be:
      - a dict {'window_tau': X, 'run_tau': Y}   (new style from select_threshold info)
      - a plain float Y                           (backward compat — window_tau inferred
                                                   as p99 of pooled clean residuals)

    A run is flagged as attacked if:
        fraction_of_windows_exceeding_X  >  Y
    """
    # Resolve window_tau and run_tau
    if isinstance(run_threshold, dict):
        window_tau = float(run_threshold['window_tau'])
        run_tau    = float(run_threshold['run_tau'])
    else:
        # Backward compat: infer window_tau from clean residuals p99
        all_clean_windows = []
        for r in clean_run_residuals.values():
            all_clean_windows.extend(r)
        window_tau = float(np.percentile(all_clean_windows, 99)) \
                     if all_clean_windows else 0.0
        run_tau = float(run_threshold)

    clean_fractions  = compute_run_fraction_scores(clean_run_residuals,  window_tau)
    attack_fractions = compute_run_fraction_scores(attack_run_residuals, window_tau)

    y    = np.array([0] * len(clean_fractions) + [1] * len(attack_fractions))
    pred = np.array(
        [1 if f > run_tau else 0 for f in clean_fractions.values()] +
        [1 if f > run_tau else 0 for f in attack_fractions.values()]
    )

    TP = int(((pred == 1) & (y == 1)).sum())
    TN = int(((pred == 0) & (y == 0)).sum())
    FP = int(((pred == 1) & (y == 0)).sum())
    FN = int(((pred == 0) & (y == 1)).sum())

    precision = TP / (TP + FP) if (TP + FP) else 0.0
    recall    = TP / (TP + FN) if (TP + FN) else 0.0
    f1        = 2 * precision * recall / (precision + recall + 1e-12)

    all_scores = list(clean_fractions.values()) + list(attack_fractions.values())
    auroc = float(roc_auc_score(y, all_scores)) \
            if (len(clean_fractions) and len(attack_fractions)) else 0.5

    return {
        "window_tau":      window_tau,
        "run_tau":         run_tau,
        "run_threshold":   run_tau,   # legacy key
        "auroc":           auroc,
        "f1":              float(f1),
        "type_I_error":    FP / (FP + TN) if (FP + TN) else 0.0,
        "type_II_error":   FN / (FN + TP) if (FN + TP) else 0.0,
        "precision":       float(precision),
        "recall":          float(recall),
        "accuracy":        float((TP + TN) / max(1, len(y))),
        "num_clean_runs":  len(clean_fractions),
        "num_attack_runs": len(attack_fractions),
        "clean_flagged":   int(sum(1 for f in clean_fractions.values()  if f > run_tau)),
        "attack_flagged":  int(sum(1 for f in attack_fractions.values() if f > run_tau)),
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
    }
