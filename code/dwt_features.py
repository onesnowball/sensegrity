"""
DWT feature extraction for both reconstruction targets and classifier input.

Changes:
- Default level: 9 → 11 (true max for db4 + 2048 samples)
- Added safe_level clamp so short signals never crash
- Features per sensor: 9×12=108 → 11×12=132
- All-sensors features: 4×108=432 → 4×132=528
"""

import numpy as np
import pywt
from typing import List


def shannon_entropy(x: np.ndarray, num_bins: int = 64) -> float:
    """Compute Shannon entropy"""
    if x.size == 0:
        return 0.0
    hist, _ = np.histogram(x, bins=num_bins, density=True)
    p = hist + 1e-12
    p = p / p.sum()
    return float(-np.sum(p * np.log2(p)))


def rms(x: np.ndarray) -> float:
    """Root mean square"""
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x**2)))


def zero_crossing_rate(x: np.ndarray) -> float:
    """Zero crossing rate"""
    if x.size < 2:
        return 0.0
    signs = np.signbit(x)
    crossings = signs[:-1] != signs[1:]
    return float(np.mean(crossings))


def mean_crossing_rate(x: np.ndarray) -> float:
    """Mean crossing rate"""
    if x.size < 2:
        return 0.0
    xc = x - np.mean(x)
    signs = np.signbit(xc)
    crossings = signs[:-1] != signs[1:]
    return float(np.mean(crossings))


def summarize_subband(sig: np.ndarray) -> List[float]:
    """
    Extract 12 statistical features from a DWT subband.

    Features:
    1.  Shannon entropy
    2.  Mean
    3.  Median
    4.  5th percentile
    5.  25th percentile
    6.  75th percentile
    7.  95th percentile
    8.  RMS
    9.  Variance
    10. Standard deviation
    11. Zero crossing rate
    12. Mean crossing rate
    """
    if sig.size == 0:
        return [0.0] * 12

    return [
        shannon_entropy(sig),
        float(np.mean(sig)),
        float(np.median(sig)),
        float(np.percentile(sig, 5)),
        float(np.percentile(sig, 25)),
        float(np.percentile(sig, 75)),
        float(np.percentile(sig, 95)),
        rms(sig),
        float(np.var(sig)),
        float(np.std(sig)),
        zero_crossing_rate(sig),
        mean_crossing_rate(sig),
    ]


def extract_dwt_features_single_sensor(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int = 11,
) -> np.ndarray:
    """
    Extract DWT features from a single sensor signal.

    Uses detail subbands only (approximation skipped).

    The requested level is clamped to pywt.dwt_max_level so that
    short signals (e.g. near the end of a run) never raise a
    "decomposition level too high" error.

    Args:
        signal:  Raw signal array
        wavelet: Wavelet type (default db4)
        level:   Decomposition level (clamped to safe max)

    Returns:
        Feature vector of shape (num_subbands * 12,)
        With level=11 and db4: 11 × 12 = 132 features
    """
    sig = np.asarray(signal, dtype=float)

    # Safety clamp — prevents crash on short signals
    safe_level = min(level, pywt.dwt_max_level(len(sig), wavelet))
    safe_level = max(safe_level, 1)

    coeffs = pywt.wavedec(sig, wavelet=wavelet, level=safe_level)

    # Skip coeffs[0] (approximation) — use only detail subbands
    features = []
    for subband in coeffs[1:]:
        features.extend(summarize_subband(np.asarray(subband, dtype=float)))

    # If safe_level < requested level, pad with zeros so the output
    # vector is always the same length for the classifier.
    expected_subbands = level
    actual_subbands   = safe_level
    if actual_subbands < expected_subbands:
        padding = [0.0] * (12 * (expected_subbands - actual_subbands))
        features.extend(padding)

    return np.array(features, dtype=np.float32)


def extract_dwt_features_all_sensors(
    run_raw: dict,
    sensor_order: List[str],
    wavelet: str = "db4",
    level: int = 11,
) -> np.ndarray:
    """
    Extract DWT features from all sensors in a run.

    Args:
        run_raw:      Dictionary mapping sensor name to signal array
        sensor_order: Order of sensors to process
        wavelet:      Wavelet type
        level:        Decomposition level

    Returns:
        Feature vector of shape (4 * level * 12,)
        With level=11: 4 × 132 = 528 features
    """
    feat_all_sensors = []
    for sensor_name in sensor_order:
        sig = np.asarray(run_raw[sensor_name], dtype=float)
        sensor_feats = extract_dwt_features_single_sensor(sig, wavelet, level)
        feat_all_sensors.extend(sensor_feats)

    return np.array(feat_all_sensors, dtype=np.float32)
