"""
Attack implementations.

Changes:
- apply_dwt_injection: REMOVED (requires model internals knowledge)
- apply_sensor_drift:  normalized by signal std (scale-invariant across sensors)
- apply_bias:          normalized by signal std, extended to negative values
- scale:               bounds [0.1, 10.0] already cover both directions; documented
"""

import copy
import random
import numpy as np
from typing import Dict, List, Any, Optional
from collections import defaultdict


def _get_sensor_view(raw, sensor_name, sensor_order):
    if isinstance(raw, dict):
        return raw[sensor_name]
    arr = raw
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError("raw must be dict or 2D numpy array")
    idx = sensor_order.index(sensor_name)
    if arr.shape[0] == len(sensor_order):
        return arr[idx]
    if arr.shape[1] == len(sensor_order):
        return arr[:, idx]
    raise ValueError(f"Cannot infer sensor axis for raw shape {arr.shape}")


def _match_length(src: np.ndarray, tgt_len: int) -> np.ndarray:
    src = np.asarray(src, dtype=np.float32)
    if len(src) == tgt_len:
        return src
    if len(src) > tgt_len:
        return src[:tgt_len]
    pad_len = tgt_len - len(src)
    if len(src) == 0:
        return np.zeros((tgt_len,), dtype=np.float32)
    return np.concatenate([src, np.full((pad_len,), src[-1], dtype=np.float32)])


# ============================================================================
# Fixed attacks
# ============================================================================

def apply_scale_attack(raw, target_sensor, scale_factor, sensor_order):
    """
    Scale attack: sensor x scale_factor.
    <1.0 = attenuation, >1.0 = amplification, 1.0 = noop.
    Realistic: gain miscalibration, ADC range error.
    Bounds search covers both sides of noop=1.0.
    """
    attacked = copy.deepcopy(raw)
    x = _get_sensor_view(attacked, target_sensor, sensor_order)
    x[...] = x * float(scale_factor)
    return attacked


def apply_zero_attack(raw, target_sensor, sensor_order):
    """Zero-out: sensor disconnection or ADC failure."""
    attacked = copy.deepcopy(raw)
    x = _get_sensor_view(attacked, target_sensor, sensor_order)
    x[...] = 0.0
    return attacked


def apply_rotation_attack(raw, target_sensor, k, sensor_order):
    """
    Circular rotation by k samples.
    Preserves amplitude distribution; disrupts cross-sensor timing.
    Realistic: buffer wraparound, timestamp corruption.
    """
    attacked = copy.deepcopy(raw)
    x = _get_sensor_view(attacked, target_sensor, sensor_order)
    x[...] = np.roll(x, int(k))
    return attacked


def build_replay_pairs(
    cache: Dict[Any, Dict[str, Any]],
    victim_ids: List[Any],
    seed: int,
    replay_mode: str = "any",
    get_label_fn=None,
    source_pool_ids: List[Any] = None,
) -> Dict[Any, Any]:
    """Build victim->source replay pairs."""
    rng = random.Random(seed)
    if get_label_fn is None:
        get_label_fn = lambda entry: entry.get("meta", {}).get("Label", None)
    pool_ids = list(source_pool_ids) if source_pool_ids is not None else list(cache.keys())
    by_label = defaultdict(list)
    for rid in pool_ids:
        by_label[get_label_fn(cache[rid])].append(rid)
    pairs = {}
    for vid in victim_ids:
        if vid not in cache:
            raise ValueError(f"Victim id {vid} not found in cache.")
        vlabel = get_label_fn(cache[vid])
        if replay_mode == "same" and vlabel is not None:
            candidates = [r for r in by_label.get(vlabel, []) if r != vid]
        elif replay_mode == "cross" and len(by_label) > 1:
            candidates = [r for lab, rids in by_label.items()
                          if lab != vlabel for r in rids if r != vid]
        elif replay_mode == "any":
            candidates = [r for r in pool_ids if r != vid]
        else:
            raise ValueError(f"Unknown replay_mode: {replay_mode}")
        if not candidates and replay_mode == "same":
            raise ValueError(f"Same-class replay: label {vlabel} has only one run in pool.")
        if not candidates:
            candidates = [r for r in pool_ids if r != vid]
        if not candidates:
            raise ValueError("Pool has only the victim run.")
        pairs[vid] = rng.choice(candidates)
    return pairs


def apply_replay_attack(cache, victim_id, source_id, target_sensor):
    """Replace target sensor with data from source run."""
    attacked = copy.deepcopy(cache[victim_id]["raw"])
    v = np.asarray(attacked[target_sensor], dtype=np.float32)
    s = np.asarray(cache[source_id]["raw"][target_sensor], dtype=np.float32)
    attacked[target_sensor] = _match_length(s, len(v))
    return attacked


# ============================================================================
# Intensity attacks
# ============================================================================

def apply_gaussian_noise(raw, target_sensor, snr_db, sensor_order,
                         seed: Optional[int] = None):
    """
    Gaussian noise at specified SNR (dB). Higher = less noise. noop=50dB.
    Realistic: EMI interference, ADC quantization noise.
    """
    rng      = np.random.default_rng(seed)
    attacked = copy.deepcopy(raw)
    x        = _get_sensor_view(attacked, target_sensor, sensor_order)
    signal_power = np.mean(x ** 2)
    if signal_power < 1e-12:
        return attacked
    noise_power = signal_power / (10 ** (snr_db / 10))
    x[...]      = x + rng.normal(0, np.sqrt(noise_power), len(x))
    return attacked


def apply_clipping(raw, target_sensor, clip_percentile, sensor_order):
    """
    Clip at percentile. Lower = more aggressive. noop=99.9.
    Realistic: ADC saturation, sensor range exceedance.
    """
    attacked  = copy.deepcopy(raw)
    x         = _get_sensor_view(attacked, target_sensor, sensor_order)
    threshold = np.percentile(np.abs(x), clip_percentile)
    x[...]    = np.clip(x, -threshold, threshold)
    return attacked


def apply_sensor_drift(raw, target_sensor, drift_rate_normalized, sensor_order):
    """
    Linear drift normalized by signal std.

    drift_rate_normalized: drift per sample as fraction of signal std.
    e.g. 0.0001 -> drifts 0.0001*sigma per sample.

    Normalization makes intensity scale-invariant across sensors —
    same value has same relative effect regardless of sensor units.
    Realistic: thermocouple drift, baseline wander, sensor aging.
    """
    attacked = copy.deepcopy(raw)
    x        = _get_sensor_view(attacked, target_sensor, sensor_order)
    sigma    = float(np.std(x))
    if sigma < 1e-12:
        return attacked
    drift  = drift_rate_normalized * sigma * np.arange(len(x), dtype=np.float32)
    x[...] = x + drift
    return attacked


def apply_bias(raw, target_sensor, bias_normalized, sensor_order):
    """
    Constant DC offset normalized by signal std.

    bias_normalized: offset as multiple of signal std.
    Positive = shift up, negative = shift down, 0 = noop.

    Normalization makes intensity comparable across sensors.
    Realistic: grounding issue, calibration error, baseline drift.
    Bounds: [-3.0, 3.0] sigma.
    """
    attacked = copy.deepcopy(raw)
    x        = _get_sensor_view(attacked, target_sensor, sensor_order)
    sigma    = float(np.std(x))
    if sigma < 1e-12:
        return attacked
    x[...]   = x + bias_normalized * sigma
    return attacked
