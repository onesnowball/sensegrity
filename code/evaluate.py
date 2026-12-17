"""
Evaluation utilities: residuals on attacked data.

Attack types handled:
  scale_attenuation, scale_gain — both use apply_scale_attack (intensity < 1 or > 1)
  zero_out, rotation, replay_same, replay_cross, bias
"""

import numpy as np
from typing import Dict, List, Any

from detection import compute_window_residuals_signal
from attacks import (
    apply_scale_attack,
    apply_rotation_attack,
    apply_zero_attack,
    apply_replay_attack,
    build_replay_pairs,
    apply_bias,
)


def _iter_attacked_runs(
    cache, run_ids, input_sensors, target_sensor, stats,
    attack_info, window_size, stride, device, sensor_order, model, **_kwargs,
):
    """
    Generator: yield (rid, residuals_list) for each attacked run.

    compute_window_residuals_signal handles the 7-channel context window
    construction internally, so callers here just pass the attacked raw dict.
    """
    attack_type = attack_info['type']
    intensity   = attack_info.get('intensity', None)

    if attack_type in ("replay_same", "replay_cross"):
        replay_mode  = "same" if attack_type == "replay_same" else "cross"
        replay_seed  = attack_info.get('seed', 123)
        replay_pairs = build_replay_pairs(
            cache, run_ids, seed=replay_seed,
            replay_mode=replay_mode, source_pool_ids=run_ids,
        )
        for rid in run_ids:
            raw_att = apply_replay_attack(cache, rid, replay_pairs[rid], target_sensor)
            yield rid, compute_window_residuals_signal(
                model, raw_att, input_sensors, target_sensor,
                stats, window_size, stride, device,
            )

    elif attack_type in ("scale_attenuation", "scale_gain"):
        for rid in run_ids:
            raw_att = apply_scale_attack(
                cache[rid]["raw"], target_sensor, intensity, sensor_order)
            yield rid, compute_window_residuals_signal(
                model, raw_att, input_sensors, target_sensor,
                stats, window_size, stride, device,
            )

    elif attack_type == "zero_out":
        for rid in run_ids:
            raw_att = apply_zero_attack(cache[rid]["raw"], target_sensor, sensor_order)
            yield rid, compute_window_residuals_signal(
                model, raw_att, input_sensors, target_sensor,
                stats, window_size, stride, device,
            )

    elif attack_type == "rotation":
        for rid in run_ids:
            raw_att = apply_rotation_attack(
                cache[rid]["raw"], target_sensor, int(intensity), sensor_order)
            yield rid, compute_window_residuals_signal(
                model, raw_att, input_sensors, target_sensor,
                stats, window_size, stride, device,
            )

    elif attack_type == "bias":
        for rid in run_ids:
            raw_att = apply_bias(cache[rid]["raw"], target_sensor, intensity, sensor_order)
            yield rid, compute_window_residuals_signal(
                model, raw_att, input_sensors, target_sensor,
                stats, window_size, stride, device,
            )

    else:
        raise ValueError(f"Unknown attack_type: {attack_type}")


def compute_scores_attacked(
    model, cache, run_ids, input_sensors, target_sensor,
    stats, attack_info, window_size, stride, device, sensor_order,
    **_kwargs,
) -> np.ndarray:
    """Flat array of per-window residuals across all attacked runs."""
    scores = []
    for _, residuals in _iter_attacked_runs(
        cache, run_ids, input_sensors, target_sensor, stats,
        attack_info, window_size, stride, device, sensor_order, model,
    ):
        scores.extend(residuals)
    return np.asarray(scores, dtype=float)


def compute_run_residuals_attacked(
    model, cache, run_ids, input_sensors, target_sensor,
    stats, attack_info, window_size, stride, device, sensor_order,
    **_kwargs,
) -> Dict[Any, list]:
    """Per-run residual lists for attacked runs."""
    return {
        rid: residuals
        for rid, residuals in _iter_attacked_runs(
            cache, run_ids, input_sensors, target_sensor, stats,
            attack_info, window_size, stride, device, sensor_order, model,
        )
    }
