"""
Partial attack study with one seeded contiguous random block per run.
"""

import copy
from typing import Dict, List, Optional

import numpy as np

from attacks import (
    apply_scale_attack, apply_zero_attack, apply_rotation_attack,
    apply_replay_attack, build_replay_pairs, apply_bias, _get_sensor_view,
)
from classifier import classify_run
from detection import compute_window_residuals_signal, compute_run_fraction_scores


def apply_partial_attack(raw, target_sensor, full_attack_fn, corrupt_fraction,
                         sensor_order, seed=None):
    rng = np.random.default_rng(seed)
    x_orig = np.asarray(_get_sensor_view(raw, target_sensor, sensor_order), dtype=np.float32)
    n = len(x_orig)
    seg_len = max(1, int(corrupt_fraction * n))
    start = int(rng.integers(0, max(1, n - seg_len + 1)))
    end = start + seg_len

    attacked_full = full_attack_fn()
    x_attacked = np.asarray(_get_sensor_view(attacked_full, target_sensor, sensor_order), dtype=np.float32)

    result = copy.deepcopy(raw)
    x_result = _get_sensor_view(result, target_sensor, sensor_order)
    x_result[start:end] = x_attacked[start:end]
    return result, (start, end)


def _make_full_attack_fn(raw, attack_name, target_sensor, attack_info,
                         sensor_order, rid, replay_pairs=None, cache=None):
    intensity = attack_info.get('intensity')
    if attack_name == 'zero_out':
        return lambda: apply_zero_attack(raw, target_sensor, sensor_order)
    if attack_name in ('scale_attenuation', 'scale_gain'):
        return lambda: apply_scale_attack(raw, target_sensor, intensity, sensor_order)
    if attack_name == 'rotation':
        return lambda: apply_rotation_attack(raw, target_sensor, int(intensity), sensor_order)
    if attack_name in ('replay_same', 'replay_cross'):
        assert replay_pairs is not None and cache is not None
        src_rid = replay_pairs[rid]
        return lambda: apply_replay_attack(cache, rid, src_rid, target_sensor)
    if attack_name == 'bias':
        return lambda: apply_bias(raw, target_sensor, intensity, sensor_order)
    raise ValueError(f"Unknown attack_name: {attack_name}")


def _detect_run(reconstructor, raw, input_sensors, target_sensor, stats, ds, config):
    rt = ds['run_threshold']
    window_tau = float(rt['window_tau'])
    run_tau = float(rt['run_tau'])
    residuals = compute_window_residuals_signal(
        reconstructor, raw, input_sensors, target_sensor,
        stats, config.window_size, config.stride, config.device,
    )
    arr = np.array(residuals, dtype=float) if residuals else np.array([])
    run_score = float(np.mean(arr > window_tau)) if arr.size > 0 else 0.0
    return run_score > run_tau, run_score


def run_partial_attack_study(cache, test_ids, classifier_model, classifier_scaler,
                             fallback_classifiers, reconstructor_models, stats, attack_info,
                             detector_states, config,
                             spec_inputs: Optional[Dict[str, List[str]]] = None):
    print("\n" + "=" * 80)
    print("PARTIAL ATTACK STUDY")
    print("=" * 80 + "\n")

    from classifier import compute_accuracy
    baseline_acc = compute_accuracy(
        cache, test_ids, classifier_model, classifier_scaler,
        config.sensor_order, config.wavelet, config.dwt_level, config.device,
    )
    print(f"Baseline classifier accuracy (full, clean): {baseline_acc:.1%}\n")

    results = {}
    for target_sensor in config.sensor_order:
        print(f"\n[{target_sensor}]")
        results[target_sensor] = {}
        reconstructor = reconstructor_models.get(target_sensor)
        ds = detector_states.get(target_sensor)
        if reconstructor is None or ds is None:
            print("  Missing reconstructor or detector state — skipping.")
            continue
        input_sensors = spec_inputs.get(target_sensor) if spec_inputs and target_sensor in spec_inputs \
            else [s for s in config.sensor_order if s != target_sensor]
        rt = ds['run_threshold']
        window_tau = float(rt['window_tau'])
        run_tau = float(rt['run_tau'])
        print(f"  Detector: V1  input_sensors={input_sensors}  window_tau={window_tau:.6f}  run_tau={run_tau:.4f}")

        clean_residuals = {
            rid: compute_window_residuals_signal(
                reconstructor, cache[rid]['raw'], input_sensors, target_sensor,
                stats, config.window_size, config.stride, config.device,
            )
            for rid in test_ids
        }
        clean_scores_v1 = compute_run_fraction_scores(clean_residuals, window_tau)
        mean_resid_cln = float(np.mean(list(clean_scores_v1.values()))) if clean_scores_v1 else 0.0

        for attack_name, a_info in attack_info.get(target_sensor, {}).items():
            print(f"\n  {attack_name} [{a_info.get('selection_status', 'fixed')}]")
            results[target_sensor][attack_name] = {}
            replay_pairs = None
            if attack_name in ('replay_same', 'replay_cross'):
                mode = 'same' if attack_name == 'replay_same' else 'cross'
                replay_pairs = build_replay_pairs(
                    cache, test_ids, seed=config.replay_seed_offset,
                    replay_mode=mode, source_pool_ids=test_ids,
                )

            for frac in config.partial_attack_fractions:
                frac_key = f"{frac:.2f}"
                flagged = 0
                correct = 0
                attacked_score_values = []
                per_run_records = []

                for rid in test_ids:
                    seg_seed = config.partial_attack_seed + abs(hash((str(rid), target_sensor, attack_name, frac))) % 1000000
                    atk_fn = _make_full_attack_fn(
                        cache[rid]['raw'], attack_name, target_sensor,
                        a_info, config.sensor_order, rid,
                        replay_pairs=replay_pairs, cache=cache,
                    )
                    partial_raw, (start, end) = apply_partial_attack(
                        cache[rid]['raw'], target_sensor, atk_fn, frac,
                        config.sensor_order, seed=seg_seed,
                    )
                    pred = classify_run(
                        partial_raw, classifier_model, classifier_scaler,
                        config.sensor_order, config.wavelet,
                        config.dwt_level, config.device,
                    )
                    if pred == cache[rid]['meta']['Label']:
                        correct += 1
                    detected, run_score = _detect_run(
                        reconstructor, partial_raw, input_sensors,
                        target_sensor, stats, ds, config,
                    )
                    if detected:
                        flagged += 1
                    attacked_residuals = compute_window_residuals_signal(
                        reconstructor, partial_raw, input_sensors, target_sensor,
                        stats, config.window_size, config.stride, config.device,
                    )
                    attacked_arr = np.array(attacked_residuals, dtype=float) if attacked_residuals else np.array([])
                    attacked_fraction_score = float(np.mean(attacked_arr > window_tau)) if attacked_arr.size > 0 else 0.0
                    attacked_score_values.append(attacked_fraction_score)
                    per_run_records.append({
                        'run_id': str(rid),
                        'start': int(start),
                        'end': int(end),
                        'segment_length': int(end - start),
                        'detected': bool(detected),
                        'run_score': float(run_score),
                        'pred_label': int(pred) if pred is not None else None,
                        'true_label': cache[rid]['meta']['Label'],
                    })

                attacked_acc = correct / max(1, len(test_ids))
                mean_acc_drop = baseline_acc - attacked_acc
                mean_detection = flagged / max(1, len(test_ids))
                mean_resid_atk = float(np.mean(attacked_score_values)) if attacked_score_values else 0.0
                results[target_sensor][attack_name][frac_key] = {
                    'corrupt_fraction': frac,
                    'baseline_acc': baseline_acc,
                    'attacked_acc': attacked_acc,
                    'mean_accuracy_drop': mean_acc_drop,
                    'mean_detection_rate': mean_detection,
                    'mean_residual_clean': mean_resid_cln,
                    'mean_residual_attack': mean_resid_atk,
                    'window_tau': window_tau,
                    'run_tau': run_tau,
                    'run_threshold': run_tau,
                    'n_runs': len(test_ids),
                    'n_flagged': flagged,
                    'selection_status': a_info.get('selection_status', 'fixed'),
                    'detector_method': 'v1',
                    'placement_mode': 'seeded_random_contiguous_single_block',
                    'run_records': per_run_records,
                }
                print(f"    frac={frac:.2f}  acc_drop={mean_acc_drop:+.1%}  detection={mean_detection:.1%}  residual={mean_resid_atk:.4f}")
    print("\n" + "=" * 80)
    print("PARTIAL ATTACK STUDY COMPLETE")
    print("=" * 80 + "\n")
    return results
