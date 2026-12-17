"""
Recovery experiment: detection-gated fallback classifier.

For stratified experiments only.
Detection uses the unified two-stage percentile (v1) rule for all sensors.

FIX: input_sensors now resolved from spec_inputs (passed by run_experiment.py)
     instead of being re-derived from config.sensor_order.  Re-deriving produced
     a different channel ORDER than the one used during training (e.g. AE model
     trained on ["LVDT","Mic","Power"] but received ["LVDT","Power","Mic"]),
     causing the reconstructor to produce garbage residuals → detector always/
     never fires → TypeI=1.0 / TypeII=0.0.
"""

import copy
import numpy as np
from typing import Dict, List, Any, Optional

from attacks import (
    apply_scale_attack, apply_zero_attack, apply_rotation_attack,
    apply_replay_attack, build_replay_pairs, apply_bias,
)
from classifier import classify_run, classify_run_degraded
from detection import compute_window_residuals_signal


def apply_attack_to_cache(cache, run_ids, attack_name, target_sensor, attack_info, config):
    """Apply a full attack to every run in run_ids; return dict of attacked entries."""
    attacked  = {}
    intensity = attack_info.get('intensity')

    if attack_name in ('replay_same', 'replay_cross'):
        mode  = 'same' if attack_name == 'replay_same' else 'cross'
        pairs = build_replay_pairs(cache, run_ids, seed=config.replay_seed_offset,
                                   replay_mode=mode, source_pool_ids=run_ids)
        for rid in run_ids:
            attacked[rid]        = copy.deepcopy(cache[rid])
            attacked[rid]['raw'] = apply_replay_attack(cache, rid, pairs[rid], target_sensor)
    elif attack_name == 'zero_out':
        for rid in run_ids:
            attacked[rid]        = copy.deepcopy(cache[rid])
            attacked[rid]['raw'] = apply_zero_attack(
                cache[rid]['raw'], target_sensor, config.sensor_order)
    elif attack_name in ('scale_attenuation', 'scale_gain'):
        for rid in run_ids:
            attacked[rid]        = copy.deepcopy(cache[rid])
            attacked[rid]['raw'] = apply_scale_attack(
                cache[rid]['raw'], target_sensor, intensity, config.sensor_order)
    elif attack_name == 'rotation':
        for rid in run_ids:
            attacked[rid]        = copy.deepcopy(cache[rid])
            attacked[rid]['raw'] = apply_rotation_attack(
                cache[rid]['raw'], target_sensor, int(intensity), config.sensor_order)
    elif attack_name == 'bias':
        for rid in run_ids:
            attacked[rid]        = copy.deepcopy(cache[rid])
            attacked[rid]['raw'] = apply_bias(
                cache[rid]['raw'], target_sensor, intensity, config.sensor_order)
    else:
        raise ValueError(f"Unknown attack_name: {attack_name}")
    return attacked


def _is_detected(raw, reconstructor, input_sensors, target_sensor,
                 stats, ds, config):
    """Return True if the run is flagged as attacked (v1 decision rule)."""
    rt         = ds['run_threshold']
    window_tau = float(rt['window_tau'])
    run_tau    = float(rt['run_tau'])
    residuals  = compute_window_residuals_signal(
        reconstructor, raw, input_sensors, target_sensor,
        stats, config.window_size, config.stride, config.device)
    arr       = np.array(residuals, dtype=float) if residuals else np.array([])
    run_score = float(np.mean(arr > window_tau)) if arr.size > 0 else 0.0
    return run_score > run_tau


def recovery_experiment(
    cache, test_ids, classifier_model, classifier_scaler,
    fallback_classifiers, reconstructor_models, stats, attack_info,
    detector_states, config,
    spec_inputs: Optional[Dict[str, List[str]]] = None,
    run_thresholds=None,   # legacy, ignored
):
    """
    spec_inputs: dict mapping target_sensor -> input_sensors list, in the exact
                 channel order used during model training.  When None, falls back
                 to deriving order from config.sensor_order (may be wrong if
                 model_specs uses a different ordering).
    """
    print(f"\n{'='*80}")
    print("RECOVERY EXPERIMENT  (detection-gated fallback classifier)")
    print(f"{'='*80}\n")

    results = {}

    for target_sensor in config.sensor_order:
        print(f"\n[{target_sensor}]")
        results[target_sensor] = {}

        if target_sensor not in fallback_classifiers:
            print(f"  No fallback classifier — skipping."); continue
        reconstructor = reconstructor_models.get(target_sensor)
        if reconstructor is None:
            print(f"  No reconstructor — skipping."); continue
        ds = detector_states.get(target_sensor)
        if ds is None:
            print(f"  No detector state — skipping."); continue

        fallback_model, fallback_scaler = fallback_classifiers[target_sensor]

        # ---- CRITICAL: use training-time channel order, not sensor_order ----
        if spec_inputs is not None and target_sensor in spec_inputs:
            input_sensors = spec_inputs[target_sensor]
        else:
            import os, torch
            ckpt_path = (f"{config.model_dir}/model_stratified_0_{target_sensor}.pth"
                         if not hasattr(config, '_split_mode')
                         else f"{config.model_dir}/model_{config._split_mode}_"
                              f"{config._split_idx}_{target_sensor}.pth")
            if os.path.exists(ckpt_path):
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                input_sensors = ckpt.get('input_sensors',
                    [s for s in config.sensor_order if s != target_sensor])
            else:
                input_sensors = [s for s in config.sensor_order if s != target_sensor]

        sensor_attacks = attack_info.get(target_sensor, {})
        if not sensor_attacks:
            print("  No attacks defined — skipping."); continue

        print(f"  Detector: V1  input_sensors={input_sensors}")

        perfect_correct = sum(
            1 for rid in test_ids
            if classify_run(cache[rid]['raw'], classifier_model, classifier_scaler,
                            config.sensor_order, config.wavelet,
                            config.dwt_level, config.device) == cache[rid]['meta']['Label'])
        perfect_acc = perfect_correct / len(test_ids)
        print(f"  Perfect ceiling (4-sensor, all clean): {perfect_acc:.1%}")

        for attack_name, a_info in sensor_attacks.items():
            severity = a_info.get('severity', 'classifier-ineffective')
            print(f"  {attack_name:20s} [{severity:22s}]: ", end="", flush=True)

            attacked_cache = apply_attack_to_cache(
                cache, test_ids, attack_name, target_sensor, a_info, config)
            reconstructor.to(config.device)

            mixed_runs = (
                [(rid, cache[rid]['raw'],         False) for rid in test_ids] +
                [(rid, attacked_cache[rid]['raw'], True)  for rid in test_ids]
            )
            n_mixed = len(mixed_runs)

            # Baseline: 4-sensor, no detection
            baseline_correct = sum(
                1 for rid, raw, _ in mixed_runs
                if classify_run(raw, classifier_model, classifier_scaler,
                                config.sensor_order, config.wavelet,
                                config.dwt_level, config.device) == cache[rid]['meta']['Label'])
            baseline_acc = baseline_correct / n_mixed

            # Gated pass
            gated_correct = n_clean_flagged = n_attack_detected = n_attack_missed = 0

            for rid, raw, is_attacked in mixed_runs:
                true_label = cache[rid]['meta']['Label']
                detected   = _is_detected(raw, reconstructor, input_sensors,
                                           target_sensor, stats, ds, config)
                if detected:
                    if is_attacked: n_attack_detected += 1
                    else:           n_clean_flagged   += 1
                    pred = classify_run_degraded(
                        raw, target_sensor, fallback_model, fallback_scaler,
                        config.sensor_order, config.wavelet,
                        config.dwt_level, config.device)
                else:
                    if is_attacked: n_attack_missed += 1
                    pred = classify_run(raw, classifier_model, classifier_scaler,
                                        config.sensor_order, config.wavelet,
                                        config.dwt_level, config.device)
                if pred == true_label:
                    gated_correct += 1

            reconstructor.cpu()

            gated_acc = gated_correct / n_mixed
            gap       = perfect_acc - baseline_acc
            if gap > 1e-6:
                recovery_rate_raw = (gated_acc - baseline_acc) / gap
            else:
                recovery_rate_raw = float('nan')

            recovery_rate  = float(np.clip(recovery_rate_raw, 0.0, 1.0)) \
                             if not np.isnan(recovery_rate_raw) else float('nan')
            type_I_rate    = n_clean_flagged   / len(test_ids)
            type_II_rate   = n_attack_missed   / len(test_ids)
            detection_rate = n_attack_detected / len(test_ids)

            results[target_sensor][attack_name] = {
                'perfect_acc':           perfect_acc,
                'baseline_acc':          baseline_acc,
                'gated_acc':             gated_acc,
                'gap':                   gap,
                'absolute_improvement':   float(gated_acc - baseline_acc),
                'recovery_rate':         recovery_rate,
                'recovery_rate_raw':     (float(recovery_rate_raw)
                                          if not np.isnan(recovery_rate_raw) else None),
                'n_mixed':               n_mixed,
                'n_clean_flagged':       n_clean_flagged,
                'n_attack_detected':     n_attack_detected,
                'n_attack_missed':       n_attack_missed,
                'type_I_rate':           type_I_rate,
                'type_II_rate':          type_II_rate,
                'detection_rate':        detection_rate,
                'input_sensors':         input_sensors,
                'fallback_sensor_order': [s for s in config.sensor_order if s != target_sensor],
                'severity':              severity,
                'detector_method':       'v1',
            }

            recovery_str = f"{recovery_rate:.1%}" if not np.isnan(recovery_rate) else "N/A"
            print(f"Perfect={perfect_acc:.1%}  Baseline={baseline_acc:.1%}  "
                  f"Gated={gated_acc:.1%}  Improvement={gated_acc - baseline_acc:+.1%}  Recovery={recovery_str}  "
                  f"TypeI={type_I_rate:.2f}  TypeII={type_II_rate:.2f}")

    print(f"\n{'='*80}")
    print("RECOVERY EXPERIMENT COMPLETE")
    print(f"{'='*80}\n")
    return results
