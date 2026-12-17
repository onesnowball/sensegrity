"""
Attack calibration and canonical intensity aggregation.
"""

import copy
import os
from typing import Dict, List, Any, Optional

import numpy as np

from attacks import apply_scale_attack, apply_rotation_attack, apply_bias
from classifier import compute_accuracy
from utils import save_json


def _apply_attack(raw, attack_type, target_sensor, intensity, sensor_order):
    if attack_type in ("scale_attenuation", "scale_gain"):
        return apply_scale_attack(raw, target_sensor, intensity, sensor_order)
    if attack_type == "rotation":
        return apply_rotation_attack(raw, target_sensor, int(intensity), sensor_order)
    if attack_type == "bias":
        return apply_bias(raw, target_sensor, intensity, sensor_order)
    raise ValueError(f"Unknown intensity attack: {attack_type}")


def _test_intensity(cache, run_ids, classifier_model, classifier_scaler,
                    sensor_order, wavelet, dwt_level, device,
                    attack_type, target_sensor, intensity, baseline_acc):
    attacked = {}
    for rid in run_ids:
        attacked[rid] = copy.deepcopy(cache[rid])
        attacked[rid]["raw"] = _apply_attack(
            cache[rid]["raw"], attack_type, target_sensor, intensity, sensor_order
        )
    acc = compute_accuracy(
        attacked, run_ids, classifier_model, classifier_scaler,
        sensor_order, wavelet, dwt_level, device
    )
    return acc, baseline_acc - acc


def _choose_target_point(curve, target_drop, tolerance):
    lo = target_drop - tolerance
    hi = target_drop + tolerance
    in_band = [pt for pt in curve if lo <= pt['drop'] <= hi]
    if in_band:
        chosen = min(in_band, key=lambda pt: abs(pt['drop'] - target_drop))
        status = 'target-reached'
    else:
        over = [pt for pt in curve if pt['drop'] >= target_drop]
        if over:
            chosen = min(over, key=lambda pt: pt['intensity'])
            status = 'target-crossed'
        else:
            chosen = curve[-1]
            status = 'max-range'
    return chosen, status


def screen_attacks(cache, train_ids, classifier_model, classifier_scaler,
                   sensor_order, config):
    print("\n" + "=" * 80)
    print("ATTACK CALIBRATION")
    print(f"Target classifier drop: {config.attack_target_drop:.0%} ± {config.attack_target_tolerance:.0%}")
    print("=" * 80)

    results = {}
    baseline_acc = compute_accuracy(
        cache, train_ids, classifier_model, classifier_scaler,
        sensor_order, config.wavelet, config.dwt_level, config.device,
    )
    print(f"Baseline accuracy (computed once for this split): {baseline_acc:.1%}")

    search_map = {
        'scale_attenuation': list(config.scale_attenuation_search_values),
        'scale_gain': list(config.scale_gain_search_values),
        'rotation': list(config.rotation_search_values),
        'bias': list(config.bias_search_values),
    }

    for sensor in sensor_order:
        print(f"\n[{sensor}]")
        results[sensor] = {}
        for attack_name in config.intensity_attacks:
            search_values = search_map[attack_name]
            curve = []
            print(f"  {attack_name}: testing {search_values}")
            for intensity in search_values:
                acc, drop = _test_intensity(
                    cache, train_ids, classifier_model, classifier_scaler,
                    sensor_order, config.wavelet, config.dwt_level, config.device,
                    attack_name, sensor, intensity, baseline_acc,
                )
                curve.append({
                    'intensity': float(intensity),
                    'acc': float(acc),
                    'drop': float(drop),
                })
                print(f"    intensity={intensity}  acc={acc:.1%}  drop={drop:+.1%}")

            chosen, status = _choose_target_point(
                curve,
                target_drop=config.attack_target_drop,
                tolerance=config.attack_target_tolerance,
            )
            print(f"    -> chosen={chosen['intensity']}  drop={chosen['drop']:.1%}  status={status}")
            results[sensor][attack_name] = {
                'intensity': int(chosen['intensity']) if attack_name == 'rotation' else float(chosen['intensity']),
                'baseline_acc': float(baseline_acc),
                'attacked_acc': float(chosen['acc']),
                'acc_drop': float(chosen['drop']),
                'selection_status': status,
                'target_drop': float(config.attack_target_drop),
                'target_tolerance': float(config.attack_target_tolerance),
                'search_curve': curve,
            }
    return results


def aggregate_screening_results(screening_runs: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    if not screening_runs:
        return {}
    sensors = screening_runs[0].keys()
    canonical = {}
    for sensor in sensors:
        canonical[sensor] = {}
        attacks = screening_runs[0][sensor].keys()
        for attack in attacks:
            rows = [run[sensor][attack] for run in screening_runs if sensor in run and attack in run[sensor]]
            intensities = [float(r['intensity']) for r in rows]
            baseline_accs = [float(r['baseline_acc']) for r in rows]
            attacked_accs = [float(r['attacked_acc']) for r in rows]
            acc_drops = [float(r['acc_drop']) for r in rows]
            status_counts = {}
            for r in rows:
                status = r.get('selection_status', 'unknown')
                status_counts[status] = status_counts.get(status, 0) + 1
            median_intensity = float(np.median(intensities))
            if attack == 'rotation':
                median_intensity = int(round(median_intensity))
            canonical[sensor][attack] = {
                'intensity': median_intensity,
                'baseline_acc': float(np.mean(baseline_accs)),
                'attacked_acc': float(np.mean(attacked_accs)),
                'acc_drop': float(np.mean(acc_drops)),
                'selection_status': max(status_counts, key=status_counts.get),
                'screening_intensities': intensities,
                'screening_acc_drops': acc_drops,
                'screening_statuses': [r.get('selection_status', 'unknown') for r in rows],
                'screening_curves': [r.get('search_curve', []) for r in rows],
                'n_screening_splits': len(rows),
            }
    return canonical


def save_canonical_intensities(screening_results: Dict, results_dir: str, seed: int = 0) -> Dict:
    path = os.path.join(results_dir, 'screening', f'canonical_intensities_seed{seed}.json')
    save_json(screening_results, path)
    print(f"Saved canonical intensities -> {path}")
    return screening_results


def load_canonical_intensities(results_dir: str, seed: int = 0) -> Optional[Dict]:
    import json
    path = os.path.join(results_dir, 'screening', f'canonical_intensities_seed{seed}.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def build_attack_info(canonical: Dict, sensor_order: List[str], config) -> Dict[str, Dict[str, Any]]:
    attack_info = {}
    for sensor in sensor_order:
        attack_info[sensor] = {}
        for attack in config.fixed_attacks:
            attack_info[sensor][attack] = {
                'intensity': None,
                'selection_status': 'fixed',
                'acc_drop': None,
                'baseline_acc': None,
                'attacked_acc': None,
                'fixed': True,
            }
        for attack in config.intensity_attacks:
            canon = canonical.get(sensor, {}).get(attack, {})
            attack_info[sensor][attack] = {
                'intensity': canon.get('intensity'),
                'selection_status': canon.get('selection_status', 'unknown'),
                'acc_drop': canon.get('acc_drop'),
                'baseline_acc': canon.get('baseline_acc'),
                'attacked_acc': canon.get('attacked_acc'),
                'fixed': False,
            }
    return attack_info
