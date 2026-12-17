"""
Multi-sensor tampering experiments.

Evaluates all non-empty subsets of a vulnerable sensor combo being attacked
simultaneously.  For each attacked subset × attack type:

  Per-sensor detection
    Each compromised sensor has its own reconstructor trained on safe-sensor
    inputs only.  Detection is evaluated independently per sensor.

  Combined detection (OR logic)
    A run is flagged if ANY sensor in the combo exceeds its own run_tau
    threshold.  Combined TypeI / TypeII / AUROC are reported.

  Recovery experiment (stratified splits only)
    When detected: classify with multi-fallback (safe sensors only).
    When not detected: classify with full 4-sensor classifier.

Attack scenario for subset S ⊆ combo:
  Sensors in S          : attacked with their canonical intensities.
  Sensors in combo \\ S : clean (untouched).
  Safe sensors           : always clean; used as reconstructor inputs.

Because every reconstructor uses ONLY safe-sensor inputs the residuals for
a sensor in S are identical whether computed under a S-only attack or a
full-combo attack.  This lets us evaluate each attacked sensor independently
and combine the results for the multi-sensor case.

Output files (all subsets in one JSON per split):
  results/detection/detection_multi{n}_{combo_str}_stratified_{idx}.json
  results/reconstruction/reconstruction_multi{n}_{combo_str}_stratified_{idx}.json
  results/summary_multi{n}_{combo_str}_stratified_{idx}.json
  results/stratified_average_multi{n}_{combo_str}.json
"""

import os
import copy
import numpy as np
import torch
from pathlib import Path
from itertools import combinations
from typing import Dict, List, Tuple, Any, Optional
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from config import ExperimentConfig, split_seed, train_seed, classifier_seed
from data import (
    load_split_indices, save_split_indices,
    estimate_sensor_stats, split_stratified,
)
from classifier import (
    DWTClassifier, train_classifier, classify_run, compute_accuracy,
)
from models import SignalReconstructor, SignalDataset, train_signal_model
from detection import (
    compute_scores_clean, select_threshold, bootstrap_threshold_ci,
    compute_window_metrics, compute_run_residuals, compute_run_metrics_score,
    compute_window_residuals_signal,
)
from evaluate import compute_scores_attacked, compute_run_residuals_attacked
from attacks import (
    apply_scale_attack, apply_zero_attack, apply_rotation_attack,
    apply_replay_attack, build_replay_pairs, apply_bias,
)
from run_experiment import calibrate_detector, evaluate_attack_detection
from utils import set_seed, save_json


# ============================================================================
# Constants
# ============================================================================

MULTI_SEED_OFFSET = 2_000_000   # keeps multi-sensor seeds well away from 1-sensor

# Independent per-sensor replay seeds so two sensors get different source runs
SENSOR_REPLAY_OFFSETS: Dict[str, int] = {
    "AE": 0, "LVDT": 1000, "Power": 2000, "Mic": 3000,
}


# ============================================================================
# Utility helpers
# ============================================================================

def get_combo_str(combo, sensor_order) -> str:
    """Canonical string preserving sensor_order, e.g. ('LVDT','AE') -> 'AE_LVDT'."""
    return "_".join(s for s in sensor_order if s in set(combo))


def get_safe_sensors(combo, sensor_order) -> List[str]:
    return [s for s in sensor_order if s not in set(combo)]


def build_multi_model_specs(combo, safe_sensors) -> List[Dict]:
    """Each compromised sensor reconstructed from ALL safe sensors only."""
    return [{"target": s, "inputs": list(safe_sensors)} for s in combo]


def get_attacked_subsets(combo, sensor_order) -> List[Tuple[str, ...]]:
    """
    All non-empty subsets of combo in canonical order (size-ascending,
    then by position in sensor_order).
    """
    ordered = [s for s in sensor_order if s in set(combo)]
    result: List[Tuple[str, ...]] = []
    for size in range(1, len(ordered) + 1):
        for subset in combinations(ordered, size):
            result.append(subset)
    return result


def get_subset_key(subset, sensor_order) -> str:
    """E.g. ('AE','Power') -> 'AE_Power'."""
    return "_".join(s for s in sensor_order if s in set(subset))


# ============================================================================
# Multi-fallback classifier
# ============================================================================

def train_or_load_multi_fallback_classifier(
    config: ExperimentConfig,
    cache: Dict,
    train_ids: List,
    val_ids: List,
    safe_sensors: List[str],
    combo_str: str,
    n: int,
    split_idx: int,
) -> Tuple:
    """
    Train or load a DWTClassifier restricted to safe_sensors.

    Path: results/classifiers/multi{n}_{combo_str}_fallback_split{split_idx}.pth
    in_dim = len(safe_sensors) * num_subbands * features_per_subband
    """
    save_path = os.path.join(
        config.results_dir, "classifiers",
        f"multi{n}_{combo_str}_fallback_split{split_idx}.pth",
    )
    in_dim = (len(safe_sensors)
              * config.num_subbands
              * config.features_per_subband)

    if os.path.exists(save_path):
        print(f"  Loading multi-fallback "
              f"(combo={combo_str}, safe={safe_sensors}, split={split_idx})...")
        ckpt  = torch.load(save_path, map_location="cpu", weights_only=False)
        model = DWTClassifier(in_dim=in_dim,
                              num_classes=config.classifier_num_classes)
        model.load_state_dict(ckpt["model_state_dict"])
        model  = model.to(config.device)
        scaler = ckpt["scaler"]
    else:
        print(f"\n  Training multi-fallback "
              f"(combo={combo_str}, safe={safe_sensors}, split={split_idx})...")
        set_seed(classifier_seed(config.base_seed, split_idx) + MULTI_SEED_OFFSET)
        model, scaler = train_classifier(
            cache, train_ids, val_ids,
            sensor_order=safe_sensors,
            in_dim=in_dim,
            num_classes=config.classifier_num_classes,
            batch_size=config.classifier_batch_size,
            lr=config.classifier_lr,
            epochs=config.classifier_epochs,
            patience=config.classifier_patience,
            device=config.device,
            wavelet=config.wavelet,
            dwt_level=config.dwt_level,
        )
        torch.save(
            {"model_state_dict": model.state_dict(),
             "scaler": scaler,
             "safe_sensors": safe_sensors,
             "combo_str": combo_str,
             "split_idx": split_idx},
            save_path,
        )
        print(f"  Saved multi-fallback: {save_path}")

    return model, scaler


# ============================================================================
# Attack application for the recovery experiment
# ============================================================================

def apply_subset_attack_to_cache(
    cache: Dict,
    run_ids: List,
    attack_name: str,
    attacked_subset: Tuple[str, ...],
    attack_info: Dict,
    config: ExperimentConfig,
) -> Dict:
    """
    Apply attack_name to ONLY the sensors in attacked_subset.

    Returns {run_id: attacked_entry} where sensors NOT in attacked_subset
    are untouched.  Replay attacks use independent per-sensor seeds.
    """
    # Shallow-copy only the raw dict per run; deep-copy is not needed since
    # attack functions either return a new raw dict or replace individual keys.
    attacked = {
        rid: {**cache[rid], "raw": dict(cache[rid]["raw"])}
        for rid in run_ids
    }

    if attack_name in ("replay_same", "replay_cross"):
        mode = "same" if attack_name == "replay_same" else "cross"
        for sensor in attacked_subset:
            seed  = config.replay_seed_offset + SENSOR_REPLAY_OFFSETS.get(sensor, 0)
            pairs = build_replay_pairs(
                cache, run_ids, seed=seed,
                replay_mode=mode, source_pool_ids=run_ids,
            )
            for rid in run_ids:
                source_id = pairs[rid]
                # Manually splice the source sensor into the running copy so
                # earlier sensors' replacements are not overwritten.
                v = np.asarray(attacked[rid]["raw"][sensor], dtype=np.float32)
                s = np.asarray(cache[source_id]["raw"][sensor], dtype=np.float32)
                # match length (same logic as attacks._match_length)
                if len(s) > len(v):
                    s = s[: len(v)]
                elif len(s) < len(v):
                    if len(s) == 0:
                        s = np.zeros(len(v), dtype=np.float32)
                    else:
                        s = np.concatenate(
                            [s, np.full(len(v) - len(s), s[-1], dtype=np.float32)]
                        )
                attacked[rid]["raw"][sensor] = s
    else:
        for sensor in attacked_subset:
            a_info    = attack_info.get(sensor, {}).get(attack_name, {})
            intensity = a_info.get("intensity")
            for rid in run_ids:
                raw = attacked[rid]["raw"]
                if attack_name == "zero_out":
                    attacked[rid]["raw"] = apply_zero_attack(
                        raw, sensor, config.sensor_order)
                elif attack_name in ("scale_attenuation", "scale_gain"):
                    attacked[rid]["raw"] = apply_scale_attack(
                        raw, sensor, intensity, config.sensor_order)
                elif attack_name == "rotation":
                    attacked[rid]["raw"] = apply_rotation_attack(
                        raw, sensor, int(intensity), config.sensor_order)
                elif attack_name == "bias":
                    attacked[rid]["raw"] = apply_bias(
                        raw, sensor, intensity, config.sensor_order)
                else:
                    raise ValueError(f"Unknown attack: {attack_name}")

    return attacked


# ============================================================================
# Combined detection utilities
# ============================================================================

def _frac_score(residuals, window_tau: float) -> float:
    """Fraction of window residuals exceeding window_tau."""
    arr = np.array(residuals, dtype=float)
    return float(np.mean(arr > window_tau)) if arr.size > 0 else 0.0


def is_run_detected_multi(
    raw: Dict[str, np.ndarray],
    reconstructors: Dict[str, torch.nn.Module],
    spec_inputs: Dict[str, List[str]],
    stats: Dict,
    detector_states: Dict,
    combo: Tuple[str, ...],
    config: ExperimentConfig,
) -> bool:
    """
    OR logic: True if ANY sensor in combo fires its detector.
    Used in the recovery experiment.
    """
    for sensor in combo:
        if sensor not in reconstructors or sensor not in detector_states:
            continue
        model      = reconstructors[sensor]
        ds         = detector_states[sensor]
        window_tau = float(ds["run_threshold"]["window_tau"])
        run_tau    = float(ds["run_threshold"]["run_tau"])
        residuals  = compute_window_residuals_signal(
            model, raw, spec_inputs[sensor], sensor,
            stats, config.window_size, config.stride, config.device,
        )
        if _frac_score(residuals, window_tau) > run_tau:
            return True
    return False


def compute_combined_run_metrics(
    clean_rr: Dict[str, Dict],   # {sensor: {run_id: [residuals]}}
    atk_rr:   Dict[str, Dict],   # {sensor: {run_id: [residuals]}}
    detector_states: Dict,
    combo: Tuple[str, ...],
    eval_ids: List,
) -> Dict:
    """
    Combined detection using OR logic with sensor-specific thresholds.

    A run is detected if any sensor's fraction-score > that sensor's run_tau.
    AUROC is computed using per-run max-fraction-score as ranking statistic.
    """
    def _or_detected(rr_dict, rid):
        for sensor in combo:
            if sensor not in detector_states or sensor not in rr_dict:
                continue
            ds         = detector_states[sensor]
            window_tau = float(ds["run_threshold"]["window_tau"])
            run_tau    = float(ds["run_threshold"]["run_tau"])
            if _frac_score(rr_dict[sensor].get(rid, []), window_tau) > run_tau:
                return True
        return False

    def _max_frac(rr_dict, rid):
        scores = []
        for sensor in combo:
            if sensor not in detector_states or sensor not in rr_dict:
                continue
            wt = float(detector_states[sensor]["run_threshold"]["window_tau"])
            scores.append(_frac_score(rr_dict[sensor].get(rid, []), wt))
        return max(scores) if scores else 0.0

    n        = len(eval_ids)
    type_I   = sum(1 for rid in eval_ids if _or_detected(clean_rr, rid)) / n
    type_II  = sum(1 for rid in eval_ids if not _or_detected(atk_rr, rid)) / n

    clean_scores = [_max_frac(clean_rr, rid) for rid in eval_ids]
    atk_scores   = [_max_frac(atk_rr,   rid) for rid in eval_ids]
    labels       = [0] * n + [1] * n
    all_scores   = clean_scores + atk_scores

    try:
        auroc = float(roc_auc_score(labels, all_scores))
    except Exception:
        auroc = float("nan")

    return {"auroc": auroc, "type_I_error": type_I, "type_II_error": type_II}


# ============================================================================
# Multi-sensor recovery experiment
# ============================================================================

def multi_recovery_experiment(
    cache: Dict,
    test_ids: List,
    classifier_model,
    classifier_scaler,
    multi_fallback_model,
    multi_fallback_scaler,
    safe_sensors: List[str],
    reconstructor_models: Dict[str, torch.nn.Module],
    stats: Dict,
    attack_info: Dict,
    detector_states: Dict,
    spec_inputs: Dict[str, List[str]],
    compromised_combo: Tuple[str, ...],
    config: ExperimentConfig,
    clean_rr_ps: Optional[Dict[str, Dict]] = None,
    atk_rr_cache: Optional[Dict[Tuple[str, str], Dict]] = None,
) -> Dict:
    """
    Recovery experiment for every attacked_subset × attack_name.

    When a run is detected (any sensor fires): classify with multi-fallback
    (safe sensors only).  Otherwise: classify with full 4-sensor classifier.

    If clean_rr_ps and atk_rr_cache are provided (precomputed in the detection
    phase), all reconstructor inference is skipped — detection uses dict lookups
    instead of per-run forward passes.
    """
    print(f"\n{'='*70}")
    print("MULTI-SENSOR RECOVERY EXPERIMENT")
    print(f"  combo={list(compromised_combo)}  safe={safe_sensors}")
    print(f"{'='*70}\n")

    sensor_order     = config.sensor_order
    attacked_subsets = get_attacked_subsets(compromised_combo, sensor_order)
    all_attacks      = list(config.fixed_attacks) + list(config.intensity_attacks)

    use_precomputed = (clean_rr_ps is not None and atk_rr_cache is not None)

    def _or_detected_from_rr(rr_by_sensor: Dict, rid) -> bool:
        """OR detection from precomputed per-run residual dicts."""
        for sensor in compromised_combo:
            if sensor not in detector_states or sensor not in rr_by_sensor:
                continue
            ds         = detector_states[sensor]
            window_tau = float(ds["run_threshold"]["window_tau"])
            run_tau    = float(ds["run_threshold"]["run_tau"])
            if _frac_score(rr_by_sensor[sensor].get(rid, []), window_tau) > run_tau:
                return True
        return False

    if use_precomputed:
        # Precompute clean predictions and detection — invariant across all attacks
        clean_full_preds = {
            rid: classify_run(
                cache[rid]["raw"], classifier_model, classifier_scaler,
                sensor_order, config.wavelet, config.dwt_level, config.device,
            ) for rid in test_ids
        }
        clean_fallback_preds = {
            rid: classify_run(
                cache[rid]["raw"], multi_fallback_model, multi_fallback_scaler,
                safe_sensors, config.wavelet, config.dwt_level, config.device,
            ) for rid in test_ids
        }
        clean_detected_map = {
            rid: _or_detected_from_rr(clean_rr_ps, rid) for rid in test_ids
        }
        perfect_correct = sum(
            1 for rid in test_ids
            if clean_full_preds[rid] == cache[rid]["meta"]["Label"]
        )
    else:
        # Fallback: move reconstructors to device and compute on-the-fly
        for s in compromised_combo:
            if s in reconstructor_models:
                reconstructor_models[s].to(config.device)
        perfect_correct = sum(
            1 for rid in test_ids
            if classify_run(
                cache[rid]["raw"], classifier_model, classifier_scaler,
                sensor_order, config.wavelet, config.dwt_level, config.device,
            ) == cache[rid]["meta"]["Label"]
        )

    perfect_acc = perfect_correct / len(test_ids)
    print(f"  Perfect ceiling (4-sensor, all clean): {perfect_acc:.1%}\n")

    results: Dict = {}

    for attacked_subset in attacked_subsets:
        subset_key  = get_subset_key(attacked_subset, sensor_order)
        results[subset_key] = {}
        print(f"  [Attacked subset: {subset_key}]")
        attacked_set = set(attacked_subset)

        for attack_name in all_attacks:
            # Build attacked cache for classifier inference on attacked signals
            attacked_cache = apply_subset_attack_to_cache(
                cache, test_ids, attack_name,
                attacked_subset, attack_info, config,
            )
            n_mixed = 2 * len(test_ids)

            # Baseline: full classifier, no gating
            if use_precomputed:
                clean_baseline_correct = sum(
                    1 for rid in test_ids
                    if clean_full_preds[rid] == cache[rid]["meta"]["Label"]
                )
            else:
                clean_baseline_correct = sum(
                    1 for rid in test_ids
                    if classify_run(
                        cache[rid]["raw"], classifier_model, classifier_scaler,
                        sensor_order, config.wavelet, config.dwt_level, config.device,
                    ) == cache[rid]["meta"]["Label"]
                )
            atk_baseline_correct = sum(
                1 for rid in test_ids
                if classify_run(
                    attacked_cache[rid]["raw"], classifier_model, classifier_scaler,
                    sensor_order, config.wavelet, config.dwt_level, config.device,
                ) == cache[rid]["meta"]["Label"]
            )
            baseline_correct = clean_baseline_correct + atk_baseline_correct
            baseline_acc = baseline_correct / n_mixed

            # Gated pass
            gated_correct = n_clean_flagged = n_attack_detected = n_attack_missed = 0

            if use_precomputed:
                # Build per-sensor residual dict for attacked runs this (subset, attack)
                rr_for_atk: Dict[str, Dict] = {}
                for sensor in compromised_combo:
                    if sensor in attacked_set and (sensor, attack_name) in atk_rr_cache:
                        rr_for_atk[sensor] = atk_rr_cache[(sensor, attack_name)]
                    elif sensor in clean_rr_ps:
                        rr_for_atk[sensor] = clean_rr_ps[sensor]

                # Clean half — use precomputed detection + predictions
                for rid in test_ids:
                    true_label = cache[rid]["meta"]["Label"]
                    if clean_detected_map[rid]:
                        n_clean_flagged += 1
                        pred = clean_fallback_preds[rid]
                    else:
                        pred = clean_full_preds[rid]
                    gated_correct += (pred == true_label)

                # Attacked half — detection from precomputed residuals, classify attacked signal
                for rid in test_ids:
                    true_label   = cache[rid]["meta"]["Label"]
                    atk_raw      = attacked_cache[rid]["raw"]
                    atk_detected = _or_detected_from_rr(rr_for_atk, rid)
                    if atk_detected:
                        n_attack_detected += 1
                        pred = classify_run(
                            atk_raw, multi_fallback_model, multi_fallback_scaler,
                            safe_sensors, config.wavelet, config.dwt_level, config.device,
                        )
                    else:
                        n_attack_missed += 1
                        pred = classify_run(
                            atk_raw, classifier_model, classifier_scaler,
                            sensor_order, config.wavelet, config.dwt_level, config.device,
                        )
                    gated_correct += (pred == true_label)

            else:
                # Fallback: original per-run reconstructor inference
                mixed_runs = (
                    [(rid, cache[rid]["raw"],           False) for rid in test_ids]
                    + [(rid, attacked_cache[rid]["raw"], True)  for rid in test_ids]
                )
                for rid, raw, is_attacked in mixed_runs:
                    true_label = cache[rid]["meta"]["Label"]
                    detected   = is_run_detected_multi(
                        raw, reconstructor_models, spec_inputs,
                        stats, detector_states, compromised_combo, config,
                    )
                    if detected:
                        n_attack_detected += is_attacked
                        n_clean_flagged   += not is_attacked
                        pred = classify_run(
                            raw, multi_fallback_model, multi_fallback_scaler,
                            safe_sensors, config.wavelet, config.dwt_level, config.device,
                        )
                    else:
                        n_attack_missed += is_attacked
                        pred = classify_run(
                            raw, classifier_model, classifier_scaler,
                            sensor_order, config.wavelet, config.dwt_level, config.device,
                        )
                    gated_correct += (pred == true_label)

            gated_acc = gated_correct / n_mixed
            gap       = perfect_acc - baseline_acc
            if gap > 1e-6:
                rrr = (gated_acc - baseline_acc) / gap
                recovery_rate = float(np.clip(rrr, 0.0, 1.0))
            else:
                rrr           = float("nan")
                recovery_rate = float("nan")

            type_I_rate    = n_clean_flagged   / len(test_ids)
            type_II_rate   = n_attack_missed   / len(test_ids)
            detection_rate = n_attack_detected / len(test_ids)

            results[subset_key][attack_name] = {
                "perfect_acc":          perfect_acc,
                "baseline_acc":         baseline_acc,
                "gated_acc":            gated_acc,
                "gap":                  gap,
                "absolute_improvement": float(gated_acc - baseline_acc),
                "recovery_rate":        recovery_rate,
                "recovery_rate_raw":    (float(rrr) if not np.isnan(rrr) else None),
                "n_mixed":              n_mixed,
                "n_clean_flagged":      n_clean_flagged,
                "n_attack_detected":    n_attack_detected,
                "n_attack_missed":      n_attack_missed,
                "type_I_rate":          type_I_rate,
                "type_II_rate":         type_II_rate,
                "detection_rate":       detection_rate,
                "attacked_subset":      list(attacked_subset),
                "safe_sensors":         safe_sensors,
                "detector_method":      "v1",
            }

            rstr = f"{recovery_rate:.1%}" if not np.isnan(recovery_rate) else "N/A"
            print(f"    {attack_name:22s}: Baseline={baseline_acc:.1%}  "
                  f"Gated={gated_acc:.1%}  Recovery={rstr}  "
                  f"TypeI={type_I_rate:.2f}  TypeII={type_II_rate:.2f}")

    if not use_precomputed:
        # Fallback path: move reconstructors back to CPU
        for s in compromised_combo:
            if s in reconstructor_models:
                reconstructor_models[s].cpu()

    print(f"\n{'='*70}\nRECOVERY COMPLETE\n{'='*70}\n")
    return results


# ============================================================================
# Main experiment function
# ============================================================================

def run_multi_sensor_experiment(
    config: ExperimentConfig,
    cache: Dict,
    attack_info: Dict,
    compromised_combo: Tuple[str, ...],
    split_idx: int,
    all_summaries: Dict,
    classifier_model=None,
    classifier_scaler=None,
    multi_fallback_model=None,
    multi_fallback_scaler=None,
    classifier_val_acc: float = 0.0,
    canonical_intensities=None,
) -> Dict:
    """
    Run the full multi-sensor experiment for one combo and one stratified split.
    """
    n            = len(compromised_combo)
    combo_str    = get_combo_str(compromised_combo, config.sensor_order)
    safe_sensors = get_safe_sensors(compromised_combo, config.sensor_order)
    split_mode   = "stratified"

    print("\n" + "=" * 80)
    print(f"MULTI-SENSOR EXPERIMENT  combo={list(compromised_combo)}  "
          f"safe={safe_sensors}  split={split_idx}  [device={config.device}]")
    print("=" * 80 + "\n")

    # ------------------------------------------------------------------
    # [1/5] Data split
    # ------------------------------------------------------------------
    print("[1/5] Loading data split...")
    split_path = (f"{config.results_dir}/splits/"
                  f"split_{split_mode}_{split_idx}.pkl")
    seed = split_seed(config.base_seed, split_mode, split_idx)
    set_seed(seed)

    if os.path.exists(split_path):
        blob      = load_split_indices(split_path)
        train_ids = blob["train_ids"]
        val_ids   = blob["val_ids"]
        test_ids  = blob["test_ids"]
        print(f"  Reused existing split: {split_path}")
    else:
        train_ids, val_ids, test_ids = split_stratified(
            cache, train_frac=config.train_frac,
            val_frac=config.val_frac, seed=seed,
        )
        save_split_indices(
            split_path, train_ids, val_ids, test_ids,
            metadata={"split_mode": split_mode, "split_idx": split_idx},
        )
    print(f"  train={len(train_ids)}  val={len(val_ids)}  test={len(test_ids)}")

    # ------------------------------------------------------------------
    # [2/5] Sensor stats  (train-only for stratified)
    # ------------------------------------------------------------------
    stats = estimate_sensor_stats(cache, train_ids, config.sensor_order)

    baseline_acc = 0.0
    if classifier_model is not None:
        baseline_acc = compute_accuracy(
            cache, test_ids, classifier_model, classifier_scaler,
            config.sensor_order, config.wavelet, config.dwt_level, config.device,
        )
        print(f"  Full 4-sensor classifier on clean test: {baseline_acc:.1%}")

    # ------------------------------------------------------------------
    # [3/5] Train reconstructors + calibrate detectors
    # ------------------------------------------------------------------
    print(f"\n[3/5] Reconstructors & detectors  "
          f"(safe inputs={safe_sensors})...")
    models_dict:    Dict[str, torch.nn.Module] = {}
    detector_states: Dict[str, Dict]            = {}
    spec_inputs:     Dict[str, List[str]]       = {}

    multi_specs = build_multi_model_specs(compromised_combo, safe_sensors)

    for spec in multi_specs:
        target_sensor = spec["target"]
        input_sensors = spec["inputs"]
        spec_inputs[target_sensor] = input_sensors

        print(f"\n  [{target_sensor}]  inputs={input_sensors}")
        model_path = (
            f"{config.model_dir}/model_multi{n}_{combo_str}_"
            f"{split_mode}_{split_idx}_{target_sensor}.pth"
        )
        set_seed(
            train_seed(config.base_seed, split_mode, split_idx, target_sensor)
            + MULTI_SEED_OFFSET
        )

        train_ds = SignalDataset(
            cache, train_ids, input_sensors, target_sensor,
            stats, config.window_size, config.stride,
        )
        val_ds = SignalDataset(
            cache, val_ids, input_sensors, target_sensor,
            stats, config.window_size, config.stride,
        )
        if len(train_ds) == 0 or len(val_ds) == 0:
            print(f"    WARNING: empty dataset — skipping {target_sensor}")
            continue

        print(f"    Train windows={len(train_ds)}  Val windows={len(val_ds)}")
        train_loader = DataLoader(
            train_ds, batch_size=config.batch_size,
            shuffle=True, num_workers=2, pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=config.batch_size,
            shuffle=False, num_workers=2, pin_memory=True,
        )

        if os.path.exists(model_path):
            print(f"    Loading existing model: {model_path}")
            ckpt  = torch.load(model_path, map_location="cpu", weights_only=False)
            model = SignalReconstructor(
                n_input_sensors=len(input_sensors),
                hidden=config.signal_hidden_channels,
                skip_channels=config.signal_skip_channels,
                context_dim=config.signal_context_dim,
                dilations=config.signal_dilations,
                kernel_size=config.signal_kernel_size,
                dropout=config.signal_dropout,
            )
            model.load_state_dict(ckpt["model_state_dict"])
        else:
            model = SignalReconstructor(
                n_input_sensors=len(input_sensors),
                hidden=config.signal_hidden_channels,
                skip_channels=config.signal_skip_channels,
                context_dim=config.signal_context_dim,
                dilations=config.signal_dilations,
                kernel_size=config.signal_kernel_size,
                dropout=config.signal_dropout,
            )
            model = train_signal_model(
                model, train_loader, val_loader,
                device          = config.device,
                lr              = config.lr,
                epochs          = config.epochs,
                patience        = config.patience,
                use_adversarial = getattr(config, "use_adversarial_training", False),
                num_classes     = config.classifier_num_classes,
                grl_lambda      = getattr(config, "grl_lambda", 0.1),
                adv_loss_weight = getattr(config, "adv_loss_weight", 0.1),
            )
            torch.save(
                {"model_state_dict": model.state_dict(),
                 "input_sensors": input_sensors,
                 "target_sensor": target_sensor,
                 "stats": stats},
                model_path,
            )

        model.cpu()
        models_dict[target_sensor] = model

        model.to(config.device)
        ds = calibrate_detector(
            sensor          = target_sensor,
            model           = model,
            cache           = cache,
            train_ids       = train_ids,
            val_ids         = val_ids,
            input_sensors   = input_sensors,
            stats           = stats,
            config          = config,
            attack_info     = attack_info,
            extra_clean_ids = None,
        )
        detector_states[target_sensor] = ds
        model.cpu()

    # ------------------------------------------------------------------
    # [4/5] Detection evaluation
    # ------------------------------------------------------------------
    print(f"\n[4/5] Detection evaluation "
          f"({len(get_attacked_subsets(compromised_combo, config.sensor_order))} "
          f"subsets × 7 attacks)...")

    all_attacks      = list(config.fixed_attacks) + list(config.intensity_attacks)
    attacked_subsets = get_attacked_subsets(compromised_combo, config.sensor_order)
    detection_results: Dict = {}

    # Move all models to GPU once for the entire detection phase
    for sensor in compromised_combo:
        if sensor in models_dict:
            models_dict[sensor].to(config.device)

    # Pre-compute clean residuals and scores for every compromised sensor
    clean_scores_ps: Dict[str, np.ndarray] = {}
    clean_rr_ps:     Dict[str, Dict]       = {}

    for sensor in compromised_combo:
        if sensor not in models_dict:
            continue
        model = models_dict[sensor]
        clean_scores_ps[sensor] = compute_scores_clean(
            model, cache, test_ids, spec_inputs[sensor], sensor,
            stats, config.window_size, config.stride, config.device,
        )
        clean_rr_ps[sensor] = compute_run_residuals(
            model, cache, test_ids, spec_inputs[sensor], sensor,
            stats, config.window_size, config.stride, config.device,
        )

    # Pre-cache attacked residuals and scores per (sensor, attack_name).
    # Because reconstructors use only safe-sensor inputs, residuals are
    # subset-independent: compute once and reuse across all attacked subsets.
    atk_rr_cache:     Dict[Tuple[str, str], Dict]       = {}
    atk_scores_cache: Dict[Tuple[str, str], np.ndarray] = {}
    print("  Pre-caching attacked residuals/scores per sensor × attack...")
    for sensor in compromised_combo:
        if sensor not in models_dict:
            continue
        model = models_dict[sensor]
        for attack_name in all_attacks:
            a_info_s  = attack_info.get(sensor, {}).get(attack_name, {})
            intensity = a_info_s.get("intensity")
            params    = {"type": attack_name, "intensity": intensity}
            if "replay" in attack_name:
                params["seed"] = (config.replay_seed_offset
                                  + SENSOR_REPLAY_OFFSETS.get(sensor, 0))
            atk_rr_cache[(sensor, attack_name)] = compute_run_residuals_attacked(
                model, cache, test_ids, spec_inputs[sensor], sensor,
                stats, params, config.window_size, config.stride,
                config.device, config.sensor_order,
            )
            atk_scores_cache[(sensor, attack_name)] = compute_scores_attacked(
                model, cache, test_ids, spec_inputs[sensor], sensor,
                stats, params, config.window_size, config.stride,
                config.device, config.sensor_order,
                wavelet=config.wavelet, dwt_level=config.dwt_level,
            )

    for attacked_subset in attacked_subsets:
        subset_key = get_subset_key(attacked_subset, config.sensor_order)
        print(f"\n  [Subset: {subset_key}]")
        detection_results[subset_key] = {"per_sensor": {}, "combined": {}}
        attacked_set = set(attacked_subset)

        for attack_name in all_attacks:
            per_sensor_metrics: Dict = {}
            atk_rr_ps: Dict         = {}

            for sensor in compromised_combo:
                if sensor not in models_dict:
                    continue
                ds = detector_states[sensor]

                if sensor in attacked_set:
                    # --- Sensor IS attacked in this subset ---
                    a_info_s  = attack_info.get(sensor, {}).get(attack_name, {})
                    intensity = a_info_s.get("intensity")
                    params = {"type": attack_name, "intensity": intensity}
                    if "replay" in attack_name:
                        params["seed"] = (config.replay_seed_offset
                                          + SENSOR_REPLAY_OFFSETS.get(sensor, 0))

                    # Per-sensor detection metrics — use pre-cached scores/residuals
                    metrics = evaluate_attack_detection(
                        sensor              = sensor,
                        ds                  = ds,
                        attack_name         = attack_name,
                        attack_params       = params,
                        model               = models_dict[sensor],
                        cache               = cache,
                        test_ids            = test_ids,
                        input_sensors       = spec_inputs[sensor],
                        stats               = stats,
                        clean_scores        = clean_scores_ps[sensor],
                        clean_run_residuals = clean_rr_ps[sensor],
                        config              = config,
                        precomputed_atk_scores    = atk_scores_cache[(sensor, attack_name)],
                        precomputed_atk_residuals = atk_rr_cache[(sensor, attack_name)],
                    )
                    metrics["is_attacked"] = True
                    atk_rr_ps[sensor] = atk_rr_cache[(sensor, attack_name)]

                else:
                    # --- Sensor is NOT attacked in this subset ---
                    run_metrics    = compute_run_metrics_score(
                        clean_rr_ps[sensor], clean_rr_ps[sensor],
                        ds["run_threshold"],
                    )
                    window_metrics = compute_window_metrics(
                        clean_scores_ps[sensor], clean_scores_ps[sensor],
                        ds["threshold"],
                    )
                    spurious_rate = 1.0 - run_metrics.get("type_II_error", 1.0)
                    metrics = {
                        "window":             window_metrics,
                        "run":                {
                            **run_metrics,
                            "spurious_fire_rate": spurious_rate,
                        },
                        "detector_method":    "v1",
                        "is_attacked":        False,
                        "note": (
                            "Sensor not in attacked_subset; type_II meaningless. "
                            "spurious_fire_rate shows false-alarm rate on clean signal."
                        ),
                    }
                    atk_rr_ps[sensor] = clean_rr_ps[sensor]

                per_sensor_metrics[sensor] = metrics

            # Combined OR-logic detection metrics
            combined = compute_combined_run_metrics(
                clean_rr_ps, atk_rr_ps,
                detector_states, compromised_combo, test_ids,
            )

            detection_results[subset_key]["per_sensor"][attack_name] = per_sensor_metrics
            detection_results[subset_key]["combined"][attack_name]   = combined

            det_rate = 1.0 - combined["type_II_error"]
            print(f"    {attack_name:22s}: "
                  f"AUROC={combined['auroc']:.3f}  "
                  f"TypeI={combined['type_I_error']:.3f}  "
                  f"TypeII={combined['type_II_error']:.3f}  "
                  f"DetRate={det_rate:.3f}")

    # Move all models back to CPU after detection phase
    for sensor in compromised_combo:
        if sensor in models_dict:
            models_dict[sensor].cpu()

    # Save detection JSON
    save_json(
        {"combo":            list(compromised_combo),
         "safe_sensors":     safe_sensors,
         "n_compromised":    n,
         "split_mode":       split_mode,
         "split_idx":        split_idx,
         "b_test_baseline_acc": baseline_acc,
         "attacked_subsets": detection_results},
        f"{config.results_dir}/detection/"
        f"detection_multi{n}_{combo_str}_{split_mode}_{split_idx}.json",
    )

    # ------------------------------------------------------------------
    # [5/5] Recovery experiment
    # ------------------------------------------------------------------
    reconstruction_results: Dict = {}
    if classifier_model is not None and multi_fallback_model is not None:
        print(f"\n[5/5] Recovery experiment...")
        reconstruction_results = multi_recovery_experiment(
            cache                  = cache,
            test_ids               = test_ids,
            classifier_model       = classifier_model,
            classifier_scaler      = classifier_scaler,
            multi_fallback_model   = multi_fallback_model,
            multi_fallback_scaler  = multi_fallback_scaler,
            safe_sensors           = safe_sensors,
            reconstructor_models   = {s: m for s, m in models_dict.items()},
            stats                  = stats,
            attack_info            = attack_info,
            detector_states        = detector_states,
            spec_inputs            = spec_inputs,
            compromised_combo      = compromised_combo,
            config                 = config,
            clean_rr_ps            = clean_rr_ps,
            atk_rr_cache           = atk_rr_cache,
        )

        save_json(
            {"combo":            list(compromised_combo),
             "safe_sensors":     safe_sensors,
             "attacked_subsets": reconstruction_results},
            f"{config.results_dir}/reconstruction/"
            f"reconstruction_multi{n}_{combo_str}_{split_mode}_{split_idx}.json",
        )
    else:
        print(f"\n[5/5] Recovery experiment — skipped (no classifier provided)")

    # Summary
    summary = {
        "split_mode":             split_mode,
        "split_idx":              split_idx,
        "combo":                  list(compromised_combo),
        "safe_sensors":           safe_sensors,
        "n_compromised":          n,
        "combo_str":              combo_str,
        "num_train":              len(train_ids),
        "num_val":                len(val_ids),
        "num_test":               len(test_ids),
        "classifier_val_acc":     classifier_val_acc,
        "b_test_baseline_acc":    baseline_acc,
        "detection_results":      detection_results,
        "reconstruction_results": reconstruction_results,
    }
    save_json(
        summary,
        f"{config.results_dir}/summary_multi{n}_{combo_str}_{split_mode}_{split_idx}.json",
    )

    print(f"\n✔ multi{n}_{combo_str}  split_idx={split_idx} complete")
    return summary


# ============================================================================
# Stratified averaging
# ============================================================================

def average_multi_stratified_summaries(
    summaries: List[Dict],
    combo_str: str,
    n: int,
    sensor_order: List[str],
    results_dir: str,
) -> Dict:
    """Aggregate detection + recovery metrics across stratified repeats."""
    if not summaries:
        return {}

    n_reps = len(summaries)
    print(f"\n{'='*80}")
    print(f"MULTI-SENSOR STRATIFIED AVERAGE  combo={combo_str}  ({n_reps} repeats)")
    print(f"{'='*80}")

    avg = {"n_repeats": n_reps, "combo_str": combo_str, "n_compromised": n}

    def _collect(sums, *keys):
        vals = []
        for s in sums:
            v = s
            for k in keys:
                if not isinstance(v, dict) or k not in v:
                    v = None
                    break
                v = v[k]
            if isinstance(v, (int, float)) and not (
                isinstance(v, float) and np.isnan(v)
            ):
                vals.append(float(v))
        return vals

    def _ms(vals):
        if not vals:
            return None, None
        a = np.array(vals)
        return float(a.mean()), float(a.std())

    # Collect all (subset_key, attack) pairs present in the data
    subset_attacks: set = set()
    for s in summaries:
        for sk, atk_dict in s.get("detection_results", {}).items():
            for atk in atk_dict.get("combined", {}):
                subset_attacks.add((sk, atk))

    avg["combined_detection"] = {}
    print("\nCombined Detection:")
    print(f"  {'Subset':<18} {'Attack':<22} "
          f"{'TypeI mean±std':<22} {'TypeII mean±std':<22} {'AUROC mean±std'}")
    for sk, atk in sorted(subset_attacks):
        t1 = _collect(summaries, "detection_results", sk, "combined", atk, "type_I_error")
        t2 = _collect(summaries, "detection_results", sk, "combined", atk, "type_II_error")
        au = _collect(summaries, "detection_results", sk, "combined", atk, "auroc")
        m1, s1 = _ms(t1); m2, s2 = _ms(t2); ma, sa = _ms(au)
        key = f"{sk}/{atk}"
        avg["combined_detection"][key] = {
            "type_I_mean": m1, "type_I_std": s1,
            "type_II_mean": m2, "type_II_std": s2,
            "auroc_mean": ma,  "auroc_std": sa,
            "n": len(t1),
        }
        print(f"  {str(sk):<18} {str(atk):<22} "
              f"{(m1 or 0):.3f}±{(s1 or 0):.3f}          "
              f"{(m2 or 0):.3f}±{(s2 or 0):.3f}          "
              f"{(ma or 0):.3f}±{(sa or 0):.3f}")

    # Recovery metrics
    recovery_pairs: set = set()
    for s in summaries:
        for sk, atk_dict in s.get("reconstruction_results", {}).items():
            for atk in atk_dict:
                recovery_pairs.add((sk, atk))

    if recovery_pairs:
        avg["recovery"] = {}
        print("\nRecovery (gated accuracy):")
        for sk, atk in sorted(recovery_pairs):
            gated = _collect(summaries, "reconstruction_results", sk, atk, "gated_acc")
            impr  = _collect(summaries, "reconstruction_results", sk, atk, "absolute_improvement")
            rec   = _collect(summaries, "reconstruction_results", sk, atk, "recovery_rate")
            mg, sg = _ms(gated); mi, si = _ms(impr); mr, sr = _ms(rec)
            key = f"{sk}/{atk}"
            avg["recovery"][key] = {
                "gated_acc_mean":               mg, "gated_acc_std":               sg,
                "absolute_improvement_mean":    mi, "absolute_improvement_std":    si,
                "recovery_rate_mean":           mr, "recovery_rate_std":           sr,
                "n": len(gated),
            }
            print(f"  {str(sk):<18} {str(atk):<22} "
                  f"gated={(mg or 0):.3f}±{(sg or 0):.3f}  "
                  f"improvement={(mi or 0):+.3f}±{(si or 0):.3f}  "
                  f"recovery={(mr or 0):.3f}±{(sr or 0):.3f}")

    out_path = Path(results_dir) / f"stratified_average_multi{n}_{combo_str}.json"
    save_json(avg, str(out_path))
    print(f"\nSaved → {out_path}")
    print("=" * 80 + "\n")
    return avg
