#!/usr/bin/env python3
"""
GPU 0 workload:
  - Intensity search (screening) — runs once, writes canonical_intensities.json
  - Stratified repeats 0 … num_stratified_repeats-1  (classifier + reconstructor + full pipeline)
  - Tool holdout configs 0, 1, 2 (reconstructor + detection only)

GPU 1 waits for canonical_intensities.json before starting.

Terminal 1:  python run_experiments_gpu0.py
Terminal 2:  python run_experiments_gpu1.py
"""

import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import time
import json
import numpy as np
import torch
from pathlib import Path

from run_experiment import (
    run_experiment, create_directories,
    train_or_load_classifier, run_or_load_screening,
)
from config import ExperimentConfig, split_seed
from data import load_cache, split_stratified
from utils import set_seed, save_json

GPU_ID = 0


# ============================================================================
# Stratified result averaging
# ============================================================================

def _collect_scalar(summaries, *keys):
    """Extract a scalar nested under keys from each summary; return list of floats."""
    vals = []
    for s in summaries:
        v = s
        for k in keys:
            if not isinstance(v, dict) or k not in v:
                v = None; break
            v = v[k]
        if isinstance(v, (int, float)):
            vals.append(float(v))
    return vals


def _mean_std(vals):
    if not vals:
        return None, None
    a = np.array(vals)
    return float(a.mean()), float(a.std())


def average_stratified_summaries(summaries, results_dir):
    """
    Aggregate scalar metrics across all stratified repeats.
    Saves results/stratified_average.json and prints a summary table.
    """
    if not summaries:
        return {}

    n = len(summaries)
    print(f"\n{'='*80}")
    print(f"STRATIFIED AVERAGE  ({n} repeats)")
    print(f"{'='*80}")

    avg = {'n_repeats': n}

    # ---- Classifier baseline ----
    clf_accs = _collect_scalar(summaries, 'b_test_baseline_acc')
    m, s = _mean_std(clf_accs)
    avg['classifier_test_acc_mean'] = m
    avg['classifier_test_acc_std']  = s
    print(f"\nClassifier test acc:  {m:.3f} ± {s:.3f}")

    # ---- Detection metrics per sensor per attack ----
    # Collect all (sensor, attack) pairs present
    sensor_attacks = set()
    for summary in summaries:
        for sensor, atk_dict in summary.get('detection_results', {}).items():
            for atk in atk_dict:
                sensor_attacks.add((sensor, atk))

    avg['detection'] = {}
    print("\nDetection (Run-level):")
    print(f"  {'Sensor':<8} {'Attack':<22} {'TypeI mean±std':<22} {'TypeII mean±std':<22} {'AUROC mean±std'}")

    for sensor, atk in sorted(sensor_attacks):
        type1s  = _collect_scalar(summaries, 'detection_results', sensor, atk, 'run', 'type_I_error')
        type2s  = _collect_scalar(summaries, 'detection_results', sensor, atk, 'run', 'type_II_error')
        aurocs  = _collect_scalar(summaries, 'detection_results', sensor, atk, 'run', 'auroc')
        m1, s1  = _mean_std(type1s)
        m2, s2  = _mean_std(type2s)
        ma, sa  = _mean_std(aurocs)
        key = f"{sensor}/{atk}"
        avg['detection'][key] = {
            'type_I_mean': m1, 'type_I_std': s1,
            'type_II_mean': m2, 'type_II_std': s2,
            'auroc_mean': ma,  'auroc_std': sa,
            'n': len(type1s),
        }
        print(f"  {sensor:<8} {atk:<22} {m1:.3f}±{s1:.3f}          "
              f"{m2:.3f}±{s2:.3f}          {ma:.3f}±{sa:.3f}")

    # ---- Recovery experiment ----
    recovery_pairs = set()
    for summary in summaries:
        for sensor, atk_dict in summary.get('reconstruction_results', {}).items():
            for atk in atk_dict:
                recovery_pairs.add((sensor, atk))

    if recovery_pairs:
        avg['recovery'] = {}
        print("\nRecovery (gated accuracy):")
        for sensor, atk in sorted(recovery_pairs):
            gated = _collect_scalar(summaries, 'reconstruction_results', sensor, atk, 'gated_acc')
            impr = _collect_scalar(summaries, 'reconstruction_results', sensor, atk, 'absolute_improvement')
            mg, sg = _mean_std(gated)
            mi, si = _mean_std(impr)
            key = f"{sensor}/{atk}"
            avg['recovery'][key] = {
                'gated_acc_mean': mg, 'gated_acc_std': sg,
                'absolute_improvement_mean': mi, 'absolute_improvement_std': si,
                'n': len(gated),
            }
            print(f"  {sensor:<8} {atk:<22} gated={mg:.3f}±{sg:.3f}  improvement={mi:+.3f}±{si:.3f}")

    out_path = Path(results_dir) / "stratified_average.json"
    save_json(avg, str(out_path))
    print(f"\nSaved stratified average → {out_path}")
    print("="*80 + "\n")
    return avg


# ============================================================================
# Main
# ============================================================================

def main():
    config        = ExperimentConfig()
    config.device = f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu"
    create_directories(config)

    print(f"\n{'='*80}")
    print(f"GPU {GPU_ID} WORKLOAD  |  device={config.device}")
    print(f"{'='*80}\n")

    print(f"Loading data from {config.cache_path}...")
    cache = load_cache(config.cache_path)
    print(f"Loaded {len(cache)} runs\n")

    # ---- Intensity search (uses stratified split_idx=0 training data) ----
    print("[Screening] Running or loading intensity search...")
    attack_info, canonical_intensities = run_or_load_screening(config, cache)
    print("[Screening] Done — aggregated canonical_intensities available for GPU 1\n")

    t0            = time.time()
    all_summaries = {'stratified': [], 'tool_holdout': [], 'surface_holdout': []}

    # ---- Stratified repeats ----
    print("\n" + "#"*80)
    print(f"# STRATIFIED ({config.num_stratified_repeats} repeats)")
    print("#"*80)

    for repeat_idx in range(config.num_stratified_repeats):
        print(f"\n--- Stratified Repeat {repeat_idx + 1}/{config.num_stratified_repeats} ---")

        seed = split_seed(config.base_seed, "stratified", repeat_idx)
        set_seed(seed)
        train_ids, val_ids, test_ids = split_stratified(
            cache,
            train_frac = config.train_frac,
            val_frac   = config.val_frac,
            seed       = seed,
        )

        clf_model, clf_scaler, fallbacks, clf_val_acc = train_or_load_classifier(
            config, cache, train_ids, val_ids, split_idx=repeat_idx)

        s = run_experiment(
            config               = config,
            cache                = cache,
            attack_info          = attack_info,
            split_mode           = "stratified",
            split_idx            = repeat_idx,
            all_summaries        = all_summaries,
            classifier_model     = clf_model,
            classifier_scaler    = clf_scaler,
            fallback_classifiers = fallbacks,
            classifier_val_acc   = clf_val_acc,
            canonical_intensities= canonical_intensities,
        )
        all_summaries['stratified'].append(s)

    # ---- Average stratified results ----
    average_stratified_summaries(all_summaries['stratified'], config.results_dir)

    # ---- Tool holdout configs 0, 1, 2 ----
    print("\n" + "#"*80)
    print("# TOOL HOLDOUT (configs 0-2)")
    print("#"*80)

    for idx in range(3):
        train_tools, test_tools = config.tool_holdout_configs[idx]
        print(f"\nConfig {idx}: Train={train_tools}  Test={test_tools}")
        s = run_experiment(
            config        = config,
            cache         = cache,
            attack_info   = attack_info,
            split_mode    = "tool_holdout",
            split_idx     = idx,
            all_summaries = all_summaries,
            canonical_intensities = canonical_intensities,
        )
        all_summaries['tool_holdout'].append(s)

    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"GPU {GPU_ID} COMPLETE — {elapsed / 60:.1f} min")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
