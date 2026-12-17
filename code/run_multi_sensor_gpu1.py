#!/usr/bin/env python3
"""
GPU 1 — multi-sensor tampering experiments.

Combos assigned to this GPU:
  2-sensor: (LVDT, Power)  (LVDT, Mic)  (Power, Mic)
  3-sensor: (AE, Power, Mic)  (LVDT, Power, Mic)

For each combo: stratified splits 0-4 (full pipeline including recovery).

Requires that 1-sensor experiments have already run and produced:
  results/screening/canonical_intensities_seed909090.json
  results/classifiers/classifier_stratified_{0..4}.pth
  results/splits/split_stratified_{0..4}.pkl   (created by GPU 0 if absent)

Terminal:
  python run_multi_sensor_gpu1.py
"""

import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import time
import torch
from pathlib import Path

from config import ExperimentConfig, split_seed
from data import load_cache, split_stratified
from run_experiment import train_or_load_classifier, create_directories
from attack_screening import load_canonical_intensities, build_attack_info
from run_multi_sensor_experiment import (
    get_combo_str,
    get_safe_sensors,
    train_or_load_multi_fallback_classifier,
    run_multi_sensor_experiment,
    average_multi_stratified_summaries,
)
from utils import set_seed

GPU_ID = 1

COMBOS_GPU1 = [
    ("LVDT", "Power"),
    ("LVDT", "Mic"),
    ("Power", "Mic"),
    ("AE", "Power", "Mic"),
    ("LVDT", "Power", "Mic"),
]


def main():
    config        = ExperimentConfig()
    config.device = f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu"
    create_directories(config)

    print(f"\n{'='*80}")
    print(f"GPU {GPU_ID} — MULTI-SENSOR TAMPERING  |  device={config.device}")
    print(f"{'='*80}\n")

    print(f"Loading data from {config.cache_path}...")
    cache = load_cache(config.cache_path)
    print(f"Loaded {len(cache)} runs\n")

    # Load canonical intensities written by 1-sensor experiments
    canonical = load_canonical_intensities(
        config.results_dir, seed=config.screening_cache_seed)
    if canonical is None:
        raise FileNotFoundError(
            f"canonical_intensities_seed{config.screening_cache_seed}.json not found "
            f"under {config.results_dir}/screening/.  "
            "Run the 1-sensor experiments first."
        )
    attack_info = build_attack_info(canonical, config.sensor_order, config)
    print("Loaded canonical intensities.\n")

    t0 = time.time()

    for combo in COMBOS_GPU1:
        combo_str    = get_combo_str(combo, config.sensor_order)
        n            = len(combo)
        safe_sensors = get_safe_sensors(combo, config.sensor_order)
        all_summaries = {"stratified": []}

        print(f"\n{'#'*80}")
        print(f"# COMBO: {combo_str}  (n={n} compromised, safe={safe_sensors})")
        print(f"{'#'*80}")

        for split_idx in range(config.num_stratified_repeats):
            print(f"\n--- Stratified split {split_idx + 1}/"
                  f"{config.num_stratified_repeats} ---")

            # Re-derive split (or load existing pkl) to get train/val ids
            seed = split_seed(config.base_seed, "stratified", split_idx)
            set_seed(seed)
            train_ids, val_ids, test_ids = split_stratified(
                cache,
                train_frac=config.train_frac,
                val_frac=config.val_frac,
                seed=seed,
            )

            # Load existing 4-sensor classifier (trained by 1-sensor run)
            clf, scaler, _, clf_val_acc = train_or_load_classifier(
                config, cache, train_ids, val_ids, split_idx=split_idx)

            # Train or load combo-specific multi-fallback classifier
            mfb, mfb_scaler = train_or_load_multi_fallback_classifier(
                config, cache, train_ids, val_ids,
                safe_sensors=safe_sensors,
                combo_str=combo_str,
                n=n,
                split_idx=split_idx,
            )

            summary = run_multi_sensor_experiment(
                config               = config,
                cache                = cache,
                attack_info          = attack_info,
                compromised_combo    = combo,
                split_idx            = split_idx,
                all_summaries        = all_summaries,
                classifier_model     = clf,
                classifier_scaler    = scaler,
                multi_fallback_model = mfb,
                multi_fallback_scaler= mfb_scaler,
                classifier_val_acc   = clf_val_acc,
                canonical_intensities= canonical,
            )
            all_summaries["stratified"].append(summary)

        # Average across the 5 stratified repeats for this combo
        average_multi_stratified_summaries(
            all_summaries["stratified"],
            combo_str    = combo_str,
            n            = n,
            sensor_order = config.sensor_order,
            results_dir  = config.results_dir,
        )

    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"GPU {GPU_ID} COMPLETE — {elapsed / 60:.1f} min")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
