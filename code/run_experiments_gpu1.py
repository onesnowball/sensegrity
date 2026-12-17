#!/usr/bin/env python3
"""
GPU 1 workload:
  - Tool holdout configs 3, 4, 5  (reconstructor + detection only)
  - Surface holdout configs 0-5   (reconstructor + detection only)

Waits for canonical_intensities.json before starting.
Written by GPU 0 after intensity search completes.

Terminal 2:  python run_experiments_gpu1.py
"""

import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import os
import time
import torch
from run_experiment import run_experiment, create_directories
from attack_screening import load_canonical_intensities, build_attack_info
from config import ExperimentConfig
from data import load_cache

GPU_ID          = 1
POLL_INTERVAL_S = 60


def wait_for_canonical(config: ExperimentConfig):

    seed       = config.screening_cache_seed
    canon_path = os.path.join(
        config.results_dir, "screening",
        f"canonical_intensities_seed{seed}.json")
    if os.path.exists(canon_path):
        print(f"Found canonical_intensities_seed{seed}.json — proceeding immediately.")
        return
    print(f"Waiting for GPU 0 to complete intensity search...")
    print(f"(Polling every {POLL_INTERVAL_S}s for: {canon_path})")
    while not os.path.exists(canon_path):
        time.sleep(POLL_INTERVAL_S)
        print(f"  Still waiting... ({time.strftime('%H:%M:%S')})")
    print(f"Found canonical_intensities_seed{seed}.json — proceeding.\n")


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

    wait_for_canonical(config)

    from config import split_seed
    seed        = split_seed(config.base_seed, "stratified", 0)
    canonical_intensities = load_canonical_intensities(config.results_dir, seed=config.screening_cache_seed)
    attack_info = build_attack_info(canonical_intensities, config.sensor_order, config)

    t0            = time.time()
    all_summaries = {'stratified': [], 'tool_holdout': [], 'surface_holdout': []}

    # ---- Tool holdout configs 3, 4, 5 ----
    print("\n" + "#"*80)
    print("# TOOL HOLDOUT (configs 3-5)")
    print("#"*80)

    for idx in range(3, 6):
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

    # ---- Surface holdout (all 6 configs) ----
    print("\n" + "#"*80)
    print("# SURFACE HOLDOUT (all 6 configs)")
    print("#"*80)

    for idx in range(len(config.surface_holdout_configs)):
        train_surfaces, test_surfaces = config.surface_holdout_configs[idx]
        print(f"\nConfig {idx}: Train={train_surfaces}  Test={test_surfaces}")
        s = run_experiment(
            config        = config,
            cache         = cache,
            attack_info   = attack_info,
            split_mode    = "surface_holdout",
            split_idx     = idx,
            all_summaries = all_summaries,
            canonical_intensities = canonical_intensities,
        )
        all_summaries['surface_holdout'].append(s)

    elapsed = time.time() - t0
    print(f"\n{'='*80}")
    print(f"GPU {GPU_ID} COMPLETE — {elapsed / 60:.1f} min")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
