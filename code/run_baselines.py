"""
Baseline comparison runner.

Evaluates general-purpose unsupervised anomaly detectors (baselines.py) under
EXACTLY the protocol of the main experiments:

  - same saved splits            (results/single_sensor/splits/split_*.pkl)
  - same canonical intensities   (results/single_sensor/screening/*.json)
  - same attack generation       (attacks.py functions, same replay seeds and
                                  source pools as evaluate.py)
  - same two-stage threshold     (detection.select_threshold on clean val)
  - same run-level metrics       (detection.compute_run_metrics_score)

Nothing in the existing pipeline is modified; results are written to a
separate results/baselines/ tree.

Usage (from code/):
    python run_baselines.py --split-mode stratified --split-idx 0
    python run_baselines.py --split-mode stratified --aggregate   # after 0-4
    python run_baselines.py --smoke                               # quick check

For holdout modes the C_calib/C_eval split, pooled-stats blending, and
threshold-recalibration pool replicate run_experiment.py FIX 2/3.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from config import ExperimentConfig, split_seed
from data import load_cache, load_split_indices
from attacks import (
    apply_scale_attack, apply_rotation_attack, apply_zero_attack,
    apply_replay_attack, build_replay_pairs, apply_bias,
)
from detection import select_threshold, compute_run_metrics_score
from utils import set_seed, save_json
from baselines import (
    make_scorers, baseline_seed, pool_run, fit_pooled_stats, normalize_pooled,
    POOL_FACTOR, WIN_POOLED, STRIDE_POOLED, _all_variant_keys,
)

PKG_ROOT = Path(__file__).resolve().parent.parent

ALL_METHODS = ['self_ae', 'usad', 'tranad', 'gdn', 'pca', 'mahalanobis', 'iforest']
ATTACK_ORDER = ['zero_out', 'replay_same', 'replay_cross',
                'scale_attenuation', 'scale_gain', 'rotation', 'bias']


# ----------------------------------------------------------------------------
# Attack info (inlined from attack_screening.build_attack_info to keep the
# cluster dependency set to torch/numpy/sklearn — no PyWavelets import chain)
# ----------------------------------------------------------------------------

def load_attack_info(results_dir: Path, config) -> dict:
    path = results_dir / 'screening' / f'canonical_intensities_seed{config.screening_cache_seed}.json'
    with open(path) as f:
        canonical = json.load(f)
    attack_info = {}
    for sensor in config.sensor_order:
        attack_info[sensor] = {}
        for attack in config.fixed_attacks:
            attack_info[sensor][attack] = {'intensity': None, 'fixed': True}
        for attack in config.intensity_attacks:
            canon = canonical.get(sensor, {}).get(attack, {})
            attack_info[sensor][attack] = {'intensity': canon.get('intensity'),
                                           'fixed': False}
    return attack_info


# ----------------------------------------------------------------------------
# Attacked-run generation — mirrors evaluate.py::_iter_attacked_runs exactly
# ----------------------------------------------------------------------------

def iter_attacked_raws(cache, run_ids, target_sensor, params, sensor_order):
    attack_type = params['type']
    intensity   = params.get('intensity', None)

    if attack_type in ("replay_same", "replay_cross"):
        replay_mode = "same" if attack_type == "replay_same" else "cross"
        replay_seed = params.get('seed', 123)
        pairs = build_replay_pairs(cache, run_ids, seed=replay_seed,
                                   replay_mode=replay_mode,
                                   source_pool_ids=run_ids)
        for rid in run_ids:
            yield rid, apply_replay_attack(cache, rid, pairs[rid], target_sensor)
    elif attack_type in ("scale_attenuation", "scale_gain"):
        for rid in run_ids:
            yield rid, apply_scale_attack(cache[rid]["raw"], target_sensor,
                                          intensity, sensor_order)
    elif attack_type == "zero_out":
        for rid in run_ids:
            yield rid, apply_zero_attack(cache[rid]["raw"], target_sensor, sensor_order)
    elif attack_type == "rotation":
        for rid in run_ids:
            yield rid, apply_rotation_attack(cache[rid]["raw"], target_sensor,
                                             int(intensity), sensor_order)
    elif attack_type == "bias":
        for rid in run_ids:
            yield rid, apply_bias(cache[rid]["raw"], target_sensor,
                                  intensity, sensor_order)
    else:
        raise ValueError(f"Unknown attack_type: {attack_type}")


# ----------------------------------------------------------------------------
# Split handling — replicates run_experiment.py FIX 2/3 for holdout modes
# ----------------------------------------------------------------------------

def resolve_split(config, split_mode, split_idx, results_dir: Path):
    blob = load_split_indices(
        str(results_dir / 'splits' / f'split_{split_mode}_{split_idx}.pkl'))
    train_ids, val_ids, test_ids = blob['train_ids'], blob['val_ids'], blob['test_ids']

    if split_mode in ("tool_holdout", "surface_holdout") and len(test_ids) > 0:
        seed        = split_seed(config.base_seed, split_mode, split_idx)
        calib_frac  = getattr(config, 'holdout_calib_frac', 0.30)
        rng_split   = np.random.default_rng(seed + 99991)
        test_arr    = np.array(test_ids)
        rng_split.shuffle(test_arr)
        n_calib     = max(1, int(len(test_arr) * calib_frac))
        calib_ids   = test_arr[:n_calib].tolist()
        eval_ids    = test_arr[n_calib:].tolist()
    else:
        calib_ids, eval_ids = None, test_ids

    return train_ids, val_ids, test_ids, calib_ids, eval_ids


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def run_split(config, args, split_mode, split_idx):
    results_dir = Path(args.results_dir)
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device      = args.device

    print(f"\n{'='*78}\nBASELINES: {split_mode} split {split_idx}   "
          f"[device={device}]  methods={args.methods}\n{'='*78}")

    print("[1/5] Loading cache + split + canonical intensities...")
    cache = load_cache(args.cache)
    train_ids, val_ids, test_ids, calib_ids, eval_ids = resolve_split(
        config, split_mode, split_idx, results_dir)
    attack_info = load_attack_info(results_dir, config)

    if args.smoke:
        train_ids, val_ids, eval_ids = train_ids[:12], val_ids[:6], eval_ids[:8]
        calib_ids = calib_ids[:4] if calib_ids else None
    print(f"  train={len(train_ids)}  val={len(val_ids)}  "
          f"eval={len(eval_ids)}" + (f"  calib={len(calib_ids)}" if calib_ids else ""))

    # ---- Pooled representation + normalization stats (train only; holdout
    #      blends in C_calib stats with alpha=0.2, mirroring FIX 2) ----
    print("[2/5] Pooling signals (32x block mean+RMS)...")
    pooled_raw = {rid: pool_run(cache[rid]['raw'], config.sensor_order)
                  for rid in set(train_ids) | set(val_ids) | set(eval_ids)
                  | (set(calib_ids) if calib_ids else set())}
    mu, sd = fit_pooled_stats([pooled_raw[r] for r in train_ids])
    if calib_ids:
        mu_c, sd_c = fit_pooled_stats([pooled_raw[r] for r in calib_ids])
        alpha = getattr(config, 'holdout_stats_blend_alpha', 0.2)
        mu = (1 - alpha) * mu + alpha * mu_c
        sd = (1 - alpha) * sd + alpha * sd_c

    def norm(rid_or_arr):
        arr = pooled_raw[rid_or_arr] if not isinstance(rid_or_arr, np.ndarray) else rid_or_arr
        return normalize_pooled(arr, mu, sd)

    pooled_train = {r: norm(r) for r in train_ids}
    pooled_val   = {r: norm(r) for r in val_ids}
    calib_pool_ids = list(val_ids) + (list(calib_ids) if calib_ids else [])

    variant_keys = _all_variant_keys(config.sensor_order)
    results = {}

    # ---- Fit + calibrate every scorer ----
    print("[3/5] Fitting scorers on clean training data...")
    scorers = make_scorers(config.sensor_order, args.methods, smoke=args.smoke)
    fitted = []
    for sc in scorers:
        seed = baseline_seed(config.base_seed, split_mode, split_idx, sc.name)
        set_seed(seed)
        t0 = time.time()
        sc.fit(pooled_train, pooled_val, seed, device)
        fit_s = time.time() - t0
        print(f"  {sc.name:12s} fitted in {fit_s:6.1f}s")

        # threshold calibration on clean val (+ C_calib for holdout)
        calib_scores = {vk: {} for vk in variant_keys}
        for rid in calib_pool_ids:
            sc_out = sc.score(norm(rid))
            for vk in variant_keys:
                calib_scores[vk][rid] = list(map(float, sc_out[vk]))
        thresholds = {}
        for vk in variant_keys:
            _, info = select_threshold(calib_scores[vk], None,
                                       fpr=config.threshold_fpr)
            thresholds[vk] = {'window_tau': info['window_tau'],
                              'run_tau':    info['run_tau']}
        results[sc.name] = {'fit_seconds': fit_s, 'thresholds': thresholds,
                            'fit_diagnostics': getattr(sc, 'fit_diagnostics', {}),
                            'clean_val_mean_score': {
                                vk: float(np.mean([v for r in calib_scores[vk].values()
                                                   for v in r]))
                                for vk in variant_keys},
                            'detection': {'agg': {}, 'target': {}}}
        fitted.append((sc, thresholds))

    # ---- Clean eval scores (Type I side) ----
    print("[4/5] Scoring clean evaluation runs...")
    clean_eval = {sc.name: {vk: {} for vk in variant_keys} for sc, _ in fitted}
    for rid in eval_ids:
        p = norm(rid)
        for sc, _ in fitted:
            sc_out = sc.score(p)
            for vk in variant_keys:
                clean_eval[sc.name][vk][rid] = list(map(float, sc_out[vk]))

    # ---- Attack loop: build each attacked set once, score with all scorers ----
    print("[5/5] Scoring attacked runs...")
    for target in config.sensor_order:
        for attack in ATTACK_ORDER:
            a_info = attack_info[target][attack]
            if not a_info.get('fixed') and a_info.get('intensity') is None:
                continue
            params = {'type': attack, 'intensity': a_info.get('intensity')}
            if 'replay' in attack:
                params['seed'] = config.replay_seed_offset
            try:
                attacked_pooled = {
                    rid: norm(pool_run(raw_att, config.sensor_order))
                    for rid, raw_att in iter_attacked_raws(
                        cache, eval_ids, target, params, config.sensor_order)}
            except ValueError as exc:
                print(f"  {target:6s} {attack:18s}  SKIPPED ({exc})")
                continue

            for sc, thresholds in fitted:
                atk_scores = {vk: {} for vk in ('agg', f'target:{target}')}
                for rid, p in attacked_pooled.items():
                    sc_out = sc.score(p)
                    atk_scores['agg'][rid] = list(map(float, sc_out['agg']))
                    atk_scores[f'target:{target}'][rid] = \
                        list(map(float, sc_out[f'target:{target}']))

                for variant, vk in (('agg', 'agg'), ('target', f'target:{target}')):
                    m = compute_run_metrics_score(
                        clean_eval[sc.name][vk], atk_scores[vk], thresholds[vk])
                    results[sc.name]['detection'][variant] \
                        .setdefault(target, {})[attack] = m
            done = [f"{sc.name}:II={results[sc.name]['detection']['target'][target][attack]['type_II_error']:.2f}"
                    for sc, _ in fitted]
            print(f"  {target:6s} {attack:18s}  " + "  ".join(done))

    out = {
        'split_mode': split_mode, 'split_idx': split_idx,
        'methods': args.methods, 'smoke': bool(args.smoke),
        'pooling': {'factor': POOL_FACTOR, 'window_pooled': WIN_POOLED,
                    'stride_pooled': STRIDE_POOLED,
                    'features': 'block_mean+block_rms'},
        'n_train': len(train_ids), 'n_val': len(val_ids),
        'n_eval': len(eval_ids), 'n_calib': len(calib_ids) if calib_ids else 0,
        'results': results,
    }
    tag = '_smoke' if args.smoke else ''
    save_json(out, str(Path(args.out_dir) / f'baselines_{split_mode}_{split_idx}{tag}.json'))
    print(f"\n✔ baselines {split_mode} split {split_idx} complete")


def aggregate(args, split_mode):
    out_dir = Path(args.out_dir)
    blobs = []
    for p in sorted(out_dir.glob(f'baselines_{split_mode}_[0-9]*.json')):
        if p.name.endswith('_smoke.json'):
            continue
        with open(p) as f:
            blobs.append(json.load(f))
    if not blobs:
        raise SystemExit(f'No per-split results found under {out_dir}')
    print(f'Aggregating {len(blobs)} splits: '
          + ', '.join(str(b["split_idx"]) for b in blobs))

    agg = {}
    for method in blobs[0]['results']:
        agg[method] = {}
        for variant in ('agg', 'target'):
            agg[method][variant] = {}
            for sensor in blobs[0]['results'][method]['detection'][variant]:
                agg[method][variant][sensor] = {}
                for attack in blobs[0]['results'][method]['detection'][variant][sensor]:
                    vals = {k: [] for k in ('type_I_error', 'type_II_error', 'auroc', 'f1')}
                    for b in blobs:
                        m = b['results'][method]['detection'][variant][sensor][attack]
                        for k in vals:
                            vals[k].append(m[k])
                    agg[method][variant][sensor][attack] = {
                        **{f'{k}_mean': float(np.mean(v)) for k, v in vals.items()},
                        **{f'{k}_std':  float(np.std(v))  for k, v in vals.items()},
                        'n_splits': len(blobs)}
    save_json({'split_mode': split_mode, 'n_splits': len(blobs),
               'methods': blobs[0]['methods'], 'aggregate': agg},
              str(out_dir / f'baselines_{split_mode}_average.json'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split-mode', default='stratified',
                    choices=['stratified', 'tool_holdout', 'surface_holdout'])
    ap.add_argument('--split-idx', type=int, default=0)
    ap.add_argument('--methods', nargs='+', default=ALL_METHODS,
                    choices=ALL_METHODS)
    ap.add_argument('--cache', default=str(PKG_ROOT / 'data' / 'runs_cache_1030_2025.pkl'))
    ap.add_argument('--results-dir', default=str(PKG_ROOT / 'results' / 'single_sensor'))
    ap.add_argument('--out-dir', default=str(PKG_ROOT / 'results' / 'baselines'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true',
                    help='tiny subset + 2 epochs, for end-to-end verification')
    ap.add_argument('--aggregate', action='store_true',
                    help='average existing per-split JSONs instead of running')
    args = ap.parse_args()

    config = ExperimentConfig()
    if args.aggregate:
        aggregate(args, args.split_mode)
    else:
        run_split(config, args, args.split_mode, args.split_idx)


if __name__ == '__main__':
    main()
