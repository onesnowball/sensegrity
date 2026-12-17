"""
Architecture-controlled mechanism ablation: target-excluded vs target-included.

Tests whether EXCLUDING the vulnerable sensor from its own predictor is a
material cause of detection performance, holding everything else constant.

  Arm A — target-excluded (the proposed method)
      predictor input = 3 trusted sensors            (n_input_sensors = 3)
      Uses the SAVED models from models/single_sensor/, i.e. literally the
      models behind the paper's numbers. Detection metrics are RECOMPUTED here
      through the same code path as Arm B, and cross-checked against the saved
      summary_stratified_<i>.json to confirm reproducibility.

  Arm B — target-included (the ablation)
      predictor input = the same 3 trusted sensors PLUS the target sensor
      itself, appended as a 4th input channel      (n_input_sensors = 4)
      Identical backbone, hidden/skip/context dims, dilations, kernel size,
      dropout, window/stride, normalization, loss, SWA schedule, adversarial
      discriminator, optimizer, epochs, batch size, seed, splits, attacks, and
      two-stage threshold procedure. The ONLY difference is that the target
      channel is visible to the model that predicts it.

Both arms are calibrated on their own clean validation residuals (no attack
data at calibration) and evaluated on identical attacked runs.

Degeneracy diagnostics (per arm, clean test data):
  clean_mse        mean window residual in normalized signal space
  pred_corr        Pearson corr(prediction, observed target) over all windows
  target_reliance  mean window residual when the TARGET INPUT CHANNEL is zeroed
                   at inference while trusted channels are untouched
                   (Arm B only; large increase => model leans on the shortcut,
                    i.e. it is reconstructing the target from itself)

Usage:
    python run_ablation_target_included.py --split-idx 0
    python run_ablation_target_included.py --aggregate
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import ExperimentConfig, train_seed
from data import load_cache, load_split_indices, estimate_sensor_stats
from models import SignalReconstructor, SignalDataset, train_signal_model
from detection import (
    compute_run_residuals, select_threshold, compute_run_metrics_score,
)
from evaluate import compute_run_residuals_attacked
from utils import set_seed, save_json

PKG_ROOT = Path(__file__).resolve().parent.parent
ATTACK_ORDER = ['zero_out', 'replay_same', 'replay_cross',
                'scale_attenuation', 'scale_gain', 'rotation', 'bias']


# ----------------------------------------------------------------------------
# Attack info (same canonical intensities as the main experiments)
# ----------------------------------------------------------------------------

def load_attack_info(results_dir: Path, config) -> dict:
    path = (results_dir / 'screening' /
            f'canonical_intensities_seed{config.screening_cache_seed}.json')
    canonical = json.load(open(path))
    info = {}
    for sensor in config.sensor_order:
        info[sensor] = {}
        for a in config.fixed_attacks:
            info[sensor][a] = {'intensity': None, 'fixed': True}
        for a in config.intensity_attacks:
            c = canonical.get(sensor, {}).get(a, {})
            info[sensor][a] = {'intensity': c.get('intensity'), 'fixed': False}
    return info


# ----------------------------------------------------------------------------
# Diagnostics — mirrors detection.compute_window_residuals_signal, with the
# option to zero one input channel at inference time.
# ----------------------------------------------------------------------------

def diagnose_run(model, run_raw, input_sensors, target_sensor, stats,
                 window_size, stride, device, zero_input_sensor=None):
    """Returns (residuals, preds_concat, true_concat) for one run."""
    model.eval()
    length = len(run_raw[target_sensor])
    if length < window_size:
        return [], np.array([]), np.array([])

    mu_t, sigma_t = stats[target_sensor]
    normed = {s: (np.asarray(run_raw[s], dtype=np.float32) - stats[s][0]) / stats[s][1]
              for s in input_sensors}
    if zero_input_sensor is not None:
        normed[zero_input_sensor] = np.zeros_like(normed[zero_input_sensor])

    starts = list(range(0, length - window_size + 1, stride))
    residuals, preds, trues = [], [], []
    with torch.no_grad():
        for i, start in enumerate(starts):
            end = start + window_size
            curr = np.stack([normed[s][start:end] for s in input_sensors])
            if i == 0:
                prev = np.zeros_like(curr)
            else:
                ps = starts[i - 1]
                prev = np.stack([normed[s][ps:ps + window_size] for s in input_sensors])
            pos = np.full((1, window_size), start / max(1, length - 1), dtype=np.float32)
            x = torch.tensor(np.concatenate([curr, prev, pos], axis=0),
                             dtype=torch.float32).unsqueeze(0).to(device)
            y_pred = model(x).squeeze(0).cpu().numpy()
            y_true = (np.asarray(run_raw[target_sensor][start:end],
                                 dtype=np.float32) - mu_t) / sigma_t
            residuals.append(float(np.mean((y_pred - y_true) ** 2)))
            preds.append(y_pred[::16]); trues.append(y_true[::16])   # subsample for corr
    return residuals, np.concatenate(preds), np.concatenate(trues)


def arm_diagnostics(model, cache, run_ids, input_sensors, target_sensor, stats,
                    config, device, zero_input_sensor=None, max_runs=10):
    mses, P, T = [], [], []
    for rid in run_ids[:max_runs]:
        r, p, t = diagnose_run(model, cache[rid]['raw'], input_sensors, target_sensor,
                               stats, config.window_size, config.stride, device,
                               zero_input_sensor=zero_input_sensor)
        mses.extend(r); P.append(p); T.append(t)
    P, T = np.concatenate(P), np.concatenate(T)
    corr = float(np.corrcoef(P, T)[0, 1]) if len(P) > 2 else float('nan')
    return {'clean_mse': float(np.mean(mses)), 'pred_corr': corr,
            'n_runs_used': min(len(run_ids), max_runs)}


# ----------------------------------------------------------------------------
# Evaluate one arm end to end
# ----------------------------------------------------------------------------

def evaluate_arm(model, cache, val_ids, test_ids, input_sensors, target_sensor,
                 stats, attack_info, config, device):
    model.to(device)
    t0 = time.time()

    val_clean = compute_run_residuals(model, cache, val_ids, input_sensors,
                                      target_sensor, stats, config.window_size,
                                      config.stride, device)
    _, fit = select_threshold(val_clean, None, fpr=config.threshold_fpr)
    run_threshold = {'window_tau': fit['window_tau'], 'run_tau': fit['run_tau']}

    clean_res = compute_run_residuals(model, cache, test_ids, input_sensors,
                                      target_sensor, stats, config.window_size,
                                      config.stride, device)
    calib_infer_s = time.time() - t0

    detection = {}
    t1 = time.time()
    for attack in ATTACK_ORDER:
        a = attack_info[target_sensor][attack]
        if not a.get('fixed') and a.get('intensity') is None:
            continue
        params = {'type': attack, 'intensity': a.get('intensity')}
        if 'replay' in attack:
            params['seed'] = config.replay_seed_offset
        atk_res = compute_run_residuals_attacked(
            model, cache, test_ids, input_sensors, target_sensor, stats, params,
            config.window_size, config.stride, device, config.sensor_order)
        detection[attack] = compute_run_metrics_score(clean_res, atk_res, run_threshold)
    attack_infer_s = time.time() - t1

    return {'window_tau': fit['window_tau'], 'run_tau': fit['run_tau'],
            'threshold_stats': {k: v for k, v in fit.items()
                                if isinstance(v, (int, float, str))},
            'detection': detection,
            'calib_infer_seconds': calib_infer_s,
            'attack_infer_seconds': attack_infer_s}


# ----------------------------------------------------------------------------
# Main per-split routine
# ----------------------------------------------------------------------------

def run_split(config, args, split_idx):
    results_dir = Path(args.results_dir)
    device = args.device
    print(f"\n{'='*78}\nABLATION target-excluded vs target-included — "
          f"stratified split {split_idx}  [device={device}]\n{'='*78}")

    cache = load_cache(args.cache)
    blob = load_split_indices(str(results_dir / 'splits' /
                                  f'split_stratified_{split_idx}.pkl'))
    train_ids, val_ids, test_ids = blob['train_ids'], blob['val_ids'], blob['test_ids']
    attack_info = load_attack_info(results_dir, config)
    stats = estimate_sensor_stats(cache, train_ids, config.sensor_order)

    specs = config.model_specs
    global ATTACK_ORDER
    if args.smoke:
        train_ids, val_ids, test_ids = train_ids[:6], val_ids[:4], test_ids[:3]
        config.epochs = 2
        specs = config.model_specs[:1]
        ATTACK_ORDER = ['zero_out', 'replay_same']

    print(f"  train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}")

    out = {'split_mode': 'stratified', 'split_idx': split_idx,
           'smoke': bool(args.smoke), 'epochs': config.epochs,
           'n_train': len(train_ids), 'n_val': len(val_ids), 'n_test': len(test_ids),
           'arms': {'excluded': {}, 'included': {}}}

    for spec in specs:
        target = spec['target']
        trusted = spec['inputs']
        print(f"\n  ===== target sensor: {target}  (trusted={trusted}) =====")

        run_excluded = args.arms in ('both', 'excluded')
        run_included = args.arms in ('both', 'included')

        # ---------------- Arm A: target-excluded (saved proposed model) -------
        if run_excluded:
            ckpt_path = (Path(args.model_dir) /
                         f'model_stratified_{split_idx}_{target}.pth')
            ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            assert ck['input_sensors'] == trusted, \
                f"channel order mismatch: {ck['input_sensors']} vs {trusted}"
            stat_max_dev = max(abs(ck['stats'][s][0] - stats[s][0]) +
                               abs(ck['stats'][s][1] - stats[s][1])
                               for s in config.sensor_order)
            model_a = SignalReconstructor(
                n_input_sensors=len(trusted), hidden=config.signal_hidden_channels,
                skip_channels=config.signal_skip_channels,
                context_dim=config.signal_context_dim,
                dilations=config.signal_dilations,
                kernel_size=config.signal_kernel_size, dropout=config.signal_dropout)
            model_a.load_state_dict(ck['model_state_dict'])
            n_par_a = sum(p.numel() for p in model_a.parameters())
            print(f"    [A excluded] loaded {ckpt_path.name}  params={n_par_a:,}  "
                  f"stats_max_dev={stat_max_dev:.3e}")
            res_a = evaluate_arm(model_a, cache, val_ids, test_ids, trusted, target,
                                 stats, attack_info, config, device)
            res_a['diagnostics'] = arm_diagnostics(model_a, cache, test_ids, trusted,
                                                   target, stats, config, device)
            res_a.update({'n_params': n_par_a, 'train_seconds': None,
                          'input_sensors': trusted,
                          'checkpoint_stats_max_dev': float(stat_max_dev)})
            model_a.cpu()
            out['arms']['excluded'][target] = res_a
            print(f"    [A excluded] clean_mse={res_a['diagnostics']['clean_mse']:.5f} "
                  f"corr={res_a['diagnostics']['pred_corr']:.4f} "
                  f"tau_w={res_a['window_tau']:.5f}")

        # ---------------- Arm B: target-included (fresh training) -------------
        if run_included:
            inputs_b = list(trusted) + [target]          # same order + target appended
            set_seed(train_seed(config.base_seed, 'stratified', split_idx, target))
            tr_ds = SignalDataset(cache, train_ids, inputs_b, target, stats,
                                  config.window_size, config.stride)
            va_ds = SignalDataset(cache, val_ids, inputs_b, target, stats,
                                  config.window_size, config.stride)
            tr_ld = DataLoader(tr_ds, batch_size=config.batch_size, shuffle=True,
                               num_workers=0, pin_memory=True)
            va_ld = DataLoader(va_ds, batch_size=config.batch_size, shuffle=False,
                               num_workers=0, pin_memory=True)
            model_b = SignalReconstructor(
                n_input_sensors=len(inputs_b), hidden=config.signal_hidden_channels,
                skip_channels=config.signal_skip_channels,
                context_dim=config.signal_context_dim,
                dilations=config.signal_dilations,
                kernel_size=config.signal_kernel_size, dropout=config.signal_dropout)
            n_par_b = sum(p.numel() for p in model_b.parameters())
            print(f"    [B included] inputs={inputs_b}  params={n_par_b:,}  "
                  f"train_windows={len(tr_ds)}")
            t0 = time.time()
            model_b = train_signal_model(
                model_b, tr_ld, va_ld, device=device, lr=config.lr,
                epochs=config.epochs, patience=config.patience,
                use_adversarial=getattr(config, 'use_adversarial_training', False),
                num_classes=config.classifier_num_classes,
                grl_lambda=getattr(config, 'grl_lambda', 0.1),
                adv_loss_weight=getattr(config, 'adv_loss_weight', 0.1))
            train_s = time.time() - t0
            torch.save({'model_state_dict': model_b.state_dict(),
                        'input_sensors': inputs_b, 'target_sensor': target,
                        'stats': stats, 'arm': 'target_included'},
                       str(Path(args.out_dir) /
                           f'model_included_stratified_{split_idx}_{target}.pth'))
            res_b = evaluate_arm(model_b, cache, val_ids, test_ids, inputs_b, target,
                                 stats, attack_info, config, device)
            res_b['diagnostics'] = arm_diagnostics(model_b, cache, test_ids, inputs_b,
                                                   target, stats, config, device)
            # degeneracy probe: zero the target's own input channel at inference
            probe = arm_diagnostics(model_b, cache, test_ids, inputs_b, target, stats,
                                    config, device, zero_input_sensor=target)
            res_b['diagnostics']['target_reliance_mse'] = probe['clean_mse']
            res_b['diagnostics']['target_reliance_ratio'] = (
                probe['clean_mse'] / max(res_b['diagnostics']['clean_mse'], 1e-12))
            res_b.update({'n_params': n_par_b, 'train_seconds': train_s,
                          'input_sensors': inputs_b})
            model_b.cpu()
            out['arms']['included'][target] = res_b
            d = res_b['diagnostics']
            print(f"    [B included] clean_mse={d['clean_mse']:.5f} "
                  f"corr={d['pred_corr']:.4f} "
                  f"reliance_ratio={d['target_reliance_ratio']:.1f}x "
                  f"train={train_s/60:.1f}min")

        # ---- per-sensor summary line ----
        if run_excluded and run_included:
            for atk in ATTACK_ORDER:
                a = out['arms']['excluded'][target]['detection'].get(atk)
                b = out['arms']['included'][target]['detection'].get(atk)
                if a and b:
                    print(f"      {atk:18s} TypeII  A(excl)={a['type_II_error']:.3f}"
                          f"   B(incl)={b['type_II_error']:.3f}")

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    tag = '_smoke' if args.smoke else ''
    save_json(out, str(Path(args.out_dir) / f'ablation_stratified_{split_idx}{tag}.json'))
    print(f"\n✔ ablation split {split_idx} complete")


# ----------------------------------------------------------------------------
# Aggregation + cross-check against the paper's saved summaries
# ----------------------------------------------------------------------------

def aggregate(args, config):
    out_dir = Path(args.out_dir)
    blobs = []
    for p in sorted(out_dir.glob('ablation_stratified_[0-9].json')):
        blobs.append(json.load(open(p)))
    if not blobs:
        raise SystemExit(f'No ablation results in {out_dir}')
    print(f'Aggregating {len(blobs)} splits')

    agg = {'n_splits': len(blobs), 'arms': {}, 'crosscheck_vs_paper': {}}
    for arm in ('excluded', 'included'):
        agg['arms'][arm] = {'by_attack': {}, 'by_sensor': {}, 'overall': {}}
        t1_all, auc_all = [], []
        for atk in ATTACK_ORDER:
            vals = [b['arms'][arm][s]['detection'][atk]['type_II_error']
                    for b in blobs for s in config.sensor_order
                    if atk in b['arms'][arm].get(s, {}).get('detection', {})]
            aucs = [b['arms'][arm][s]['detection'][atk]['auroc']
                    for b in blobs for s in config.sensor_order
                    if atk in b['arms'][arm].get(s, {}).get('detection', {})]
            agg['arms'][arm]['by_attack'][atk] = {
                'type_II_mean': float(np.mean(vals)), 'type_II_std': float(np.std(vals)),
                'auroc_mean': float(np.mean(aucs))}
            auc_all.extend(aucs)
        for s in config.sensor_order:
            v = [b['arms'][arm][s]['detection'][a]['type_II_error']
                 for b in blobs for a in ATTACK_ORDER
                 if a in b['arms'][arm].get(s, {}).get('detection', {})]
            rs = [b['arms'][arm][s]['detection']['replay_same']['type_II_error']
                  for b in blobs]
            t1 = [b['arms'][arm][s]['detection'][a]['type_I_error']
                  for b in blobs for a in ATTACK_ORDER
                  if a in b['arms'][arm].get(s, {}).get('detection', {})]
            t1_all.extend(t1)
            agg['arms'][arm]['by_sensor'][s] = {
                'type_II_mean': float(np.mean(v)),
                'replay_same_mean': float(np.mean(rs)),
                'replay_same_std': float(np.std(rs)),
                'type_I_mean': float(np.mean(t1)),
                'clean_mse_mean': float(np.mean(
                    [b['arms'][arm][s]['diagnostics']['clean_mse'] for b in blobs])),
                'pred_corr_mean': float(np.mean(
                    [b['arms'][arm][s]['diagnostics']['pred_corr'] for b in blobs])),
            }
            if arm == 'included':
                agg['arms'][arm]['by_sensor'][s]['target_reliance_ratio_mean'] = \
                    float(np.mean([b['arms'][arm][s]['diagnostics']
                                   ['target_reliance_ratio'] for b in blobs]))
        agg['arms'][arm]['overall'] = {
            'type_I_mean': float(np.mean(t1_all)),
            'auroc_mean': float(np.mean(auc_all)),
            'train_seconds_mean': float(np.mean(
                [b['arms'][arm][s]['train_seconds'] for b in blobs
                 for s in config.sensor_order
                 if b['arms'][arm][s].get('train_seconds') is not None] or [float('nan')])),
            'attack_infer_seconds_mean': float(np.mean(
                [b['arms'][arm][s]['attack_infer_seconds'] for b in blobs
                 for s in config.sensor_order])),
        }

    # cross-check recomputed Arm A against the paper's saved detection results
    devs = []
    for b in blobs:
        i = b['split_idx']
        pth = Path(args.results_dir) / f'summary_stratified_{i}.json'
        if not pth.exists():
            continue
        paper = json.load(open(pth))['detection_results']
        for s in config.sensor_order:
            for atk in ATTACK_ORDER:
                if atk in b['arms']['excluded'].get(s, {}).get('detection', {}):
                    mine = b['arms']['excluded'][s]['detection'][atk]['type_II_error']
                    theirs = paper[s][atk]['run']['type_II_error']
                    devs.append(abs(mine - theirs))
    agg['crosscheck_vs_paper'] = {
        'n_compared': len(devs),
        'max_abs_type_II_deviation': float(np.max(devs)) if devs else None,
        'mean_abs_type_II_deviation': float(np.mean(devs)) if devs else None,
    }
    save_json(agg, str(out_dir / 'ablation_average.json'))
    print(json.dumps(agg['crosscheck_vs_paper'], indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split-idx', type=int, default=0)
    ap.add_argument('--arms', default='both', choices=['both', 'excluded', 'included'])
    ap.add_argument('--cache', default=str(PKG_ROOT / 'data' / 'runs_cache_1030_2025.pkl'))
    ap.add_argument('--results-dir', default=str(PKG_ROOT / 'results' / 'single_sensor'))
    ap.add_argument('--model-dir', default=str(PKG_ROOT / 'models' / 'single_sensor'))
    ap.add_argument('--out-dir', default=str(PKG_ROOT / 'results' / 'ablation'))
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--aggregate', action='store_true')
    args = ap.parse_args()
    config = ExperimentConfig()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate(args, config)
    else:
        run_split(config, args, args.split_idx)


if __name__ == '__main__':
    main()
