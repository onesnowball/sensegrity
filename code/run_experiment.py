"""
Main experiment orchestrator.

Decision rule: unified two-stage percentile (v1) for all sensors.
  Stage 1 — window_tau: p99 of pooled clean-val window residuals
  Stage 2 — run_tau:    p95 of per-run fraction-of-windows exceeding window_tau
  Flag a run if fraction_of_windows_exceeding_window_tau > run_tau

FIX 1 — spec_inputs propagated to recovery_experiment and run_partial_attack_study.
  Both functions previously re-derived input_sensors from config.sensor_order, which
  can produce a different channel permutation than the one used at training time
  (e.g. AE trained on ["LVDT","Mic","Power"] but called with ["LVDT","Power","Mic"]).
  Wrong channel order → garbage residuals → TypeI=1.0 / TypeII=0.0.

FIX 2 — Domain-adaptive sensor stats for holdout splits.
  For tool_holdout and surface_holdout the test distribution is genuinely different.
  stats are now a blend of train (80%) and test (20%) per-sensor mean/std so that
  normalisation is not purely anchored to the training conditions.

FIX 3 — Threshold recalibration on a held-out portion of the test group (C_calib)
  for holdout splits, with evaluation on the remainder (C_eval).
"""

import os
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

from config import ExperimentConfig, split_seed, train_seed, classifier_seed
from data import (
    load_cache, save_split_indices, estimate_sensor_stats,
    split_stratified, split_tool_holdout, split_surface_holdout,
    load_split_indices,
)
from classifier import train_classifier, compute_accuracy, train_all_fallback_classifiers
from models import SignalReconstructor, SignalDataset, train_signal_model
from detection import (
    compute_scores_clean, select_threshold, bootstrap_threshold_ci,
    compute_window_metrics, compute_run_residuals, compute_run_metrics_score,
)
from evaluate import compute_scores_attacked, compute_run_residuals_attacked
from attack_screening import (
    screen_attacks, save_canonical_intensities,
    load_canonical_intensities, build_attack_info, aggregate_screening_results,
)
from reconstruction import recovery_experiment
from partial_attacks import run_partial_attack_study
from export_results import write_experiment_excel
from figures import generate_all_figures
from utils import set_seed, save_json


# ============================================================================
# Directory setup
# ============================================================================

def create_directories(config: ExperimentConfig):
    for d in [
        config.model_dir, config.results_dir, config.figures_dir,
        f"{config.results_dir}/splits",
        f"{config.results_dir}/classifiers",
        f"{config.results_dir}/screening",
        f"{config.results_dir}/detection",
        f"{config.results_dir}/reconstruction",
        f"{config.results_dir}/partial_attacks",
        f"{config.results_dir}/excel",
    ]:
        Path(d).mkdir(parents=True, exist_ok=True)


# ============================================================================
# Classifier training
# ============================================================================

def train_or_load_classifier(config, cache, train_ids, val_ids, split_idx):
    clf_path = (f"{config.results_dir}/classifiers/"
                f"classifier_stratified_{split_idx}.pth")

    if os.path.exists(clf_path):
        print(f"  Loading existing classifier (split {split_idx})...")
        from classifier import DWTClassifier
        ckpt = torch.load(clf_path, map_location='cpu', weights_only=False)
        clf  = DWTClassifier(in_dim=config.classifier_in_dim,
                             num_classes=config.classifier_num_classes)
        clf.load_state_dict(ckpt['model_state_dict'])
        clf     = clf.to(config.device)
        scaler  = ckpt['scaler']
        val_acc = ckpt.get('val_acc', 0.0)
    else:
        print(f"  Training classifier (split {split_idx})...")
        set_seed(classifier_seed(config.base_seed, split_idx))
        clf, scaler = train_classifier(
            cache, train_ids, val_ids,
            sensor_order=config.sensor_order,
            in_dim=config.classifier_in_dim,
            num_classes=config.classifier_num_classes,
            batch_size=config.classifier_batch_size,
            lr=config.classifier_lr,
            epochs=config.classifier_epochs,
            patience=config.classifier_patience,
            device=config.device,
            wavelet=config.wavelet,
            dwt_level=config.dwt_level,
        )
        val_acc = compute_accuracy(
            cache, val_ids, clf, scaler,
            config.sensor_order, config.wavelet, config.dwt_level, config.device)
        torch.save({'model_state_dict': clf.state_dict(),
                    'scaler': scaler, 'val_acc': val_acc}, clf_path)
        print(f"  Classifier val acc: {val_acc:.1%}")

    # train_all_fallback_classifiers handles its own load-or-train logic
    fallbacks = train_all_fallback_classifiers(
        cache             = cache,
        train_ids         = train_ids,
        val_ids           = val_ids,
        full_sensor_order = config.sensor_order,
        results_dir       = config.results_dir,
        num_classes       = config.classifier_num_classes,
        batch_size        = config.classifier_batch_size,
        lr                = config.classifier_lr,
        epochs            = config.classifier_epochs,
        patience          = config.classifier_patience,
        device            = config.device,
        wavelet           = config.wavelet,
        dwt_level         = config.dwt_level,
        split_idx         = split_idx,
    )

    return clf, scaler, fallbacks, val_acc


# ============================================================================
# Screening
# ============================================================================

def run_or_load_screening(config, cache, train_ids=None, val_ids=None):
    """
    Run (or reload) canonical attack calibration using dedicated stratified
    screening splits that are separate from the main evaluation splits.
    """
    seed = config.screening_cache_seed
    canonical = load_canonical_intensities(config.results_dir, seed=seed)
    if canonical is None:
        print("  Running aggregated attack calibration on dedicated stratified splits...")
        per_split_results = []
        split_records = []
        for screening_idx in config.screening_split_indices:
            screening_seed = split_seed(config.base_seed, "stratified", screening_idx)
            split_path = f"{config.results_dir}/splits/screening_stratified_{screening_idx}.pkl"
            if os.path.exists(split_path):
                split_blob = load_split_indices(split_path)
                train_ids = split_blob['train_ids']
                val_ids = split_blob['val_ids']
                test_ids = split_blob['test_ids']
            else:
                train_ids, val_ids, test_ids = split_stratified(
                    cache, train_frac=config.train_frac, val_frac=config.val_frac, seed=screening_seed)
                save_split_indices(split_path, train_ids, val_ids, test_ids,
                                   metadata={'split_mode': 'screening_stratified', 'split_idx': screening_idx})
            clf_model, clf_scaler, _, _ = train_or_load_classifier(
                config, cache, train_ids, val_ids, split_idx=screening_idx)
            split_result = screen_attacks(
                cache=cache, train_ids=train_ids,
                classifier_model=clf_model, classifier_scaler=clf_scaler,
                sensor_order=config.sensor_order, config=config)
            per_split_results.append(split_result)
            split_records.append({
                'screening_split_idx': screening_idx,
                'seed': screening_seed,
                'n_train': len(train_ids),
                'n_val': len(val_ids),
                'n_test': len(test_ids),
            })
        canonical = aggregate_screening_results(per_split_results)
        canonical['_meta'] = {
            'screening_split_indices': list(config.screening_split_indices),
            'split_records': split_records,
            'target_drop': config.attack_target_drop,
            'target_tolerance': config.attack_target_tolerance,
        }
        save_canonical_intensities(canonical, config.results_dir, seed=seed)
    else:
        print(f"  Loaded existing canonical intensities (seed={seed}).")
    return build_attack_info(canonical, config.sensor_order, config), canonical


# ============================================================================
# Per-sensor detector calibration (v1 only)
# ============================================================================

def calibrate_detector(sensor, model, cache, train_ids, val_ids,
                       input_sensors, stats, config, attack_info,
                       extra_clean_ids=None):
    """
    Calibrate the two-stage percentile detector for one sensor.

    Returns a detector_state dict with keys:
        method, threshold, run_threshold, threshold_stats
    where run_threshold = {'window_tau': X, 'run_tau': Y}.

    extra_clean_ids: additional run IDs (e.g. clean test runs for holdout splits)
                     whose residuals are included in the calibration pool.
    """
    model.to(config.device)

    calib_ids = list(val_ids)
    if extra_clean_ids:
        calib_ids = calib_ids + list(extra_clean_ids)

    val_clean = compute_run_residuals(
        model, cache, calib_ids, input_sensors, sensor,
        stats, config.window_size, config.stride, config.device)

    attacked_val = {}
    for atk, a_info in attack_info.get(sensor, {}).items():
        params = {'type': atk, 'intensity': a_info.get('intensity')}
        if 'replay' in atk:
            params['seed'] = config.replay_seed_offset
        try:
            per = compute_run_residuals_attacked(
                model, cache, val_ids, input_sensors, sensor,
                stats, params, config.window_size, config.stride,
                config.device, config.sensor_order,
                wavelet=config.wavelet, dwt_level=config.dwt_level)
            for rid, r in per.items():
                attacked_val[(atk, rid)] = r
        except Exception:
            pass

    threshold, fit = select_threshold(val_clean, attacked_val,
                                      fpr=config.threshold_fpr)
    run_threshold  = {'window_tau': fit['window_tau'], 'run_tau': fit['run_tau']}

    if config.bootstrap_ci:
        ci     = bootstrap_threshold_ci(
            val_clean, attacked_val,
            fpr=config.threshold_fpr, n_bootstrap=config.bootstrap_n_samples,
            random_state=config.bootstrap_random_state)
        tstats = {**ci, **fit}
        print(f"    WindowTau={fit['window_tau']:.6f}  "
              f"RunTau={fit['run_tau']:.4f}  "
              f"95% CI=[{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}]  "
              f"n_clean={fit.get('n_clean_val')}"
              + (f"  (+{len(extra_clean_ids)} test runs)" if extra_clean_ids else ""))
    else:
        tstats = fit
        print(f"    WindowTau={fit['window_tau']:.6f}  "
              f"RunTau={fit['run_tau']:.4f}  n_clean={fit.get('n_clean_val')}"
              + (f"  (+{len(extra_clean_ids)} test runs)" if extra_clean_ids else ""))

    return {'method': 'v1', 'threshold': threshold,
            'run_threshold': run_threshold, 'threshold_stats': tstats}


# ============================================================================
# Per-attack detection evaluation
# ============================================================================

def evaluate_attack_detection(sensor, ds, attack_name, attack_params,
                               model, cache, test_ids, input_sensors, stats,
                               clean_scores, clean_run_residuals, config,
                               precomputed_atk_scores=None,
                               precomputed_atk_residuals=None):
    """Evaluate one attack on one sensor using v1 decision rule."""
    if precomputed_atk_scores is not None:
        atk_scores = precomputed_atk_scores
    else:
        atk_scores = compute_scores_attacked(
            model, cache, test_ids, input_sensors, sensor,
            stats, attack_params, config.window_size, config.stride,
            config.device, config.sensor_order,
            wavelet=config.wavelet, dwt_level=config.dwt_level)
    window_metrics = compute_window_metrics(
        clean_scores, atk_scores, ds['threshold'])

    if precomputed_atk_residuals is not None:
        atk_residuals = precomputed_atk_residuals
    else:
        atk_residuals = compute_run_residuals_attacked(
            model, cache, test_ids, input_sensors, sensor,
            stats, attack_params, config.window_size, config.stride,
            config.device, config.sensor_order,
            wavelet=config.wavelet, dwt_level=config.dwt_level)
    run_metrics = compute_run_metrics_score(
        clean_run_residuals, atk_residuals, ds['run_threshold'])

    return {'window': window_metrics, 'run': run_metrics, 'detector_method': 'v1'}


# ============================================================================
# Main experiment
# ============================================================================

def run_experiment(
    config, cache, attack_info, split_mode, split_idx, all_summaries,
    classifier_model=None, classifier_scaler=None,
    fallback_classifiers=None, classifier_val_acc=0.0,
    canonical_intensities=None,
):
    print("\n" + "="*80)
    print(f"EXPERIMENT: {split_mode.upper()} — Split {split_idx}  [device={config.device}]")
    print("="*80 + "\n")

    # ---- 1. Data split ----
    print("[1/6] Creating data split...")
    seed = split_seed(config.base_seed, split_mode, split_idx)
    set_seed(seed)

    if split_mode == "stratified":
        train_ids, val_ids, test_ids = split_stratified(
            cache, train_frac=config.train_frac, val_frac=config.val_frac, seed=seed)
        split_metadata = {"mode": "stratified", "split_idx": split_idx}
    elif split_mode == "tool_holdout":
        train_tools, test_tools = config.tool_holdout_configs[split_idx]
        train_ids, val_ids, test_ids = split_tool_holdout(
            cache, train_tools=train_tools, test_tools=test_tools,
            within_train_frac=config.holdout_within_train_frac,
            within_val_frac=config.holdout_within_val_frac, seed=seed)
        split_metadata = {"mode": "tool_holdout",
                          "train_tools": train_tools, "test_tools": test_tools}
    elif split_mode == "surface_holdout":
        train_surfaces, test_surfaces = config.surface_holdout_configs[split_idx]
        train_ids, val_ids, test_ids = split_surface_holdout(
            cache, train_surfaces=train_surfaces, test_surfaces=test_surfaces,
            within_train_frac=config.holdout_within_train_frac,
            within_val_frac=config.holdout_within_val_frac, seed=seed)
        split_metadata = {"mode": "surface_holdout",
                          "train_surfaces": train_surfaces, "test_surfaces": test_surfaces}
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    save_split_indices(
        f"{config.results_dir}/splits/split_{split_mode}_{split_idx}.pkl",
        train_ids, val_ids, test_ids, split_metadata)
    print(f"  train={len(train_ids)}  val={len(val_ids)}  test={len(test_ids)}")

    # ---- FIX 3: Split test group into C_calib and C_eval for holdout splits ----
    if split_mode in ("tool_holdout", "surface_holdout") and len(test_ids) > 0:
        calib_frac  = getattr(config, 'holdout_calib_frac', 0.30)
        rng_split   = np.random.default_rng(seed + 99991)
        test_arr    = np.array(test_ids)
        rng_split.shuffle(test_arr)
        n_calib     = max(1, int(len(test_arr) * calib_frac))
        calib_ids   = test_arr[:n_calib].tolist()
        eval_ids    = test_arr[n_calib:].tolist()
        print(f"  Holdout test split: C_calib={len(calib_ids)}  C_eval={len(eval_ids)}  "
              f"(calib_frac={calib_frac:.0%})")
    else:
        calib_ids = None
        eval_ids  = test_ids

    # ---- FIX 2: Domain-adaptive sensor normalisation for holdout splits ----
    if split_mode in ("tool_holdout", "surface_holdout") and calib_ids:
        train_stats = estimate_sensor_stats(cache, train_ids, config.sensor_order)
        calib_stats = estimate_sensor_stats(cache, calib_ids, config.sensor_order)
        alpha = getattr(config, 'holdout_stats_blend_alpha', 0.2)
        stats = {
            s: (
                (1.0 - alpha) * train_stats[s][0] + alpha * calib_stats[s][0],
                (1.0 - alpha) * train_stats[s][1] + alpha * calib_stats[s][1],
            )
            for s in config.sensor_order
        }
        print(f"  Stats: blended train({1-alpha:.0%}) + C_calib({alpha:.0%}) "
              f"[holdout domain adaptation]")
    else:
        stats = estimate_sensor_stats(cache, train_ids, config.sensor_order)

    baseline_acc = 0.0
    if split_mode == "stratified" and classifier_model is not None:
        baseline_acc = compute_accuracy(
            cache, test_ids, classifier_model, classifier_scaler,
            config.sensor_order, config.wavelet, config.dwt_level, config.device)
        print(f"  Classifier on test (clean): {baseline_acc:.1%}")

    # ---- 2. Train reconstructors + calibrate detectors ----
    print(f"\n[2/6] Training reconstructors and calibrating detectors...")
    models          = {}
    detector_states = {}
    run_thresholds  = {}
    thresholds      = {}
    threshold_stats = {}

    # spec_inputs: training-time channel order, sensor → [input sensors]
    spec_inputs = {spec["target"]: spec["inputs"] for spec in config.model_specs}

    extra_calib_ids = calib_ids  # None for stratified
    if extra_calib_ids:
        print(f"  Threshold recalibration: val + {len(extra_calib_ids)} C_calib runs  "
              f"[evaluation will use {len(eval_ids)} C_eval runs]")

    for spec in config.model_specs:
        target_sensor = spec["target"]
        input_sensors = spec["inputs"]

        print(f"\n  [{target_sensor}]  detector=V1  input_sensors={input_sensors}")
        set_seed(train_seed(config.base_seed, split_mode, split_idx, target_sensor))

        train_ds = SignalDataset(cache, train_ids, input_sensors, target_sensor,
                                 stats, config.window_size, config.stride)
        val_ds   = SignalDataset(cache, val_ids, input_sensors, target_sensor,
                                 stats, config.window_size, config.stride)

        if len(train_ds) == 0 or len(val_ds) == 0:
            print(f"    WARNING: empty dataset — skipping {target_sensor}")
            continue

        train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                                  shuffle=True,  num_workers=0, pin_memory=True)
        val_loader   = DataLoader(val_ds,   batch_size=config.batch_size,
                                  shuffle=False, num_workers=0, pin_memory=True)
        print(f"    Train windows={len(train_ds)}  Val windows={len(val_ds)}")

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
            use_adversarial = getattr(config, 'use_adversarial_training', False),
            num_classes     = config.classifier_num_classes,
            grl_lambda      = getattr(config, 'grl_lambda', 0.1),
            adv_loss_weight = getattr(config, 'adv_loss_weight', 0.1),
        )
        torch.save({'model_state_dict': model.state_dict(),
                    'input_sensors': input_sensors,
                    'target_sensor': target_sensor,
                    'stats': stats},
                   f"{config.model_dir}/model_{split_mode}_{split_idx}_{target_sensor}.pth")
        model.cpu()
        models[target_sensor] = model

        model.to(config.device)
        ds = calibrate_detector(
            sensor        = target_sensor,
            model         = model,
            cache         = cache,
            train_ids     = train_ids,
            val_ids       = val_ids,
            input_sensors = input_sensors,
            stats         = stats,
            config        = config,
            attack_info   = attack_info,
            extra_clean_ids = extra_calib_ids,
        )
        detector_states[target_sensor] = ds
        run_thresholds[target_sensor]  = ds['run_threshold']
        thresholds[target_sensor]      = ds.get('threshold', 0.0)
        threshold_stats[target_sensor] = ds['threshold_stats']
        model.cpu()

    # ---- 3. Detection evaluation ----
    print(f"\n[3/6] Evaluating detection...")
    detection_results = {}

    for target_sensor in config.sensor_order:
        if target_sensor not in models:
            continue
        ds            = detector_states[target_sensor]
        model         = models[target_sensor].to(config.device)
        input_sensors = spec_inputs.get(target_sensor,
                            [s for s in config.sensor_order if s != target_sensor])
        sensor_attacks = attack_info.get(target_sensor, {})

        print(f"\n  [{target_sensor}]  (V1)")
        detection_results[target_sensor] = {}

        clean_scores = compute_scores_clean(
            model, cache, eval_ids, input_sensors, target_sensor,
            stats, config.window_size, config.stride, config.device)
        clean_residuals = compute_run_residuals(
            model, cache, eval_ids, input_sensors, target_sensor,
            stats, config.window_size, config.stride, config.device)

        clean_clf_acc = compute_accuracy(
            cache, eval_ids, classifier_model, classifier_scaler,
            config.sensor_order, config.wavelet, config.dwt_level, config.device
        ) if classifier_model is not None else None

        for attack_name, a_info in sensor_attacks.items():
            severity  = a_info.get('severity', 'classifier-ineffective')
            intensity = a_info.get('intensity')
            params    = {'type': attack_name, 'intensity': intensity}
            if 'replay' in attack_name:
                params['seed'] = config.replay_seed_offset

            metrics = evaluate_attack_detection(
                sensor=target_sensor, ds=ds,
                attack_name=attack_name, attack_params=params,
                model=model, cache=cache, test_ids=eval_ids,
                input_sensors=input_sensors, stats=stats,
                clean_scores=clean_scores,
                clean_run_residuals=clean_residuals,
                config=config)

            # Classifier accuracy under this full attack
            attacked_clf_acc = None
            clf_acc_drop     = None
            if classifier_model is not None and split_mode == "stratified":
                try:
                    from reconstruction import apply_attack_to_cache
                    attacked_cache_tmp = apply_attack_to_cache(
                        cache, eval_ids, attack_name, target_sensor, a_info, config)
                    attacked_clf_acc = compute_accuracy(
                        attacked_cache_tmp, eval_ids, classifier_model, classifier_scaler,
                        config.sensor_order, config.wavelet, config.dwt_level, config.device)
                    clf_acc_drop = (clean_clf_acc - attacked_clf_acc
                                    if clean_clf_acc is not None else None)
                except Exception as exc:
                    print(f"      WARNING: clf acc under {attack_name} failed — {exc}")

            enriched_a_info = {
                **a_info,
                'clean_clf_acc':    clean_clf_acc,
                'attacked_clf_acc': attacked_clf_acc,
                'clf_acc_drop':     clf_acc_drop,
            }
            detection_results[target_sensor][attack_name] = {
                **metrics, 'attack_info': enriched_a_info}
            det_rate = 1.0 - metrics['run']['type_II_error']
            print(f"    {attack_name:22s}: [{severity:22s}]  "
                  f"Win AUROC={metrics['window']['auroc']:.3f}  "
                  f"Run AUROC={metrics['run']['auroc']:.3f}  "
                  f"TypeI={metrics['run']['type_I_error']:.3f}  "
                  f"TypeII={metrics['run']['type_II_error']:.3f}  "
                  f"DetRate={det_rate:.3f}"
                  + (f"  ClfAcc={attacked_clf_acc:.3f}(drop={clf_acc_drop:+.3f})"
                     if attacked_clf_acc is not None else ""))

        model.cpu()

    save_json(detection_results,
              f"{config.results_dir}/detection/detection_{split_mode}_{split_idx}.json")

    # ---- 4. Recovery experiment ----
    reconstruction_results = {}
    if split_mode == "stratified":
        print(f"\n[4/6] Recovery experiment...")
        for s in config.sensor_order:
            if s in models: models[s].to(config.device)
        reconstruction_results = recovery_experiment(
            cache=cache, test_ids=test_ids,
            classifier_model=classifier_model,
            classifier_scaler=classifier_scaler,
            fallback_classifiers=fallback_classifiers,
            reconstructor_models={s: m for s, m in models.items()},
            stats=stats, attack_info=attack_info,
            detector_states=detector_states,
            spec_inputs=spec_inputs,
            config=config)
        for s in config.sensor_order:
            if s in models: models[s].cpu()
        save_json(reconstruction_results,
                  f"{config.results_dir}/reconstruction/"
                  f"reconstruction_{split_mode}_{split_idx}.json")
    else:
        print(f"\n[4/6] Recovery experiment — skipped (stratified only)")

    # ---- 5. Partial attack study ----
    partial_attack_results = {}
    if split_mode == "stratified":
        print(f"\n[5/6] Partial attack study...")
        for s in config.sensor_order:
            if s in models: models[s].to(config.device)
        partial_attack_results = run_partial_attack_study(
            cache=cache, test_ids=test_ids,
            classifier_model=classifier_model,
            classifier_scaler=classifier_scaler,
            fallback_classifiers=fallback_classifiers,
            reconstructor_models={s: m for s, m in models.items()},
            stats=stats, attack_info=attack_info,
            detector_states=detector_states,
            spec_inputs=spec_inputs,
            config=config)
        save_json(partial_attack_results,
                  f"{config.results_dir}/partial_attacks/"
                  f"partial_{split_mode}_{split_idx}.json")
        for s in config.sensor_order:
            if s in models: models[s].cpu()
    else:
        print(f"\n[5/6] Partial attack study — skipped (stratified only)")

    # ---- 6. Summary + export ----
    print(f"\n[6/6] Building summary and exporting...")

    ds_json = {s: {k: v for k, v in ds.items()
                   if k not in ('calibrator',)}
               for s, ds in detector_states.items()}

    summary = {
        'split_mode':             split_mode,
        'split_idx':              split_idx,
        'split_metadata':         split_metadata,
        'num_train':              len(train_ids),
        'num_val':                len(val_ids),
        'num_test':               len(test_ids),
        'num_calib':              len(calib_ids) if calib_ids else 0,
        'num_eval':               len(eval_ids),
        'classifier_val_acc':     classifier_val_acc,
        'b_test_baseline_acc':    baseline_acc,
        'test_ids':               test_ids,
        'eval_ids':               eval_ids,
        'calib_ids':              calib_ids if calib_ids else [],
        'sensor_detector':        dict(config.sensor_detector),
        'thresholds':             thresholds,
        'run_thresholds':         run_thresholds,
        'threshold_stats':        threshold_stats,
        'detector_states':        ds_json,
        'detection_results':      detection_results,
        'reconstruction_results': reconstruction_results,
        'attack_info':            attack_info,
        'partial_attack_results': partial_attack_results,
    }

    save_json(summary, f"{config.results_dir}/summary_{split_mode}_{split_idx}.json")
    write_experiment_excel(summary,
                           f"{config.results_dir}/excel/results_{split_mode}_{split_idx}.xlsx")

    for s in config.sensor_order:
        if s in models: models[s].to(config.device)
    if getattr(config, 'generate_figures', False):
        try:
            generate_all_figures(
            summary=summary, all_summaries=all_summaries, cache=cache,
            models={s: m for s, m in models.items()}, stats=stats,
            config=config, figures_dir=config.figures_dir,
            split_mode=split_mode, split_idx=split_idx,
            canonical_intensities=canonical_intensities)
        except Exception as e:
            print(f"  WARNING: figures failed — {e}")
        finally:
            for s in config.sensor_order:
                if s in models: models[s].cpu()
    else:
        for s in config.sensor_order:
            if s in models: models[s].cpu()

    print(f"\n✔ {split_mode} split_idx={split_idx} complete")
    return summary
