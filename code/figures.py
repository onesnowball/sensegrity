"""
Figure generation for sensor attack detection experiments.

Publication-quality figures with clean, modern academic styling.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, List, Any, Optional


# ============================================================================
# Global style
# ============================================================================

SENSOR_COLORS = {
    'AE':    '#1565C0',
    'LVDT':  '#2E7D32',
    'Power': '#E65100',
    'Mic':   '#6A1B9A',
}

SEVERITY_COLORS = {
    'severe':                 '#B71C1C',
    'subtle':                 '#E65100',
    'classifier-ineffective': '#78909C',
}

ATTACK_LABELS = {
    'zero_out':          'Zero-Out',
    'replay_same':       'Replay (Same)',
    'replay_cross':      'Replay (Cross)',
    'scale_attenuation': 'Scale (Atten.)',
    'scale_gain':        'Scale (Gain)',
    'rotation':          'Rotation',
    'bias':              'Bias',
}

ATTACK_MARKERS = {
    'zero_out':          'o',
    'replay_same':       's',
    'replay_cross':      '^',
    'scale_attenuation': 'D',
    'scale_gain':        'd',
    'rotation':          'v',
    'bias':              'P',
}

AUROC_CMAP = LinearSegmentedColormap.from_list(
    'auroc', ['#B71C1C', '#FFEB3B', '#1B5E20'], N=256)

plt.rcParams.update({
    'font.family':        'DejaVu Sans',
    'font.size':          11,
    'axes.titlesize':     13,
    'axes.titleweight':   'bold',
    'axes.labelsize':     11,
    'axes.linewidth':     0.8,
    'axes.grid':          True,
    'axes.grid.axis':     'y',
    'axes.axisbelow':     True,
    'grid.color':         '#CFD8DC',
    'grid.linewidth':     0.5,
    'grid.alpha':         0.7,
    'xtick.labelsize':    9,
    'ytick.labelsize':    9,
    'legend.fontsize':    9,
    'legend.framealpha':  0.92,
    'legend.edgecolor':   '#CFD8DC',
    'figure.dpi':         150,
    'figure.facecolor':   'white',
    'savefig.dpi':        300,
    'savefig.facecolor':  'white',
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.facecolor':     '#FAFAFA',
})


def _save(fig, path_no_ext):
    os.makedirs(os.path.dirname(path_no_ext) or '.', exist_ok=True)
    fig.savefig(path_no_ext + '.png', bbox_inches='tight', dpi=300)
    fig.savefig(path_no_ext + '.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {path_no_ext}.png/pdf")

def _alabel(name): return ATTACK_LABELS.get(name, name)

def _sev(summary, sensor, attack):
    return (summary.get('attack_info', {}).get(sensor, {})
                   .get(attack, {}).get('severity', 'classifier-ineffective'))

def _ls(sev):
    return {'severe': '-', 'subtle': '--', 'classifier-ineffective': ':'}.get(sev, ':')

def _lw(sev):
    return {'severe': 2.2, 'subtle': 1.8, 'classifier-ineffective': 1.4}.get(sev, 1.4)

def _sensor_title(sensor, sensor_detector):
    return f"{sensor}  [{sensor_detector.get(sensor,'v1').upper()}]"

def _group_separators(ax, entries, key='sensor'):
    prev = None
    for i, e in enumerate(entries):
        if e[key] != prev and prev is not None:
            ax.axvline(i - 0.5, color='#B0BEC5', linewidth=0.9, linestyle='-', alpha=0.5, zorder=1)
        prev = e[key]

def _color_xticklabels(ax, entries):
    for tick, e in zip(ax.get_xticklabels(), entries):
        tick.set_color(SENSOR_COLORS.get(e['sensor'], '#212121'))


# ============================================================================
# Figure 1: AUROC Heatmap
# ============================================================================

def plot_auroc_heatmap(stratified_summaries, sensor_detector, output_path):
    sensor_order = ["AE", "LVDT", "Power", "Mic"]
    all_attacks = []
    for s in stratified_summaries:
        for sensor in s.get('detection_results', {}):
            for attack in s['detection_results'][sensor]:
                if attack not in all_attacks:
                    all_attacks.append(attack)
    if not all_attacks:
        print("  No detection results — skipping AUROC heatmap.")
        return

    auroc_mean = np.full((len(sensor_order), len(all_attacks)), np.nan)
    auroc_std  = np.full((len(sensor_order), len(all_attacks)), np.nan)

    for j, attack in enumerate(all_attacks):
        for i, sensor in enumerate(sensor_order):
            vals = [
                s['detection_results'][sensor][attack]['run']['auroc']
                for s in stratified_summaries
                if sensor in s.get('detection_results', {})
                and attack in s['detection_results'].get(sensor, {})
                and s['detection_results'][sensor][attack].get('run', {}).get('auroc') is not None
            ]
            if vals:
                auroc_mean[i, j] = np.mean(vals)
                auroc_std[i, j]  = np.std(vals)

    n_s, n_a = len(sensor_order), len(all_attacks)
    fig, ax = plt.subplots(figsize=(max(7, n_a * 1.3), max(3.5, n_s * 1.0)))
    im = ax.imshow(auroc_mean, vmin=0.5, vmax=1.0, cmap=AUROC_CMAP,
                   aspect='auto', interpolation='nearest')

    for i in range(n_s):
        for j in range(n_a):
            val, std = auroc_mean[i, j], auroc_std[i, j]
            if not np.isnan(val):
                tc = 'white' if val < 0.62 or val > 0.88 else '#212121'
                ax.text(j, i - 0.13, f"{val:.2f}", ha='center', va='center',
                        fontsize=10, color=tc, fontweight='bold')
                if not np.isnan(std) and std > 0:
                    ax.text(j, i + 0.22, f"±{std:.2f}", ha='center', va='center',
                            fontsize=7, color=tc, alpha=0.85)

    ax.set_xticks(range(n_a))
    ax.set_xticklabels([_alabel(a) for a in all_attacks], rotation=30, ha='right', fontsize=10)
    ax.set_yticks(range(n_s))
    ax.set_yticklabels([f"{s}\n({sensor_detector.get(s,'v1').upper()})"
                        for s in sensor_order], fontsize=10)
    ax.set_title("Run-Level Detection AUROC  —  Mean ± Std across Stratified Splits", pad=14)
    ax.set_xticks(np.arange(-0.5, n_a, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_s, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("AUROC", fontsize=10)
    fig.tight_layout()
    _save(fig, output_path)


# ============================================================================
# Figure 2: ROC Curves
# ============================================================================

def plot_roc_curves(stratified_summaries, cache, models, stats, config, output_path):
    from sklearn.metrics import roc_curve, roc_auc_score
    from detection import compute_window_residuals_signal, compute_run_fraction_scores
    from evaluate import compute_run_residuals_attacked

    sensor_order = config.sensor_order
    summary  = stratified_summaries[0]
    test_ids = summary.get('test_ids', [])
    n = len(sensor_order)

    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4), sharey=True)
    if n == 1: axes = [axes]

    for ax, sensor in zip(axes, sensor_order):
        model         = models.get(sensor)
        input_sensors = [s for s in sensor_order if s != sensor]
        ds_json       = summary.get('detector_states', {}).get(sensor, {})

        ax.plot([0,1],[0,1], '--', color='#90A4AE', linewidth=0.9, alpha=0.5, zorder=1)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("False Positive Rate", fontsize=10)
        ax.set_title(_sensor_title(sensor, config.sensor_detector), fontsize=11)
        if ax == axes[0]: ax.set_ylabel("True Positive Rate", fontsize=10)
        if model is None or not test_ids: continue

        try:
            rt = ds_json.get('run_threshold', {})
            window_tau = float(rt.get('window_tau', 0)) if isinstance(rt, dict) else 0.0
            clean_rr = {
                rid: compute_window_residuals_signal(
                    model, cache[rid]["raw"], input_sensors, sensor,
                    stats, config.window_size, config.stride, config.device)
                for rid in test_ids
            }
            clean_scores_roc = compute_run_fraction_scores(clean_rr, window_tau)
        except Exception:
            continue

        for attack, det in summary.get('detection_results', {}).get(sensor, {}).items():
            sev = det.get('attack_info', {}).get('severity', 'classifier-ineffective')
            intensity = det.get('attack_info', {}).get('intensity')
            params = {'type': attack, 'intensity': intensity}
            if 'replay' in attack: params['seed'] = config.replay_seed_offset
            try:
                atk_rr = compute_run_residuals_attacked(
                    model, cache, test_ids, input_sensors, sensor,
                    stats, params, config.window_size, config.stride,
                    config.device, sensor_order,
                    wavelet=config.wavelet, dwt_level=config.dwt_level)
                atk_scores_roc = compute_run_fraction_scores(atk_rr, window_tau)

                y_true  = [0]*len(clean_scores_roc) + [1]*len(atk_scores_roc)
                y_score = list(clean_scores_roc.values()) + list(atk_scores_roc.values())
                if len(set(y_true)) < 2: continue
                fpr_, tpr_, _ = roc_curve(y_true, y_score)
                auroc_ = roc_auc_score(y_true, y_score)
                ax.plot(fpr_, tpr_, linestyle=_ls(sev), color=SEVERITY_COLORS.get(sev, '#78909C'),
                        linewidth=_lw(sev), alpha=0.9, zorder=3,
                        label=f"{_alabel(attack)}  ({auroc_:.2f})")
            except Exception:
                pass

        ax.legend(fontsize=7.5, loc='lower right', framealpha=0.92,
                  handlelength=1.8, labelspacing=0.3)

    sev_handles = [
        mpatches.Patch(color=SEVERITY_COLORS['severe'], label='Severe'),
        mpatches.Patch(color=SEVERITY_COLORS['subtle'], label='Subtle'),
        mpatches.Patch(color=SEVERITY_COLORS['classifier-ineffective'], label='Classifier-Ineffective'),
    ]
    fig.legend(handles=sev_handles, loc='upper center', ncol=3, fontsize=8.5,
               framealpha=0.9, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle("Run-Level ROC Curves  (Actual Detector Scores)", y=1.06, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, output_path)


# ============================================================================
# Figure 3: Recovery Bars
# ============================================================================

def plot_recovery_bars(stratified_summaries, output_path):
    sensor_order = ["AE", "LVDT", "Power", "Mic"]
    groups = []
    first_s = stratified_summaries[0]

    for sensor in sensor_order:
        for attack in first_s.get('detection_results', {}).get(sensor, {}):
            vals = {'clean': [], 'attacked': [], 'gated': []}
            for s in stratified_summaries:
                ai  = (s.get('detection_results', {}).get(sensor, {})
                        .get(attack, {}).get('attack_info', {}))
                rec = s.get('reconstruction_results', {}).get(sensor, {}).get(attack, {})
                if ai.get('clean_clf_acc')    is not None: vals['clean'].append(ai['clean_clf_acc'])
                if ai.get('attacked_clf_acc') is not None: vals['attacked'].append(ai['attacked_clf_acc'])
                if rec and rec.get('gated_acc') is not None: vals['gated'].append(rec['gated_acc'])
            if any(vals[k] for k in vals):
                groups.append({
                    'sensor':   sensor,
                    'attack':   attack,
                    'label':    f"{sensor}\n{_alabel(attack)}",
                    'clean':    float(np.mean(vals['clean']))    if vals['clean']    else None,
                    'attacked': float(np.mean(vals['attacked'])) if vals['attacked'] else None,
                    'gated':    float(np.mean(vals['gated']))    if vals['gated']    else None,
                })

    if not groups:
        print("  No recovery data — skipping recovery bars.")
        return

    sensors_present = [s for s in sensor_order if any(g['sensor'] == s for g in groups)]
    n_sensors = len(sensors_present)
    fig, axes = plt.subplots(1, n_sensors, figsize=(max(10, n_sensors * 3.5), 5.2), sharey=True)
    if n_sensors == 1: axes = [axes]

    bar_w  = 0.22
    colors = {'clean': '#388E3C', 'attacked': '#C62828', 'gated': '#1565C0'}
    labels = {'clean': 'Clean (no attack)', 'attacked': 'Attacked (no defense)',
              'gated': 'Gated (detection+fallback)'}

    for ax, sensor in zip(axes, sensors_present):
        sg = [g for g in groups if g['sensor'] == sensor]
        x  = np.arange(len(sg))
        for ki, key in enumerate(['clean', 'attacked', 'gated']):
            vals = [g[key] if g[key] is not None else 0.0 for g in sg]
            bars = ax.bar(x + (ki-1)*bar_w, vals, bar_w, label=labels[key],
                          color=colors[key], alpha=0.88, zorder=3,
                          edgecolor='white', linewidth=0.5)
            for bar, v in zip(bars, vals):
                if v > 0.02:
                    ax.text(bar.get_x() + bar.get_width()/2., v + 0.01,
                            f'{v:.0%}', ha='center', va='bottom',
                            fontsize=7, color=colors[key], fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([_alabel(g['attack']) for g in sg], rotation=25, ha='right', fontsize=8.5)
        ax.set_ylim(0, 1.13)
        ax.set_title(sensor, fontsize=12, fontweight='bold')
        ax.axhline(1.0, color='#90A4AE', linewidth=0.8, linestyle='--', alpha=0.5)
        if ax == axes[0]: ax.set_ylabel("Classification Accuracy", fontsize=10)
        ax.tick_params(axis='x', length=0)

    handles = [mpatches.Patch(color=colors[k], label=labels[k])
               for k in ['clean', 'attacked', 'gated']]
    fig.legend(handles=handles, loc='upper center', ncol=3,
               fontsize=9, framealpha=0.92, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Recovery Experiment: Classification Accuracy Under Attack",
                 y=1.07, fontsize=13)
    fig.tight_layout()
    _save(fig, output_path)


# ============================================================================
# Figure 4: Partial Attack Curves
# ============================================================================

def plot_partial_attack_curves(stratified_summaries, output_path):
    sensor_order = ["AE", "LVDT", "Power", "Mic"]
    n = len(sensor_order)
    fig = plt.figure(figsize=(4.2 * n, 7.5))
    gs  = gridspec.GridSpec(2, n, hspace=0.10, wspace=0.28)

    for col, sensor in enumerate(sensor_order):
        ax_acc = fig.add_subplot(gs[0, col])
        ax_det = fig.add_subplot(gs[1, col], sharex=ax_acc)

        all_attacks_fracs = {}
        method = None
        for s in stratified_summaries:
            method = s.get('sensor_detector', {}).get(sensor, 'v1')
            for attack, fracs in s.get('partial_attack_results', {}).get(sensor, {}).items():
                if attack not in all_attacks_fracs:
                    all_attacks_fracs[attack] = {}
                for frac_key, info in fracs.items():
                    fk = float(frac_key)
                    all_attacks_fracs[attack].setdefault(fk, {'drop': [], 'det': []})
                    all_attacks_fracs[attack][fk]['drop'].append(
                        info.get('mean_accuracy_drop', info.get('accuracy_drop', 0)) or 0)
                    all_attacks_fracs[attack][fk]['det'].append(
                        info.get('mean_detection_rate', info.get('detection_rate', 0)) or 0)

        ax_acc.set_title(f"{sensor}  [{(method or 'v1').upper()}]",
                         fontsize=11, fontweight='bold')
        ax_det.set_xlabel("Corrupt Fraction", fontsize=9)
        plt.setp(ax_acc.get_xticklabels(), visible=False)
        if col == 0:
            ax_acc.set_ylabel("Accuracy Drop", fontsize=10)
            ax_det.set_ylabel("Detection Rate", fontsize=10)

        for attack, frac_data in all_attacks_fracs.items():
            fracs_sorted = sorted(frac_data.keys())
            drops = [np.mean(frac_data[f]['drop']) for f in fracs_sorted]
            dets  = [np.mean(frac_data[f]['det'])  for f in fracs_sorted]
            sev   = _sev(stratified_summaries[0], sensor, attack)
            color  = SEVERITY_COLORS.get(sev, '#78909C')
            marker = ATTACK_MARKERS.get(attack, 'o')
            kw = dict(marker=marker, markersize=5, linestyle=_ls(sev),
                      color=color, linewidth=_lw(sev), alpha=0.9)
            ax_acc.plot(fracs_sorted, drops, **kw, label=_alabel(attack))
            ax_det.plot(fracs_sorted, dets,  **kw)

        ax_acc.set_ylim(bottom=-0.02)
        ax_det.set_ylim(-0.02, 1.05)
        ax_det.axhline(0.95, color='#B71C1C', linewidth=0.8, linestyle='--', alpha=0.45)
        if col == 0:
            ax_acc.legend(fontsize=7.5, loc='upper left', handlelength=1.6)

    fig.suptitle("Partial Attack Study: Accuracy Drop and Detection Rate vs Corrupt Fraction",
                 fontsize=13, y=1.01)
    _save(fig, output_path)


# ============================================================================
# Figure 5: Generalization Heatmap
# ============================================================================

def plot_generalization_heatmap(all_summaries, output_path):
    sensor_order  = ["AE", "LVDT", "Power", "Mic"]
    split_labels  = []
    auroc_columns = []

    for split_mode, summaries in all_summaries.items():
        for summary in summaries:
            meta = summary.get('split_metadata', {})
            if split_mode == 'stratified':
                label = f"Strat-{summary.get('split_idx','')}"
            elif split_mode == 'tool_holdout':
                test  = meta.get('test_tools', [])
                label = f"Tool→{'+'.join(str(t) for t in test)}"
            else:
                test  = meta.get('test_surfaces', [])
                label = f"Surf→{'+'.join(str(t) for t in test)}"
            col = {}
            for sensor in sensor_order:
                for attack, det in summary.get('detection_results', {}).get(sensor, {}).items():
                    v = det.get('run', {}).get('auroc')
                    if v is not None: col.setdefault(attack, []).append(v)
            split_labels.append(label)
            auroc_columns.append({a: float(np.mean(v)) for a, v in col.items()})

    all_attacks = sorted(set(a for col in auroc_columns for a in col))
    if not all_attacks or not split_labels:
        print("  Insufficient data for generalization heatmap — skipping.")
        return

    matrix = np.full((len(all_attacks), len(split_labels)), np.nan)
    for j, col in enumerate(auroc_columns):
        for i, attack in enumerate(all_attacks):
            if attack in col: matrix[i, j] = col[attack]

    n_a, n_s = len(all_attacks), len(split_labels)
    fig, ax = plt.subplots(figsize=(max(9, n_s * 1.25), max(4, n_a * 0.78)))
    im = ax.imshow(matrix, vmin=0.5, vmax=1.0, cmap=AUROC_CMAP,
                   aspect='auto', interpolation='nearest')

    for i in range(n_a):
        for j in range(n_s):
            val = matrix[i, j]
            if not np.isnan(val):
                tc = 'white' if val < 0.62 or val > 0.88 else '#212121'
                ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                        fontsize=8.5, color=tc, fontweight='bold')

    ax.set_xticks(range(n_s))
    ax.set_xticklabels(split_labels, rotation=40, ha='right', fontsize=8.5)
    ax.set_yticks(range(n_a))
    ax.set_yticklabels([_alabel(a) for a in all_attacks], fontsize=9)
    ax.set_title("Detection AUROC Generalization  (Mean across Sensors per Attack)", pad=14)
    ax.set_xticks(np.arange(-0.5, n_s, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_a, 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1.5)
    ax.tick_params(which='minor', bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("AUROC", fontsize=10)
    fig.tight_layout()
    _save(fig, output_path)


# ============================================================================
# Figure 6: Residual Distributions
# ============================================================================

def plot_residual_distributions(summary, cache, models, stats, config, output_path):
    from detection import compute_window_residuals_signal
    from evaluate import compute_scores_attacked

    sensor_order = config.sensor_order
    test_ids = summary.get('test_ids', [])
    if not test_ids: return

    n = len(sensor_order)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2))
    if n == 1: axes = [axes]

    for ax, sensor in zip(axes, sensor_order):
        model = models.get(sensor)
        input_sensors = [s for s in sensor_order if s != sensor]
        if model is None: continue

        clean = []
        for rid in test_ids:
            clean.extend(compute_window_residuals_signal(
                model, cache[rid]["raw"], input_sensors, sensor,
                stats, config.window_size, config.stride, config.device))

        if not clean: continue
        clean = np.array(clean)
        p99 = np.percentile(clean, 99)

        ax.hist(clean, bins=60, density=True, alpha=0.65,
                color=SENSOR_COLORS.get(sensor, '#1565C0'),
                label='Clean', edgecolor='none', zorder=3)

        for attack, det in summary.get('detection_results', {}).get(sensor, {}).items():
            sev = det.get('attack_info', {}).get('severity', 'classifier-ineffective')
            intensity = det.get('attack_info', {}).get('intensity')
            params = {'type': attack, 'intensity': intensity}
            if 'replay' in attack: params['seed'] = config.replay_seed_offset
            try:
                atk_scores = compute_scores_attacked(
                    model, cache, test_ids, input_sensors, sensor,
                    stats, params, config.window_size, config.stride,
                    config.device, sensor_order,
                    wavelet=config.wavelet, dwt_level=config.dwt_level)
                ax.hist(atk_scores, bins=60, density=True, alpha=0.35,
                        histtype='step', linewidth=1.6, linestyle=_ls(sev),
                        color=SEVERITY_COLORS.get(sev, '#78909C'),
                        label=_alabel(attack), zorder=2)
            except Exception:
                pass

        ax.axvline(p99, color='#B71C1C', linewidth=1.2, linestyle='--',
                   alpha=0.75, label=f'p99={p99:.4f}')
        ax.set_xlabel("Window MSE Residual", fontsize=10)
        ax.set_title(_sensor_title(sensor, config.sensor_detector), fontsize=11)
        if ax == axes[0]: ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=7.5, loc='upper right', handlelength=1.6)
        ax.set_xlim(left=0)

    fig.suptitle("Window Residual Distributions: Clean vs Attacked  (Test Set)", fontsize=13)
    fig.tight_layout()
    _save(fig, output_path)


# ============================================================================
# Figure 7: Type I / Type II Errors
# ============================================================================

def plot_type_errors(stratified_summaries, sensor_detector, output_path):
    sensor_order = ["AE", "LVDT", "Power", "Mic"]
    first_s = stratified_summaries[0]
    entries = []

    for sensor in sensor_order:
        for attack in first_s.get('detection_results', {}).get(sensor, {}):
            t1, t2 = [], []
            for s in stratified_summaries:
                run_m = s.get('detection_results', {}).get(sensor, {}).get(attack, {}).get('run', {})
                if run_m.get('type_I_error')  is not None: t1.append(run_m['type_I_error'])
                if run_m.get('type_II_error') is not None: t2.append(run_m['type_II_error'])
            if t1 or t2:
                entries.append({
                    'label':      f"{sensor}\n{_alabel(attack)}",
                    'sensor':     sensor,
                    'type1_mean': float(np.mean(t1)) if t1 else 0,
                    'type1_std':  float(np.std(t1))  if t1 else 0,
                    'type2_mean': float(np.mean(t2)) if t2 else 0,
                    'type2_std':  float(np.std(t2))  if t2 else 0,
                })

    if not entries: return

    n, w = len(entries), 0.32
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(11, n * 0.95), 5.2))

    t1m = [e['type1_mean'] for e in entries]
    t1s = [e['type1_std']  for e in entries]
    t2m = [e['type2_mean'] for e in entries]
    t2s = [e['type2_std']  for e in entries]
    ekw = {'linewidth': 1.2, 'ecolor': '#37474F'}

    ax.bar(x - w/2, t1m, w, yerr=t1s, capsize=3, label='Type I  (false alarm)',
           color='#FF6F00', alpha=0.88, zorder=3, edgecolor='white', linewidth=0.4,
           error_kw=ekw)
    b2 = ax.bar(x + w/2, t2m, w, yerr=t2s, capsize=3, label='Type II  (missed attack)',
                color='#1565C0', alpha=0.88, zorder=3, edgecolor='white', linewidth=0.4,
                error_kw=ekw)

    ax.axhline(0.05, color='#B71C1C', linestyle='--', linewidth=1.2, alpha=0.75,
               label='5% TypeI target')

    for bar, t2 in zip(b2.patches, t2m):
        if t2 < 0.005:
            ax.text(bar.get_x() + bar.get_width()/2., 0.006, '0',
                    ha='center', va='bottom', fontsize=8, color='#1565C0', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([e['label'] for e in entries], rotation=35, ha='right', fontsize=8.5)
    _color_xticklabels(ax, entries)
    _group_separators(ax, entries)
    ax.set_ylabel("Error Rate", fontsize=11)
    ax.set_ylim(0, min(1.05, max(max(t1m + t2m) * 1.5 + 0.05, 0.15)))
    ax.legend(loc='upper right', fontsize=9.5, framealpha=0.92)
    ax.set_title("Detection Errors: Type I and Type II  —  Mean ± Std across Stratified Splits",
                 fontsize=13, pad=12)
    fig.tight_layout()
    _save(fig, output_path)


# ============================================================================
# Figure 8: Classifier Accuracy Under Attack
# ============================================================================

def plot_classifier_accuracy(stratified_summaries, sensor_detector, output_path):
    sensor_order = ["AE", "LVDT", "Power", "Mic"]
    first_s = stratified_summaries[0]
    entries = []

    for sensor in sensor_order:
        for attack in first_s.get('detection_results', {}).get(sensor, {}):
            cv, av = [], []
            for s in stratified_summaries:
                ai = (s.get('detection_results', {}).get(sensor, {})
                       .get(attack, {}).get('attack_info', {}))
                if ai.get('clean_clf_acc')    is not None: cv.append(ai['clean_clf_acc'])
                if ai.get('attacked_clf_acc') is not None: av.append(ai['attacked_clf_acc'])
            if cv or av:
                entries.append({
                    'label':      f"{sensor}\n{_alabel(attack)}",
                    'sensor':     sensor,
                    'clean_mean': float(np.mean(cv)) if cv else None,
                    'clean_std':  float(np.std(cv))  if cv else 0,
                    'atk_mean':   float(np.mean(av)) if av else None,
                    'atk_std':    float(np.std(av))  if av else 0,
                })

    if not entries:
        print("  No classifier accuracy data — skipping fig8.")
        return

    n, w = len(entries), 0.32
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(11, n * 0.95), 5.2))
    ekw = {'linewidth': 1.2, 'ecolor': '#37474F'}

    cm = [e['clean_mean'] if e['clean_mean'] is not None else 0 for e in entries]
    cs = [e['clean_std'] for e in entries]
    am = [e['atk_mean']  if e['atk_mean']  is not None else 0 for e in entries]
    as_ = [e['atk_std'] for e in entries]

    ax.bar(x - w/2, cm, w, yerr=cs, capsize=3, label='Clean (no attack)',
           color='#2E7D32', alpha=0.88, zorder=3, edgecolor='white', linewidth=0.4,
           error_kw=ekw)
    ax.bar(x + w/2, am, w, yerr=as_, capsize=3, label='Attacked',
           color='#B71C1C', alpha=0.88, zorder=3, edgecolor='white', linewidth=0.4,
           error_kw=ekw)

    for i, (c, a) in enumerate(zip(cm, am)):
        if c and a and (c - a) > 0.05:
            ax.annotate(f"−{(c-a):.0%}",
                        xy=(x[i] + w/2, a + 0.01),
                        fontsize=7.5, ha='center', va='bottom',
                        color='#B71C1C', fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels([e['label'] for e in entries], rotation=35, ha='right', fontsize=8.5)
    _color_xticklabels(ax, entries)
    _group_separators(ax, entries)
    ax.set_ylabel("Classification Accuracy", fontsize=11)
    ax.set_ylim(0, 1.13)
    ax.axhline(1.0, color='#90A4AE', linewidth=0.8, linestyle='--', alpha=0.45)
    ax.legend(loc='lower right', fontsize=9.5, framealpha=0.92)
    ax.set_title("4-Sensor Classifier Accuracy: Clean vs Attacked  —  All Test Runs Attacked\n"
                 "Mean ± Std across Stratified Splits", fontsize=13, pad=12)
    fig.tight_layout()
    _save(fig, output_path)


# ============================================================================
# Figure 9: Attack Intensity Curves
# ============================================================================

def plot_intensity_curves(canonical_intensities, sensor_order, config, output_path):
    """
    Plot classifier accuracy vs. attack intensity for all intensity attacks
    (scale_attenuation, scale_gain, rotation), one subplot per sensor.

    Data source: canonical_intensities JSON produced by attack_screening.py.
    Each entry has a 'search_curve' list of {intensity, acc, drop} dicts
    covering every evaluated grid point.  The chosen operating point is
    marked with a star.

    This figure directly answers reviewer questions about how intensity
    operating points were chosen and whether the severity labels are justified.

    Layout:  3 rows (one per attack type) × N columns (one per sensor).
    """
    intensity_attacks = list(getattr(config, 'intensity_attacks',
                                     ('scale_attenuation', 'scale_gain', 'rotation')))
    n_attacks = len(intensity_attacks)
    n_sensors = len(sensor_order)

    if not canonical_intensities:
        print("  No canonical_intensities data — skipping intensity curves.")
        return

    # Check we have at least one search_curve entry to plot
    has_curve = any(
        canonical_intensities.get(s, {}).get(a, {}).get('search_curve')
        for s in sensor_order for a in intensity_attacks
    )
    if not has_curve:
        print("  No search_curve data in canonical_intensities — "
              "re-run screening with the updated attack_screening.py to generate curves.")
        return

    attack_xlabels = {
        'scale_attenuation': 'Scale Factor',
        'scale_gain':        'Scale Factor',
        'rotation':          'Rotation (samples)',
    }
    attack_titles = {
        'scale_attenuation': 'Scale Attenuation',
        'scale_gain':        'Scale Gain',
        'rotation':          'Rotation (Time-Shift)',
    }

    fig, axes = plt.subplots(
        n_attacks, n_sensors,
        figsize=(4.0 * n_sensors, 3.6 * n_attacks),
        squeeze=False,
    )

    for row, attack in enumerate(intensity_attacks):
        for col, sensor in enumerate(sensor_order):
            ax   = axes[row][col]
            info = canonical_intensities.get(sensor, {}).get(attack, {})
            curve = info.get('search_curve', [])

            if not curve:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                        transform=ax.transAxes, fontsize=10, color='#90A4AE')
                ax.set_title(f"{sensor} — {attack_titles.get(attack, attack)}",
                             fontsize=10)
                continue

            xs        = [pt['intensity'] for pt in curve]
            accs      = [pt['acc']       for pt in curve]
            baseline  = info.get('baseline_acc')
            chosen_x  = info.get('intensity')
            chosen_acc= info.get('attacked_acc')
            severity  = info.get('severity', 'classifier-ineffective')
            sev_color = SEVERITY_COLORS.get(severity, '#78909C')

            sensor_color = SENSOR_COLORS.get(sensor, '#1565C0')

            # Main accuracy curve
            ax.plot(xs, accs, '-o', color=sensor_color, linewidth=1.8,
                    markersize=5, zorder=3, label='Accuracy')

            # Baseline horizontal reference
            if baseline is not None:
                ax.axhline(baseline, color='#546E7A', linewidth=1.0,
                           linestyle='--', alpha=0.6, label=f'Baseline ({baseline:.0%})')

            # Severity threshold lines
            severe_thresh = baseline - config.severe_accuracy_drop if baseline else None
            subtle_thresh = baseline - config.subtle_accuracy_drop if baseline else None
            if severe_thresh is not None:
                ax.axhline(severe_thresh, color=SEVERITY_COLORS['severe'],
                           linewidth=0.9, linestyle=':', alpha=0.70,
                           label=f'Severe ({config.severe_accuracy_drop:.0%} drop)')
            if subtle_thresh is not None:
                ax.axhline(subtle_thresh, color=SEVERITY_COLORS['subtle'],
                           linewidth=0.9, linestyle=':', alpha=0.70,
                           label=f'Subtle ({config.subtle_accuracy_drop:.0%} drop)')

            # Chosen operating point — large star in severity colour
            if chosen_x is not None and chosen_acc is not None:
                ax.plot(chosen_x, chosen_acc, marker='*', markersize=14,
                        color=sev_color, zorder=5, linestyle='none',
                        label=f'Chosen ({severity})')
                ax.annotate(
                    f"  {chosen_x:.3g}\n  [{severity[:3]}]",
                    xy=(chosen_x, chosen_acc),
                    fontsize=7.5, color=sev_color, fontweight='bold',
                    va='center',
                )

            # Axis formatting
            ax.set_ylim(-0.02, 1.05)
            ax.set_ylabel('Classifier Accuracy', fontsize=9)
            ax.set_xlabel(attack_xlabels.get(attack, 'Intensity'), fontsize=9)

            if row == 0:
                ax.set_title(sensor, fontsize=12, fontweight='bold',
                             color=sensor_color)
            if col == 0:
                ax.text(-0.30, 0.5, attack_titles.get(attack, attack),
                        transform=ax.transAxes, fontsize=10, fontweight='bold',
                        va='center', ha='center', rotation=90,
                        color='#37474F')

            # Smaller legend only on first column
            if col == 0:
                ax.legend(fontsize=7, loc='lower left',
                          framealpha=0.88, handlelength=1.5, labelspacing=0.25)

    fig.suptitle(
        "Attack Intensity Screening Curves\n"
        "Classifier accuracy vs. intensity for each sensor  "
        "(★ = chosen operating point)",
        fontsize=13, y=1.01,
    )
    fig.tight_layout(rect=[0.04, 0, 1, 1])
    _save(fig, output_path)


# ============================================================================
# Master function
# ============================================================================

def generate_all_figures(summary, all_summaries, cache, models, stats,
                         config, figures_dir, split_mode, split_idx,
                         canonical_intensities=None):
    prefix = os.path.join(figures_dir, f"{split_mode}_{split_idx}")
    os.makedirs(prefix, exist_ok=True)
    print(f"\n  Generating figures → {prefix}/")

    sensor_detector      = getattr(config, 'sensor_detector', {})
    stratified_summaries = all_summaries.get('stratified', [summary])

    def _try(name, fn, *args):
        try: fn(*args)
        except Exception as e: print(f"  WARNING {name}: {e}")

    if split_mode == 'stratified':
        _try('fig1', plot_auroc_heatmap,
             stratified_summaries, sensor_detector,
             os.path.join(prefix, 'fig1_auroc_heatmap'))

    _try('fig2', plot_roc_curves,
         stratified_summaries, cache, models, stats, config,
         os.path.join(prefix, 'fig2_roc_curves'))

    if split_mode == 'stratified':
        _try('fig3', plot_recovery_bars,
             stratified_summaries, os.path.join(prefix, 'fig3_recovery_bars'))
        _try('fig4', plot_partial_attack_curves,
             stratified_summaries, os.path.join(prefix, 'fig4_partial_curves'))

    _try('fig5', plot_generalization_heatmap,
         all_summaries, os.path.join(prefix, 'fig5_generalization'))

    _try('fig6', plot_residual_distributions,
         summary, cache, models, stats, config,
         os.path.join(prefix, 'fig6_residual_dist'))

    if split_mode == 'stratified':
        _try('fig7', plot_type_errors,
             stratified_summaries, sensor_detector,
             os.path.join(prefix, 'fig7_type_errors'))
        _try('fig8', plot_classifier_accuracy,
             stratified_summaries, sensor_detector,
             os.path.join(prefix, 'fig8_classifier_accuracy'))

    # Fig 9: intensity screening curves — generated once (stratified split 0 only)
    # because canonical_intensities come from that split regardless of split_mode.
    if split_mode == 'stratified' and split_idx == 0 and canonical_intensities:
        _try('fig9', plot_intensity_curves,
             canonical_intensities, config.sensor_order, config,
             os.path.join(prefix, 'fig9_intensity_curves'))

    print(f"  Figures complete.")
