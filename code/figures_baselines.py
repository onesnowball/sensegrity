"""
Figures for the baseline comparison and the mechanism ablation.

Style is deliberately identical to notebooks/generate_figures.ipynb (the
notebook that produced the figures already in the paper): Arial 9 pt, no
top/right spines, muted palette, bold "(A)" panel titles, annotated YlOrRd
heatmaps with hidden spines, PDF + PNG at 300 dpi into figures/single_sensor/.

Outputs
-------
figures/single_sensor/baseline_comparison.{pdf,png}
    (A) run-level Type I per method, (B) method x attack run-level Type II
    heatmap, (C) run-level AUROC per method.

figures/single_sensor/ablation_target_inclusion.{pdf,png}
    (A) Type II by attack for both arms, (B) replay-same by sensor,
    (C) target-reliance ratio per sensor (log scale).

Scoring variants for the baselines are read from manuscript/key_numbers.json
so the figures cannot disagree with the tables.

Usage:  python figures_baselines.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
R    = ROOT / 'results'
O    = ROOT / 'figures' / 'single_sensor'
O.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- style
# (verbatim from notebooks/generate_figures.ipynb)
plt.rcParams.update({
    'font.family':        'sans-serif',
    'font.sans-serif':    ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size':          9,
    'axes.titlesize':     10,
    'axes.titleweight':   'bold',
    'axes.labelsize':     9,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          True,
    'grid.color':         '#e8e8e8',
    'grid.linewidth':     0.6,
    'xtick.labelsize':    8,
    'ytick.labelsize':    8,
    'legend.fontsize':    8,
    'legend.frameon':     False,
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
    'savefig.pad_inches': 0.05,
    'xtick.direction':    'out',
    'ytick.direction':    'out',
    'xtick.major.size':   3,
    'ytick.major.size':   3,
})

SENSORS    = ['AE', 'LVDT', 'Power', 'Mic']
ATTACKS    = ['zero_out', 'replay_same', 'replay_cross',
              'scale_attenuation', 'scale_gain', 'rotation', 'bias']
ATK_LABELS = ['Zero-out', 'Replay(same)', 'Replay(cross)',
              'Scale Atten.', 'Scale Gain', 'Rotation', 'Bias']
SENSOR_COLORS = {'AE': '#4E8EC4', 'LVDT': '#57A75C',
                 'Power': '#E07A5F', 'Mic': '#9B72B0'}

# proposed vs. everything else — kept out of the sensor palette so the two
# colour languages never collide
C_OURS     = '#3C6E9F'
C_BASELINE = '#A9B2B9'
C_ABLATED  = '#E07A5F'

METHODS = [('self_ae', 'AE (per-sensor)'), ('usad', 'USAD'), ('tranad', 'TranAD'),
           ('gdn', 'GDN'), ('pca', 'PCA (SPE)'), ('mahalanobis', 'Mahalanobis'),
           ('iforest', 'Isolation Forest')]


def save_fig(fig, name, dpi=300):
    stem = os.path.splitext(name)[0]
    for ext in ('.pdf', '.png'):
        p = O / (stem + ext)
        fig.savefig(p, dpi=dpi, bbox_inches='tight')
        print(f'Saved: {p}')
    plt.close(fig)


def draw_heatmap(ax, data, title, row_labels, cmap='YlOrRd', vmin=0.0, vmax=1.0,
                 hi_rows=()):
    """Row x attack heatmap with annotated cell values (notebook convention)."""
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax,
                   aspect='auto', interpolation='nearest')
    ax.grid(False, which='both', axis='both')
    ax.set_xticks(range(len(ATK_LABELS)))
    ax.set_xticklabels(ATK_LABELS, fontsize=8, rotation=45, ha='right',
                       rotation_mode='anchor')
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.tick_params(axis='y', pad=8)
    ax.set_title(title, pad=6)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            norm_v = (v - vmin) / max(vmax - vmin, 1e-9)
            fc = 'white' if norm_v > 0.65 else '#222222'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    fontsize=8, color=fc,
                    fontweight='bold' if i in hi_rows else 'normal')
    for spine in ax.spines.values():
        spine.set_visible(False)
    for r in hi_rows:                      # separate "ours" from the baselines
        ax.axhline(r - 0.5, color='#333333', lw=1.1)
    return im


# ---------------------------------------------------------------- data
def load_all():
    bl = [json.load(open(R / 'baselines' / f'baselines_stratified_{i}.json'))
          for i in range(5)]
    pr = [json.load(open(R / 'single_sensor' / f'summary_stratified_{i}.json'))
          for i in range(5)]
    abl_files = sorted((R / 'ablation').glob('ablation_stratified_[0-9].json'))
    ab = [json.load(open(f)) for f in abl_files]
    kn = json.load(open(ROOT / 'manuscript' / 'key_numbers.json'))
    return bl, pr, ab, kn


def baseline_matrix(bl, kn, field):
    """(n_methods, n_attacks) mean over sensors x splits, favourable variant."""
    M = np.zeros((len(METHODS), len(ATTACKS)))
    for mi, (key, _) in enumerate(METHODS):
        v = kn['per_method'][key]['variant']
        for ai, a in enumerate(ATTACKS):
            M[mi, ai] = np.mean([b['results'][key]['detection'][v][s][a][field]
                                 for b in bl for s in SENSORS])
    return M


def proposed_row(pr, field):
    return np.array([np.mean([p['detection_results'][s][a]['run'][field]
                              for p in pr for s in SENSORS]) for a in ATTACKS])


# ---------------------------------------------------------------- figure 1
def fig_baselines(bl, pr, kn):
    t2 = np.vstack([baseline_matrix(bl, kn, 'type_II_error'),
                    proposed_row(pr, 'type_II_error')])
    labels = [d for _, d in METHODS] + ['Proposed']
    n = len(labels)

    t1 = [np.mean([b['results'][k]['detection'][kn['per_method'][k]['variant']][s][a]['type_I_error']
                   for b in bl for s in SENSORS for a in ATTACKS]) for k, _ in METHODS]
    t1.append(np.mean([p['detection_results'][s][a]['run']['type_I_error']
                       for p in pr for s in SENSORS for a in ATTACKS]))
    au = [np.mean([b['results'][k]['detection'][kn['per_method'][k]['variant']][s][a]['auroc']
                   for b in bl for s in SENSORS for a in ATTACKS]) for k, _ in METHODS]
    au.append(np.mean([p['detection_results'][s][a]['run']['auroc']
                       for p in pr for s in SENSORS for a in ATTACKS]))

    colors = [C_BASELINE] * len(METHODS) + [C_OURS]

    fig = plt.figure(figsize=(13, 4.0))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.0, 2.9, 1.0], wspace=0.40)
    y = np.arange(n)

    # (A) Type I
    ax_a = fig.add_subplot(gs[0])
    ax_a.barh(y, t1, height=0.6, color=colors, edgecolor='white', lw=0.5)
    ax_a.set_yticks(y); ax_a.set_yticklabels(labels, fontsize=8)
    ax_a.set_xlabel('Type I error (run level)')
    ax_a.set_title('(A)', pad=6)
    ax_a.set_xlim(0, max(t1) * 1.45)
    ax_a.invert_yaxis()
    ax_a.xaxis.set_major_locator(MaxNLocator(4))
    for yy, v in zip(y, t1):
        ax_a.text(v + max(t1) * 0.04, yy, f'{v:.3f}', va='center',
                  fontsize=7.5, color='#333333')

    # (B) Type II heatmap
    ax_b = fig.add_subplot(gs[1])
    draw_heatmap(ax_b, t2, '(B)', labels, hi_rows=(n - 1,))

    # (C) AUROC
    ax_c = fig.add_subplot(gs[2])
    ax_c.barh(y, au, height=0.6, color=colors, edgecolor='white', lw=0.5)
    ax_c.set_yticks(y); ax_c.set_yticklabels([])
    ax_c.set_xlabel('Run-level AUROC')
    ax_c.set_title('(C)', pad=6)
    ax_c.set_xlim(0.5, 1.02)
    ax_c.invert_yaxis()
    ax_c.xaxis.set_major_locator(MaxNLocator(4))
    for yy, (v, c) in enumerate(zip(au, colors)):
        # contrast follows the BAR colour, not the value
        ax_c.text(v - 0.012, yy, f'{v:.3f}', va='center', ha='right',
                  fontsize=7.5, color='white' if c == C_OURS else '#333333')

    save_fig(fig, 'baseline_comparison.png')


# ---------------------------------------------------------------- figure 2
def fig_ablation(ab):
    # Error bars are ACROSS-SPLIT variation of the sensor-averaged value, i.e.
    # sampling variation. Pooling sensors would instead display the (large,
    # structural) between-sensor spread as if it were noise: the included arm
    # is bimodal by sensor, so that would overstate uncertainty and overshoot 1.
    def arm_stats(arm, attack):
        per_split = [np.mean([b['arms'][arm][s]['detection'][attack]['type_II_error']
                              for s in SENSORS]) for b in ab]
        return float(np.mean(per_split)), float(np.std(per_split))

    ex, ex_sd, inc, inc_sd = [], [], [], []
    for a in ATTACKS:
        m, sd = arm_stats('excluded', a); ex.append(m); ex_sd.append(sd)
        m, sd = arm_stats('included', a); inc.append(m); inc_sd.append(sd)
    ex, ex_sd = np.array(ex), np.array(ex_sd)
    inc, inc_sd = np.array(inc), np.array(inc_sd)
    # Type II is bounded [0, 1] — never draw a whisker outside it
    ex_err = np.vstack([np.minimum(ex_sd, ex), np.minimum(ex_sd, 1 - ex)])
    inc_err = np.vstack([np.minimum(inc_sd, inc), np.minimum(inc_sd, 1 - inc)])

    fig = plt.figure(figsize=(13, 3.8))
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[2.3, 1.3, 1.3], wspace=0.30)

    # (A) Type II by attack, both arms
    ax_a = fig.add_subplot(gs[0])
    x = np.arange(len(ATTACKS)); w = 0.38
    ax_a.bar(x - w/2, ex, w, yerr=ex_err, capsize=2, color=C_OURS,
             edgecolor='white', lw=0.5, label='Target-excluded (proposed)',
             error_kw=dict(lw=0.7, ecolor='#666666'))
    ax_a.bar(x + w/2, inc, w, yerr=inc_err, capsize=2, color=C_ABLATED,
             edgecolor='white', lw=0.5, label='Target-included (ablation)',
             error_kw=dict(lw=0.7, ecolor='#666666'))
    # near-zero bars are invisible — label them so they don't read as missing
    for xx, v in zip(x, ex):
        if v < 0.04:
            ax_a.text(xx - w/2, v + 0.03, f'{v:.2f}', ha='center', fontsize=6.5,
                      color=C_OURS)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(ATK_LABELS, rotation=45, ha='right', rotation_mode='anchor')
    ax_a.set_ylabel('Type II error (run level)')
    ax_a.set_ylim(0, 1.05)
    ax_a.set_title('(A)', pad=6)
    ax_a.legend(loc='upper left', ncol=1)

    # (B) replay-same by sensor
    ax_b = fig.add_subplot(gs[1])
    xb = np.arange(len(SENSORS))
    e_s = [np.mean([b['arms']['excluded'][s]['detection']['replay_same']['type_II_error']
                    for b in ab]) for s in SENSORS]
    i_s = [np.mean([b['arms']['included'][s]['detection']['replay_same']['type_II_error']
                    for b in ab]) for s in SENSORS]
    i_sd = [np.std([b['arms']['included'][s]['detection']['replay_same']['type_II_error']
                    for b in ab]) for s in SENSORS]
    i_err = np.vstack([np.minimum(i_sd, i_s), np.minimum(i_sd, np.subtract(1, i_s))])
    ax_b.bar(xb - w/2, e_s, w, color=C_OURS, edgecolor='white', lw=0.5)
    ax_b.bar(xb + w/2, i_s, w, yerr=i_err, capsize=2, color=C_ABLATED,
             edgecolor='white', lw=0.5, error_kw=dict(lw=0.7, ecolor='#666666'))
    for xx, v in zip(xb, e_s):
        if v < 0.04:
            ax_b.text(xx - w/2, v + 0.03, f'{v:.2f}', ha='center', fontsize=6.5,
                      color=C_OURS)
    ax_b.set_xticks(xb); ax_b.set_xticklabels(SENSORS)
    ax_b.set_ylabel('Type II error, replay(same)')
    ax_b.set_ylim(0, 1.05)
    ax_b.set_title('(B)', pad=6)

    # (C) target-reliance ratio (log)
    ax_c = fig.add_subplot(gs[2])
    rel = [np.mean([b['arms']['included'][s]['diagnostics']['target_reliance_ratio']
                    for b in ab]) for s in SENSORS]
    # this diagnostic is a property of the ABLATED arm, so it keeps that arm's
    # colour rather than switching to the sensor palette mid-figure
    ax_c.bar(xb, rel, 0.6, color=C_ABLATED, edgecolor='white', lw=0.5)
    ax_c.set_yscale('log')
    ax_c.axhline(1.0, color='#cc3333', lw=1.0, ls='--',
                 label='no reliance on target')
    ax_c.set_xticks(xb); ax_c.set_xticklabels(SENSORS)
    ax_c.set_ylabel('Target-reliance ratio (log)')
    ax_c.set_ylim(0.4, max(rel) * 12)
    ax_c.set_title('(C)', pad=6)
    ax_c.legend(loc='lower right')
    for xx, v in zip(xb, rel):
        ax_c.text(xx, v * 1.6, f'{v:,.0f}×', ha='center', fontsize=7.5,
                  color='#333333')

    save_fig(fig, 'ablation_target_inclusion.png')


if __name__ == '__main__':
    bl, pr, ab, kn = load_all()
    print(f'baselines: {len(bl)} splits | proposed: {len(pr)} | ablation: {len(ab)}')
    fig_baselines(bl, pr, kn)
    # The ablation is reported as Supplementary Table 4: its table already
    # carries every quantity the figure showed, and the proposed arm's bars
    # sit at ~0 so the paired-bar form conveys little. Kept behind a flag.
    if '--ablation-fig' in sys.argv:
        if ab:
            fig_ablation(ab)
        else:
            print('ablation artifacts absent — skipped')
