"""
Regenerate every results table in the manuscript from saved result artifacts.

Sources (read-only):
    results/single_sensor/summary_stratified_{0..4}.json   proposed method
    results/baselines/baselines_stratified_{0..4}.json     7 baselines
    results/ablation/ablation_stratified_{0..4}.json       mechanism ablation

Outputs (LaTeX, written into the Overleaf project so main.tex can \\input them):
    tab_baseline_comparison.tex   main text: per-method favorable variant
    tab_baseline_replay.tex       main text: replay-same by sensor
    tab_baseline_variants.tex     supplement: BOTH variants, all methods
    tab_ablation.tex              supplement: target-excluded vs target-included

NOTE: the Supplementary Information is a SEPARATE Overleaf project, so main-text
captions must cite supplementary floats by literal number (Table~S2, Table~S3,
Section~S1..S6), never with \\ref{} -- those labels do not exist in the main
project and would compile to "??".

Variant policy (see PAPER1_COMPLETION_AUDIT.md, finding F3): the target-restricted
variant is NOT uniformly more favorable to the baselines (GDN and Mahalanobis
are harmed by it). The main table therefore reports, for each baseline, whichever
of {aggregate, target-restricted} yields the LOWER mean Type II error — a choice
made in the baselines' favor. Both variants are reported in the supplement.

Usage:  python make_paper_tables.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEX = ROOT / 'manuscript' / 'overleaf' / 'Project_A_JS'
# The Supplementary Information is a separate Overleaf project. It consumes
# tab_baseline_variants, tab_ablation, and the generated macro files, so those
# artifacts are mirrored into it -- see _si_mirror below.
SI_TEX = ROOT / 'manuscript' / 'overleaf' / 'Project_A_SI'
TEX.mkdir(parents=True, exist_ok=True)
SI_TEX.mkdir(parents=True, exist_ok=True)
SI_MIRRORED = {'tab_baseline_variants.tex', 'tab_ablation.tex',
               'prose_numbers.tex', 'cost_numbers.tex'}


class _TexDir:
    """Path-like wrapper that mirrors SI-consumed artifacts into SI_TEX."""

    def __init__(self, main, si):
        self._main, self._si = main, si

    def __truediv__(self, name):
        return _TexFile(self._main / name, self._si / name
                        if name in SI_MIRRORED else None)


class _TexFile:
    def __init__(self, main, si):
        self._main, self._si = main, si

    def write_text(self, text):
        n = self._main.write_text(text)
        if self._si is not None and self._si.parent.is_dir():
            self._si.write_text(text)
        return n

    def __getattr__(self, item):
        return getattr(self._main, item)

    def __fspath__(self):
        return str(self._main)

    def __str__(self):
        return str(self._main)


TEX = _TexDir(TEX, SI_TEX)
SENSORS = ['AE', 'LVDT', 'Power', 'Mic']
ATTACKS = [('zero_out', 'Zero-out'), ('replay_same', 'Replay (same)'),
           ('replay_cross', 'Replay (cross)'), ('scale_attenuation', 'Scale atten.'),
           ('scale_gain', 'Scale gain'), ('rotation', 'Rotation'), ('bias', 'Bias')]
METHODS = [
    ('self_ae', 'AE (per-sensor)~\\cite{sakurada2014,lee2024autoencoder}'),
    ('usad', 'USAD~\\cite{audibert2020}'),
    ('tranad', 'TranAD~\\cite{tuli2022}'),
    ('gdn', 'GDN~\\cite{deng2021}'),
    ('pca', 'PCA (SPE)~\\cite{qin2012}'),
    ('mahalanobis', 'Mahalanobis'),
    ('iforest', 'Isolation Forest~\\cite{liu2008isolation}'),
]
SPLITS = range(5)


def load_baselines():
    out = []
    for i in SPLITS:
        p = ROOT / 'results' / 'baselines' / f'baselines_stratified_{i}.json'
        if p.exists():
            out.append(json.load(open(p)))
    return out


def load_proposed():
    out = []
    for i in SPLITS:
        p = ROOT / 'results' / 'single_sensor' / f'summary_stratified_{i}.json'
        if p.exists():
            out.append(json.load(open(p)))
    return out


def load_ablation():
    out = []
    for i in SPLITS:
        p = ROOT / 'results' / 'ablation' / f'ablation_stratified_{i}.json'
        if p.exists():
            out.append(json.load(open(p)))
    return out


def pull(blobs, method, variant, sensor, attack, key):
    return [b['results'][method]['detection'][variant][sensor][attack][key] for b in blobs]


def choose_variant(blobs, method):
    """Per-method favorable variant = lower mean Type II across all cells."""
    means = {}
    for v in ('agg', 'target'):
        vals = [x for s in SENSORS for a, _ in ATTACKS for x in pull(blobs, method, v, s, a, 'type_II_error')]
        means[v] = float(np.mean(vals))
    best = min(means, key=means.get)
    return best, means


def fmt(m, s):
    return f"{m:.3f}\\,$\\pm$\\,{s:.2f}"


def table_main(blobs, prop):
    rows, notes = [], {}
    for key, disp in METHODS:
        v, means = choose_variant(blobs, key)
        notes[key] = (v, means)
        cells = []
        for a, _ in ATTACKS:
            vals = [x for s in SENSORS for x in pull(blobs, key, v, s, a, 'type_II_error')]
            cells.append(fmt(float(np.mean(vals)), float(np.std(vals))))
        t1 = np.mean([x for s in SENSORS for a, _ in ATTACKS for x in pull(blobs, key, v, s, a, 'type_I_error')])
        au = np.mean([x for s in SENSORS for a, _ in ATTACKS for x in pull(blobs, key, v, s, a, 'auroc')])
        tag = 'agg.' if v == 'agg' else 'targ.'
        rows.append(f"{disp} & {tag} & " + " & ".join(cells) + f" & {t1:.3f} & {au:.3f} \\\\")

    pcells, pt1, pau = [], [], []
    for a, _ in ATTACKS:
        vals = [b['detection_results'][s][a]['run']['type_II_error'] for b in prop for s in SENSORS]
        pcells.append(f"\\textbf{{{np.mean(vals):.3f}}}\\,$\\pm$\\,{np.std(vals):.2f}")
    for s in SENSORS:
        for a, _ in ATTACKS:
            pt1 += [b['detection_results'][s][a]['run']['type_I_error'] for b in prop]
            pau += [b['detection_results'][s][a]['run']['auroc'] for b in prop]
    prow = ("\\textbf{Proposed} & --- & " + " & ".join(pcells) +
            f" & {np.mean(pt1):.3f} & \\textbf{{{np.mean(pau):.3f}}} \\\\")

    tex = f"""% Generated by code/make_paper_tables.py. Do not edit numbers by hand.
\\begin{{table*}}[t]
\\centering
\\caption{{Run-level miss rate (Type~II error, mean\\,$\\pm$\\,std over four sensors
and five stratified splits) for general-purpose unsupervised baselines and the
proposed framework, under the UMW protocol of Section~\\ref{{subsec:baseline-protocol}}.
Every method is calibrated label-free on its own clean validation scores with the
same two-stage percentile rule (nominal 5\\% false alarm rate) and evaluated on
byte-identical attacked runs. Var.\\ indicates which scoring variant is reported:
for each baseline we report whichever of aggregate (agg.) or target-restricted
(targ.) scoring gives the lower mean Type~II error, a selection made in the
baselines' favor; both variants appear in Supplementary
Table~S2. Type~I and AUROC are averaged over all
sensor--attack combinations.}}
\\label{{tab:baseline-comparison}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l c ccccccc cc}}
\\toprule
 & & \\multicolumn{{7}}{{c}}{{Type~II error (miss rate)}} & & \\\\
\\cmidrule(lr){{3-9}}
Method & Var. & {' & '.join(d for _, d in ATTACKS)} & Type I & AUROC \\\\
\\midrule
""" + "\n".join(rows) + f"""
\\midrule
{prow}
\\bottomrule
\\end{{tabular}}}}
\\end{{table*}}
"""
    (TEX / 'tab_baseline_comparison.tex').write_text(tex)
    return notes


def table_replay(blobs, prop, notes):
    rows = []
    for key, disp in METHODS:
        v = notes[key][0]
        cells = [f"{np.mean(pull(blobs, key, v, s, 'replay_same', 'type_II_error')):.3f}"
                 for s in SENSORS]
        rows.append(f"{disp} & " + " & ".join(cells) + " \\\\")
    pcells = [f"\\textbf{{{np.mean([b['detection_results'][s]['replay_same']['run']['type_II_error'] for b in prop]):.3f}}}"
              for s in SENSORS]
    tex = f"""% Generated by code/make_paper_tables.py. Do not edit numbers by hand.
\\begin{{table}}[t]
\\centering
\\caption{{Replay-same miss rate by target sensor (mean over five stratified
splits), the attack class least visible to single-channel statistics. Baseline
variant as in Table~\\ref{{tab:baseline-comparison}}.}}
\\label{{tab:baseline-replay}}
\\begin{{tabular}}{{l cccc}}
\\toprule
Method & {' & '.join(SENSORS)} \\\\
\\midrule
""" + "\n".join(rows) + f"""
\\midrule
\\textbf{{Proposed}} & {' & '.join(pcells)} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (TEX / 'tab_baseline_replay.tex').write_text(tex)


def table_variants(blobs):
    rows = []
    for key, disp in METHODS:
        for v, vname in (('agg', 'aggregate'), ('target', 'target-restricted')):
            cells = []
            for a, _ in ATTACKS:
                vals = [x for s in SENSORS for x in pull(blobs, key, v, s, a, 'type_II_error')]
                cells.append(f"{np.mean(vals):.3f}")
            t1 = np.mean([x for s in SENSORS for a, _ in ATTACKS for x in pull(blobs, key, v, s, a, 'type_I_error')])
            au = np.mean([x for s in SENSORS for a, _ in ATTACKS for x in pull(blobs, key, v, s, a, 'auroc')])
            label = disp if v == 'agg' else ''
            rows.append(f"{label} & {vname} & " + " & ".join(cells) + f" & {t1:.3f} & {au:.3f} \\\\")
        rows.append("\\addlinespace")
    tex = f"""% Generated by code/make_paper_tables.py. Do not edit numbers by hand.
\\begin{{table*}}[t]
\\centering
\\caption{{Both baseline scoring variants (mean Type~II error over four sensors and
five stratified splits). Aggregate scoring uses all channels; target-restricted
scoring confines the anomaly score to the known networked sensor and calibrates a
separate threshold per sensor. Target restriction helps most methods but harms
GDN and Mahalanobis, so the main table reports the more favorable variant per
method rather than assuming one dominates.}}
\\label{{tab:baseline-variants}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l l ccccccc cc}}
\\toprule
Method & Variant & {' & '.join(d for _, d in ATTACKS)} & Type I & AUROC \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}}
\\end{table*}
"""
    (TEX / 'tab_baseline_variants.tex').write_text(tex)


def table_ablation(abl):
    if not abl:
        return False
    def cell(arm, attack):
        vals = [b['arms'][arm][s]['detection'][attack]['type_II_error']
                for b in abl for s in SENSORS
                if attack in b['arms'][arm].get(s, {}).get('detection', {})]
        return fmt(float(np.mean(vals)), float(np.std(vals))) if vals else '---'
    def t1(arm):
        v = [b['arms'][arm][s]['detection'][a]['type_I_error'] for b in abl
             for s in SENSORS for a, _ in ATTACKS
             if a in b['arms'][arm].get(s, {}).get('detection', {})]
        return float(np.mean(v))
    def auc(arm):
        v = [b['arms'][arm][s]['detection'][a]['auroc'] for b in abl
             for s in SENSORS for a, _ in ATTACKS
             if a in b['arms'][arm].get(s, {}).get('detection', {})]
        return float(np.mean(v))

    rows = []
    for arm, disp in (('excluded', 'Target-excluded (proposed)'),
                      ('included', 'Target-included (ablation)')):
        cells = [cell(arm, a) for a, _ in ATTACKS]
        rows.append(f"{disp} & " + " & ".join(cells) + f" & {t1(arm):.3f} & {auc(arm):.3f} \\\\")

    diag = []
    for s in SENSORS:
        ex_mse = np.mean([b['arms']['excluded'][s]['diagnostics']['clean_mse'] for b in abl])
        in_mse = np.mean([b['arms']['included'][s]['diagnostics']['clean_mse'] for b in abl])
        ratio = np.mean([b['arms']['included'][s]['diagnostics']['target_reliance_ratio'] for b in abl])
        rs_ex = np.mean([b['arms']['excluded'][s]['detection']['replay_same']['type_II_error'] for b in abl])
        rs_in = np.mean([b['arms']['included'][s]['detection']['replay_same']['type_II_error'] for b in abl])
        diag.append(f"{s} & {ex_mse:.4f} & {in_mse:.4f} & {ex_mse/max(in_mse,1e-12):.1f}$\\times$ & "
                    f"{ratio:.1f}$\\times$ & {rs_ex:.3f} & {rs_in:.3f} \\\\")

    n = len(abl)
    tex = f"""% Generated by code/make_paper_tables.py. Do not edit numbers by hand.
\\begin{{table*}}[t]
\\centering
\\caption{{Architecture-controlled mechanism ablation over {n} stratified split(s).
Both arms use the same backbone, capacity, windowing, normalization, loss, SWA
schedule, adversarial discriminator, optimizer, seeds, splits, attacks, and
two-stage threshold procedure. The only difference is whether the target sensor
is admitted to the input of the model that predicts it. Upper block: run-level
Type~II error (mean\\,$\\pm$\\,std over sensors and splits). Lower block:
degeneracy diagnostics --- clean test window MSE per arm, their ratio, the
target-reliance ratio (clean MSE with the target's own input channel zeroed,
divided by clean MSE; large values indicate the model is reconstructing the
target from itself), and replay-same miss rate per arm.}}
\\label{{tab:ablation}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l ccccccc cc}}
\\toprule
Arm & {' & '.join(d for _, d in ATTACKS)} & Type I & AUROC \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}}

\\vspace{1em}
\\begin{tabular}{l cccc cc}
\\toprule
 & \\multicolumn{2}{c}{Clean test MSE} & & Target & \\multicolumn{2}{c}{Replay-same Type II} \\\\
\\cmidrule(lr){2-3}\\cmidrule(lr){6-7}
Sensor & excluded & included & ratio & reliance & excluded & included \\\\
\\midrule
""" + "\n".join(diag) + """
\\bottomrule
\\end{tabular}
\\end{table*}
"""
    (TEX / 'tab_ablation.tex').write_text(tex)
    return True


def key_numbers(blobs, prop, notes):
    """Every baseline-derived number quoted in PROSE (abstract, results text).

    Written to manuscript/key_numbers.json so the narrative can be reconciled
    against the artifacts mechanically instead of by memory.
    """
    kn = {}
    replay = {}
    for key, disp in METHODS:
        v = notes[key][0]
        vals = [x for a in ('replay_same', 'replay_cross')
                for s in SENSORS for x in pull(blobs, key, v, s, a, 'type_II_error')]
        replay[key] = float(np.mean(vals))
        kn.setdefault('per_method', {})[key] = {
            'variant': v,
            'replay_mean': replay[key],
            'replay_same_mean': float(np.mean(
                [x for s in SENSORS for x in pull(blobs, key, v, s, 'replay_same', 'type_II_error')])),
            'auroc_mean': float(np.mean(
                [x for s in SENSORS for a, _ in ATTACKS for x in pull(blobs, key, v, s, a, 'auroc')])),
            'type_I_mean': float(np.mean(
                [x for s in SENSORS for a, _ in ATTACKS for x in pull(blobs, key, v, s, a, 'type_I_error')])),
        }
    pm = kn['per_method']
    prop_rs = float(np.mean([b['detection_results'][s]['replay_same']['run']['type_II_error']
                             for b in prop for s in SENSORS]))
    prop_auc = float(np.mean([b['detection_results'][s][a]['run']['auroc']
                              for b in prop for s in SENSORS for a, _ in ATTACKS]))
    prop_t1 = float(np.mean([b['detection_results'][s][a]['run']['type_I_error']
                             for b in prop for s in SENSORS for a, _ in ATTACKS]))
    best_auroc = max(pm, key=lambda k: pm[k]['auroc_mean'])
    best_replay = min(pm, key=lambda k: pm[k]['replay_same_mean'])
    # best single (method, sensor) replay-same cell across all baselines
    cells = [(k, s, float(np.mean(pull(blobs, k, pm[k]['variant'], s, 'replay_same', 'type_II_error'))))
             for k, _ in METHODS for s in SENSORS]
    best_cell = min(cells, key=lambda t: t[2])
    kn['prose'] = {
        'abstract_replay_range_pct': [round(100 * min(pm[k]['replay_same_mean'] for k in pm), 1),
                                      round(100 * max(pm[k]['replay_same_mean'] for k in pm), 1)],
        'proposed_replay_same_pct': round(100 * prop_rs, 1),
        'best_baseline_by_auroc': best_auroc,
        'best_baseline_auroc': round(pm[best_auroc]['auroc_mean'], 3),
        'proposed_auroc': round(prop_auc, 3),
        'proposed_type_I': round(prop_t1, 3),
        'best_baseline_by_replay_same': best_replay,
        'best_baseline_replay_same_pct': round(100 * pm[best_replay]['replay_same_mean'], 1),
        'self_ae_replay_same_pct': round(100 * pm['self_ae']['replay_same_mean'], 1),
        'best_single_replay_cell': {'method': best_cell[0], 'sensor': best_cell[1],
                                    'value': round(best_cell[2], 3)},
        'type_I_range': [round(min(pm[k]['type_I_mean'] for k in pm), 3),
                         round(max(pm[k]['type_I_mean'] for k in pm), 3)],
        'proposed_type_I': round(prop_t1, 3),
    }
    (ROOT / 'manuscript' / 'key_numbers.json').write_text(json.dumps(kn, indent=2))

    # LaTeX macros so prose numbers cannot drift from the artifacts
    disp = dict(METHODS)
    p = kn['prose']
    def nm(k):   # display name without citation
        return disp[k].split('~\\cite')[0]
    tex = f"""% Generated by code/make_paper_tables.py. Do not edit.
% Prose numbers derived from results/baselines/*.json and
% results/single_sensor/summary_stratified_*.json.
\\newcommand{{\\blReplayRangeLo}}{{{p['abstract_replay_range_pct'][0]:.1f}}}
\\newcommand{{\\blReplayRangeHi}}{{{p['abstract_replay_range_pct'][1]:.1f}}}
\\newcommand{{\\propReplaySame}}{{{p['proposed_replay_same_pct']:.1f}}}
\\newcommand{{\\blBestAurocName}}{{{nm(p['best_baseline_by_auroc'])}}}
\\newcommand{{\\blBestAuroc}}{{{p['best_baseline_auroc']:.3f}}}
\\newcommand{{\\propAuroc}}{{{p['proposed_auroc']:.3f}}}
\\newcommand{{\\blBestReplayName}}{{{nm(p['best_baseline_by_replay_same'])}}}
\\newcommand{{\\blBestReplaySame}}{{{p['best_baseline_replay_same_pct']:.1f}}}
\\newcommand{{\\blSelfAeReplaySame}}{{{p['self_ae_replay_same_pct']:.1f}}}
\\newcommand{{\\blBestCellName}}{{{nm(p['best_single_replay_cell']['method'])}}}
\\newcommand{{\\blBestCellSensor}}{{{p['best_single_replay_cell']['sensor']}}}
\\newcommand{{\\blBestCellValue}}{{{p['best_single_replay_cell']['value']:.3f}}}
\\newcommand{{\\blTypeIlo}}{{{p['type_I_range'][0]:.3f}}}
\\newcommand{{\\blTypeIhi}}{{{p['type_I_range'][1]:.3f}}}
\\newcommand{{\\propTypeI}}{{{p['proposed_type_I']:.3f}}}
"""
    (TEX / 'prose_numbers.tex').write_text(tex)
    print("\nKEY NUMBERS for prose (manuscript/key_numbers.json):")
    for k, v in kn['prose'].items():
        print(f"  {k}: {v}")
    return kn


def cost_numbers(abl):
    """Training cost + deployment latency macros, from measured artifacts."""
    bench_path = ROOT / 'results' / 'timing' / 'inference_benchmark.json'
    # Every macro used by the manuscript must always be defined, or the document
    # will not compile while an artifact is still pending. Start from
    # placeholders and overwrite whatever is measurable.
    M = {k: '--' for k in (
        'trainMinPerModel', 'trainHrPerSplit', 'latencyMs', 'latencyMsAllFour',
        'latencyBatchOneMs', 'latencySpeedup', 'benchGPU', 'batchEquivDev',
        'nParamsDetector', 'ablExclReplay', 'ablInclReplay', 'ablExclAuroc',
        'ablInclAuroc', 'ablExclTypeI', 'ablInclTypeI', 'ablInclCorr',
        'ablReliMin', 'ablReliMax', 'ablInclPower', 'ablInclMic', 'ablNSplits')}
    M['windowsPerRun'] = '194'
    lines = ["% Generated by code/make_paper_tables.py. Do not edit."]

    if abl:
        secs = [b['arms']['included'][s]['train_seconds'] for b in abl for s in SENSORS
                if b['arms']['included'].get(s, {}).get('train_seconds')]
        if secs:
            M['trainMinPerModel'] = f"{np.mean(secs)/60:.0f}"
            M['trainHrPerSplit'] = f"{4*np.mean(secs)/3600:.1f}"

    if bench_path.exists():
        b = json.load(open(bench_path))
        sens = b['sensors']
        bss = sorted((int(k) for k in next(iter(sens.values()))['batches']), reverse=True)
        big, one = str(bss[0]), '1'
        lat_b = np.mean([sens[s]['batches'][big]['ms_per_run_mean'] for s in sens])
        lat_1 = np.mean([sens[s]['batches'][one]['ms_per_run_mean'] for s in sens])
        dev = np.max([sens[s]['batched_vs_batch1_max_abs_dev'] for s in sens])
        M['latencyMs'] = f"{lat_b:.0f}"
        M['latencyMsAllFour'] = f"{4*lat_b:.0f}"
        M['latencyBatchOneMs'] = f"{lat_1:.0f}"
        M['latencySpeedup'] = f"{lat_1/max(lat_b,1e-9):.0f}"
        M['benchGPU'] = str(b['gpu'])
        M['windowsPerRun'] = str(b['windows_per_run'])
        M['batchEquivDev'] = f"{dev:.0e}"
        M['nParamsDetector'] = f"{next(iter(sens.values()))['n_params']:,}"

    # ablation prose macros (supplement narrative)
    if abl:
        def m(arm, attack):
            return float(np.mean([b['arms'][arm][s]['detection'][attack]['type_II_error']
                                  for b in abl for s in SENSORS]))
        def agg(arm, key):
            return float(np.mean([b['arms'][arm][s]['detection'][a][key]
                                  for b in abl for s in SENSORS for a, _ in ATTACKS]))
        rel = [b['arms']['included'][s]['diagnostics']['target_reliance_ratio']
               for b in abl for s in SENSORS]
        corr = min(b['arms']['included'][s]['diagnostics']['pred_corr']
                   for b in abl for s in SENSORS)
        def per_sensor(sensor):
            return float(np.mean([b['arms']['included'][sensor]['detection']
                                  ['replay_same']['type_II_error'] for b in abl]))
        M['ablExclReplay'] = f"{m('excluded','replay_same'):.3f}"
        M['ablInclReplay'] = f"{m('included','replay_same'):.3f}"
        M['ablExclAuroc'] = f"{agg('excluded','auroc'):.3f}"
        M['ablInclAuroc'] = f"{agg('included','auroc'):.3f}"
        M['ablExclTypeI'] = f"{agg('excluded','type_I_error'):.3f}"
        M['ablInclTypeI'] = f"{agg('included','type_I_error'):.3f}"
        M['ablInclCorr'] = f"{corr:.3f}"
        M['ablReliMin'] = f"{min(rel):.0f}"
        M['ablReliMax'] = f"{max(rel):.0f}"
        M['ablInclPower'] = f"{per_sensor('Power'):.3f}"
        M['ablInclMic'] = f"{per_sensor('Mic'):.3f}"
        M['ablNSplits'] = str(len(abl))
    for k in sorted(M):
        lines.append(f"\\newcommand{{\\{k}}}{{{M[k]}}}")
    (TEX / 'cost_numbers.tex').write_text("\n".join(lines) + "\n")
    n_pending = sum(1 for v in M.values() if v == '--')
    print(f"\nCOST/ABLATION MACROS -> cost_numbers.tex "
          f"({len(M)-n_pending} measured, {n_pending} pending)")
    for k in sorted(M):
        if M[k] != '--':
            print(f"  \\{k} = {M[k]}")


def main():
    blobs, prop, abl = load_baselines(), load_proposed(), load_ablation()
    print(f"baselines: {len(blobs)} splits | proposed: {len(prop)} splits | ablation: {len(abl)} splits")
    if blobs and prop:
        notes = table_main(blobs, prop)
        table_replay(blobs, prop, notes)
        table_variants(blobs)
        print("variant selection (per method, lower mean Type II wins):")
        for k, (v, means) in notes.items():
            print(f"  {k:12s} -> {v:6s}  (agg={means['agg']:.3f}, target={means['target']:.3f})")
        key_numbers(blobs, prop, notes)
    cost_numbers(abl)
    if table_ablation(abl):
        print(f"wrote tab_ablation.tex from {len(abl)} split(s)")
    else:
        print("ablation results not present yet — tab_ablation.tex not written")


if __name__ == '__main__':
    main()
