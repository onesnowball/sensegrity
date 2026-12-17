"""
Excel export of all experiment results.

Sheets:
  overview         — split metadata, run counts, classifier accuracy
  attack_info      — intensities and severity for all sensors x attacks
  detection_window — window-level AUROC, TypeI/II, TP/TN/FP/FN
  detection_run    — run-level AUROC, TypeI/II, detector method (V1/V2)
  reconstruction   — recovery rates (stratified only)
  partial_attacks  — detection rate vs corrupt fraction (stratified only)

Requires: pip install openpyxl
"""

import os
from typing import Dict, Any, Optional

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    _HAS_OPENPYXL = True
except ImportError:
    _HAS_OPENPYXL = False
    print("WARNING: openpyxl not installed — Excel export disabled.\n"
          "Install with: pip install openpyxl")


def _header(ws, row, columns):
    fill  = PatternFill("solid", fgColor="1F4E79")
    font  = Font(bold=True, color="FFFFFF", size=11)
    align = Alignment(horizontal="center")
    for col_idx in range(1, len(columns) + 1):
        cell           = ws.cell(row=row, column=col_idx)
        cell.font      = font
        cell.fill      = fill
        cell.alignment = align


def _autowidth(ws):
    for col in ws.columns:
        max_len = max((len(str(c.value)) for c in col if c.value is not None), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 2, 40)


def _sheet(wb, name, columns, rows):
    ws = wb.create_sheet(name)
    ws.append(columns)
    _header(ws, 1, columns)
    for row in rows:
        ws.append(row)
    _autowidth(ws)
    return ws


def _pct(v):
    if v is None: return ""
    try: return f"{float(v):.2%}"
    except: return ""


def _fmt(v, d=4):
    if v is None: return ""
    if isinstance(v, float): return round(v, d)
    return v


def _attack_info_rows(attack_info):
    rows = []
    for sensor, attacks in attack_info.items():
        for attack, info in attacks.items():
            rows.append([
                sensor, attack,
                info.get('selection_status', info.get('severity', '')),
                _fmt(info.get('intensity'), 4),
                _pct(info.get('acc_drop')),
                _pct(info.get('baseline_acc')),
                _pct(info.get('attacked_acc')),
                'yes' if info.get('fixed') else 'no',
            ])
    return rows


def _detection_window_rows(detection_results):
    rows = []
    for sensor, attacks in detection_results.items():
        for attack, info in attacks.items():
            w   = info.get('window', {})
            sev = info.get('attack_info', {}).get('severity', '')
            rows.append([
                sensor, attack, sev,
                info.get('detector_method', 'v1'),
                _fmt(w.get('auroc')), _fmt(w.get('f1')),
                _fmt(w.get('type_I_error')), _fmt(w.get('type_II_error')),
                _fmt(w.get('precision')), _fmt(w.get('recall')),
                _fmt(w.get('threshold'), 6),
                w.get('TP',''), w.get('TN',''), w.get('FP',''), w.get('FN',''),
            ])
    return rows


def _detection_run_rows(detection_results):
    rows = []
    for sensor, attacks in detection_results.items():
        for attack, info in attacks.items():
            r   = info.get('run', {})
            ai  = info.get('attack_info', {})
            sev = ai.get('severity', '')
            rows.append([
                sensor, attack, sev,
                info.get('detector_method', 'v1'),
                _fmt(r.get('auroc')), _fmt(r.get('f1')),
                _fmt(r.get('type_I_error')), _fmt(r.get('type_II_error')),
                # detection rate = 1 - TypeII
                _fmt(1.0 - r.get('type_II_error', 1.0)),
                _fmt(r.get('precision')), _fmt(r.get('recall')),
                r.get('num_clean_runs',''), r.get('num_attack_runs',''),
                r.get('clean_flagged',''), r.get('attack_flagged',''),
                _fmt(r.get('run_threshold'), 6),
                r.get('TP',''), r.get('TN',''), r.get('FP',''), r.get('FN',''),
                # Classifier accuracy under attack (test set, all runs attacked)
                _pct(ai.get('clean_clf_acc')),
                _pct(ai.get('attacked_clf_acc')),
                _pct(ai.get('clf_acc_drop')),
            ])
    return rows


def _reconstruction_rows(recon):
    rows = []
    for sensor, attacks in recon.items():
        for attack, info in attacks.items():
            rows.append([
                sensor, attack,
                info.get('selection_status', info.get('severity', '')),
                info.get('detector_method', ''),
                _pct(info.get('perfect_acc')),
                _pct(info.get('baseline_acc')),
                _pct(info.get('gated_acc')),
                _pct(info.get('absolute_improvement')),
                _fmt(info.get('recovery_rate')),
                _fmt(info.get('recovery_rate_raw')),
                _fmt(info.get('type_I_rate')),
                _fmt(info.get('type_II_rate')),
                _fmt(info.get('detection_rate')),
                info.get('n_attack_detected',''),
                info.get('n_attack_missed',''),
                info.get('n_clean_flagged',''),
            ])
    return rows


def _partial_rows(partial):
    rows = []
    if not partial:
        return rows
    for sensor, attacks in partial.items():
        for attack, fracs in attacks.items():
            for frac_key, info in sorted(fracs.items()):
                rows.append([
                    sensor, attack,
                    round(float(frac_key), 2),
                    info.get('severity', ''),
                    info.get('detector_method', ''),
                    _pct(info.get('baseline_acc')),
                    _pct(info.get('attacked_acc')),
                    _pct(info.get('mean_accuracy_drop')),
                    _pct(info.get('mean_detection_rate')),
                    _fmt(info.get('mean_residual_clean'), 6),
                    _fmt(info.get('mean_residual_attack'), 6),
                    _fmt(info.get('run_threshold'), 6),
                    info.get('n_flagged',''), info.get('n_runs',''),
                ])
    return rows


def write_experiment_excel(summary: Dict, output_path: str):
    if not _HAS_OPENPYXL:
        print("Excel export skipped (openpyxl not installed).")
        return

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    wb = openpyxl.Workbook()
    if 'Sheet' in wb.sheetnames:
        del wb['Sheet']

    # Overview
    ws_ov = wb.create_sheet("overview")
    rows = [
        ("split_mode",         summary.get('split_mode','')),
        ("split_idx",          summary.get('split_idx','')),
        ("num_train",          summary.get('num_train','')),
        ("num_val",            summary.get('num_val','')),
        ("num_test",           summary.get('num_test','')),
        ("classifier_val_acc", _pct(summary.get('classifier_val_acc'))),
        ("test_baseline_acc",  _pct(summary.get('b_test_baseline_acc'))),
    ]
    for k, v in summary.get('split_metadata', {}).items():
        rows.append((k, str(v)))
    for k, v in summary.get('sensor_detector', {}).items():
        rows.append((f"detector_{k}", v.upper()))
    for r in rows:
        ws_ov.append(list(r))
    _autowidth(ws_ov)

    _sheet(wb, "attack_info",
           ["sensor","attack","severity","intensity","acc_drop",
            "baseline_acc","attacked_acc","fixed_attack"],
           _attack_info_rows(summary.get('attack_info', {})))

    _sheet(wb, "detection_window",
           ["sensor","attack","severity","detector","auroc","f1",
            "type_I","type_II","precision","recall","threshold",
            "TP","TN","FP","FN"],
           _detection_window_rows(summary.get('detection_results', {})))

    _sheet(wb, "detection_run",
           ["sensor","attack","severity","detector","auroc","f1",
            "type_I","type_II","detection_rate","precision","recall",
            "n_clean","n_attack","clean_flagged","attack_flagged",
            "run_threshold","TP","TN","FP","FN",
            "clean_clf_acc","attacked_clf_acc","clf_acc_drop"],
           _detection_run_rows(summary.get('detection_results', {})))

    recon = summary.get('reconstruction_results', {})
    if recon:
        _sheet(wb, "reconstruction",
               ["sensor","attack","selection_status","detector",
                "perfect_acc","baseline_acc","gated_acc","absolute_improvement",
                "recovery_rate","recovery_rate_raw",
                "type_I_rate","type_II_rate","detection_rate",
                "n_detected","n_missed","n_clean_flagged"],
               _reconstruction_rows(recon))

    partial = summary.get('partial_attack_results', {})
    if partial:
        _sheet(wb, "partial_attacks",
               ["sensor","attack","corrupt_fraction","selection_status","detector",
                "baseline_acc","attacked_acc","mean_acc_drop","mean_detection_rate",
                "residual_clean","residual_attack","run_threshold",
                "n_flagged","n_runs"],
               _partial_rows(partial))

    wb.save(output_path)
    print(f"Saved Excel: {output_path}")
