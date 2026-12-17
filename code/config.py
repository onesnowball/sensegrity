"""
Configuration for sensor attack detection experiments.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple

import torch


def default_device() -> str:
    """CUDA where available, Apple MPS next, CPU otherwise.

    Every module takes its device from ExperimentConfig.device, so this is the
    only place the accelerator is chosen. Mixed precision is separately gated
    on a CUDA device in models.py and stays off elsewhere.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class ExperimentConfig:

    # ---- Paths ----
    cache_path:  str = "runs_cache_1030_2025.pkl"
    model_dir:   str = "models"
    results_dir: str = "results"
    figures_dir: str = "figures"

    # ---- Sensors ----
    sensor_order: List[str] = field(default_factory=lambda: ["AE", "LVDT", "Power", "Mic"])

    # ---- Per-sensor detector ----
    sensor_detector: Dict[str, str] = field(default_factory=lambda: {
        "AE":    "v1",
        "LVDT":  "v1",
        "Power": "v1",
        "Mic":   "v1",
    })

    # ---- DWT parameters ----
    wavelet:              str = "db4"
    dwt_level:            int = 11
    features_per_subband: int = 12
    num_subbands:         int = 11

    # ---- Windowing ----
    window_size: int = 2048
    stride:      int = 1024

    # ---- Signal reconstructor architecture ----
    signal_hidden_channels: int            = 64
    signal_skip_channels:   int            = 32
    signal_context_dim:     int            = 64
    signal_dilations:       Tuple[int,...] = (1, 2, 4, 8, 16, 32, 64, 128)
    signal_kernel_size:     int            = 3
    signal_dropout:         float          = 0.1

    # ---- Training hyperparameters ----
    batch_size: int   = 64
    epochs:     int   = 75
    lr:         float = 1e-3
    patience:   int   = 5
    device:     str   = field(default_factory=default_device)

    # ---- Classifier hyperparameters ----
    classifier_in_dim:      int   = 528
    classifier_num_classes: int   = 9
    classifier_batch_size:  int   = 54
    classifier_lr:          float = 1e-3
    classifier_epochs:      int   = 100
    classifier_patience:    int   = 10

    # ---- Reproducibility ----
    base_seed:              int = 237
    num_stratified_repeats: int = 5

    # ---- Split ratios ----
    train_frac:    float = 0.60
    val_frac:      float = 0.20
    val_stop_frac: float = 0.0

    holdout_within_train_frac: float = 0.75
    holdout_within_val_frac:   float = 0.25

    # ---- Split configurations ----
    split_modes: Tuple[str,...] = ("stratified", "tool_holdout", "surface_holdout")

    tool_holdout_configs: List[Tuple[List[str], List[str]]] = field(default_factory=lambda: [
        (["Damaged"],          ["New", "Worn"]),
        (["New"],              ["Damaged", "Worn"]),
        (["Worn"],             ["Damaged", "New"]),
        (["Damaged", "New"],   ["Worn"]),
        (["Damaged", "Worn"],  ["New"]),
        (["New", "Worn"],      ["Damaged"]),
    ])

    surface_holdout_configs: List[Tuple[List[str], List[str]]] = field(default_factory=lambda: [
        (["Clean"],                    ["Contaminated", "Polished"]),
        (["Contaminated"],             ["Clean", "Polished"]),
        (["Polished"],                 ["Clean", "Contaminated"]),
        (["Clean", "Contaminated"],    ["Polished"]),
        (["Clean", "Polished"],        ["Contaminated"]),
        (["Contaminated", "Polished"], ["Clean"]),
    ])

    # ---- Threshold / detection ----
    threshold_fpr:          float = 0.05
    bootstrap_ci:           bool  = True
    bootstrap_n_samples:    int   = 1000
    bootstrap_random_state: int   = 42

    # ---- Attack calibration ----
    screening_split_indices: Tuple[int, ...] = (100, 101, 102, 103, 104)
    screening_cache_seed:    int             = 909090
    attack_target_drop:      float           = 0.15
    attack_target_tolerance: float           = 0.03

    fixed_attacks:     Tuple[str,...] = ("zero_out", "replay_same", "replay_cross")
    intensity_attacks: Tuple[str,...] = ("scale_attenuation", "scale_gain", "rotation", "bias")

    scale_attenuation_search_values: Tuple[float, ...] = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
    scale_gain_search_values:        Tuple[float, ...] = (1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
    rotation_search_values:          Tuple[int,...]    = (1000, 2500, 5000, 10000, 15000, 20000)
    bias_search_values:              Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)

    replay_seed_offset: int = 30000

    # ---- Partial attack study ----
    partial_attack_fractions: Tuple[float,...] = (0.05, 0.10, 0.20, 0.40)
    partial_attack_seed:      int              = 99999

    # ---- Adversarial discriminator ----
    use_adversarial_training: bool  = True
    grl_lambda:              float = 1.0
    adv_loss_weight:         float = 0.1
    stronger_grl_lambda:     float = 1.0

    # ---- Output controls ----
    generate_figures: bool = False

    # ---- Model specs ----
    model_specs: List[Dict] = field(default_factory=lambda: [
        {"target": "AE",    "inputs": ["LVDT", "Mic", "Power"]},
        {"target": "LVDT",  "inputs": ["AE",   "Mic", "Power"]},
        {"target": "Power", "inputs": ["AE",   "LVDT", "Mic"]},
        {"target": "Mic",   "inputs": ["AE",   "LVDT", "Power"]},
    ])



def split_seed(base_seed: int, split_mode: str, split_idx: int) -> int:
    mode_offset = {"stratified": 0, "tool_holdout": 100000,
                   "surface_holdout": 200000}.get(split_mode, 0)
    return base_seed + mode_offset + 1000 * split_idx



def train_seed(base_seed: int, split_mode: str, split_idx: int,
               target_sensor: str) -> int:
    sensor_offset = {"AE": 0, "LVDT": 10, "Power": 20, "Mic": 30}.get(target_sensor, 99)
    mode_offset   = {"stratified": 0, "tool_holdout": 100000,
                     "surface_holdout": 200000}.get(split_mode, 0)
    return base_seed + mode_offset + sensor_offset + 2000 * split_idx



def classifier_seed(base_seed: int, split_idx: int) -> int:
    return base_seed + 500000 + split_idx



def replay_seed(base_seed: int, split_mode: str, split_idx: int,
                replay_seed_offset: int) -> int:
    mode_offset = {"stratified": 0, "tool_holdout": 100000,
                   "surface_holdout": 200000}.get(split_mode, 0)
    return base_seed + mode_offset + replay_seed_offset + 3000 * split_idx
