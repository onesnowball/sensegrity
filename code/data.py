"""
Data loading and splitting utilities.

Unified single-split design — no Pool A/B separation.
Classifier and reconstructor share the same train/val/test split.

Stratified: split by label.
Holdout:    train/val from training conditions, test from held-out condition.
"""

import pickle
import random
import numpy as np
from typing import Dict, List, Tuple, Any
from collections import defaultdict


def load_cache(cache_path: str) -> Dict[Any, Dict[str, Any]]:
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def get_label(entry):
    return entry.get("meta", {}).get("Label", None)

def get_tool(entry):
    return entry.get("meta", {}).get("Tool", None)

def get_surface(entry):
    return entry.get("meta", {}).get("Surface", None)


# ============================================================================
# Stratified split
# ============================================================================

def split_stratified(
    cache: Dict[Any, Dict[str, Any]],
    train_frac: float,
    val_frac: float,
    seed: int,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """
    Stratified train/val/test split over all runs.

    Both classifier and reconstructor use the same split.
    test_frac = 1 - train_frac - val_frac.

    Returns: train_ids, val_ids, test_ids
    """
    rng      = random.Random(seed)
    by_label = defaultdict(list)

    for rid, entry in cache.items():
        label = get_label(entry)
        if label is not None:
            by_label[label].append(rid)

    train_ids, val_ids, test_ids = [], [], []

    for label, rids in by_label.items():
        rng.shuffle(rids)
        n       = len(rids)
        n_train = max(1, int(train_frac * n))
        n_val   = max(1, int(val_frac * n))
        # Guard against overflow
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)

        train_ids.extend(rids[:n_train])
        val_ids.extend(rids[n_train:n_train + n_val])
        test_ids.extend(rids[n_train + n_val:])

    return train_ids, val_ids, test_ids


# ============================================================================
# Tool holdout split
# ============================================================================

def split_tool_holdout(
    cache: Dict[Any, Dict[str, Any]],
    train_tools: List[str],
    test_tools: List[str],
    within_train_frac: float,
    within_val_frac: float,
    seed: int,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """
    Split by tool condition.

    Train/val from runs with train_tools.
    Test from runs with test_tools (all of them, no subsampling).

    Returns: train_ids, val_ids, test_ids
    """
    rng     = random.Random(seed)
    by_tool = defaultdict(list)

    for rid, entry in cache.items():
        tool = get_tool(entry)
        if tool:
            by_tool[tool].append(rid)

    train_ids, val_ids = [], []
    for tool in train_tools:
        rids = by_tool[tool][:]
        rng.shuffle(rids)
        n       = len(rids)
        n_val   = max(1, int(within_val_frac * n))
        n_train = max(1, int(within_train_frac * n))
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        val_ids.extend(rids[:n_val])
        train_ids.extend(rids[n_val:n_val + n_train])

    test_ids = []
    for tool in test_tools:
        test_ids.extend(by_tool[tool])

    return train_ids, val_ids, test_ids


# ============================================================================
# Surface holdout split
# ============================================================================

def split_surface_holdout(
    cache: Dict[Any, Dict[str, Any]],
    train_surfaces: List[str],
    test_surfaces: List[str],
    within_train_frac: float,
    within_val_frac: float,
    seed: int,
) -> Tuple[List[Any], List[Any], List[Any]]:
    """
    Split by surface condition.

    Train/val from runs with train_surfaces.
    Test from runs with test_surfaces.

    Returns: train_ids, val_ids, test_ids
    """
    rng        = random.Random(seed)
    by_surface = defaultdict(list)

    for rid, entry in cache.items():
        surface = get_surface(entry)
        if surface:
            by_surface[surface].append(rid)

    train_ids, val_ids = [], []
    for surface in train_surfaces:
        rids = by_surface[surface][:]
        rng.shuffle(rids)
        n       = len(rids)
        n_val   = max(1, int(within_val_frac * n))
        n_train = max(1, int(within_train_frac * n))
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        val_ids.extend(rids[:n_val])
        train_ids.extend(rids[n_val:n_val + n_train])

    test_ids = []
    for surface in test_surfaces:
        test_ids.extend(by_surface[surface])

    return train_ids, val_ids, test_ids


# ============================================================================
# Sensor stats
# ============================================================================

def estimate_sensor_stats(
    cache: Dict,
    run_ids: List[Any],
    sensor_order: List[str],
    max_points_per_run: int = 20000,
    seed: int = 0,
) -> Dict[str, Tuple[float, float]]:
    """Estimate per-sensor (mean, std) from training runs."""
    rng   = np.random.default_rng(seed)
    stats = {}
    for s in sensor_order:
        chunks = []
        for rid in run_ids:
            x = np.asarray(cache[rid]["raw"][s], dtype=np.float32)
            T = len(x)
            if T == 0:
                continue
            L     = min(max_points_per_run, T)
            start = int(rng.integers(0, max(1, T - L + 1)))
            chunks.append(x[start:start + L])
        if not chunks:
            stats[s] = (0.0, 1.0)
            continue
        allx     = np.concatenate(chunks)
        stats[s] = (float(allx.mean()), float(allx.std() + 1e-6))
    return stats


# ============================================================================
# Persistence
# ============================================================================

def save_split_indices(filepath, train_ids, val_ids, test_ids, metadata=None):
    import os
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
    data = {"train_ids": train_ids, "val_ids": val_ids,
            "test_ids": test_ids, "metadata": metadata or {}}
    with open(filepath, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved split: {filepath}")


def load_split_indices(filepath):
    with open(filepath, "rb") as f:
        return pickle.load(f)
