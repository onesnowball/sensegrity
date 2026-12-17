import random
import numpy as np
import torch
import os
import json


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class NumpyEncoder(json.JSONEncoder):
    """
    JSON encoder that handles numpy scalar and array types.

    Without this, saving results dicts that contain np.float32, np.int64,
    np.ndarray etc. raises TypeError at json.dump time.
    """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def save_json(data: dict, filepath: str):
    """Save dictionary to JSON file (handles numpy types)"""
    os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)
    print(f"Saved JSON: {filepath}")


def load_json(filepath: str) -> dict:
    """Load dictionary from JSON file"""
    with open(filepath, "r") as f:
        return json.load(f)
