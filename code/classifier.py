"""
DWT-based 9-class welding classifier — full and fallback (3-sensor) variants.

Full classifier:     in_dim=528  (4 sensors x 11 x 12)
Fallback classifier: in_dim=396  (3 sensors x 11 x 12)

Fallback classifiers are trained once per stratified split and saved as:
    {results_dir}/classifiers/fallback_{missing_sensor}_split{split_idx}.pth

Both full and fallback use identical architecture: in → 150 → 100 → 50 → 9
"""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Any, Optional
from dwt_features import extract_dwt_features_all_sensors


# ============================================================================
# Model architecture
# ============================================================================

class DWTClassifier(nn.Module):
    """
    DWT-based 9-class welding classifier.
    Full:     in_dim=528  (4 x 11 x 12)
    Fallback: in_dim=396  (3 x 11 x 12)
    """

    def __init__(self, in_dim: int = 528, num_classes: int = 9):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 150),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(150, 100),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(50, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================================
# Dataset
# ============================================================================

class ClassifierDataset(Dataset):
    def __init__(
        self,
        cache: Dict,
        run_ids: List[Any],
        sensor_order: List[str],
        scaler: Optional[StandardScaler] = None,
        wavelet: str = "db4",
        dwt_level: int = 11,
    ):
        features_list = []
        labels_list   = []

        for rid in run_ids:
            features = extract_dwt_features_all_sensors(
                cache[rid]['raw'], sensor_order,
                wavelet=wavelet, level=dwt_level,
            )
            label = cache[rid]['meta']['Label']
            features_list.append(features)
            labels_list.append(label)

        X = np.stack(features_list)
        y = np.array(labels_list)

        if scaler is None:
            self.scaler  = StandardScaler()
            X_scaled     = self.scaler.fit_transform(X)
        else:
            self.scaler  = scaler
            X_scaled     = self.scaler.transform(X)

        self.samples = [(X_scaled[i], y[i]) for i in range(len(X_scaled))]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# ============================================================================
# Internal training loop
# ============================================================================

def _train_classifier_internal(
    cache: Dict,
    train_ids: List[Any],
    val_ids: List[Any],
    sensor_order: List[str],
    in_dim: int,
    num_classes: int,
    batch_size: int,
    lr: float,
    epochs: int,
    patience: int,
    device: str,
    wavelet: str,
    dwt_level: int,
    label: str = "",
) -> Tuple[DWTClassifier, StandardScaler]:
    print(f"\n  Training DWT Classifier [{label}]  "
          f"sensors={sensor_order}  in_dim={in_dim}")

    train_dataset = ClassifierDataset(
        cache, train_ids, sensor_order,
        scaler=None, wavelet=wavelet, dwt_level=dwt_level)
    val_dataset = ClassifierDataset(
        cache, val_ids, sensor_order,
        scaler=train_dataset.scaler, wavelet=wavelet, dwt_level=dwt_level)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

    print(f"  Train: {len(train_dataset)}  Val: {len(val_dataset)}")

    model     = DWTClassifier(in_dim=in_dim, num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state   = None
    bad_epochs   = 0

    for epoch in range(epochs):
        model.train()
        train_correct = train_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss   = criterion(logits, y)
            loss.backward()
            optimizer.step()
            preds          = torch.argmax(logits, dim=1)
            train_correct += (preds == y).sum().item()
            train_total   += len(y)
        train_acc = train_correct / train_total

        model.eval()
        val_correct = val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds       = torch.argmax(model(x), dim=1)
                val_correct += (preds == y).sum().item()
                val_total   += len(y)
        val_acc = val_correct / val_total

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:03d}/{epochs} | "
                  f"Train={train_acc:.1%}  Val={val_acc:.1%}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.cpu() for k, v in model.state_dict().items()}
            bad_epochs   = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    print(f"  Best val accuracy: {best_val_acc:.1%}")
    return model, train_dataset.scaler


# ============================================================================
# Public API — full classifier
# ============================================================================

def train_classifier(
    cache: Dict,
    train_ids: List[Any],
    val_ids: List[Any],
    sensor_order: List[str],
    in_dim: int = 528,
    num_classes: int = 9,
    batch_size: int = 54,
    lr: float = 1e-3,
    epochs: int = 100,
    patience: int = 10,
    device: str = "cuda",
    wavelet: str = "db4",
    dwt_level: int = 11,
) -> Tuple[DWTClassifier, StandardScaler]:
    return _train_classifier_internal(
        cache, train_ids, val_ids, sensor_order,
        in_dim, num_classes, batch_size, lr, epochs, patience,
        device, wavelet, dwt_level, label="full",
    )


def classify_run(
    run_raw: Dict[str, np.ndarray],
    model: DWTClassifier,
    scaler: StandardScaler,
    sensor_order: List[str],
    wavelet: str = "db4",
    dwt_level: int = 11,
    device: str = "cuda",
) -> int:
    features        = extract_dwt_features_all_sensors(
        run_raw, sensor_order, wavelet, dwt_level)
    features_scaled = scaler.transform(features.reshape(1, -1))
    model.eval()
    with torch.no_grad():
        x    = torch.tensor(features_scaled, dtype=torch.float32).to(device)
        pred = torch.argmax(model(x), dim=1).item()
    return pred


def compute_accuracy(
    cache: Dict,
    run_ids: List[Any],
    model: DWTClassifier,
    scaler: StandardScaler,
    sensor_order: List[str],
    wavelet: str = "db4",
    dwt_level: int = 11,
    device: str = "cuda",
) -> float:
    correct = total = 0
    for rid in run_ids:
        true_label = cache[rid]["meta"]["Label"]
        pred_label = classify_run(
            cache[rid]["raw"], model, scaler,
            sensor_order, wavelet, dwt_level, device)
        if pred_label == true_label:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0


# ============================================================================
# Public API — fallback classifiers (one per missing sensor, per split)
# ============================================================================

def train_all_fallback_classifiers(
    cache: Dict,
    train_ids: List[Any],
    val_ids: List[Any],
    full_sensor_order: List[str],
    results_dir: str,
    num_classes: int = 9,
    batch_size: int = 54,
    lr: float = 1e-3,
    epochs: int = 100,
    patience: int = 10,
    device: str = "cuda",
    wavelet: str = "db4",
    dwt_level: int = 11,
    split_idx: int = 0,
) -> Dict[str, Tuple[DWTClassifier, StandardScaler]]:
    """
    Train one fallback classifier per sensor for a given stratified split.

    Saved as:
        {results_dir}/classifiers/fallback_{missing_sensor}_split{split_idx}.pth

    Returns Dict mapping missing_sensor -> (model, scaler).
    """
    fallbacks       = {}
    fallback_in_dim = (len(full_sensor_order) - 1) * dwt_level * 12  # 396

    for missing_sensor in full_sensor_order:
        save_path = os.path.join(
            results_dir, "classifiers",
            f"fallback_{missing_sensor}_split{split_idx}.pth")

        degraded_sensor_order = [s for s in full_sensor_order if s != missing_sensor]

        if os.path.exists(save_path):
            print(f"  Loading existing fallback (missing={missing_sensor}, "
                  f"split={split_idx})...")
            checkpoint = torch.load(save_path, map_location='cpu',
                                    weights_only=False)
            model      = DWTClassifier(in_dim=fallback_in_dim,
                                       num_classes=num_classes)
            model.load_state_dict(checkpoint['model_state_dict'])
            model      = model.to(device)
            scaler     = checkpoint['scaler']
        else:
            print(f"\n  Training fallback (missing={missing_sensor}, "
                  f"split={split_idx})...")
            model, scaler = _train_classifier_internal(
                cache, train_ids, val_ids,
                sensor_order  = degraded_sensor_order,
                in_dim        = fallback_in_dim,
                num_classes   = num_classes,
                batch_size    = batch_size,
                lr            = lr,
                epochs        = epochs,
                patience      = patience,
                device        = device,
                wavelet       = wavelet,
                dwt_level     = dwt_level,
                label         = f"fallback_no_{missing_sensor}_split{split_idx}",
            )
            torch.save({
                'model_state_dict': model.state_dict(),
                'scaler':           scaler,
                'missing_sensor':   missing_sensor,
                'split_idx':        split_idx,
            }, save_path)
            print(f"  Saved fallback: {save_path}")

        fallbacks[missing_sensor] = (model, scaler)

    return fallbacks


def classify_run_degraded(
    run_raw: Dict[str, np.ndarray],
    missing_sensor: str,
    fallback_model: DWTClassifier,
    fallback_scaler: StandardScaler,
    full_sensor_order: List[str],
    wavelet: str = "db4",
    dwt_level: int = 11,
    device: str = "cuda",
) -> int:
    """Classify using 3-sensor fallback, ignoring the compromised sensor."""
    degraded_sensor_order = [s for s in full_sensor_order if s != missing_sensor]
    features        = extract_dwt_features_all_sensors(
        run_raw, degraded_sensor_order, wavelet, dwt_level)
    features_scaled = fallback_scaler.transform(features.reshape(1, -1))
    fallback_model.eval()
    with torch.no_grad():
        x    = torch.tensor(features_scaled, dtype=torch.float32).to(device)
        pred = torch.argmax(fallback_model(x), dim=1).item()
    return pred


def compute_accuracy_degraded(
    cache: Dict,
    run_ids: List[Any],
    missing_sensor: str,
    fallback_model: DWTClassifier,
    fallback_scaler: StandardScaler,
    full_sensor_order: List[str],
    wavelet: str = "db4",
    dwt_level: int = 11,
    device: str = "cuda",
) -> float:
    correct = total = 0
    for rid in run_ids:
        true_label = cache[rid]["meta"]["Label"]
        pred_label = classify_run_degraded(
            cache[rid]["raw"], missing_sensor,
            fallback_model, fallback_scaler,
            full_sensor_order, wavelet, dwt_level, device)
        if pred_label == true_label:
            correct += 1
        total += 1
    return correct / total if total > 0 else 0.0
