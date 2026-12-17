"""
Baseline anomaly scorers for the cross-sensor detection comparison.

Every scorer satisfies the same contract as the proposed reconstructor:

    fit(pooled_train, pooled_val, seed, device)   — clean data only
    score(pooled_run) -> Dict[variant, np.ndarray(n_windows,)]

where `pooled_run` is the shared block-pooled representation (below) and the
returned variants are:

    'agg'            aggregate score over all channels (deployment-realistic:
                     the method does not know which sensor is networked)
    'target:<S>'     score restricted to sensor S's feature rows (charitable:
                     grants the baseline the same "networked sensor is known
                     a priori" assumption the proposed method uses)

Downstream (two-stage percentile threshold, run-level decision, Type I/II,
AUROC) is the existing machinery in detection.py, untouched.

Shared representation — 32x block pooling
-----------------------------------------
The published baselines (USAD, TranAD, GDN) were designed for low-rate
multivariate telemetry (SWaT/WADI at ~1 Hz), not 200 kHz waveforms. Feeding
raw 2048-sample windows would be an unfair strawman. Each full-rate window
(2048 samples, stride 1024 — the same grid as the proposed method) is reduced
to a 64-step sequence by non-overlapping 32-sample block pooling; each block
contributes per-channel BLOCK MEAN and BLOCK RMS:

    mean  — preserves low-frequency structure and DC level (bias attacks)
    rms   — preserves the high-frequency energy envelope (AE/Mic content
            above the post-pooling Nyquist that plain decimation would erase)

4 sensors x 2 features = 8 feature rows, so one run (200,000 samples) becomes
an (8, 6250) array and window j covers pooled columns [32j, 32j+64) — exactly
aligned with the full-rate window grid used by the proposed method.
Normalization is per feature row (z-score) with statistics from the training
split only.

Methods
-------
SelfAEScorer      per-sensor undercomplete conv autoencoder (self-
                  reconstruction; the single-sensor paradigm, cf. Sakurada &
                  Yairi 2014; Malhotra et al. 2016).
USADScorer        UnSupervised Anomaly Detection (Audibert et al., KDD 2020).
                  Compact faithful reimplementation: shared encoder, two
                  decoders, two-phase adversarial training with 1/n weights.
TranADScorer      TranAD (Tuli et al., VLDB 2022). Compact reimplementation:
                  transformer encoder, two decoders, self-conditioning on the
                  phase-1 residual, 1/n adversarial schedule.
GDNScorer         Graph Deviation Network (Deng & Hooi, AAAI 2021). Node
                  embeddings, top-k learned graph, attention aggregation,
                  next-step forecasting; per-node median/IQR score
                  normalization from clean validation, max-over-nodes.
PCAScorer         PCA subspace on window vectors; SPE (Q-statistic) score —
                  the classical multivariate SPC baseline.
MahalanobisScorer Ledoit-Wolf covariance; squared Mahalanobis distance.
IForestScorer     Isolation Forest on window vectors.

All deep scorers train on clean training windows only; no attack information
is used anywhere (training, tuning, or thresholding).
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, List, Optional

# ============================================================================
# Shared pooled representation
# ============================================================================

POOL_FACTOR   = 32          # raw samples per block
WIN_POOLED    = 2048 // POOL_FACTOR   # 64 pooled steps per window
STRIDE_POOLED = 1024 // POOL_FACTOR   # 32 pooled steps per stride


def pool_run(raw: Dict[str, np.ndarray], sensor_order: List[str]) -> np.ndarray:
    """(n_sensors*2, n_blocks) block mean + block RMS per sensor."""
    rows = []
    for s in sensor_order:
        x = np.asarray(raw[s], dtype=np.float32)
        n = (len(x) // POOL_FACTOR) * POOL_FACTOR
        b = x[:n].reshape(-1, POOL_FACTOR)
        rows.append(b.mean(axis=1))
        rows.append(np.sqrt((b.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32))
    return np.stack(rows)


def sensor_rows(sensor: str, sensor_order: List[str]) -> List[int]:
    i = sensor_order.index(sensor)
    return [2 * i, 2 * i + 1]


def fit_pooled_stats(pooled_runs: List[np.ndarray]):
    """Per-row (mean, std) over concatenated pooled training runs."""
    allp = np.concatenate(pooled_runs, axis=1)
    mu   = allp.mean(axis=1)
    sd   = allp.std(axis=1) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


def normalize_pooled(pooled: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (pooled - mu[:, None]) / sd[:, None]


def window_view(arr: np.ndarray) -> np.ndarray:
    """(R, B) -> (n_win, R, WIN_POOLED) on the shared window grid."""
    R, B  = arr.shape
    n_win = (B - WIN_POOLED) // STRIDE_POOLED + 1
    idx   = np.arange(WIN_POOLED)[None, :] + STRIDE_POOLED * np.arange(n_win)[:, None]
    return arr[:, idx].transpose(1, 0, 2)


def _collect_windows(pooled_runs: Dict[Any, np.ndarray]) -> np.ndarray:
    """Stack windows from all runs: (N, R, WIN_POOLED)."""
    ws = [window_view(a) for a in pooled_runs.values()]
    return np.concatenate(ws, axis=0)


def _all_variant_keys(sensor_order: List[str]) -> List[str]:
    return ['agg'] + [f'target:{s}' for s in sensor_order]


# ============================================================================
# Base class — per-row window errors -> variants
# ============================================================================

class BaseScorer:
    """Scorers producing per-row per-window errors E (n_win, R)."""
    name = 'base'

    def __init__(self, sensor_order: List[str]):
        self.sensor_order = sensor_order
        self.device = 'cpu'

    def fit(self, pooled_train, pooled_val, seed, device):
        raise NotImplementedError

    def _window_errors(self, pooled: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def score(self, pooled: np.ndarray) -> Dict[str, np.ndarray]:
        E = self._window_errors(pooled)          # (n_win, R)
        out = {'agg': E.mean(axis=1)}
        for s in self.sensor_order:
            out[f'target:{s}'] = E[:, sensor_rows(s, self.sensor_order)].mean(axis=1)
        return out


def _train_torch(model, loss_fn, loader_train, loader_val, epochs, lr, device,
                 patience: Optional[int] = None, log_prefix: str = ''):
    """Generic Adam loop with optional early stopping on val loss."""
    opt  = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state, bad = float('inf'), None, 0
    for ep in range(1, epochs + 1):
        model.train()
        for xb in loader_train:
            xb = xb.to(device)
            opt.zero_grad()
            loss = loss_fn(model, xb, ep)
            loss.backward()
            opt.step()
        if loader_val is not None:
            model.eval()
            with torch.no_grad():
                vl = np.mean([loss_fn(model, xb.to(device), ep).item()
                              for xb in loader_val])
            if vl < best - 1e-7:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if patience is not None and bad > patience:
                    break
    if best_state is not None and patience is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _loader(x: np.ndarray, batch: int, shuffle: bool):
    t = torch.tensor(x, dtype=torch.float32)
    return torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(t), batch_size=batch, shuffle=shuffle,
        collate_fn=lambda b: torch.stack([r[0] for r in b]))


# ============================================================================
# 1. Per-sensor self-reconstruction autoencoder
# ============================================================================

class _ConvAE(nn.Module):
    """Undercomplete conv AE for one sensor's (2, 64) window. Latent dim 16."""
    def __init__(self, latent: int = 16):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(2, 32, 5, stride=2, padding=2), nn.GELU(),    # 32 x 32
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU(),   # 64 x 16
            nn.Flatten(), nn.Linear(64 * 16, latent))
        self.dec = nn.Sequential(
            nn.Linear(latent, 64 * 16), nn.GELU(), nn.Unflatten(1, (64, 16)),
            nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose1d(32, 2, 4, stride=2, padding=1))

    def forward(self, x):
        return self.dec(self.enc(x))


class SelfAEScorer(BaseScorer):
    name = 'self_ae'

    def __init__(self, sensor_order, latent=16, epochs=60, lr=1e-3,
                 batch=256, patience=8):
        super().__init__(sensor_order)
        self.latent, self.epochs, self.lr = latent, epochs, lr
        self.batch, self.patience = batch, patience
        self.models: Dict[str, _ConvAE] = {}

    def fit(self, pooled_train, pooled_val, seed, device):
        self.device = device
        Wtr = _collect_windows(pooled_train)    # (N, R, 64)
        Wva = _collect_windows(pooled_val)
        for s in self.sensor_order:
            torch.manual_seed(seed + 17 * self.sensor_order.index(s))
            rows = sensor_rows(s, self.sensor_order)
            m = _ConvAE(self.latent).to(device)
            loss = lambda model, xb, ep: ((model(xb) - xb) ** 2).mean()
            _train_torch(m, loss,
                         _loader(Wtr[:, rows, :], self.batch, True),
                         _loader(Wva[:, rows, :], self.batch, False),
                         self.epochs, self.lr, device, self.patience)
            self.models[s] = m

    def _window_errors(self, pooled):
        W = window_view(pooled)                 # (n_win, R, 64)
        E = np.zeros((W.shape[0], pooled.shape[0]), dtype=np.float64)
        with torch.no_grad():
            for s in self.sensor_order:
                rows = sensor_rows(s, self.sensor_order)
                x  = torch.tensor(W[:, rows, :], dtype=torch.float32).to(self.device)
                r  = ((self.models[s](x) - x) ** 2).mean(dim=2).cpu().numpy()  # (n_win, 2)
                E[:, rows] = r
        return E


# ============================================================================
# 2. USAD  (Audibert et al., KDD 2020)
# ============================================================================

class _USAD(nn.Module):
    def __init__(self, in_dim, z=64):
        super().__init__()
        h1, h2 = in_dim // 2, in_dim // 4
        def enc(): return nn.Sequential(
            nn.Linear(in_dim, h1), nn.ReLU(),
            nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, z), nn.ReLU())
        def dec(): return nn.Sequential(
            nn.Linear(z, h2), nn.ReLU(),
            nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, in_dim))
        self.E, self.D1, self.D2 = enc(), dec(), dec()

    def ae1(self, x): return self.D1(self.E(x))
    def ae2(self, x): return self.D2(self.E(x))
    def ae2ae1(self, x): return self.D2(self.E(self.ae1(x)))


class USADScorer(BaseScorer):
    name = 'usad'

    def __init__(self, sensor_order, z=64, epochs=60, lr=1e-3, batch=512,
                 alpha=0.5, beta=0.5, clip_grad=1.0, minmax=True):
        super().__init__(sensor_order)
        self.z, self.epochs, self.lr, self.batch = z, epochs, lr, batch
        self.alpha, self.beta = alpha, beta
        self.clip_grad = clip_grad
        # USAD's original pipeline min-max scales inputs to [0,1]; the shared
        # pooled representation is z-scored, so we apply that per-feature
        # rescaling here (a monotone transform of the SAME features — no extra
        # information, only the scaling the method was designed for).
        self.minmax = minmax
        self._lo = self._hi = None
        self.model: Optional[_USAD] = None
        self.R = None
        self.fit_diagnostics = {}

    def _scale(self, X, fit=False):
        if not self.minmax:
            return X
        if fit:
            self._lo, self._hi = X.min(axis=0), X.max(axis=0)
        rng = np.maximum(self._hi - self._lo, 1e-6)
        return np.clip((X - self._lo) / rng, 0.0, 1.0)

    def fit(self, pooled_train, pooled_val, seed, device):
        self.device = device
        torch.manual_seed(seed)
        Wtr = _collect_windows(pooled_train)
        Wva = _collect_windows(pooled_val)
        self.R = Wtr.shape[1]
        Xtr = self._scale(Wtr.reshape(len(Wtr), -1), fit=True)
        Xva = torch.tensor(self._scale(Wva.reshape(len(Wva), -1)),
                           dtype=torch.float32).to(device)
        m   = _USAD(Xtr.shape[1], self.z).to(device)
        o1  = torch.optim.Adam(list(m.E.parameters()) + list(m.D1.parameters()), lr=self.lr)
        o2  = torch.optim.Adam(list(m.E.parameters()) + list(m.D2.parameters()), lr=self.lr)
        loader = _loader(Xtr, self.batch, True)
        # Published two-phase 1/n objective (Audibert et al., Eq. 7-8) is kept
        # verbatim. Phase 2 MAXIMISES an unbounded term,
        # -(1-1/n)*||x - AE2(AE1(x))||^2, whose weight (1-1/n) grows with the
        # epoch index, so on this data training walks steadily to infinity:
        # without intervention validation scores reach ~1e13, and with gradient
        # clipping alone they still reach ~1e9 (audit F2/F2b).
        # Two stabilisers, neither of which alters the objective:
        #   (i)  gradient-norm clipping (max_norm=1.0, as in the proposed
        #        method's own training loop) bounds the step size;
        #   (ii) CLEAN-VALIDATION MODEL SELECTION: the returned weights are the
        #        epoch minimising AE1's reconstruction error on clean validation
        #        data. This is a clean-data-only criterion, the same kind of
        #        selection already granted to the per-sensor autoencoder (early
        #        stopping) and to GDN (top-k). No attack data is involved.
        best_val, best_state, best_ep = float('inf'), None, 0
        for ep in range(1, self.epochs + 1):
            m.train()
            w1, w2 = 1.0 / ep, 1.0 - 1.0 / ep
            for xb in loader:
                xb = xb.to(device)
                r1, r21 = m.ae1(xb), m.ae2ae1(xb)
                l1 = w1 * ((xb - r1) ** 2).mean() + w2 * ((xb - r21) ** 2).mean()
                o1.zero_grad(); l1.backward()
                if self.clip_grad:
                    torch.nn.utils.clip_grad_norm_(
                        list(m.E.parameters()) + list(m.D1.parameters()), self.clip_grad)
                o1.step()
                r2, r21 = m.ae2(xb), m.ae2ae1(xb)
                l2 = w1 * ((xb - r2) ** 2).mean() - w2 * ((xb - r21) ** 2).mean()
                o2.zero_grad(); l2.backward()
                if self.clip_grad:
                    torch.nn.utils.clip_grad_norm_(
                        list(m.E.parameters()) + list(m.D2.parameters()), self.clip_grad)
                o2.step()
            # clean-validation model selection on AE1 reconstruction error
            m.eval()
            with torch.no_grad():
                v_ae1 = ((Xva - m.ae1(Xva)) ** 2).mean().item()
                v_score = (self.alpha * (Xva - m.ae1(Xva)) ** 2
                           + self.beta * (Xva - m.ae2ae1(Xva)) ** 2).mean().item()
            if np.isfinite(v_ae1) and v_ae1 < best_val:
                best_val, best_ep = v_ae1, ep
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            if ep in (1, max(1, self.epochs // 2), self.epochs):
                self.fit_diagnostics[f'val_score_epoch_{ep}'] = float(v_score)
                self.fit_diagnostics[f'val_ae1_epoch_{ep}'] = float(v_ae1)

        final_score = self.fit_diagnostics.get(f'val_score_epoch_{self.epochs}', 0.0)
        if best_state is not None:
            m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            sel_score = (self.alpha * (Xva - m.ae1(Xva)) ** 2
                         + self.beta * (Xva - m.ae2ae1(Xva)) ** 2).mean().item()
        self.model = m
        self.fit_diagnostics.update({
            'selected_epoch': best_ep,
            'selected_val_ae1_mse': float(best_val),
            'selected_val_score': float(sel_score),
            'final_epoch_val_score': float(final_score),
            'training_diverged_before_selection': bool(final_score > 1e6),
            'selected_model_diverged': bool(sel_score > 1e6),
        })

    def _window_errors(self, pooled):
        W = window_view(pooled)
        X = torch.tensor(self._scale(W.reshape(len(W), -1)),
                         dtype=torch.float32).to(self.device)
        with torch.no_grad():
            se = (self.alpha * (X - self.model.ae1(X)) ** 2
                  + self.beta * (X - self.model.ae2ae1(X)) ** 2).cpu().numpy()
        return se.reshape(len(W), self.R, WIN_POOLED).mean(axis=2)


# ============================================================================
# 3. TranAD  (Tuli et al., VLDB 2022)
# ============================================================================

class _PosEnc(nn.Module):
    def __init__(self, d, max_len=512):
        super().__init__()
        pe  = torch.zeros(max_len, d)
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-np.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, x):          # x: (B, T, d)
        return x + self.pe[:x.shape[1]][None]


class _TranAD(nn.Module):
    """Encoder + two decoders with self-conditioning on the phase-1 residual."""
    def __init__(self, feats, d=64, heads=4, layers=2, ff=256):
        super().__init__()
        self.inp  = nn.Linear(2 * feats, d)
        self.pos  = _PosEnc(d)
        enc_layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1,
                                               batch_first=True)
        self.enc  = nn.TransformerEncoder(enc_layer, layers)
        self.dec1 = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, feats))
        self.dec2 = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, feats))

    def _encode(self, w, c):
        z = self.pos(self.inp(torch.cat([w, c], dim=2)))
        return self.enc(z)

    def forward(self, w):          # w: (B, T, F)
        c0 = torch.zeros_like(w)
        z  = self._encode(w, c0)
        o1, o2 = self.dec1(z), self.dec2(z)
        c1 = (w - o1) ** 2                     # focus score
        o2_hat = self.dec2(self._encode(w, c1))
        return o1, o2, o2_hat


class TranADScorer(BaseScorer):
    name = 'tranad'

    def __init__(self, sensor_order, d=64, epochs=40, lr=1e-3, batch=256):
        super().__init__(sensor_order)
        self.d, self.epochs, self.lr, self.batch = d, epochs, lr, batch
        self.model: Optional[_TranAD] = None

    def fit(self, pooled_train, pooled_val, seed, device):
        self.device = device
        torch.manual_seed(seed)
        Wtr = _collect_windows(pooled_train).transpose(0, 2, 1)   # (N, T, F)
        Wva = _collect_windows(pooled_val).transpose(0, 2, 1)
        m = _TranAD(Wtr.shape[2], self.d).to(device)

        def loss(model, xb, ep):   # 1/n adversarial schedule (paper Eq. 9)
            o1, o2, o2h = model(xb)
            w1 = 1.0 / ep
            l_d1 = w1 * ((o1 - xb) ** 2).mean() + (1 - w1) * ((o2h - xb) ** 2).mean()
            l_d2 = w1 * ((o2 - xb) ** 2).mean() - (1 - w1) * ((o2h - xb) ** 2).mean()
            return l_d1 + l_d2

        _train_torch(m, loss, _loader(Wtr, self.batch, True),
                     _loader(Wva, self.batch, False),
                     self.epochs, self.lr, device, patience=8)
        self.model = m

    def _window_errors(self, pooled):
        W = window_view(pooled).transpose(0, 2, 1)                # (n_win, T, F)
        X = torch.tensor(W, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            o1, _, o2h = self.model(X)
            se = (0.5 * (X - o1) ** 2 + 0.5 * (X - o2h) ** 2).cpu().numpy()
        return se.mean(axis=1)                                    # (n_win, F)


# ============================================================================
# 4. GDN  (Deng & Hooi, AAAI 2021)
# ============================================================================

class _GDN(nn.Module):
    def __init__(self, n_nodes, w, d=64, emb=32, topk=5):
        super().__init__()
        self.n, self.w, self.topk = n_nodes, w, topk
        self.emb  = nn.Parameter(torch.randn(n_nodes, emb))
        self.win  = nn.Linear(w, d)
        self.att  = nn.Linear(2 * (d + emb), 1)
        self.out  = nn.Sequential(nn.Linear(d + emb, d), nn.ReLU(), nn.Linear(d, 1))

    def adjacency(self):
        e = self.emb / (self.emb.norm(dim=1, keepdim=True) + 1e-8)
        sim = e @ e.t()
        sim.fill_diagonal_(-2.0)                       # self excluded from candidates
        idx = sim.topk(self.topk, dim=1).indices       # (n, k)
        mask = torch.zeros(self.n, self.n, dtype=torch.bool, device=sim.device)
        mask.scatter_(1, idx, True)
        mask.fill_diagonal_(True)                      # self included in aggregation
        return mask

    def forward(self, x):        # x: (B, n, w) node histories
        B = x.shape[0]
        v = self.win(x)                                # (B, n, d)
        g = torch.cat([v, self.emb[None].expand(B, -1, -1)], dim=2)   # (B, n, d+emb)
        gi = g[:, :, None, :].expand(B, self.n, self.n, -1)
        gj = g[:, None, :, :].expand(B, self.n, self.n, -1)
        scores = self.att(torch.cat([gi, gj], dim=3)).squeeze(3)      # (B, n, n)
        scores = nn.functional.leaky_relu(scores, 0.2)
        mask   = self.adjacency()[None]
        scores = scores.masked_fill(~mask, float('-inf'))
        alpha  = torch.softmax(scores, dim=2)
        z = torch.relu(torch.einsum('bij,bjd->bid', alpha, v))        # (B, n, d)
        h = torch.cat([z, self.emb[None].expand(B, -1, -1)], dim=2)
        return self.out(h).squeeze(2)                  # (B, n) next-step prediction


class GDNScorer(BaseScorer):
    name = 'gdn'

    def __init__(self, sensor_order, w=16, d=64, emb=32, topk=None,
                 topk_grid=(2, 3, 5), epochs=25, lr=1e-3, batch=4096,
                 train_stride=3):
        super().__init__(sensor_order)
        self.w, self.d, self.embdim = w, d, emb
        self.topk, self.topk_grid = topk, topk_grid
        self.epochs, self.lr, self.batch = epochs, lr, batch
        self.train_stride = train_stride
        self.model: Optional[_GDN] = None
        self.med = None
        self.iqr = None
        self.fit_diagnostics = {}

    @staticmethod
    def _sliding(arr, w, stride):
        """arr (R, B) -> X (M, R, w), y (M, R) next-step targets."""
        R, B = arr.shape
        ts   = np.arange(w, B, stride)
        X    = np.stack([arr[:, t - w:t] for t in ts])
        y    = np.stack([arr[:, t] for t in ts])
        return X.astype(np.float32), y.astype(np.float32)

    def fit(self, pooled_train, pooled_val, seed, device):
        self.device = device
        Xs, ys = [], []
        for a in pooled_train.values():
            X, y = self._sliding(a, self.w, self.train_stride)
            Xs.append(X); ys.append(y)
        X = np.concatenate(Xs); y = np.concatenate(ys)
        Xv, yv = [], []
        for a in pooled_val.values():
            xx, yy = self._sliding(a, self.w, self.train_stride)
            Xv.append(xx); yv.append(yy)
        Xv = torch.tensor(np.concatenate(Xv)); yv = torch.tensor(np.concatenate(yv))
        n_nodes = X.shape[1]
        ds = torch.utils.data.TensorDataset(torch.tensor(X), torch.tensor(y))
        dl = torch.utils.data.DataLoader(ds, batch_size=self.batch, shuffle=True)

        # top-k selected on CLEAN VALIDATION forecast MSE (no attack information).
        # With only n_nodes=8, a large k makes the learned graph nearly complete
        # and GDN's sparse-structure inductive bias inactive; the grid lets the
        # method choose its own sparsity. See PAPER1_COMPLETION_AUDIT.md.
        grid = [self.topk] if self.topk is not None else list(self.topk_grid)
        best = (float('inf'), None, None)
        for k in grid:
            torch.manual_seed(seed)
            m = _GDN(n_nodes, self.w, self.d, self.embdim, min(k, n_nodes - 1)).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=self.lr)
            for _ in range(self.epochs):
                m.train()
                for xb, yb in dl:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    loss = ((m(xb) - yb) ** 2).mean()
                    loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = np.mean([((m(Xv[i:i+8192].to(device)) - yv[i:i+8192].to(device)) ** 2
                               ).mean().item() for i in range(0, len(Xv), 8192)])
            self.fit_diagnostics[f'val_forecast_mse_topk_{k}'] = float(vl)
            if vl < best[0]:
                best = (vl, k, m)
        self.fit_diagnostics['selected_topk'] = best[1]
        self.fit_diagnostics['n_nodes'] = int(n_nodes)
        self.topk = best[1]
        m = best[2]
        self.model = m
        # per-node median/IQR normalization from clean validation errors
        errs = [self._raw_errors(a) for a in pooled_val.values()]
        E = np.concatenate([e[self.w:] for e in errs], axis=0)   # skip warm-up NaNs
        self.med = np.median(E, axis=0)
        q75, q25 = np.percentile(E, 75, axis=0), np.percentile(E, 25, axis=0)
        self.iqr = (q75 - q25) + 1e-6

    def _raw_errors(self, pooled):
        """(B, n) absolute next-step errors; first w rows are NaN (warm-up)."""
        R, B = pooled.shape
        X, y = self._sliding(pooled, self.w, 1)
        errs = np.full((B, R), np.nan, dtype=np.float64)
        with torch.no_grad():
            preds = []
            xb_t = torch.tensor(X)
            for i in range(0, len(xb_t), 8192):
                preds.append(self.model(xb_t[i:i + 8192].to(self.device)).cpu().numpy())
        errs[self.w:self.w + len(X)] = np.abs(np.concatenate(preds) - y)
        return errs

    def score(self, pooled):
        import warnings
        warnings.filterwarnings('ignore', message='All-NaN slice encountered')
        errs = self._raw_errors(pooled)                 # (B, n) with warm-up NaNs
        norm = (errs - self.med[None]) / self.iqr[None]
        n_win = (pooled.shape[1] - WIN_POOLED) // STRIDE_POOLED + 1
        out = {}
        agg_t = np.nanmax(norm, axis=1)                 # max over nodes per step
        out['agg'] = np.array([np.nanmean(agg_t[j * STRIDE_POOLED:
                                                j * STRIDE_POOLED + WIN_POOLED])
                               for j in range(n_win)])
        for s in self.sensor_order:
            rows = sensor_rows(s, self.sensor_order)
            st = np.nanmax(norm[:, rows], axis=1)
            out[f'target:{s}'] = np.array([np.nanmean(st[j * STRIDE_POOLED:
                                                         j * STRIDE_POOLED + WIN_POOLED])
                                           for j in range(n_win)])
        return {k: np.nan_to_num(v, nan=0.0) for k, v in out.items()}


# ============================================================================
# 5-7. Classical scorers
# ============================================================================

class PCAScorer(BaseScorer):
    name = 'pca'

    def __init__(self, sensor_order, var_kept=0.95):
        super().__init__(sensor_order)
        self.var_kept = var_kept
        self.pca = None
        self.R = None

    def fit(self, pooled_train, pooled_val, seed, device):
        from sklearn.decomposition import PCA
        W = _collect_windows(pooled_train)
        self.R = W.shape[1]
        X = W.reshape(len(W), -1)
        self.pca = PCA(n_components=self.var_kept, svd_solver='full',
                       random_state=seed).fit(X)

    def _window_errors(self, pooled):
        W = window_view(pooled)
        X = W.reshape(len(W), -1)
        Xh = self.pca.inverse_transform(self.pca.transform(X))
        se = (X - Xh) ** 2
        return se.reshape(len(W), self.R, WIN_POOLED).mean(axis=2)


class MahalanobisScorer(BaseScorer):
    """Joint Ledoit-Wolf Mahalanobis (agg) + per-sensor covariances (target)."""
    name = 'mahalanobis'

    def __init__(self, sensor_order):
        super().__init__(sensor_order)
        self.cov_all = None
        self.cov_sensor = {}

    def fit(self, pooled_train, pooled_val, seed, device):
        from sklearn.covariance import LedoitWolf
        W = _collect_windows(pooled_train)
        X = W.reshape(len(W), -1)
        self.cov_all = LedoitWolf().fit(X)
        for s in self.sensor_order:
            rows = sensor_rows(s, self.sensor_order)
            Xs = W[:, rows, :].reshape(len(W), -1)
            self.cov_sensor[s] = LedoitWolf().fit(Xs)

    def score(self, pooled):
        W = window_view(pooled)
        X = W.reshape(len(W), -1)
        out = {'agg': self.cov_all.mahalanobis(X)}
        for s in self.sensor_order:
            rows = sensor_rows(s, self.sensor_order)
            Xs = W[:, rows, :].reshape(len(W), -1)
            out[f'target:{s}'] = self.cov_sensor[s].mahalanobis(Xs)
        return out


class IForestScorer(BaseScorer):
    """Isolation Forest; higher score = more anomalous (negated sklearn score)."""
    name = 'iforest'

    def __init__(self, sensor_order, n_estimators=300, max_samples=1024):
        super().__init__(sensor_order)
        self.n_estimators, self.max_samples = n_estimators, max_samples
        self.forest_all = None
        self.forest_sensor = {}

    def fit(self, pooled_train, pooled_val, seed, device):
        from sklearn.ensemble import IsolationForest
        W = _collect_windows(pooled_train)
        X = W.reshape(len(W), -1)
        kw = dict(n_estimators=self.n_estimators,
                  max_samples=min(self.max_samples, len(X)), random_state=seed)
        self.forest_all = IsolationForest(**kw).fit(X)
        for s in self.sensor_order:
            rows = sensor_rows(s, self.sensor_order)
            Xs = W[:, rows, :].reshape(len(W), -1)
            self.forest_sensor[s] = IsolationForest(**kw).fit(Xs)

    def score(self, pooled):
        W = window_view(pooled)
        X = W.reshape(len(W), -1)
        out = {'agg': -self.forest_all.score_samples(X)}
        for s in self.sensor_order:
            rows = sensor_rows(s, self.sensor_order)
            Xs = W[:, rows, :].reshape(len(W), -1)
            out[f'target:{s}'] = -self.forest_sensor[s].score_samples(Xs)
        return out


# ============================================================================
# Registry
# ============================================================================

def make_scorers(sensor_order: List[str], methods: List[str],
                 smoke: bool = False) -> List[BaseScorer]:
    reg = {
        'self_ae':     lambda: SelfAEScorer(sensor_order),
        'usad':        lambda: USADScorer(sensor_order),
        'tranad':      lambda: TranADScorer(sensor_order),
        'gdn':         lambda: GDNScorer(sensor_order),
        'pca':         lambda: PCAScorer(sensor_order),
        'mahalanobis': lambda: MahalanobisScorer(sensor_order),
        'iforest':     lambda: IForestScorer(sensor_order),
    }
    scorers = [reg[m]() for m in methods]
    if smoke:
        for sc in scorers:
            for attr, val in (('epochs', 2), ('n_estimators', 20)):
                if hasattr(sc, attr):
                    setattr(sc, attr, val)
    return scorers


METHOD_SEED_OFFSET = {'self_ae': 0, 'usad': 10, 'tranad': 20, 'gdn': 30,
                      'pca': 40, 'mahalanobis': 50, 'iforest': 60}


def baseline_seed(base_seed: int, split_mode: str, split_idx: int, method: str) -> int:
    mode_offset = {"stratified": 0, "tool_holdout": 100000,
                   "surface_holdout": 200000}.get(split_mode, 0)
    return base_seed + 700000 + mode_offset + 2000 * split_idx \
        + METHOD_SEED_OFFSET.get(method, 99)
