import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from typing import List, Dict, Tuple, Optional


# ============================================================================
# Context encoder — summarises previous window into a fixed-size vector
# ============================================================================

class ContextEncoder(nn.Module):
    """
    Encodes previous-window sensor data into a fixed-size context vector.

    3-layer dilated CNN (dilations 1, 4, 16) with increasing receptive field,
    followed by global average pooling to collapse the time dimension.

    Input:  [B, n_sensors, window_size]
    Output: [B, context_dim]
    """

    def __init__(self, n_sensors: int, context_dim: int = 128, kernel_size: int = 3):
        super().__init__()
        mid = context_dim // 2
        self.net = nn.Sequential(
            nn.Conv1d(n_sensors, mid, kernel_size, padding=kernel_size // 2),
            nn.ReLU(),
            nn.Conv1d(mid, mid, kernel_size,
                      dilation=4, padding=4 * (kernel_size - 1) // 2),
            nn.ReLU(),
            nn.Conv1d(mid, context_dim, kernel_size,
                      dilation=16, padding=16 * (kernel_size - 1) // 2),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)                    # [B, context_dim, L]
        return self.pool(h).squeeze(-1)    # [B, context_dim]


# ============================================================================
# FiLM — Feature-wise Linear Modulation
# ============================================================================

class FiLM(nn.Module):
    """
    Conditions channel activations on a context vector via scale + shift.

    For context vector c: h ← (1 + γ(c)) * h + β(c)
    The (1 + γ) formulation initialises close to identity, stabilising early training.

    Input:  x [B, C, L],  context [B, context_dim]
    Output: [B, C, L]
    """

    def __init__(self, context_dim: int, channels: int):
        super().__init__()
        self.to_gamma = nn.Linear(context_dim, channels)
        self.to_beta  = nn.Linear(context_dim, channels)
        # Initialise near identity
        nn.init.zeros_(self.to_gamma.weight)
        nn.init.zeros_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight)
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        gamma = self.to_gamma(context).unsqueeze(-1)   # [B, C, 1]
        beta  = self.to_beta(context).unsqueeze(-1)    # [B, C, 1]
        return (1.0 + gamma) * x + beta


# ============================================================================
# Gated residual block — WaveNet-style with FiLM conditioning
# ============================================================================

class GatedResidualBlock(nn.Module):
    """
    WaveNet-style gated dilated convolution with FiLM context conditioning.

    Activation:  h = tanh(W_f * x) ⊙ sigmoid(W_g * x)
    FiLM is applied to the filter stream before the gate multiplication.
    The sigmoid gate learns to suppress activations when the model is uncertain.

    Outputs two tensors:
      residual: skip + input (same shape as input, passed to next block)
      skip:     projected to skip_channels (accumulated across all blocks for output)
    """

    def __init__(
        self,
        channels: int,
        skip_channels: int,
        context_dim: int,
        dilation: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv_filter = nn.Conv1d(channels, channels, kernel_size,
                                     dilation=dilation, padding=pad)
        self.conv_gate   = nn.Conv1d(channels, channels, kernel_size,
                                     dilation=dilation, padding=pad)
        self.film        = FiLM(context_dim, channels)
        self.dropout     = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.res_proj    = nn.Conv1d(channels, channels, 1)
        self.skip_proj   = nn.Conv1d(channels, skip_channels, 1)
        self.bn          = nn.BatchNorm1d(channels)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_f = self.film(self.conv_filter(x), context)   # filter stream, FiLM conditioned
        h_g = self.conv_gate(x)                          # gate stream
        h   = torch.tanh(h_f) * torch.sigmoid(h_g)      # gated activation
        h   = self.dropout(h)
        residual = self.bn(self.res_proj(h) + x)         # residual connection
        skip     = self.skip_proj(h)                     # skip output
        return residual, skip


# ============================================================================
# Gradient reversal layer — for adversarial discriminator
# ============================================================================

class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Identity on the forward pass; negates and scales gradients on backward.
    Used to make the reconstructor adversarial against the class discriminator.
    """
    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFn.apply(x, self.lambda_)


# ============================================================================
# Class discriminator — predicts welding class from reconstructor hidden state
# ============================================================================

class ClassDiscriminator(nn.Module):
    """
    Predicts the welding class label from the reconstructor's pooled skip-sum.

    Placed after a GradientReversalLayer so that gradients flowing back into
    the reconstructor are negated, forcing it to learn class-invariant features.

    Input:  [B, skip_channels]   (pooled hidden state from reconstructor)
    Output: [B, num_classes]     (class logits)
    """

    def __init__(self, in_channels: int, num_classes: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================================
# Main reconstructor
# ============================================================================

class SignalReconstructor(nn.Module):
    """
    Improved dilated CNN reconstructor with context encoder + FiLM conditioning.

    External input layout unchanged:
      [B, 2*n_sensors + 1, window_size]
      channels [0 : n]       current window, normalised input sensors
      channels [n : 2n]      previous window, same sensors (zeros for t=0)
      channel  [2n]          positional encoding

    Internally:
      - prev channels  → ContextEncoder → context vector
      - curr + pos     → input_proj → stack of GatedResidualBlocks (FiLM conditioned)
      - skip outputs   → summed → output_net → [B, window_size]

    When return_hidden=True, also returns the globally-pooled skip-sum
    [B, skip_channels] for use by the adversarial discriminator.
    """

    def __init__(
        self,
        n_input_sensors: int = 3,
        hidden: int = 128,
        skip_channels: int = 64,
        context_dim: int = 128,
        dilations: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_input_sensors = n_input_sensors
        self.skip_channels   = skip_channels

        # Previous window → context vector
        self.context_encoder = ContextEncoder(n_input_sensors, context_dim, kernel_size)

        # Main stream: current sensors + positional encoding only
        main_in = n_input_sensors + 1   # curr sensors + pos channel
        self.input_proj = nn.Conv1d(main_in, hidden, kernel_size,
                                    padding=kernel_size // 2)

        # Gated blocks — each conditioned on context vector
        self.blocks = nn.ModuleList([
            GatedResidualBlock(hidden, skip_channels, context_dim,
                               d, kernel_size, dropout)
            for d in dilations
        ])

        # Output: sum of skips → two 1×1 convs → scalar per time step
        self.output_net = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(skip_channels, skip_channels, 1),
            nn.ReLU(),
            nn.Conv1d(skip_channels, 1, 1),
        )

        # Pooling to collapse time dimension for discriminator input
        self.hidden_pool = nn.AdaptiveAvgPool1d(1)

    def forward(
        self, x: torch.Tensor, return_hidden: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x:             [B, 2*n_sensors + 1, window_size]
            return_hidden: if True, returns (output [B, L], hidden [B, skip_channels])
        Returns:
            [B, window_size]  (or tuple if return_hidden=True)
        """
        n    = self.n_input_sensors
        curr = x[:, :n, :]       # current window sensors
        prev = x[:, n:2*n, :]    # previous window sensors → context encoder
        pos  = x[:, 2*n:, :]     # positional encoding

        context  = self.context_encoder(prev)             # [B, context_dim]
        main_in  = torch.cat([curr, pos], dim=1)          # [B, n+1, L]
        h        = F.relu(self.input_proj(main_in))       # [B, hidden, L]

        skip_sum = None
        for block in self.blocks:
            h, skip  = block(h, context)
            skip_sum = skip if skip_sum is None else skip_sum + skip

        output = self.output_net(skip_sum).squeeze(1)     # [B, L]

        if return_hidden:
            hidden = self.hidden_pool(skip_sum).squeeze(-1)  # [B, skip_channels]
            return output, hidden
        return output


# ============================================================================
# Dataset
# ============================================================================

class SignalDataset(Dataset):
    """
    Dataset for raw-signal reconstruction with previous-window context.

    Each sample:
      x: [2*n_sensors + 1, window_size]
         [0 : n_sensors]        current window, normalised input sensors
         [n_sensors : 2*n]      previous window, same sensors (zeros at t=0)
         [2*n]                  positional encoding scalar broadcast to window_size
      y: [window_size]          normalised target sensor signal
      label: int                welding class label (from cache[rid]['meta']['Label'])
    """

    def __init__(
        self,
        cache: Dict,
        run_ids: List,
        input_sensors: List[str],
        target_sensor: str,
        stats: Dict[str, Tuple[float, float]],
        window_size: int = 2048,
        stride: int = 1024,
    ):
        self.windows: List[Tuple[np.ndarray, np.ndarray, int]] = []
        n_sensors = len(input_sensors)

        for rid in run_ids:
            raw    = cache[rid]['raw']
            label  = int(cache[rid].get('meta', {}).get('Label', 0))
            length = len(raw[target_sensor])
            if length < window_size:
                continue

            normed = {
                s: (np.asarray(raw[s], dtype=np.float32) - stats[s][0]) / stats[s][1]
                for s in input_sensors
            }

            starts = list(range(0, length - window_size + 1, stride))

            for i, start in enumerate(starts):
                end         = start + window_size
                curr_inputs = np.stack([normed[s][start:end] for s in input_sensors])

                if i == 0:
                    prev_inputs = np.zeros_like(curr_inputs)
                else:
                    prev_start  = starts[i - 1]
                    prev_end    = prev_start + window_size
                    prev_inputs = np.stack(
                        [normed[s][prev_start:prev_end] for s in input_sensors])

                pos = np.full(
                    (1, window_size),
                    fill_value=start / max(1, length - 1),
                    dtype=np.float32,
                )

                x = np.concatenate([curr_inputs, prev_inputs, pos], axis=0)

                mu_t, sigma_t = stats[target_sensor]
                y = (np.asarray(raw[target_sensor][start:end], dtype=np.float32)
                     - mu_t) / sigma_t

                self.windows.append((x, y, label))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        x, y, label = self.windows[idx]
        return torch.tensor(x), torch.tensor(y), torch.tensor(label, dtype=torch.long)


# ============================================================================
# Training loop — SWA + optional adversarial discriminator
# ============================================================================

def train_signal_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    lr: float = 1e-3,
    epochs: int = 50,
    patience: int = 5,           # kept for API compatibility, not used
    swa_start_frac: float = 0.6,  # fraction of epochs before SWA averaging begins
    swa_lr: float = 5e-4,
    use_adversarial: bool = False,
    num_classes: int = 9,
    grl_lambda: float = 0.1,
    adv_loss_weight: float = 0.1,
) -> nn.Module:
    """
    Train signal reconstruction model with SWA replacing early stopping.

    SWA (Stochastic Weight Averaging):
      - Trains normally for the first swa_start_frac * epochs epochs
      - Then averages model weights every epoch for the remaining epochs
      - The averaged model sits in a flatter loss basin → better generalisation
      - val_loader is used for monitoring only (not for stopping)

    Adversarial discriminator (optional, use_adversarial=True):
      - A ClassDiscriminator predicts welding class from the reconstructor's
        pooled skip-sum hidden state via a GradientReversalLayer.
      - Gradient reversal negates discriminator gradients flowing back into
        the reconstructor, forcing it to produce class-invariant features.
      - Total loss = MSE_reconstruction + adv_loss_weight * CE_class_prediction

    Returns the SWA-averaged model with BatchNorm statistics updated.
    """
    from torch.amp import autocast, GradScaler

    model.to(device)
    use_amp    = device.startswith("cuda")
    amp_scaler = GradScaler('cuda', enabled=use_amp)

    # Adversarial discriminator setup
    discriminator = None
    disc_optimizer = None
    grl = None
    if use_adversarial:
        skip_ch = getattr(model, 'skip_channels',
                          getattr(model, 'module', model).skip_channels
                          if hasattr(model, 'module') else 32)
        discriminator  = ClassDiscriminator(skip_ch, num_classes).to(device)
        disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=lr)
        grl            = GradientReversalLayer(lambda_=grl_lambda)
        print(f"    Adversarial discriminator: skip_channels={skip_ch}  "
              f"num_classes={num_classes}  grl_lambda={grl_lambda}  adv_loss_weight={adv_loss_weight}")

    optimizer     = torch.optim.Adam(model.parameters(), lr=lr)
    swa_start     = max(1, int(epochs * swa_start_frac))
    scheduler     = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=swa_start)

    swa_model     = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=swa_lr,
                          anneal_epochs=max(1, epochs - swa_start))

    print(f"    SWA: warmup={swa_start} epochs, averaging={epochs - swa_start} epochs")

    for epoch in range(epochs):
        # ---- train ----
        model.train()
        if discriminator is not None:
            discriminator.train()
        train_loss = 0.0
        adv_loss_total = 0.0

        for batch in train_loader:
            x, y, labels = batch
            x, y, labels = x.to(device), y.to(device), labels.to(device)

            optimizer.zero_grad()
            if disc_optimizer is not None:
                disc_optimizer.zero_grad()

            with autocast('cuda', enabled=use_amp):
                if use_adversarial and discriminator is not None:
                    y_pred, hidden = model(x, return_hidden=True)
                    mse_loss = F.mse_loss(y_pred, y)
                    # Gradient reversal: reconstructor sees negated discriminator gradients
                    reversed_hidden = grl(hidden)
                    class_logits    = discriminator(reversed_hidden)
                    adv_loss        = F.cross_entropy(class_logits, labels)
                    loss            = mse_loss + adv_loss_weight * adv_loss
                    adv_loss_total += adv_loss.item()
                else:
                    y_pred = model(x)
                    mse_loss = F.mse_loss(y_pred, y)
                    loss = mse_loss

            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            amp_scaler.step(optimizer)
            if disc_optimizer is not None:
                amp_scaler.step(disc_optimizer)
            amp_scaler.update()
            train_loss += mse_loss.item()

        train_loss /= max(1, len(train_loader))
        adv_loss_total /= max(1, len(train_loader))

        # ---- validate (monitoring only) ----
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                x, y, _ = batch
                x, y = x.to(device), y.to(device)
                with autocast('cuda', enabled=use_amp):
                    y_pred = model(x)
                val_loss += F.mse_loss(y_pred, y).item()
        val_loss /= max(1, len(val_loader))

        # ---- SWA update ----
        if epoch >= swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            scheduler.step()

        swa_active = epoch >= swa_start
        adv_str = f" | AdvLoss: {adv_loss_total:.6f}" if use_adversarial else ""
        print(f"    Epoch {epoch+1:02d}/{epochs} | "
              f"Train MSE: {train_loss:.6f} | "
              f"Val MSE: {val_loss:.6f}"
              + adv_str
              + (" [SWA]" if swa_active else ""))

    # Update BatchNorm running stats using training data
    print("    Updating SWA BatchNorm statistics...")
    swa_model.to(device)
    update_bn(train_loader, swa_model, device=device)

    # Return the underlying averaged module (same interface as original model)
    swa_model.cpu()
    return swa_model.module
