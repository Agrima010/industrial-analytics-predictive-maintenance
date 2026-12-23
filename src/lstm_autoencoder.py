"""LSTM autoencoder: model, training with early stopping, and reconstruction errors.

Author: Juliana (Data Engineer). Written with AI assistance (Claude).

Architecture follows the LSTM encoder-decoder for anomaly detection of
Malhotra et al. (2016): an LSTM encoder compresses a window into a latent
vector, which is repeated over time and decoded by a second LSTM.
"""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.lstm_data import window_batches


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMAutoencoder(nn.Module):
    def __init__(self, n_features: int, hidden_dim: int = 64, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.encoder(x)
        latent = self.to_latent(hidden[-1])
        decoder_input = latent.unsqueeze(1).expand(-1, x.size(1), -1)
        decoded, _ = self.decoder(decoder_input)
        return self.output_layer(decoded)


@torch.no_grad()
def reconstruction_errors(model: nn.Module, X: np.ndarray, ends: np.ndarray, window: int,
                          batch_size: int = 1024, last_steps: int = 5) -> dict:
    """Errors per window, from the squared error of every time step and feature.

    score        : mean over time and features (the primary score, as in the guide)
    score_median : median over time of the per-step error (robust to one short spike)
    score_last   : mean over the last `last_steps` minutes (reacts faster)
    feature_err  : mean over time, one column per feature (for explaining alarms)
    """
    model.eval()
    parts = {"score": [], "score_median": [], "score_last": [], "feature_err": []}
    for xb in window_batches(X, ends, window, batch_size):
        xb = torch.from_numpy(xb)
        sq = (xb - model(xb)) ** 2                 # (batch, time, features)
        per_step = sq.mean(dim=2)
        parts["score"].append(per_step.mean(dim=1))
        parts["score_median"].append(per_step.median(dim=1).values)
        parts["score_last"].append(per_step[:, -last_steps:].mean(dim=1))
        parts["feature_err"].append(sq.mean(dim=1))
    return {k: torch.cat(v).numpy() for k, v in parts.items()}


def train_autoencoder(model: nn.Module, X: np.ndarray, train_ends: np.ndarray,
                      stop_ends: np.ndarray, window: int, *, epochs: int = 50,
                      batch_size: int = 64, lr: float = 1e-3, patience: int = 5,
                      seed: int = 42, log=print) -> pd.DataFrame:
    """Train on healthy windows; stop when the hold-out loss has not improved for
    `patience` epochs and restore the best weights. Returns the learning history."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best_loss, best_state, bad_epochs, history = np.inf, None, 0, []

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        total, n = 0.0, 0
        for xb in window_batches(X, rng.permutation(train_ends), window, batch_size):
            xb = torch.from_numpy(xb)
            optimizer.zero_grad()
            loss = criterion(model(xb), xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item() * len(xb)
            n += len(xb)

        stop_loss = float(reconstruction_errors(model, X, stop_ends, window)["score"].mean())
        history.append({"epoch": epoch, "train_loss": total / n, "holdout_loss": stop_loss,
                        "seconds": time.perf_counter() - started})
        log(f"epoch {epoch:2d}  train {total / n:.5f}  hold-out {stop_loss:.5f}  "
            f"({history[-1]['seconds']:.0f} s)")

        if stop_loss < best_loss - 1e-6:
            best_loss, best_state, bad_epochs = stop_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log(f"early stop: no improvement for {patience} epochs")
                break

    model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    hist["best"] = hist["holdout_loss"].eq(hist["holdout_loss"].min())
    return hist
