"""Bidirectional LSTM with attention for engine failure prediction.

Architecture:
  - Bidirectional LSTM (configurable depth)
  - Layer normalisation on LSTM output
  - Additive attention over the time axis
  - Fully connected head with dropout and sigmoid output

Sequence-to-one: each sequence of `seq_length` feature vectors is mapped
to a single failure probability for the last timestep.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Dataset
# ------------------------------------------------------------------

class SequenceDataset(Dataset):
    """Sliding-window dataset for time-series binary classification.

    Parameters
    ----------
    X:
        2-D array of shape (n_timesteps, n_features).
    y:
        1-D array of labels, length n_timesteps.
    seq_length:
        Number of consecutive timesteps per sequence.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_length: int = 168):
        self.seq_length = seq_length
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return max(0, len(self.X) - self.seq_length + 1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_seq = self.X[idx : idx + self.seq_length]
        label = self.y[idx + self.seq_length - 1]
        return x_seq, label


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------

class AttentionLayer(nn.Module):
    """Additive (Bahdanau-style) attention over sequence dimension."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (batch, seq_len, input_dim)
        scores = self.score(h)                      # (batch, seq_len, 1)
        weights = torch.softmax(scores, dim=1)       # (batch, seq_len, 1)
        context = (h * weights).sum(dim=1)           # (batch, input_dim)
        return context


class FailureLSTM(nn.Module):
    """Bidirectional LSTM with attention for sequence classification.

    Parameters
    ----------
    input_size:
        Number of features per timestep.
    hidden_size:
        LSTM hidden units per direction.
    num_layers:
        Number of stacked LSTM layers.
    dropout:
        Dropout probability (applied between layers and before FC head).
    bidirectional:
        Whether to use a bidirectional LSTM.
    use_layer_norm:
        Apply layer normalisation on LSTM output before attention.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 192,
        num_layers: int = 2,
        dropout: float = 0.28,
        bidirectional: bool = True,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.n_directions = 2 if bidirectional else 1
        lstm_out_dim = hidden_size * self.n_directions

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )

        self.layer_norm = nn.LayerNorm(lstm_out_dim) if use_layer_norm else nn.Identity()
        self.attention = AttentionLayer(lstm_out_dim, hidden_dim=64)
        self.dropout = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)              # (batch, seq_len, lstm_out_dim)
        lstm_out = self.layer_norm(lstm_out)
        context = self.attention(lstm_out)       # (batch, lstm_out_dim)
        context = self.dropout(context)
        logits = self.head(context).squeeze(-1)  # (batch,)
        return logits


# ------------------------------------------------------------------
# Trainer
# ------------------------------------------------------------------

class LSTMFailurePredictor:
    """Training loop, early stopping, and inference for FailureLSTM.

    Parameters
    ----------
    input_size:
        Number of input features.
    hidden_size, num_layers, dropout, bidirectional, use_layer_norm:
        Forwarded to FailureLSTM.
    seq_length:
        Sequence window length in timesteps.
    batch_size:
        Mini-batch size for training and inference.
    learning_rate, weight_decay:
        AdamW optimiser parameters.
    max_epochs:
        Maximum training epochs.
    patience:
        Early-stopping patience (epochs without val loss improvement).
    warmup_epochs:
        Linear learning rate warmup period.
    grad_clip:
        Maximum gradient norm for gradient clipping.
    device:
        'cpu', 'cuda', or None (auto-detect).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 192,
        num_layers: int = 2,
        dropout: float = 0.28,
        bidirectional: bool = True,
        use_layer_norm: bool = True,
        seq_length: int = 168,
        batch_size: int = 64,
        learning_rate: float = 0.0008,
        weight_decay: float = 0.00008,
        max_epochs: int = 120,
        patience: int = 18,
        warmup_epochs: int = 5,
        grad_clip: float = 1.0,
        device: Optional[str] = None,
    ):
        self.seq_length = seq_length
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.grad_clip = grad_clip

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.net = FailureLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            use_layer_norm=use_layer_norm,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs
        )
        self._best_state: Optional[Dict] = None
        logger.info(
            f"LSTM predictor initialised on {self.device} | "
            f"params={sum(p.numel() for p in self.net.parameters()):,}"
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        pos_weight: Optional[float] = None,
    ) -> Dict[str, List[float]]:
        """Train the LSTM with early stopping on validation loss.

        Parameters
        ----------
        pos_weight:
            Weight for positive class in BCEWithLogitsLoss. If None,
            computed from y_train.
        """
        if pos_weight is None:
            n_neg = int((y_train == 0).sum())
            n_pos = int((y_train == 1).sum())
            pos_weight = n_neg / max(n_pos, 1)

        pw = torch.tensor([pos_weight], dtype=torch.float32).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

        train_loader = DataLoader(
            SequenceDataset(X_train, y_train, self.seq_length),
            batch_size=self.batch_size, shuffle=True, drop_last=True,
        )
        val_loader = None
        if X_val is not None and y_val is not None:
            val_loader = DataLoader(
                SequenceDataset(X_val, y_val, self.seq_length),
                batch_size=self.batch_size,
            )

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        patience_count = 0

        for epoch in range(self.max_epochs):
            # Linear warmup
            if epoch < self.warmup_epochs:
                for g in self.optimizer.param_groups:
                    g["lr"] = self.optimizer.defaults["lr"] * (epoch + 1) / self.warmup_epochs

            train_loss = self._train_epoch(train_loader, criterion)
            history["train_loss"].append(train_loss)

            if val_loader is not None:
                val_loss = self._eval_epoch(val_loader, criterion)
                history["val_loss"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_count = 0
                    self._best_state = {
                        k: v.cpu().clone() for k, v in self.net.state_dict().items()
                    }
                else:
                    patience_count += 1

                if patience_count >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break

                if (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch {epoch + 1:3d}/{self.max_epochs} | "
                        f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f}"
                    )

            if epoch >= self.warmup_epochs:
                self.scheduler.step()

        if self._best_state is not None:
            self.net.load_state_dict(self._best_state)
            logger.info(f"Restored best model (val_loss={best_val_loss:.5f})")

        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return failure probabilities for input sequences."""
        self.net.eval()
        ds = SequenceDataset(X, np.zeros(len(X)), self.seq_length)
        loader = DataLoader(ds, batch_size=self.batch_size)
        preds: List[np.ndarray] = []
        with torch.no_grad():
            for X_batch, _ in loader:
                logits = self.net(X_batch.to(self.device))
                proba = torch.sigmoid(logits).cpu().numpy()
                preds.append(proba)
        return np.concatenate(preds)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.net.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "seq_length": self.seq_length,
            },
            path,
        )
        logger.info(f"LSTM model saved to {path}")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["model_state"])
        self.seq_length = ckpt.get("seq_length", self.seq_length)
        logger.info(f"LSTM model loaded from {path}")

    # ------------------------------------------------------------------
    # Internal epoch loops
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader, criterion: nn.Module) -> float:
        self.net.train()
        total, n = 0.0, 0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            self.optimizer.zero_grad()
            logits = self.net(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip)
            self.optimizer.step()
            total += loss.item()
            n += 1
        return total / max(n, 1)

    def _eval_epoch(self, loader: DataLoader, criterion: nn.Module) -> float:
        self.net.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                logits = self.net(X_batch)
                loss = criterion(logits, y_batch)
                total += loss.item()
                n += 1
        return total / max(n, 1)

