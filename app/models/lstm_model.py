"""
PyTorch LSTM model for real-time traffic congestion prediction.

Architecture
------------
  Input  : sequence of T timesteps × 6 features
  LSTM   : hidden_size=64, num_layers=2, dropout=0.2
  Linear : 64 → 1
  Sigmoid: output ∈ [0, 1]  (congestion level)

Features per timestep
---------------------
  [hour_sin, hour_cos, day_sin, day_cos, vehicle_count_norm, is_weekend]
  (sine/cosine encoding gives the LSTM smooth cyclical time awareness)

Usage
-----
  from app.models.lstm_model import LSTMTrafficPredictor
  predictor = LSTMTrafficPredictor()
  predictor.train(data_dicts, epochs=50)
  level = predictor.predict_sequence(recent_24h)
"""

import os
import json
import math
import numpy as np
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_DIR = os.path.join("app", "models", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lstm_traffic.pt")
METADATA_PATH = os.path.join(MODEL_DIR, "lstm_metadata.json")

SEQ_LEN = 24          # 24 one-hour timesteps
N_FEATURES = 6        # see feature description above
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 64
LEARNING_RATE = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Feature Engineering Helpers
# ---------------------------------------------------------------------------

def _encode_cyclic(value: float, period: float) -> Tuple[float, float]:
    """Encode a cyclic feature using sine/cosine so midnight ≡ midnight."""
    angle = 2 * math.pi * value / period
    return math.sin(angle), math.cos(angle)


def build_feature_vector(record: Dict[str, Any]) -> List[float]:
    """
    Convert a single traffic data record dict to a 6-element feature vector.

    Expected record keys (all optional, defaults used if missing):
      timestamp       : ISO string or datetime
      vehicle_count   : int   (raw count from the road segment)
      speed_kmh       : float (average speed on segment)
      is_weekend      : bool  as 0/1
    """
    ts = record.get("timestamp", datetime.now().isoformat())
    if isinstance(ts, str):
        try:
            ts = datetime.fromisoformat(ts)
        except ValueError:
            ts = datetime.now()

    hour_sin, hour_cos = _encode_cyclic(ts.hour + ts.minute / 60, 24)
    day_sin, day_cos   = _encode_cyclic(ts.weekday(), 7)

    # Normalize vehicle count (cap at 200 vehicles/segment as saturation)
    vehicle_count_norm = min(record.get("vehicle_count", 0), 200) / 200.0

    is_weekend = float(ts.weekday() >= 5)

    return [hour_sin, hour_cos, day_sin, day_cos, vehicle_count_norm, is_weekend]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TrafficDataset(Dataset):
    """
    Sequence-to-scalar dataset.
    Each sample is (X: [SEQ_LEN, N_FEATURES], y: scalar congestion ∈ [0,1]).
    """

    def __init__(self, records: List[Dict[str, Any]], seq_len: int = SEQ_LEN):
        self.seq_len = seq_len
        self.X: List[torch.Tensor] = []
        self.y: List[torch.Tensor] = []

        # Build feature matrix
        features = [build_feature_vector(r) for r in records]
        targets   = [float(r.get("congestion_level", r.get("traffic_density", 0.5)))
                     for r in records]

        # Slide window over the sequence
        for i in range(seq_len, len(features)):
            self.X.append(torch.tensor(features[i - seq_len : i], dtype=torch.float32))
            self.y.append(torch.tensor(targets[i], dtype=torch.float32))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class _LSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, features]
        out, _ = self.lstm(x)
        # Take last timestep output
        out = self.fc(out[:, -1, :])
        return self.sigmoid(out).squeeze(1)


# ---------------------------------------------------------------------------
# High-level predictor
# ---------------------------------------------------------------------------

class LSTMTrafficPredictor:
    """
    Wraps _LSTMNet with training, inference, and persistence logic.

    Singleton usage:
        from app.models.lstm_model import lstm_predictor
        level = lstm_predictor.predict(recent_records)
    """

    def __init__(self):
        self.model: Optional[_LSTMNet] = None
        self.is_trained: bool = False
        self.metadata: Dict[str, Any] = {}
        self._try_load()

    # ── Persistence ─────────────────────────────────────────────────────────

    def _try_load(self) -> None:
        """Attempt to load a previously saved model from disk."""
        if not os.path.exists(MODEL_PATH):
            return
        try:
            net = _LSTMNet(N_FEATURES, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
            net.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            net.eval()
            self.model = net
            self.is_trained = True
            if os.path.exists(METADATA_PATH):
                with open(METADATA_PATH) as f:
                    self.metadata = json.load(f)
            print(f"[LSTM] Loaded pre-trained model from {MODEL_PATH}")
        except Exception as exc:
            print(f"[LSTM] Could not load model: {exc}")

    def _save(self, accuracy: float, epochs: int, samples: int) -> None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(self.model.state_dict(), MODEL_PATH)
        self.metadata = {
            "trained_at": datetime.now().isoformat(),
            "accuracy": round(accuracy, 4),
            "epochs": epochs,
            "samples": samples,
            "model_path": MODEL_PATH,
            "device": str(DEVICE),
        }
        with open(METADATA_PATH, "w") as f:
            json.dump(self.metadata, f, indent=2)
        print(f"[LSTM] Model saved — MAE={accuracy:.4f}, samples={samples}")

    # ── Training ─────────────────────────────────────────────────────────────

    def train(self, records: List[Dict[str, Any]], epochs: int = 50) -> Dict[str, Any]:
        """
        Train the LSTM on a list of traffic data records.

        Each record must have at minimum:
          'timestamp', 'vehicle_count', 'congestion_level'

        Returns metadata dict with accuracy, epochs, samples.
        """
        if len(records) < SEQ_LEN + 1:
            raise ValueError(
                f"Need at least {SEQ_LEN + 1} records to train (got {len(records)})"
            )

        dataset = TrafficDataset(records, seq_len=SEQ_LEN)
        loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

        net       = _LSTMNet(N_FEATURES, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)

        net.train()
        final_mae = 1.0

        for epoch in range(1, epochs + 1):
            epoch_loss = 0.0
            total = 0
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(DEVICE)
                y_batch = y_batch.to(DEVICE)
                optimizer.zero_grad()
                preds = net(X_batch)
                loss  = criterion(preds, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(y_batch)
                total += len(y_batch)
            scheduler.step()

            avg_loss = epoch_loss / total
            if epoch % 10 == 0 or epoch == 1:
                print(f"[LSTM] Epoch {epoch:>3}/{epochs}  MSE={avg_loss:.4f}")
            final_mae = math.sqrt(avg_loss)  # RMSE as proxy for MAE

        net.eval()
        self.model = net
        self.is_trained = True
        self._save(accuracy=final_mae, epochs=epochs, samples=len(records))
        return self.metadata

    # ── Inference ────────────────────────────────────────────────────────────

    def predict(self, recent_records: List[Dict[str, Any]]) -> float:
        """
        Predict the congestion level (0–1) given the most recent records.

        If fewer than SEQ_LEN records are available, the sequence is zero-padded
        from the left. Falls back to a simple heuristic if not trained.
        """
        if not self.is_trained or self.model is None:
            # Heuristic fallback: average vehicle count normalised
            if recent_records:
                avg = sum(r.get("vehicle_count", 0) for r in recent_records) / len(recent_records)
                return min(1.0, avg / 100.0)
            return 0.5

        # Build feature sequence
        features = [build_feature_vector(r) for r in recent_records]

        # Pad or trim to SEQ_LEN
        if len(features) < SEQ_LEN:
            pad = [[0.0] * N_FEATURES] * (SEQ_LEN - len(features))
            features = pad + features
        else:
            features = features[-SEQ_LEN:]

        x = torch.tensor([features], dtype=torch.float32).to(DEVICE)  # [1, SEQ_LEN, N_FEATURES]
        with torch.no_grad():
            pred = self.model(x).item()
        return round(float(pred), 4)

    def predict_horizon(
        self,
        recent_records: List[Dict[str, Any]],
        horizon_steps: int = 6,
    ) -> List[float]:
        """
        Auto-regressive multi-step forecast.
        Predicts congestion for the next `horizon_steps` hours.
        """
        sequence = list(recent_records)
        predictions: List[float] = []
        last_ts = datetime.now()

        for step in range(horizon_steps):
            level = self.predict(sequence[-SEQ_LEN:])
            predictions.append(level)

            # Build synthetic next record using predicted congestion
            synthetic = {
                "timestamp": last_ts.replace(hour=(last_ts.hour + step + 1) % 24).isoformat(),
                "vehicle_count": int(level * 150),
                "congestion_level": level,
            }
            sequence.append(synthetic)

        return predictions

    def get_status(self) -> Dict[str, Any]:
        return {
            "trained": self.is_trained,
            "device": str(DEVICE),
            "model_path": MODEL_PATH if self.is_trained else None,
            **self.metadata,
        }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

lstm_predictor = LSTMTrafficPredictor()
