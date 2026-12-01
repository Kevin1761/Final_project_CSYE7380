"""
Step 2: MLP verdict aggregator (feedforward network).

Combines the Step 1 signals (NLI on source and quote, quote fidelity, number
checks, the LLM's own verdict) into one verdict plus a calibrated confidence.
No single signal is reliable on its own; the network learns how to weigh them.

Train with `python ml/train_mlp.py`. Without a trained model file the
pipeline falls back to the Step 1 rules automatically.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn

from backend.service.verify_types import FEATURE_NAMES

log = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "models" / "verdict_mlp.pt"
MODEL_PATH = Path(os.getenv("VERDICT_MLP_PATH", str(DEFAULT_PATH)))


class VerdictMLP(nn.Module):
    """Small feedforward classifier: features -> [supports, contradicts, neutral] logits."""

    def __init__(self, n_in: int, hidden: Sequence[int] = (32, 16), n_out: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        d = n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPAggregator:
    def __init__(self, ckpt: Dict):
        self.feature_names = list(ckpt["feature_names"])
        self.labels = list(ckpt["labels"])
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.model = VerdictMLP(
            len(self.feature_names), ckpt["hidden"], len(self.labels), ckpt.get("dropout", 0.1)
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def predict_proba(self, features: Dict[str, float]) -> Dict[str, float]:
        x = torch.tensor([[float(features.get(n, 0.0)) for n in self.feature_names]], dtype=torch.float32)
        probs = torch.softmax(self.model(x) / self.temperature, dim=-1)[0].tolist()
        return {label: round(p, 4) for label, p in zip(self.labels, probs)}

    def predict(self, features: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        probs = self.predict_proba(features)
        verdict = max(probs, key=probs.get)
        return verdict, probs[verdict], probs


_instance: Optional[MLPAggregator] = None
_loaded = False
_lock = threading.Lock()


def get() -> Optional[MLPAggregator]:
    """The trained aggregator, or None if no usable model file exists."""
    global _instance, _loaded
    if _loaded:
        return _instance
    with _lock:
        if _loaded:
            return _instance
        _loaded = True
        if not MODEL_PATH.exists():
            log.info("No MLP model at %s; using rule-based verdicts", MODEL_PATH)
            return None
        try:
            ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        except Exception:
            log.exception("Could not load MLP model from %s; using rules", MODEL_PATH)
            return None
        if list(ckpt.get("feature_names", [])) != FEATURE_NAMES:
            log.warning("MLP was trained on a different feature set; retrain it. Using rules.")
            return None
        _instance = MLPAggregator(ckpt)
        log.info("Loaded MLP aggregator (temperature %.2f) from %s", _instance.temperature, MODEL_PATH)
    return _instance


def reload() -> Optional[MLPAggregator]:
    """Pick up a newly trained model without restarting the server."""
    global _instance, _loaded
    with _lock:
        _instance, _loaded = None, False
    return get()
