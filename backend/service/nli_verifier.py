"""
NLI verifier (Transformer encoder, BERT family).

Given a claim and some evidence text, returns entailment / neutral /
contradiction probabilities.

Long evidence is split into overlapping sentence windows, and the window
with the strongest signal wins: one supporting (or contradicting) passage
is enough, and the model's 512-token limit would otherwise cut text off.

Config (environment variables):
    NLI_MODEL_NAME   default "roberta-large-mnli" (RoBERTa, in the course list).
                     Faster alternative on CPU:
                     "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
                     (needs `pip install sentencepiece`).
    NLI_LABELS       only needed if the model's config has generic labels
                     (LABEL_0, LABEL_1, ...). Comma-separated label names in
                     index order, e.g. "contradiction,neutral,entailment".
    NLI_BATCH_SIZE   default 8.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.service.text_utils import make_windows
from backend.service.verify_types import EMPTY_NLI, NLIResult, to_relation  # noqa: F401 (re-exported)

log = logging.getLogger(__name__)

MODEL_NAME = os.getenv("NLI_MODEL_NAME", "roberta-large-mnli")
BATCH_SIZE = int(os.getenv("NLI_BATCH_SIZE", "8"))
WINDOW_SENTENCES = 3


class NLIVerifier:
    """Loads the model once per process. Use NLIVerifier.get()."""

    _instance: Optional["NLIVerifier"] = None
    _init_lock = threading.Lock()

    def __init__(self, model_name: str = MODEL_NAME, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Loading NLI model %s on %s", model_name, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()
        self.idx = self._resolve_labels(self.model.config.id2label)
        self._infer_lock = threading.Lock()  # background tasks may run in parallel threads

    @classmethod
    def get(cls) -> "NLIVerifier":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @staticmethod
    def _resolve_labels(id2label: Dict) -> Dict[str, int]:
        override = os.getenv("NLI_LABELS")
        names = (
            {i: n.strip() for i, n in enumerate(override.split(","))}
            if override
            else {int(i): n for i, n in id2label.items()}
        )
        idx: Dict[str, int] = {}
        for i, name in names.items():
            n = name.lower()
            if n.startswith("entail"):
                idx["entailment"] = i
            elif n.startswith("neutral"):
                idx["neutral"] = i
            elif n.startswith("contra"):
                idx["contradiction"] = i
        missing = {"entailment", "neutral", "contradiction"} - idx.keys()
        if missing:
            raise ValueError(
                f"Cannot map NLI labels {names}; missing {missing}. "
                "Use a 3-way NLI model or set NLI_LABELS."
            )
        return idx

    @torch.inference_mode()
    def _score(self, premises: List[str], hypotheses: List[str]) -> List[List[float]]:
        probs: List[List[float]] = []
        with self._infer_lock:
            for start in range(0, len(premises), BATCH_SIZE):
                enc = self.tokenizer(
                    premises[start:start + BATCH_SIZE],
                    hypotheses[start:start + BATCH_SIZE],
                    truncation=True,
                    max_length=512,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                probs.extend(torch.softmax(logits, dim=-1).cpu().tolist())
        return probs

    def _to_result(self, p: List[float], passage: str) -> NLIResult:
        label = max(("entailment", "neutral", "contradiction"), key=lambda name: p[self.idx[name]])
        return NLIResult(
            entailment=round(p[self.idx["entailment"]], 4),
            neutral=round(p[self.idx["neutral"]], 4),
            contradiction=round(p[self.idx["contradiction"]], 4),
            label=label,
            best_window=passage,
        )

    def verify_passages(self, claim: str, passages: List[str]) -> NLIResult:
        """Score the claim against each passage; keep the most decisive one."""
        passages = [p for p in passages if p and p.strip()]
        if not claim or not passages:
            return EMPTY_NLI
        probs = self._score(passages, [claim] * len(passages))
        e, c = self.idx["entailment"], self.idx["contradiction"]
        best_e = max(range(len(probs)), key=lambda k: probs[k][e])
        best_c = max(range(len(probs)), key=lambda k: probs[k][c])
        k = best_e if probs[best_e][e] >= probs[best_c][c] else best_c
        return self._to_result(probs[k], passages[k])

    def verify(self, claim: str, evidence_text: str) -> NLIResult:
        """Score the claim against free text (split into windows automatically)."""
        return self.verify_passages(claim, make_windows(evidence_text, size=WINDOW_SENTENCES))

    def verify_pairs(self, pairs: List[Tuple[str, str]]) -> List[NLIResult]:
        """Batch-score many (claim, passage) pairs at once. Used to build training data."""
        results: List[NLIResult] = [EMPTY_NLI] * len(pairs)
        valid = [i for i, (c, p) in enumerate(pairs) if c and p and p.strip()]
        probs = self._score([pairs[i][1] for i in valid], [pairs[i][0] for i in valid])
        for i, p in zip(valid, probs):
            results[i] = self._to_result(p, pairs[i][1])
        return results
