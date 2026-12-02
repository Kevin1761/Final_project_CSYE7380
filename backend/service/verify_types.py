"""
Shared types and constants for the verification pipeline.

No heavy imports (no torch), so training scripts and tests can use it freely.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List

# Verdict labels, in the order the MLP outputs them. Same strings as the DB.
LABELS: List[str] = ["supports", "contradicts", "neutral"]

# One feature vector per claim; input of the Step 2 MLP.
FEATURE_NAMES: List[str] = [
    "has_source",         # at least one evidence page fetched
    "src_entail_max",     # NLI on original page passages
    "src_contra_max",
    "quote_entail_max",   # NLI on the LLM-written evidence text
    "quote_contra_max",
    "quote_match_max",    # fidelity of LLM quotes to their pages (0 if none fetched)
    "quote_match_min",
    "has_numbers",
    "num_match_ratio",    # best evidence's share of claim numbers matched
    "num_conflict_frac",  # share of evidences with a number conflict
    "llm_support_frac",   # the LLM's own verdicts, kept as features
    "llm_contra_frac",
    "n_evidence",         # min(n, 5) / 5
    "llm_available",      # 1 if any source carries an LLM verdict (web search); 0 for documents
]

_TO_RELATION = {
    "entailment": "supports",
    "contradiction": "contradicts",
    "neutral": "neutral",
}


def to_relation(nli_label: str) -> str:
    """Map an NLI label to the relation labels used in the database."""
    return _TO_RELATION.get(nli_label, "neutral")


@dataclass
class NLIResult:
    entailment: float
    neutral: float
    contradiction: float
    label: str          # "entailment" | "neutral" | "contradiction"
    best_window: str    # the evidence passage that decided the result

    def to_dict(self) -> Dict:
        return asdict(self)


EMPTY_NLI = NLIResult(entailment=0.0, neutral=1.0, contradiction=0.0, label="neutral", best_window="")


def combine_relations(relations) -> str:
    """One verdict from several per-source relations, ignoring neutral sources.

    Used for the LLM-only baseline (the search model's own judgements), both in
    production and when building training data, so the two match.
    """
    rels = [r for r in relations if r in ("supports", "contradicts")]
    if not rels:
        return "neutral"
    return "contradicts" if rels.count("contradicts") >= rels.count("supports") else "supports"