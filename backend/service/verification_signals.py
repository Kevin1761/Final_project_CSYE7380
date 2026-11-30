"""
Step 1 orchestration.

Turns (claim, evidences) into:
  1. per-evidence signals (NLI on the original source, NLI on the LLM quote,
     quote fidelity, number checks) -> stored on the evidence rows;
  2. a fixed-length feature vector per claim -> input for the Step 2 MLP;
  3. an interim rule-based verdict + confidence, so the pipeline works end
     to end before the MLP is trained. Step 2 replaces only this part.

Input evidence dicts use the existing DB field names:
    {"evidence_text": str, "source_url": str | None, "relation": str | None}
where "relation" is the verdict the LLM produced during web search.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from backend.service.nli_verifier import NLIResult, NLIVerifier, to_relation
from backend.service.numeric_check import compare_numbers
from backend.service.source_fetcher import match_source

FEATURE_NAMES: List[str] = [
    "has_source",        # at least one evidence page fetched
    "src_entail_max",    # NLI on original page passages
    "src_contra_max",
    "quote_entail_max",  # NLI on the LLM-written evidence text
    "quote_contra_max",
    "quote_match_max",   # fidelity of LLM quotes to their pages (0 if none fetched)
    "quote_match_min",
    "has_numbers",
    "num_match_ratio",   # best evidence's share of claim numbers matched
    "num_conflict_frac", # share of evidences with a number conflict
    "llm_support_frac",  # the existing LLM verdicts, kept as features
    "llm_contra_frac",
    "n_evidence",        # min(n, 5) / 5
]


def compute_evidence_signals(
    claim: str,
    evidence_text: str,
    source_url: Optional[str] = None,
    llm_relation: Optional[str] = None,
) -> Dict:
    nli = NLIVerifier.get()

    quote_nli = nli.verify(claim, evidence_text)
    src = match_source(claim, evidence_text, source_url)
    src_nli: Optional[NLIResult] = nli.verify_passages(claim, src.candidates) if src.candidates else None

    primary = src_nli or quote_nli  # prefer the original wording when we have it
    number_text = " ".join(src.candidates) if src.candidates else evidence_text
    numbers = compare_numbers(claim, number_text)

    relation = to_relation(primary.label)
    # Classic NLI failure: same sentence, different number. If NLI thinks the
    # passage is about the same fact but the numbers disagree, trust the numbers.
    if numbers.status == "conflict" and primary.label != "neutral":
        relation = "contradicts"

    return {
        "relation": relation,
        "llm_relation": llm_relation,
        "source_fetched": src.fetched,
        "quote_match": src.quote_match,
        "source_passage": primary.best_window or None,
        "nli_primary": primary.to_dict(),
        "nli_source": src_nli.to_dict() if src_nli else None,
        "nli_quote": quote_nli.to_dict(),
        "numeric": numbers.to_dict(),
    }


def build_features(signals: List[Dict]) -> Dict[str, float]:
    n = len(signals)
    feats = {name: 0.0 for name in FEATURE_NAMES}
    if n == 0:
        return feats

    src = [s["nli_source"] for s in signals if s["nli_source"]]
    quotes = [s["nli_quote"] for s in signals]
    matches = [s["quote_match"] for s in signals if s["quote_match"] is not None]
    nums = [s["numeric"] for s in signals]
    llm = [s["llm_relation"] for s in signals]

    feats["has_source"] = 1.0 if src else 0.0
    feats["src_entail_max"] = max((x["entailment"] for x in src), default=0.0)
    feats["src_contra_max"] = max((x["contradiction"] for x in src), default=0.0)
    feats["quote_entail_max"] = max(x["entailment"] for x in quotes)
    feats["quote_contra_max"] = max(x["contradiction"] for x in quotes)
    feats["quote_match_max"] = max(matches, default=0.0)
    feats["quote_match_min"] = min(matches, default=0.0)
    feats["has_numbers"] = 1.0 if any(x["total"] for x in nums) else 0.0
    feats["num_match_ratio"] = max(x["match_ratio"] for x in nums)
    feats["num_conflict_frac"] = sum(x["status"] == "conflict" for x in nums) / n
    feats["llm_support_frac"] = llm.count("supports") / n
    feats["llm_contra_frac"] = llm.count("contradicts") / n
    feats["n_evidence"] = min(n, 5) / 5
    return {k: round(v, 4) for k, v in feats.items()}


def rule_based_verdict(features: Dict[str, float], signals: List[Dict]) -> Tuple[str, float]:
    """Interim verdict until the Step 2 MLP is trained. Returns (verdict, confidence)."""
    if not signals:
        return "neutral", 0.0

    if features["has_source"]:
        ent, con = features["src_entail_max"], features["src_contra_max"]
    else:  # quotes not checked against any real page: trust them less
        ent, con = 0.8 * features["quote_entail_max"], 0.8 * features["quote_contra_max"]

    relations = [s["relation"] for s in signals]
    n_contra, n_support = relations.count("contradicts"), relations.count("supports")

    if n_contra and n_contra >= n_support:
        floor = 0.7 if features["num_conflict_frac"] > 0 else 0.0
        return "contradicts", round(max(con, floor), 4)
    if n_support:
        return "supports", round(ent, 4)
    return "neutral", round(1 - max(ent, con), 4)


def verify_claim(claim_text: str, evidences: List[Dict]) -> Dict:
    """Main entry point: verify one claim against its evidence list."""
    signals = [
        compute_evidence_signals(
            claim_text,
            ev.get("evidence_text") or "",
            ev.get("source_url"),
            ev.get("relation"),
        )
        for ev in evidences
    ]
    features = build_features(signals)
    verdict, confidence = rule_based_verdict(features, signals)
    return {
        "verdict": verdict,
        "confidence": confidence,
        "method": "rules",  # becomes "mlp" in Step 2
        "features": features,
        "evidence_signals": signals,
    }
