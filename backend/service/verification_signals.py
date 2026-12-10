"""
Verification orchestration (Steps 1 and 2).

Turns (claim, evidences) into:
  1. per-evidence signals (NLI on the original source, NLI on the LLM quote,
     quote fidelity, number checks) -> stored on the evidence rows;
  2. a fixed-length feature vector per claim (FEATURE_NAMES);
  3. a verdict + confidence: from the trained MLP (Step 2) when a model file
     exists, otherwise from the Step 1 rules.

Input evidence dicts use the existing DB field names:
    {"evidence_text": str, "source_url": str | None, "relation": str | None,
     "kind": "web" | "document"}
where "relation" is the verdict the LLM produced during web search (None for
document chunks).

Config: VERDICT_BACKEND = auto (default: MLP if trained, else rules) | rules | mlp
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

from concurrent.futures import ThreadPoolExecutor

from backend.service.numeric_check import compare_numbers
from backend.service.source_fetcher import SourceMatch, fetch_page_text, match_source
from backend.service.verify_types import FEATURE_NAMES, LABELS, NLIResult, to_relation  # noqa: F401

log = logging.getLogger(__name__)

VERDICT_BACKEND = os.getenv("VERDICT_BACKEND", "auto").lower()


def assemble_signals(
    claim: str,
    quote_text: str,
    quote_nli: NLIResult,
    src: SourceMatch,
    src_nli: Optional[NLIResult],
    llm_relation: Optional[str],
) -> Dict:
    """Combine already-computed parts into one evidence's signals.

    Pure function (no model calls, no network) so that production and the
    training-data builder produce identical signals from the same inputs.
    """
    primary = src_nli or quote_nli  # prefer the original wording when we have it
    number_text = " ".join(src.candidates) if src.candidates else quote_text
    numbers = compare_numbers(claim, number_text)

    relation = to_relation(primary.label)
    # Classic NLI failure: same sentence, different number. Trust the numbers
    # when the passage is clearly about the same fact: either NLI already sees
    # it as related, or the search model judged this source decisive for the
    # claim and its quote really comes from the page. (Terse sources such as
    # tables often look "neutral" to NLI even when they settle the question;
    # tangential sources that merely contain other numbers are left alone.)
    search_says_decisive = llm_relation in ("supports", "contradicts")
    faithful_quote = (src.quote_match or 0.0) >= 0.8
    about_same_fact = primary.label != "neutral" or (faithful_quote and search_says_decisive)
    if numbers.status == "conflict" and about_same_fact:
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


def compute_evidence_signals(
    claim: str,
    evidence_text: str,
    source_url: Optional[str] = None,
    llm_relation: Optional[str] = None,
) -> Dict:
    """Production path: run NLI, fetch the source page, then assemble."""
    from backend.service.nli_verifier import NLIVerifier  # lazy: keeps torch out of light imports

    nli = NLIVerifier.get()
    quote_nli = nli.verify(claim, evidence_text)
    src = match_source(claim, evidence_text, source_url)
    src_nli = nli.verify_passages(claim, src.candidates) if src.candidates else None
    return assemble_signals(claim, evidence_text, quote_nli, src, src_nli, llm_relation)


def compute_document_signals(claim: str, chunk_text: str) -> Dict:
    """Document path (Step 4): the chunk *is* the original source text.

    No fetching and no LLM quote to check, so quote fidelity is 1 by
    definition and there is no LLM verdict.
    """
    from backend.service.nli_verifier import NLIVerifier

    nli = NLIVerifier.get().verify_passages(claim, [chunk_text])
    src = SourceMatch(fetched=True, quote_match=1.0, best_quote_passage=chunk_text, candidates=[chunk_text])
    return assemble_signals(claim, chunk_text, nli, src, nli, None)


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
    feats["llm_available"] = 1.0 if any(x in LABELS for x in llm) else 0.0
    return {k: round(v, 4) for k, v in feats.items()}


def rule_based_verdict(features: Dict[str, float], signals: List[Dict]) -> Tuple[str, float]:
    """Step 1 rules. Fallback when no MLP is trained; also a baseline in evaluation."""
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


def decide(features: Dict[str, float], signals: List[Dict]) -> Tuple[str, float, str, Optional[Dict]]:
    """Returns (verdict, confidence, method, class_probs)."""
    if signals and VERDICT_BACKEND != "rules":
        from backend.service import mlp_aggregator

        mlp = mlp_aggregator.get()
        if mlp is not None:
            verdict, confidence, probs = mlp.predict(features)
            return verdict, confidence, "mlp", probs
        if VERDICT_BACKEND == "mlp":
            log.warning("VERDICT_BACKEND=mlp but no usable model; falling back to rules")
    verdict, confidence = rule_based_verdict(features, signals)
    return verdict, confidence, "rules", None


def evidence_signals(claim_text: str, evidences: List[Dict]) -> List[Dict]:
    """Signals for each evidence item with non-empty text, in order.

    Callers that keep their evidence lists free of empty items (evidence_search
    and the agent both do) get exactly one signal per item.
    """
    usable = [ev for ev in evidences if (ev.get("evidence_text") or "").strip()]

    # Fetch all source pages at once instead of one after another; the results
    # are cached, so compute_evidence_signals below reads them instantly.
    urls = list({ev["source_url"] for ev in usable if ev.get("kind") != "document" and ev.get("source_url")})
    if len(urls) > 1:
        with ThreadPoolExecutor(max_workers=len(urls)) as pool:
            list(pool.map(fetch_page_text, urls))

    return [
        compute_document_signals(claim_text, ev["evidence_text"])
        if ev.get("kind") == "document"
        else compute_evidence_signals(
            claim_text,
            ev["evidence_text"],
            ev.get("source_url") or None,
            ev.get("relation") or None,
        )
        for ev in usable
    ]


def verdict_from_signals(signals: List[Dict]) -> Dict:
    """Features, verdict and confidence for a claim's full list of signals.

    With no signals at all the verdict is "neutral" with confidence 0, so the
    claim is escalated instead of the MLP guessing confidently from an all-zero
    feature vector.
    """
    features = build_features(signals)
    if signals:
        verdict, confidence, method, probs = decide(features, signals)
    else:
        verdict, confidence, method, probs = "neutral", 0.0, "no_evidence", None
    return {
        "verdict": verdict,
        "confidence": confidence,
        "method": method,        # "mlp" | "rules" | "no_evidence"
        "probs": probs,          # MLP class probabilities, None for rules
        "features": features,
        "evidence_signals": signals,
    }


def verify_claim(claim_text: str, evidences: List[Dict]) -> Dict:
    """Main entry point: verify one claim against its evidence list.

    Evidence with empty text is skipped. The re-retrieval agent calls the two
    halves separately so it only computes signals for newly found evidence.
    """
    return verdict_from_signals(evidence_signals(claim_text, evidences))