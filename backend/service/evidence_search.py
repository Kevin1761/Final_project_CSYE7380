import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Dict, List, Optional

from backend.service.evidence_sources import find_evidence
from backend.service.llm_review import review_claim
from backend.service.verification_signals import verify_claim
from backend.service.verify_types import combine_relations
from backend.vo.obj import claims_id_verification, claims_judgement
from practice.database import SessionLocal
from practice.models import Claim, Evidence

log = logging.getLogger(__name__)

# Claims are independent, so they are checked in parallel. Most of the time is
# spent waiting for the LLM API and web pages, which threads handle well.
VERIFY_WORKERS = int(os.getenv("VERIFY_WORKERS", "4"))


def _check_claim(claim_id: int, claim_text: str, document_id: Optional[int], use_agent: bool = False) -> Dict:
    """Retrieve, verify and review one claim. Runs in a worker thread: no DB access here.

    With use_agent, the LangGraph re-retrieval agent (verify_agent.py) runs
    instead and may search again when the first evidence is weak. If the agent
    itself fails, the claim falls back to the single-search pipeline below.
    """
    if use_agent:
        try:
            from backend.service.verify_agent import run_agent

            return run_agent(claim_id, claim_text, document_id)
        except Exception:
            log.exception("Agent failed for claim %s; falling back to a single search", claim_id)

    timings: Dict[str, float] = {}
    result: Dict = {"claim_id": claim_id, "items": [], "checked": None, "reviewed": None,
                    "trace": None, "searches": 1}

    t = time.perf_counter()
    try:
        result["items"] = find_evidence(claim_text, document_id)
    except Exception:
        log.exception("Evidence retrieval failed for claim %s", claim_id)
    timings["retrieve"] = time.perf_counter() - t

    t = time.perf_counter()
    try:
        items = result["items"]
        checked = verify_claim(claim_text, [
            {"evidence_text": it["evidence_text"], "source_url": it["source_url"],
             "relation": it["relation"], "kind": it["kind"]}
            for it in items
        ])
        result["checked"] = checked
        timings["verify"] = time.perf_counter() - t

        # Step 3: LLM review / repair, only where it is worth the cost
        t = time.perf_counter()
        passages = [
            {"title": it["source_title"], "url": it["source_url"],
             "text": signals["source_passage"] or it["evidence_text"]}
            for it, signals in zip(items, checked["evidence_signals"])
        ]
        try:
            result["reviewed"] = review_claim(
                claim_text, checked["verdict"], checked["confidence"], checked["method"], passages
            )
        except Exception:
            log.exception("LLM review failed for claim %s; keeping the MLP verdict", claim_id)
        timings["review"] = time.perf_counter() - t
    except Exception:
        log.exception("Verification failed for claim %s; keeping the LLM verdict", claim_id)

    log.info(
        "Claim %s checked in %.1fs (%s)", claim_id, sum(timings.values()),
        ", ".join(f"{k} {v:.1f}s" for k, v in timings.items()),
    )
    return result


def _apply_signals(evidence: Evidence, signals: dict) -> None:
    """Write verification signals onto an evidence row."""
    evidence.llm_relation = evidence.relation  # the LLM's own verdict (None for documents)
    evidence.relation = signals["relation"]    # verdict from NLI + number checks
    evidence.source_passage = signals["source_passage"]
    evidence.quote_match = signals["quote_match"]
    nli = signals["nli_primary"]
    evidence.nli_entailment = nli["entailment"]
    evidence.nli_neutral = nli["neutral"]
    evidence.nli_contradiction = nli["contradiction"]
    evidence.numeric_status = signals["numeric"]["status"]


def evidence_search(claims_record: list, document_id: Optional[int] = None,
                    use_agent: Optional[bool] = None) -> claims_judgement:
    """
    For each claim, in parallel:
      1. retrieve evidence: from the uploaded document when document_id is
         given (Step 4), otherwise with the LLM web search;
      2. verify it with NLI + number checks + source lookup + MLP;
      3. with use_agent, let the agent search again while the MLP is unsure;
      4. if the MLP is unsure, or the claim is contradicted, let the LLM
         review the original passages and write a correction.
    Results are then written to the database in one transaction. A failure in
    any step affects only that claim, never the whole task.
    """
    if not claims_record:
        return claims_judgement(claim_judgement=[])

    if use_agent is None:
        from backend.service.verify_agent import AGENT_DEFAULT
        use_agent = AGENT_DEFAULT

    start = time.perf_counter()
    workers = max(1, min(VERIFY_WORKERS, len(claims_record)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(
            lambda c: _check_claim(c["claim_id"], c["claim_text"], document_id, use_agent), claims_record
        ))
    log.info("Checked %d claims in %.1fs with %d workers", len(results), time.perf_counter() - start, workers)

    judgements_list = []
    with SessionLocal() as session:
        for res in results:
            claim_id, items, checked, reviewed = res["claim_id"], res["items"], res["checked"], res["reviewed"]
            now = datetime.now()
            rows = [
                Evidence(
                    claim_id=claim_id,
                    source_title=it["source_title"] or None,
                    source_url=it["source_url"] or None,
                    evidence_text=it["evidence_text"],
                    relation=it["relation"],
                    retrieved_at=now,
                    chunk_id=it["chunk_id"],
                    page=it["page"],
                )
                for it in items
            ]
            session.add_all(rows)
            claim_row = session.get(Claim, claim_id)
            if claim_row is not None:
                claim_row.agent_trace = res.get("trace")
                claim_row.searches = res.get("searches")

            verdict = combine_relations([it["relation"] for it in items])  # LLM-only fallback
            if checked is None:
                for row in rows:
                    row.llm_relation = row.relation
                if claim_row is not None:
                    claim_row.verify_method = "llm"
            else:
                # empty items are dropped upstream, so signals line up with rows
                for row, signals in zip(rows, checked["evidence_signals"]):
                    _apply_signals(row, signals)
                verdict = checked["verdict"]
                if claim_row is not None:
                    claim_row.mlp_verdict = checked["verdict"]  # before review, for evaluation
                    claim_row.confidence_score = checked["confidence"]
                    claim_row.features = checked["features"]
                    claim_row.verify_method = checked["method"]
                    if checked["method"] == "no_evidence":
                        claim_row.explanation = "No reliable evidence was found for this claim."
                if reviewed is not None:
                    verdict = reviewed["verdict"]
                    if claim_row is not None:
                        claim_row.confidence_score = reviewed["confidence"]
                        claim_row.verify_method = reviewed["method"]
                        claim_row.explanation = reviewed["explanation"]
                        claim_row.correction = reviewed["correction"]

            judgements_list.append(claims_id_verification(claims_id=claim_id, verdict=verdict))
        session.commit()
    return claims_judgement(claim_judgement=judgements_list)


if __name__ == "__main__":
    # Manual test: python -m backend.service.evidence_search
    logging.basicConfig(level=logging.INFO)
    from backend.service.claims_Process import insert_claims

    start = time.perf_counter()
    claims_record = insert_claims(1, "Python was first released in 1999. The Eiffel Tower is in Berlin.")
    print(evidence_search(claims_record))
    print(f"{time.perf_counter() - start:.1f}s")