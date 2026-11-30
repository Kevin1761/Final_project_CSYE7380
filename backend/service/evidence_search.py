import logging
import time

from backend.service.llm_websearch import retrieve_evidence
from backend.service.verification_signals import verify_claim
from backend.vo.obj import claims_id_verification, claims_judgement
from practice.database import SessionLocal
from practice.models import Claim, Evidence

log = logging.getLogger(__name__)


def _apply_signals(evidence: Evidence, signals: dict) -> None:
    """Write Step 1 signals onto an evidence row."""
    evidence.llm_relation = evidence.relation  # keep the LLM's own verdict (feature + baseline)
    evidence.relation = signals["relation"]    # verdict from NLI + number checks
    evidence.source_passage = signals["source_passage"]
    evidence.quote_match = signals["quote_match"]
    nli = signals["nli_primary"]
    evidence.nli_entailment = nli["entailment"]
    evidence.nli_neutral = nli["neutral"]
    evidence.nli_contradiction = nli["contradiction"]
    evidence.numeric_status = signals["numeric"]["status"]


def evidence_search(claims_record: list) -> claims_judgement:
    """
    For each claim:
      1. retrieve evidence with the LLM web search (existing step);
      2. verify it with NLI + number checks + source lookup (Step 1).
    If Step 1 fails for a claim, the LLM's verdict is kept so the task
    still completes.
    """
    judgements_list = []
    with SessionLocal() as session:
        for claim in claims_record:
            claim_id = claim["claim_id"]
            claim_text = claim["claim_text"]

            result = retrieve_evidence(claim_text)
            evidence = Evidence(
                claim_id=claim_id,
                source_title=result.source_title,
                source_url=result.source_url,
                evidence_text=result.evidence_text,
                relation=result.relation,
                retrieved_at=result.retrieved_at,
            )
            session.add(evidence)

            verdict = result.relation
            claim_row = session.get(Claim, claim_id)
            try:
                checked = verify_claim(claim_text, [{
                    "evidence_text": result.evidence_text,
                    "source_url": result.source_url,
                    "relation": result.relation,
                }])
                _apply_signals(evidence, checked["evidence_signals"][0])
                verdict = checked["verdict"]
                if claim_row is not None:
                    claim_row.confidence_score = checked["confidence"]
                    claim_row.features = checked["features"]
                    claim_row.verify_method = checked["method"]
            except Exception:
                log.exception("Step 1 failed for claim %s; keeping the LLM verdict", claim_id)
                evidence.llm_relation = result.relation
                if claim_row is not None:
                    claim_row.verify_method = "llm"

            judgements_list.append(claims_id_verification(claims_id=claim_id, verdict=verdict))

        session.commit()
    return claims_judgement(claim_judgement=judgements_list)


if __name__ == "__main__":
    # Manual test: python -m backend.service.evidence_search
    from backend.service.claims_Process import insert_claims

    start = time.perf_counter()
    claims_record = insert_claims(1, "python is crated in 1999")
    print(evidence_search(claims_record))
    print(f"{time.perf_counter() - start:.1f}s")
