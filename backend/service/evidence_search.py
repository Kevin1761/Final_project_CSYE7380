import logging
import time
from datetime import datetime

from backend.service.llm_websearch import retrieve_evidence
from backend.service.verification_signals import verify_claim
from backend.service.verify_types import combine_relations
from backend.vo.obj import claims_id_verification, claims_judgement
from practice.database import SessionLocal
from practice.models import Claim, Evidence

log = logging.getLogger(__name__)


def _apply_signals(evidence: Evidence, signals: dict) -> None:
    """Write verification signals onto an evidence row."""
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
      1. retrieve up to MAX_EVIDENCE sources with the LLM web search;
      2. verify them with NLI + number checks + source lookup + MLP.
    A failure in either step affects only that claim, never the whole task.
    """
    judgements_list = []
    with SessionLocal() as session:
        for claim in claims_record:
            claim_id = claim["claim_id"]
            claim_text = claim["claim_text"]

            try:
                items = retrieve_evidence(claim_text)
            except Exception:
                log.exception("Evidence retrieval failed for claim %s", claim_id)
                items = []

            now = datetime.now()
            rows = [
                Evidence(
                    claim_id=claim_id,
                    source_title=ev.source_title or None,
                    source_url=ev.source_url or None,
                    evidence_text=ev.evidence_text,
                    relation=ev.relation,
                    retrieved_at=now,
                )
                for ev in items
            ]
            session.add_all(rows)

            verdict = combine_relations([ev.relation for ev in items])  # LLM-only fallback
            claim_row = session.get(Claim, claim_id)
            try:
                checked = verify_claim(claim_text, [
                    {"evidence_text": ev.evidence_text, "source_url": ev.source_url, "relation": ev.relation}
                    for ev in items
                ])
                # retrieve_evidence drops empty items, so signals line up with rows
                for row, signals in zip(rows, checked["evidence_signals"]):
                    _apply_signals(row, signals)
                verdict = checked["verdict"]
                if claim_row is not None:
                    claim_row.confidence_score = checked["confidence"]
                    claim_row.features = checked["features"]
                    claim_row.verify_method = checked["method"]
            except Exception:
                log.exception("Verification failed for claim %s; keeping the LLM verdict", claim_id)
                for row in rows:
                    row.llm_relation = row.relation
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