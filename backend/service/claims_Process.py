from backend.service.ai_output_claims import ai
from backend.service.text_utils import locate_span
from practice.database import SessionLocal
from practice.models import Claim


def insert_claims(task_Id: int, text: str) -> list:
    """Extract claims from `text`, store them with their position in the text.

    Returns [{"claim_id", "claim_text", "start_offset", "end_offset"}, ...];
    an empty list when the text has no check-worthy claims.
    Offsets are Python string indices (Unicode code points) into `text`.
    """
    extracted = ai(text).claims
    records = []
    with SessionLocal() as session:
        cursor = 0
        for item in extracted:
            claim_text = (item.claim_text or "").strip()
            if not claim_text:
                continue
            # Several claims can come from one sentence, so search from the
            # start (not the end) of the previous match.
            span = locate_span(text, item.source_sentence or claim_text, cursor)
            if span:
                cursor = span[0]
            record = Claim(
                task_id=task_Id,
                claim_text=claim_text,
                start_offset=span[0] if span else None,
                end_offset=span[1] if span else None,
            )
            session.add(record)
            records.append(record)
        session.flush()  # assigns claim_id
        claims_info_list = [
            {
                "claim_id": r.claim_id,
                "claim_text": r.claim_text,
                "start_offset": r.start_offset,
                "end_offset": r.end_offset,
            }
            for r in records
        ]
        session.commit()
    return claims_info_list


if __name__ == "__main__":
    # Manual test: python -m backend.service.claims_Process
    print(insert_claims(1, "Python was created in 1991. Java was released in 1995."))