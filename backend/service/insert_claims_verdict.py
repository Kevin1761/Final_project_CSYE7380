from practice.database import SessionLocal
from backend.vo.obj import claims_id_verification,claims_judgement
from practice.models import Claim


def insert_claims_verdict(obj:claims_judgement)-> int:

    with SessionLocal() as session:
        for item in obj.claim_judgement:
            claim_obj =session.get(Claim,item.claims_id)
            claim_obj.verdict = item.verdict
            task_id=claim_obj.task_id
            session.add(claim_obj)

        session.commit()

    return task_id




