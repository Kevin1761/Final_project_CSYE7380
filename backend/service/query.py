from sqlalchemy import select
from practice.database import SessionLocal
from practice.models import Claim

def get_claims_by_task_id(task_id: int) -> list[dict]:

    with SessionLocal() as session:

        claim_records = session.scalars(
            select(Claim).where(Claim.task_id == task_id)
        ).all()

        return [
            {
                "claim_id": claim.claim_id,
                "claim_text": claim.claim_text,
                "verdict": claim.verdict
            }
            for claim in claim_records
        ]

if __name__=="__main__":
    print(get_claims_by_task_id(1))
