from backend.service.ai_output_claims import ai
from practice.models import Claim
from practice.database import SessionLocal
from backend.vo.obj import claim_total
from backend.vo.obj import claim_info

# input : int task id , string text:   /output claims id ,claims for object (list type)
# insert claims into sql

def insert_claims (task_Id: int, text:str):
    ai_output = ai(text)
    #print(type(result.claims))
    claims =[]
    claims_records=[]
    claims_info_list = []

    with SessionLocal() as session:
        #print(vars(claims))
        for item in ai_output.claims:
            claim_record= Claim(task_id=task_Id,claim_text=item.claim_text)
            session.add(claim_record)
            claims_records.append(claim_record)
            session.flush()
        for claim_record in claims_records:
            claims_info_list.append({
            "claim_id": claim_record.claim_id,
            "claim_text": claim_record.claim_text
        })

        session.commit()

    return claims_info_list


#obj =insert_claims(1,"Python was created in 1991. Java was released in 1995.")
#print (type(obj))
        