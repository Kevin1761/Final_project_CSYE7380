from datetime import datetime
from pydantic import BaseModel
## define pydantic obj
class verification(BaseModel):
    original_text:str

class getResult(BaseModel):
    task_Id:int

class claim_text(BaseModel):
    claim_text:str

class claims(BaseModel):
    claims:list[claim_text]
class claim_info(BaseModel):
    claim_id:int
    claim_text:str

class claim_total(BaseModel):
    claims:list[claim_info]

class result(BaseModel):
    source_title:str
    source_url:str
    evidence_text:str
    relation:str
    retrieved_at: datetime

class check_result(BaseModel):
    result:list[result]

class claims_id_verification(BaseModel):
    claims_id:int
    verdict:str
class claims_judgement(BaseModel):
    claim_judgement:list[claims_id_verification]


