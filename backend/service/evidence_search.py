from backend.service.claims_Process import insert_claims
from backend.service.llm_websearch import retrieve_evidence
from practice.database import SessionLocal
from datetime import datetime
from practice.models import Evidence
from backend.vo.obj import claims_id_verification,claims_judgement
import time
## input claims_id and text
## output relation
# 1. 根据 claim_text 生成搜索查询
# 2. 调用外部搜索 API
# 3. 获取实际搜索结果
# 4. 提取标题、URL、证据原文
# 5. 返回结构化的证据列表

claims_record = insert_claims(1,"python is crated in 1999")
def evidence_search(claims_record:list) -> claims_judgement:
    judgements_list = []
    with SessionLocal() as session:
        for claim in claims_record:
            text = claim["claim_text"]
            id = claim["claim_id"]
            result = retrieve_evidence(text)
            models = Evidence(claim_id=id, source_title=result.source_title, source_url=result.source_url,
                              evidence_text=result.evidence_text, relation=result.relation,
                              retrieved_at=result.retrieved_at)
            obj= claims_id_verification(claims_id=id,verdict=result.relation)
            judgements_list.append(obj)

            session.add(models)

        session.commit()
    return claims_judgement(claim_judgement=judgements_list)

if  __name__ == "__main__":
    start = time.perf_counter()
    obj = evidence_search(claims_record)
    print(type(obj))
    print(obj)
    end= time.perf_counter()
    print(end-start)






