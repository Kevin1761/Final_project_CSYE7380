
from fastapi import APIRouter, HTTPException

from fastapi import APIRouter, HTTPException, BackgroundTasks
from backend.service.insert_database_taskid import insert_task_id
from backend.vo.obj import verification
from backend.vo.obj import getResult
from backend.service.get_text_by_id import get_text_by_id
from backend.service.claims_Process import insert_claims
from backend.service.evidence_search import evidence_search
from backend.service.insert_claims_verdict import insert_claims_verdict
from backend.service.update_task_status import  update_task_status
from backend.service.query import get_claims_by_task_id
from practice.database import SessionLocal
from sqlalchemy import select
from practice.models import VerificationTask
from practice.models import Evidence
from practice.models import Claim

router = APIRouter(prefix="/api", tags=["Demo"])

def process_verification(task_id: int):
    # get text by id
    text_obj = get_text_by_id(task_id)
    # extract claims from text
    claims_info_object = insert_claims(task_id, text_obj)
    # grade and verify the claims by using llm
    judgement_object = evidence_search(claims_info_object)

    print(judgement_object)

    insert_claims_verdict(judgement_object)

    update_task_status(task_id)


@router.post("/verify", status_code=202)
def verify(request: verification, background_tasks: BackgroundTasks):

    # 1. 创建任务，保存用户输入
    task = insert_task_id(request.original_text)

    task_id = task["task_id"]

    # 2. 后台执行 LLM 核查
    background_tasks.add_task(process_verification, task_id)

    # 3. 立即返回任务 ID
    return {
        "task_id": task_id,
        "status": "pending"
    }

# GET：只查询任务
@router.get("/verify/{task_id}")
def get_result(task_id: int):

    with SessionLocal() as session:
        task = session.get(VerificationTask, task_id)

        if task is None:
            raise HTTPException(404, "Task not found")

        status = task.status

    # 未完成，只返回状态
    if status != "completed":
        return {
            "task_id": task_id,
            "status": status
        }

    # 完成后返回完整结果
    return {
        "task_id": task_id,
        "status": "completed",
        "text": get_text_by_id(task_id),
        "claims": get_claims_by_task_id(task_id)
    }

@router.post("/verifyResult")
def verify_result(request:getResult):
    return 0

@router.get("/claims/{claim_id}")
def get_claim_details(claim_id: int):

    with SessionLocal() as session:

        # 1. 查询 Claim
        claim = session.get(Claim, claim_id)

        if claim is None:
            raise HTTPException(
                status_code=404,
                detail="Claim not found"
            )

        # 2. 查询对应 Evidence
        evidences = session.scalars(
            select(Evidence)
            .where(Evidence.claim_id == claim_id)
        ).all()

        # 3. 返回完整详情
        return {
            "claim_id": claim.claim_id,
            "claim_text": claim.claim_text,
            "verdict": claim.verdict,
            "evidences": [
                {
                    "evidence_id": evidence.evidence_id,
                    "source_title": evidence.source_title,
                    "source_url": evidence.source_url,
                    "evidence_text": evidence.evidence_text,
                    "relation": evidence.relation
                }
                for evidence in evidences
            ]
        }

from sqlalchemy import select
from practice.database import SessionLocal
from practice.models import VerificationTask


@router.get("/history")
def get_history():

    with SessionLocal() as session:

        tasks = session.scalars(
            select(VerificationTask)
            .order_by(VerificationTask.created_at.desc())
        ).all()

        return [
            {
                "task_id": task.task_id,
                "original_text": task.original_text,
                "status": task.status,
                "created_at": task.created_at
            }
            for task in tasks
        ]
