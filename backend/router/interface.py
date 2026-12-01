import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException
from sqlalchemy import select

from backend.service.claims_Process import insert_claims
from backend.service.evidence_search import evidence_search
from backend.service.get_text_by_id import get_text_by_id
from backend.service.insert_claims_verdict import insert_claims_verdict
from backend.service.insert_database_taskid import insert_task_id
from backend.service.query import get_claims_by_task_id
from backend.service.update_task_status import update_task_status
from backend.vo.obj import getResult, verification
from practice.database import SessionLocal
from practice.models import Claim, Evidence, VerificationTask

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Demo"])


def _mark_failed(task_id: int) -> None:
    with SessionLocal() as session:
        task = session.get(VerificationTask, task_id)
        if task is not None:
            task.status = "failed"
            session.commit()


def process_verification(task_id: int):
    # Any exception used to leave the task "pending" forever and the
    # frontend polling endlessly. Now it is marked "failed" instead.
    try:
        text_obj = get_text_by_id(task_id)
        claims_info_object = insert_claims(task_id, text_obj)       # LLM: extract claims
        judgement_object = evidence_search(claims_info_object)      # LLM search + Step 1 checks
        log.info("Task %s judgements: %s", task_id, judgement_object)
        insert_claims_verdict(judgement_object)
        update_task_status(task_id)
    except Exception:
        log.exception("Verification task %s failed", task_id)
        _mark_failed(task_id)


@router.post("/verify", status_code=202)
def verify(request: verification, background_tasks: BackgroundTasks):
    # 1. 创建任务，保存用户输入
    task = insert_task_id(request.original_text)
    task_id = task["task_id"]

    # 2. 后台执行核查
    background_tasks.add_task(process_verification, task_id)

    # 3. 立即返回任务 ID
    return {"task_id": task_id, "status": "pending"}


@router.get("/verify/{task_id}")
def get_result(task_id: int):
    with SessionLocal() as session:
        task = session.get(VerificationTask, task_id)
        if task is None:
            raise HTTPException(404, "Task not found")
        status = task.status

    # 未完成（pending / failed），只返回状态
    if status != "completed":
        return {"task_id": task_id, "status": status}

    return {
        "task_id": task_id,
        "status": "completed",
        "text": get_text_by_id(task_id),
        "claims": get_claims_by_task_id(task_id),
    }


@router.post("/verifyResult")
def verify_result(request: getResult):
    return 0


@router.get("/claims/{claim_id}")
def get_claim_details(claim_id: int):
    with SessionLocal() as session:
        claim = session.get(Claim, claim_id)
        if claim is None:
            raise HTTPException(status_code=404, detail="Claim not found")

        evidences = session.scalars(select(Evidence).where(Evidence.claim_id == claim_id)).all()

        return {
            "claim_id": claim.claim_id,
            "claim_text": claim.claim_text,
            "verdict": claim.verdict,
            "confidence_score": claim.confidence_score,
            "verify_method": claim.verify_method,
            "mlp_verdict": claim.mlp_verdict,
            "explanation": claim.explanation,
            "correction": claim.correction,
            "evidences": [
                {
                    "evidence_id": e.evidence_id,
                    "source_title": e.source_title,
                    "source_url": e.source_url,
                    "evidence_text": e.evidence_text,
                    "relation": e.relation,
                    "llm_relation": e.llm_relation,
                    "source_passage": e.source_passage,
                    "quote_match": e.quote_match,
                    "nli": {
                        "entailment": e.nli_entailment,
                        "neutral": e.nli_neutral,
                        "contradiction": e.nli_contradiction,
                    },
                    "numeric_status": e.numeric_status,
                }
                for e in evidences
            ],
        }


@router.get("/history")
def get_history():
    with SessionLocal() as session:
        tasks = session.scalars(
            select(VerificationTask).order_by(VerificationTask.created_at.desc())
        ).all()
        return [
            {
                "task_id": t.task_id,
                "original_text": t.original_text,
                "status": t.status,
                "created_at": t.created_at,
            }
            for t in tasks
        ]