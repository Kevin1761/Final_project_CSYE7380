import logging
import os
from typing import Literal, Optional

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sqlalchemy import select

from backend.service.claims_Process import insert_claims
from backend.service.doc_parsing import UnsupportedDocument
from backend.service.evidence_search import evidence_search
from backend.service.get_text_by_id import get_text_by_id
from backend.service.insert_claims_verdict import insert_claims_verdict
from backend.service.insert_database_taskid import insert_task_id
from backend.service.update_task_status import update_task_status
from backend.vo.obj import getResult
from practice.database import SessionLocal
from practice.models import Claim, Document, Evidence, VerificationTask

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Demo"])

MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024


class VerifyRequest(BaseModel):
    original_text: str
    document_id: Optional[int] = None  # verify against this uploaded document instead of the web
    agent: Optional[bool] = None       # let the agent search again on weak evidence; None = VERITY_AGENT setting


class AskRequest(BaseModel):
    document_id: int
    question: str
    mode: Literal["rag", "closed_book", "perturbed"] = "rag"
    agent: Optional[bool] = None


def _require_document(document_id: int) -> None:
    with SessionLocal() as session:
        if session.get(Document, document_id) is None:
            raise HTTPException(404, f"Document {document_id} not found")


def _mark_failed(task_id: int) -> None:
    with SessionLocal() as session:
        task = session.get(VerificationTask, task_id)
        if task is not None:
            task.status = "failed"
            session.commit()


def process_verification(task_id: int, use_agent: Optional[bool] = None):
    # Any exception marks the task "failed" instead of leaving it pending forever.
    try:
        with SessionLocal() as session:
            task = session.get(VerificationTask, task_id)
            document_id = task.document_id if task is not None else None
        text_obj = get_text_by_id(task_id)
        claims_info_object = insert_claims(task_id, text_obj)                    # LLM: extract claims
        if not claims_info_object:
            with SessionLocal() as session:
                session.get(VerificationTask, task_id).summary = (
                    "No check-worthy factual claims were found in this text."
                )
                session.commit()
        judgement_object = evidence_search(claims_info_object, document_id, use_agent)  # retrieve + verify + review
        log.info("Task %s judgements: %s", task_id, judgement_object)
        if judgement_object.claim_judgement:  # insert_claims_verdict fails on an empty list
            insert_claims_verdict(judgement_object)
        update_task_status(task_id)
    except Exception:
        log.exception("Verification task %s failed", task_id)
        _mark_failed(task_id)


def _start_task(text: str, document_id: Optional[int], background_tasks: BackgroundTasks,
                use_agent: Optional[bool] = None) -> int:
    task_id = insert_task_id(text)["task_id"]
    if document_id is not None:
        with SessionLocal() as session:
            session.get(VerificationTask, task_id).document_id = document_id
            session.commit()
    background_tasks.add_task(process_verification, task_id, use_agent)
    return task_id


@router.post("/verify", status_code=202)
def verify(request: VerifyRequest, background_tasks: BackgroundTasks):
    if request.document_id is not None:
        _require_document(request.document_id)
    task_id = _start_task(request.original_text, request.document_id, background_tasks, request.agent)
    return {"task_id": task_id, "status": "pending"}


@router.get("/verify/{task_id}")
def get_result(task_id: int):
    with SessionLocal() as session:
        task = session.get(VerificationTask, task_id)
        if task is None:
            raise HTTPException(404, "Task not found")

        # 未完成（pending / failed），只返回状态
        if task.status != "completed":
            return {"task_id": task_id, "status": task.status}

        claims = session.scalars(
            select(Claim).where(Claim.task_id == task_id).order_by(Claim.claim_id)
        ).all()
        return {
            "task_id": task_id,
            "status": "completed",
            "document_id": task.document_id,
            "text": task.original_text,
            "summary": task.summary,
            # Everything the frontend needs to highlight the text; details and
            # evidence per claim come from GET /api/claims/{claim_id}.
            # Offsets are Python string indices into "text".
            "claims": [
                {
                    "claim_id": c.claim_id,
                    "claim_text": c.claim_text,
                    "verdict": c.verdict,
                    "confidence_score": c.confidence_score,
                    "verify_method": c.verify_method,
                    "correction": c.correction,
                    "start_offset": c.start_offset,
                    "end_offset": c.end_offset,
                    "searches": c.searches,
                }
                for c in claims
            ],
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
            "searches": claim.searches,
            "agent_trace": claim.agent_trace,
            "evidences": [
                {
                    "evidence_id": e.evidence_id,
                    "source_title": e.source_title,
                    "source_url": e.source_url,
                    "chunk_id": e.chunk_id,
                    "page": e.page,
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
                "document_id": t.document_id,
                "created_at": t.created_at,
            }
            for t in tasks
        ]


# ---------- Step 4: documents (RAG) ----------

@router.post("/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF, TXT, MD or DOCX file to verify text against."""
    from backend.service import doc_store

    data = await file.read()
    if not data:
        raise HTTPException(400, "The file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    try:
        # parsing and embedding are CPU-heavy: keep them off the event loop
        return await run_in_threadpool(doc_store.ingest, file.filename or "document", data)
    except UnsupportedDocument as exc:
        raise HTTPException(415, str(exc))


@router.get("/documents")
def list_documents():
    from backend.service import doc_store

    with SessionLocal() as session:
        docs = session.scalars(select(Document).order_by(Document.created_at.desc())).all()
        return [doc_store.document_summary(d) for d in docs]


@router.post("/ask", status_code=202)
def ask(request: AskRequest, background_tasks: BackgroundTasks):
    """Answer a question about a document, then verify the answer against it.

    mode "rag" answers from retrieved excerpts; "closed_book" answers without
    the document; "perturbed" plants two known errors in a correct answer and
    returns them as planted_errors, an answer key for the demo.
    """
    from backend.service.rag_answer import answer_question

    _require_document(request.document_id)
    result = answer_question(request.document_id, request.question, request.mode)
    if not result["answer"]:
        raise HTTPException(502, "The model returned an empty answer")
    task_id = _start_task(result["answer"], request.document_id, background_tasks, request.agent)
    return {**result, "task_id": task_id, "status": "pending"}