from datetime import datetime

from sqlalchemy import JSON, BigInteger, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    age: Mapped[int] = mapped_column(Integer)


class VerificationTask(Base):
    __tablename__ = "verification_task"

    task_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    original_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, server_default="pending")
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.current_timestamp()
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    # Step 4: set when the text is verified against an uploaded document
    document_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)


class Claim(Base):
    __tablename__ = "claim"

    claim_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("verification_task.task_id", ondelete="CASCADE"), nullable=False
    )
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    verdict: Mapped[str | None] = mapped_column(String(30), nullable=True)
    confidence_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    correction: Mapped[str | None] = mapped_column(Text, nullable=True)
    start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Step 1-2
    features: Mapped[dict | None] = mapped_column(JSON, nullable=True)            # MLP input
    verify_method: Mapped[str | None] = mapped_column(String(20), nullable=True)  # mlp | rules | llm_review | no_evidence | llm

    # Step 3
    mlp_verdict: Mapped[str | None] = mapped_column(String(30), nullable=True)    # verdict before LLM review
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)          # why, citing evidence [1], [2]

    # Re-retrieval agent
    agent_trace: Mapped[list | None] = mapped_column(JSON, nullable=True)         # the agent's steps; null without the agent
    searches: Mapped[int | None] = mapped_column(Integer, nullable=True)          # evidence searches run for this claim


class Evidence(Base):
    __tablename__ = "evidence"

    evidence_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    claim_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("claim.claim_id", ondelete="CASCADE"), nullable=False
    )
    source_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_text: Mapped[str] = mapped_column(Text, nullable=False)
    relation: Mapped[str | None] = mapped_column(String(30), nullable=True)
    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.current_timestamp()
    )

    # Step 1
    llm_relation: Mapped[str | None] = mapped_column(String(30), nullable=True)
    source_passage: Mapped[str | None] = mapped_column(Text, nullable=True)
    quote_match: Mapped[float | None] = mapped_column(Float, nullable=True)
    nli_entailment: Mapped[float | None] = mapped_column(Float, nullable=True)
    nli_neutral: Mapped[float | None] = mapped_column(Float, nullable=True)
    nli_contradiction: Mapped[float | None] = mapped_column(Float, nullable=True)
    numeric_status: Mapped[str | None] = mapped_column(String(20), nullable=True)

    # Step 4: document evidence
    chunk_id: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Document(Base):
    """An uploaded file used as an evidence source (Step 4)."""

    __tablename__ = "document"

    document_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    n_pages: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_chunks: Mapped[int] = mapped_column(Integer, nullable=False)
    n_chars: Mapped[int] = mapped_column(Integer, nullable=False)
    embed_model: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.current_timestamp()
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunk"

    chunk_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("document.document_id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)  # float32 vector