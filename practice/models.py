from datetime import datetime

from sqlalchemy import JSON, BigInteger, DateTime, Float, ForeignKey, Integer, String, Text, func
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