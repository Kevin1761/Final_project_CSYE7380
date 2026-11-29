from sqlalchemy import BigInteger, Integer, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from datetime import datetime
from sqlalchemy import BigInteger, String, Text, DateTime, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.orm import DeclarativeBase, MappedAsDataclass

class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True
    )

    name: Mapped[str] = mapped_column(String(100))

    age: Mapped[int] = mapped_column(Integer)

class VerificationTask(Base):
    __tablename__ = "verification_task"

    task_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )
    original_text: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        server_default="pending"
    )

    summary: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        server_default=func.current_timestamp()
    )

    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime,
        nullable=True
    )
from sqlalchemy import BigInteger, Integer, String, Text, Float, ForeignKey



class Claim(Base):
    __tablename__ = "claim"

    claim_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )

    task_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("verification_task.task_id", ondelete="CASCADE"),
        nullable=False
    )

    claim_text: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    verdict: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True
    )

    confidence_score: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    correction: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    start_offset: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    end_offset: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )



class Evidence(Base):
    __tablename__ = "evidence"

    evidence_id: Mapped[int] = mapped_column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )

    claim_id: Mapped[int] = mapped_column(
        BigInteger,
        ForeignKey("claim.claim_id", ondelete="CASCADE"),
        nullable=False
    )

    source_title: Mapped[str | None] = mapped_column(
        String(255),
        nullable=True
    )

    source_url: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    evidence_text: Mapped[str] = mapped_column(
        Text,
        nullable=False
    )

    relation: Mapped[str | None] = mapped_column(
        String(30),
        nullable=True
    )

    retrieved_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        server_default=func.current_timestamp()
    )