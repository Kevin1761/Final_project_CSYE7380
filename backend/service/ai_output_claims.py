"""
Claim extraction: split a text into check-worthy factual claims.

Changes from the original one-line prompt:
- Only check-worthy statements are extracted. Statements about the assistant
  itself ("I don't have access to the report"), opinions, advice, hypotheticals,
  formulas and offers used to come through and get "verified", producing
  nonsense such as the correction "I do have access to the report".
- Each claim is atomic (one fact) and self-contained (pronouns replaced by
  names), so evidence retrieval can find what it is about.
- Each claim carries the input sentence it came from, so the frontend can
  highlight it (start/end offsets, computed in claims_Process).

Config: CLAIM_MODEL (default gpt-5-mini).
"""
from __future__ import annotations

import os
from typing import List, Optional

from openai import OpenAI
from pydantic import BaseModel

from backend.service.llm_config import llm_call

CLAIM_MODEL = os.getenv("CLAIM_MODEL", "gpt-5-mini")


class ExtractedClaim(BaseModel):
    claim_text: str
    source_sentence: str


class ClaimList(BaseModel):
    claims: List[ExtractedClaim]


INSTRUCTIONS = """You extract check-worthy factual claims from a text, so that each one can be verified against evidence.

A check-worthy claim is a statement about the world that is either true or false: facts about people, organizations, products, places, events, dates, numbers and amounts. What an organization reported, announced, plans or expects is also factual (for example "The company expects 2026 revenue of $2 billion").

Do not extract:
- statements about the writer or the assistant itself ("I don't have access to the report", "I can calculate this for you")
- the writer's own opinions, advice, recommendations, instructions or offers
- hypothetical or conditional statements and illustrative examples ("if revenue were $120 million...")
- definitions, formulas and general methods ("growth is calculated as...")
- questions, greetings and disclaimers

For each claim:
- claim_text: one fact only. Split sentences that state several facts, but keep each number together with what it measures. Replace pronouns and vague references with the names they refer to, so the claim makes sense on its own ("It grew 14%" becomes "Lumora Robotics' revenue grew 14% in 2025"). Keep the original numbers, dates and wording: do not correct, round, add or drop anything.
- source_sentence: the sentence of the input text that the claim comes from, copied character for character.

If the text contains no check-worthy claims, return an empty list."""

_client: Optional[OpenAI] = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()  # created lazily: importing this module no longer needs the API key
    return _client


def ai(text: str) -> ClaimList:
    """Extract claims. Keeps the original name and return shape (`.claims[i].claim_text`)."""
    resp = llm_call(
        _get_client().responses.parse,
        model=CLAIM_MODEL,
        input=text,
        instructions=INSTRUCTIONS,
        text_format=ClaimList,
    )
    return resp.output_parsed or ClaimList(claims=[])