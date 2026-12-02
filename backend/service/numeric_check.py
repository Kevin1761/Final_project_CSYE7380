"""
Exact checks for numbers, percentages and years.

NLI models are weak at numbers: "revenue grew 18%" vs "revenue grew 12%"
often still scores as entailment because the two sentences are otherwise
identical. This module catches those cases with plain rules.

Supports English and Chinese magnitudes (million / billion / 万 / 亿 ...).
Day-of-month numbers ("December 31", "31 December") are recognised as dates
and only compared with other days.

Known limits: Chinese numerals (百分之十八), number ranges and units such as
kg or km are not interpreted.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List

_MAGNITUDE = {
    "trillion": 1e12, "billion": 1e9, "bn": 1e9, "million": 1e6, "mn": 1e6,
    "thousand": 1e3, "万亿": 1e12, "千万": 1e7, "百万": 1e6, "亿": 1e8, "万": 1e4, "千": 1e3,
}
_PERCENT_UNITS = {"%", "％", "percent", "per cent", "pp", "个百分点"}

_NUM_RE = re.compile(
    r"(?<![A-Za-z_.\d])(?<![A-Za-z]-)"           # skip codes like GPT-4, COVID-19, v2
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)"
    r"(?P<dec>\.\d+)?"
    r"(?P<unit>"
    r"\s?(?:%|％|percentage\s+points?|per\s?cent|percent|pp|trillion|billion|million|thousand|bn|mn)(?![A-Za-z])"
    r"|\s?(?:个百分点|万亿|千万|百万|亿|万|千)"
    r")?",
    re.IGNORECASE,
)


_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
# Day-of-month numbers ("December 31", "31 December", "March 3rd") are dates,
# not amounts: compared with other days only, never with revenue figures.
_DAY_RE = re.compile(
    rf"\b{_MONTH}\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\b"
    rf"|\b(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}",
    re.IGNORECASE,
)


def _day_spans(text: str):
    spans = set()
    for m in _DAY_RE.finditer(text):
        group = "d1" if m.group("d1") else "d2"
        spans.add(m.start(group))
    return spans


@dataclass
class Quantity:
    value: float
    kind: str        # "percent" | "year" | "day" | "number"
    raw: str
    step: float      # resolution of the stated number, e.g. 3.2 billion -> 0.1 billion


@dataclass
class NumericCheck:
    status: str      # "no_numbers" | "match" | "conflict" | "not_found"
    total: int = 0
    matched: int = 0
    conflicting: int = 0
    details: List[Dict] = field(default_factory=list)

    @property
    def match_ratio(self) -> float:
        return self.matched / self.total if self.total else 0.0

    def to_dict(self) -> Dict:
        d = asdict(self)
        d["match_ratio"] = round(self.match_ratio, 4)
        return d


def extract_quantities(text: str) -> List[Quantity]:
    text = text or ""
    out: List[Quantity] = []
    day_starts = _day_spans(text)
    for m in _NUM_RE.finditer(text):
        unit = re.sub(r"\s+", " ", (m.group("unit") or "").strip().lower())
        end = m.end()
        # "7B", "4o": model names and codes, not quantities
        if not unit and end < len(text) and text[end].isascii() and text[end].isalpha():
            continue

        int_part = m.group("int")
        dec = m.group("dec") or ""
        value = float(int_part.replace(",", "") + dec)
        step = 10.0 ** -(len(dec) - 1) if dec else 1.0

        if m.start() in day_starts and not unit and not dec:
            kind = "day"
        elif unit in _PERCENT_UNITS or unit.startswith("percentage point"):
            kind = "percent"
        elif unit in _MAGNITUDE:
            value *= _MAGNITUDE[unit]
            step *= _MAGNITUDE[unit]
            kind = "number"
        elif not dec and "," not in int_part and 1800 <= value <= 2100:
            kind = "year"
        else:
            kind = "number"
        out.append(Quantity(value=value, kind=kind, raw=m.group(0).strip(), step=step))
    return out


def _close(claim_q: Quantity, ev_q: Quantity) -> bool:
    if claim_q.kind in ("year", "day"):
        return abs(claim_q.value - ev_q.value) < 0.5
    # Allow for rounding: "3.2 billion" should match "3,214 million".
    tol = max(0.5 * max(claim_q.step, ev_q.step), 0.005 * abs(claim_q.value))
    return abs(claim_q.value - ev_q.value) <= tol


def compare_numbers(claim: str, evidence: str) -> NumericCheck:
    """Check every number in the claim against the numbers in the evidence."""
    claim_qs = extract_quantities(claim)
    if not claim_qs:
        return NumericCheck(status="no_numbers")
    ev_qs = extract_quantities(evidence)

    check = NumericCheck(status="", total=len(claim_qs))
    for q in claim_qs:
        same_kind = [e for e in ev_qs if e.kind == q.kind]
        hit = next((e for e in same_kind if _close(q, e)), None)
        if hit:
            check.matched += 1
            check.details.append({"claim": q.raw, "status": "match", "evidence": hit.raw})
        elif same_kind:
            check.conflicting += 1
            check.details.append({
                "claim": q.raw,
                "status": "conflict",
                "evidence_values": [e.raw for e in same_kind[:5]],
            })
        else:
            check.details.append({"claim": q.raw, "status": "not_found"})

    if check.conflicting:
        check.status = "conflict"
    elif check.matched == check.total:
        check.status = "match"
    else:
        check.status = "not_found"
    return check