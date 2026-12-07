"""
Generate labelled MLP training data from real runs of the pipeline.

The MLP was trained on synthetic data (VitaminC + simulated conditions), and on
real documents it was less sure of itself than it should be. This script makes
real, labelled examples automatically, with no hand labelling:

  supports     claims from a RAG answer written from the document
  contradicts  claims holding one of the two facts that "perturbed" mode changed
               (the mode reports what it changed, so the label is known)
  neutral      claims from sentences added to a correct answer about topics the
               document never mentions

Every claim runs through the real pipeline, so its features are exactly what
the MLP sees in production. Rows go to ml/data/generated_real.csv; then:
    python ml/train_mlp.py --extra-csv ml/data/generated_real.csv

Usage (backend running; REVIEW_ENABLED=0 saves money and does not change the
features, which are computed before the LLM review):
    $env:REVIEW_ENABLED="0"; uvicorn backend.main:app
    python ml/generate_real_data.py --document-id 2 --questions 20

Use a DIFFERENT document from the one you evaluate on. If you evaluate with
scripts/compare_configs.py (the Lumora sample report), generate training data
from another report, e.g. a real 10-K, so the test stays a test.

Labels are produced by rules, so a few will be wrong. The script prints a
sample per label: read through it before training.
"""
from __future__ import annotations

import argparse
import csv
import os
import pathlib
import random
import re
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.service.text_utils import sentence_spans  # noqa: E402
from backend.service.verify_types import FEATURE_NAMES  # noqa: E402

BASE = os.getenv("VERITY_URL", "http://127.0.0.1:8000")
MODEL = os.getenv("ANSWER_MODEL", "gpt-5-mini")
OUT_FIELDS = FEATURE_NAMES + ["label", "kind", "mlp_verdict", "verify_method",
                              "question", "claim_text", "task_id", "claim_id"]

QUESTION_PROMPT = (
    "Write one specific factual question that the passage answers, about a fact stated in it "
    "(a number, date, name, place or event). Name the organization the passage is about so the "
    "question makes sense on its own. Reply with the question only."
)
ADD_PROMPT = (
    "You are creating test data for a fact-checking system. Write one or two short sentences that "
    "could follow the answer below, stating plausible facts about topics the answer does not "
    "touch at all, such as a partnership, an award, an office in another city or a new hire. "
    "Do not reuse any number, date, name or place from the answer. Reply with the sentences only."
)


# ---------------------------------------------------------------- API helpers

def api(method: str, path: str, timeout: int = 180, **kwargs) -> Dict:
    import requests

    r = requests.request(method, BASE + path, timeout=timeout, **kwargs)
    if not r.ok:
        # FastAPI explains a 422 in its body (e.g. which field it rejected): show it.
        raise RuntimeError(f"{method} {path} returned {r.status_code}: {r.text[:300]}")
    return r.json()


def wait(task_id: int, limit: int = 600) -> Optional[Dict]:
    start = time.time()
    while time.time() - start < limit:
        task = api("GET", f"/api/verify/{task_id}", timeout=30)
        if task["status"] == "completed":
            return task
        if task["status"] == "failed":
            print(f"    task {task_id} failed; skipped")
            return None
        time.sleep(2)
    print(f"    task {task_id} timed out; skipped")
    return None


# ---------------------------------------------------------------- LLM helpers

_client = None


def _llm(instructions: str, prompt: str) -> str:
    global _client
    from openai import OpenAI
    from backend.service.llm_config import llm_call

    if _client is None:
        _client = OpenAI()
    resp = llm_call(_client.responses.create, model=MODEL, instructions=instructions, input=prompt)
    return (resp.output_text or "").strip()


def make_questions(document_id: int, n: int, seed: int) -> List[str]:
    from sqlalchemy import select
    from practice.database import SessionLocal
    from practice.models import Document, DocumentChunk

    with SessionLocal() as session:
        doc = session.get(Document, document_id)
        if doc is None:
            sys.exit(f"Document {document_id} not found. Upload it first; GET /api/documents lists the ids.")
        filename = doc.filename
        passages = [c.text for c in session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        ).all() if len(c.text) >= 200]

    random.Random(seed).shuffle(passages)
    questions = []
    for text in passages:
        if len(questions) >= n:
            break
        q = _llm(QUESTION_PROMPT, f"Document: {filename}\n\nPassage:\n{text}").splitlines()
        q = q[0].strip() if q else ""
        if q.endswith("?") and q not in questions:
            questions.append(q)
    print(f"Wrote {len(questions)} questions from {filename}")
    return questions


# ---------------------------------------------------------------- labelling

_TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")


def tokens(text: str) -> set:
    return {t.replace(",", "") for t in _TOKEN.findall((text or "").lower())}


def changed_tokens(original: str, altered: str) -> set:
    """Words or numbers the alteration introduced: "$1,842" -> "$1,942" gives {"1942"}."""
    return {t for t in tokens(altered) - tokens(original) if len(t) > 1 or t.isdigit()}


def overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def sentence_of(text: str, phrase: str) -> Optional[Tuple[int, int]]:
    i = text.lower().find((phrase or "").lower())
    if i < 0:
        return None
    return next(((s, e) for s, e in sentence_spans(text) if s <= i < e), None)


def claim_span(c: Dict) -> Optional[Tuple[int, int]]:
    if isinstance(c.get("start_offset"), int) and isinstance(c.get("end_offset"), int):
        return c["start_offset"], c["end_offset"]
    return None


def label_rag(task: Dict) -> List[Tuple[Dict, str]]:
    return [(c, "supports") for c in task["claims"]]


def label_perturbed(task: Dict, planted: List[Dict]) -> List[Tuple[Dict, str]]:
    """A claim is wrong if it sits in the sentence that holds a changed fact and
    mentions what was changed; the rest of the answer is still correct."""
    errors = []
    for p in planted:
        toks = changed_tokens(p.get("original", ""), p.get("altered", ""))
        if not toks:
            return []  # can't tell which claim holds this change: skip the task
        errors.append((sentence_of(task["text"], p.get("altered", "")), toks))
    labelled = []
    for c in task["claims"]:
        span, ctoks = claim_span(c), tokens(c["claim_text"])
        wrong = any(
            (toks & ctoks) and (sent is None or span is None or overlaps(span, sent))
            for sent, toks in errors
        )
        labelled.append((c, "contradicts" if wrong else "supports"))
    if not any(label == "contradicts" for _, label in labelled):
        return []  # no claim kept a changed fact (e.g. merged away): skip rather than mislabel
    return labelled


def label_neutral(task: Dict, added: Tuple[int, int]) -> List[Tuple[Dict, str]]:
    labelled = []
    for c in task["claims"]:
        span = claim_span(c)
        if span is not None:
            labelled.append((c, "neutral" if overlaps(span, added) else "supports"))
    return labelled


# ---------------------------------------------------------------- features

def features_for(claim_ids: List[int]) -> Dict[int, Tuple[Dict, Optional[str], Optional[str]]]:
    from practice.database import SessionLocal
    from practice.models import Claim

    out = {}
    with SessionLocal() as session:
        for cid in claim_ids:
            c = session.get(Claim, cid)
            if c is not None and c.features:
                out[cid] = (c.features, c.mlp_verdict, c.verify_method)
    return out


def write_rows(path: pathlib.Path, rows: List[Dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def collect(kind: str, task: Dict, labelled: List[Tuple[Dict, str]], question: str) -> List[Dict]:
    feats = features_for([c["claim_id"] for c, _ in labelled])
    rows = []
    for c, label in labelled:
        if c["claim_id"] not in feats:
            continue  # verification failed for this claim: no features
        features, mlp_verdict, method = feats[c["claim_id"]]
        rows.append({
            **{name: features.get(name, 0.0) for name in FEATURE_NAMES},
            "label": label, "kind": kind, "mlp_verdict": mlp_verdict, "verify_method": method,
            "question": question, "claim_text": c["claim_text"],
            "task_id": task["task_id"], "claim_id": c["claim_id"],
        })
    return rows


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--document-id", type=int, required=True, help="uploaded document to generate from")
    ap.add_argument("--questions", type=int, default=20, help="how many questions to write")
    ap.add_argument("--questions-file", help="use your own questions, one per line, instead")
    ap.add_argument("--no-neutral", action="store_true", help="skip the neutral examples")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "ml" / "data" / "generated_real.csv"))
    args = ap.parse_args()

    try:
        api("GET", "/api/documents", timeout=10)
    except Exception:
        sys.exit("Backend not reachable. Start it first (with REVIEW_ENABLED=0 to save money).")
    # The perturbed mode was added in a later version of backend/router/interface.py.
    # This probe is invalid on purpose (document_id is not a number), so it never
    # runs anything; an outdated backend also rejects the mode and lists the ones it knows.
    probe = __import__("requests").post(f"{BASE}/api/ask", json={"document_id": "probe", "question": "probe", "mode": "perturbed"}, timeout=30)
    if probe.status_code == 422 and "closed_book" in probe.text:
        sys.exit("The backend does not know the 'perturbed' mode yet: update backend/router/interface.py "
                 "to the latest version and restart the backend.")

    if args.questions_file:
        questions = [q.strip() for q in open(args.questions_file, encoding="utf-8") if q.strip()]
    else:
        questions = make_questions(args.document_id, args.questions, args.seed)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    samples: Dict[str, List[str]] = {"supports": [], "contradicts": [], "neutral": []}
    start = time.time()

    for qi, question in enumerate(questions, 1):
        print(f"\n[{qi}/{len(questions)}] {question}")
        try:
            doc = {"document_id": args.document_id, "question": question}
            rag = api("POST", "/api/ask", json={**doc, "mode": "rag"})
            pending = [("rag", rag["task_id"], None)]

            pert = api("POST", "/api/ask", json={**doc, "mode": "perturbed"})
            if pert.get("planted_errors"):
                pending.append(("perturbed", pert["task_id"], pert["planted_errors"]))

            answer = (rag.get("answer") or "").rstrip()
            if not args.no_neutral and answer:
                extra = " ".join(_llm(ADD_PROMPT, answer).split())
                if extra:
                    text = f"{answer} {extra}"
                    v = api("POST", "/api/verify", json={"original_text": text, "document_id": args.document_id})
                    pending.append(("neutral", v["task_id"], (len(answer) + 1, len(text))))

            # All tasks were started before waiting, so they run at the same time.
            for kind, task_id, extra_info in pending:
                task = wait(task_id)
                if task is None:
                    continue
                if kind == "rag":
                    labelled = label_rag(task)
                elif kind == "perturbed":
                    labelled = label_perturbed(task, extra_info)
                else:
                    labelled = label_neutral(task, extra_info)
                rows = collect(kind, task, labelled, question)
                write_rows(out, rows)
                for r in rows:
                    counts[r["label"]] += 1
                    if len(samples[r["label"]]) < 6:
                        samples[r["label"]].append(r["claim_text"])
                print(f"    {kind:<9} {len(rows)} rows " + str(dict(Counter(r["label"] for r in rows))))
        except Exception as exc:
            print(f"    skipped: {type(exc).__name__}: {exc}")

    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Rows by label: {dict(counts)}")
    print(f"Saved to {out}")
    for label, texts in samples.items():
        print(f"\nSample '{label}' claims (check these look right):")
        for t in texts:
            print(f"  - {t}")
    print(f"\nNext: python ml/train_mlp.py --extra-csv {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()