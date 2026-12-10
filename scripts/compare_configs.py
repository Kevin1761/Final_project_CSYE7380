"""
Compare system configurations on the Lumora test cases, whose answers are known.

The backend reads its configuration at start-up, so run this once per
configuration, restarting the backend in between (PowerShell):

  1. Full system (MLP + LLM review):
         uvicorn backend.main:app
         python scripts/compare_configs.py --label full
  2. Without the LLM review:
         $env:REVIEW_ENABLED="0"; uvicorn backend.main:app
         python scripts/compare_configs.py --label no_review
  3. Hand-written rules only (no MLP, no review):
         $env:VERDICT_BACKEND="rules"; $env:REVIEW_ENABLED="0"; uvicorn backend.main:app
         python scripts/compare_configs.py --label rules_only

  4. Full system plus the re-retrieval agent (no restart needed, the flag
     is sent with each request):
         uvicorn backend.main:app
         python scripts/compare_configs.py --label agent --agent

  Then print the comparison table:
         python scripts/compare_configs.py --summarize

Results are saved to ml/reports/compare_<label>.json. To undo the settings
in a terminal: Remove-Item Env:REVIEW_ENABLED, Env:VERDICT_BACKEND
"""
import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPORTS = ROOT / "ml" / "reports"
SAMPLE = ROOT / "samples" / "Lumora_Robotics_2025_Annual_Report.pdf"
BASE = os.getenv("VERITY_URL", "http://127.0.0.1:8000")

# The four texts from samples/Lumora_test_cases.md
TEXTS = [
    "Lumora Robotics reported revenue of $1.84 billion in 2025, up 14% from the prior year. "
    "Net income rose to $252 million. The company acquired Fieldsense for $95 million in July 2025.",
    "Agricultural Systems was Lumora's fastest-growing segment in 2025. "
    "Warehouse Automation revenue declined during the year.",
    "Lumora launched the Atlas-7 picking robot in March 2024. The company was founded in 2009 in Boston.",
    "Lumora will open a new plant in Monterrey, Mexico, in 2026, creating 900 jobs. "
    "The company also plans to enter the Japanese market next year. "
    "Lumora's CEO expects revenue to double by 2028.",
]

# Expected verdict by keyword, most specific first. The claim extractor may
# split or merge sentences differently on each run, so claims are labelled
# by what they mention rather than by position.
EXPECTED = [
    (("252",), "contradicts"),
    (("Agricultural",), "contradicts"),
    (("declin",), "contradicts"),
    (("Atlas",), "contradicts"),
    (("Boston",), "contradicts"),
    (("Japan",), "contradicts"),
    (("double", "2028"), "neutral"),
    (("1.84",), "supports"),
    (("14%",), "supports"),
    (("Fieldsense",), "supports"),
    (("95 million",), "supports"),
    (("Monterrey",), "supports"),
    (("900",), "supports"),
    (("2009",), "supports"),       # "founded in 2009" alone is true
]
LABELS = ("supports", "contradicts", "neutral")


def expected_for(claim_text):
    for keywords, label in EXPECTED:
        if any(k.lower() in claim_text.lower() for k in keywords):
            return label
    return None


def ensure_document(requests):
    docs = requests.get(f"{BASE}/api/documents", timeout=10).json()
    doc = next((d for d in docs if d["filename"] == SAMPLE.name), None)
    if doc:
        return doc["document_id"]
    if not SAMPLE.exists():
        sys.exit(f"{SAMPLE} not found. Put the sample report in the samples folder.")
    with open(SAMPLE, "rb") as f:
        r = requests.post(f"{BASE}/api/documents", files={"file": (SAMPLE.name, f, "application/pdf")}, timeout=600)
    r.raise_for_status()
    return r.json()["document_id"]


def check(requests, text, document_id, agent=False):
    start = time.time()
    r = requests.post(f"{BASE}/api/verify", json={"original_text": text, "document_id": document_id, "agent": agent},
                      timeout=30)
    r.raise_for_status()
    task_id = r.json()["task_id"]
    while True:
        task = requests.get(f"{BASE}/api/verify/{task_id}", timeout=30).json()
        if task["status"] == "completed":
            return task, time.time() - start
        if task["status"] == "failed":
            sys.exit(f"Task {task_id} failed; see the backend log.")
        if time.time() - start > 600:
            sys.exit(f"Task {task_id} took over 10 minutes.")
        time.sleep(2)


def run(label, agent=False):
    import requests

    try:
        document_id = ensure_document(requests)
    except requests.RequestException:
        sys.exit("Backend not reachable. Start it first: uvicorn backend.main:app")

    claims, seconds = [], []
    for i, text in enumerate(TEXTS, 1):
        print(f"Text {i}/{len(TEXTS)} ...", end=" ", flush=True)
        task, took = check(requests, text, document_id, agent)
        seconds.append(took)
        print(f"{len(task['claims'])} claims in {took:.0f}s")
        for c in task["claims"]:
            claims.append({
                "text": c["claim_text"],
                "expected": expected_for(c["claim_text"]),
                "verdict": c["verdict"],
                "confidence": c.get("confidence_score"),
                "method": c.get("verify_method"),
                "searches": c.get("searches") or 1,
            })

    labelled = [c for c in claims if c["expected"]]
    correct = sum(c["verdict"] == c["expected"] for c in labelled)
    result = {
        "label": label,
        "settings": {**{k: os.getenv(k) for k in ("REVIEW_ENABLED", "VERDICT_BACKEND", "REVIEW_THRESHOLD")},
                     "agent": agent},
        "claims": claims,
        "n_labelled": len(labelled),
        "correct": correct,
        "accuracy": round(correct / len(labelled), 4) if labelled else None,
        "llm_reviews": sum(c["method"] == "llm_review" for c in claims),
        "searches": sum(c["searches"] for c in claims),
        "seconds_per_text": round(sum(seconds) / len(seconds), 1),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out = REPORTS / f"compare_{label}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{label}: {correct}/{len(labelled)} correct, {result['llm_reviews']} LLM reviews, "
          f"{result['searches']} searches, {result['seconds_per_text']}s per text. Saved {out.relative_to(ROOT)}")
    for c in claims:
        mark = "  " if not c["expected"] else ("OK" if c["verdict"] == c["expected"] else "XX")
        exp = c["expected"] or "unlabelled"
        extra = f", {c['searches']} searches" if c["searches"] > 1 else ""
        print(f"  [{mark}] {c['verdict']:<11} expected {exp:<11} via {c['method']}{extra}: {c['text']}")
    unlabelled = [c for c in claims if not c["expected"]]
    if unlabelled:
        print(f"\n{len(unlabelled)} claim(s) matched no keyword and were left out of the accuracy. Check them by hand.")


def summarize():
    files = sorted(REPORTS.glob("compare_*.json"))
    if not files:
        sys.exit("No results yet. Run with --label first.")
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    order = {"agent": 0, "full": 1, "no_review": 2, "rules_only": 3}
    rows.sort(key=lambda r: order.get(r["label"], 9))

    print("| Configuration | Correct | Accuracy | LLM reviews | Searches | Seconds per text |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        acc = f"{r['accuracy']:.0%}" if r["accuracy"] is not None else "-"
        searches = r.get("searches", "-")  # runs saved before the agent existed have no count
        print(f"| {r['label']} | {r['correct']}/{r['n_labelled']} | {acc} | {r['llm_reviews']} | {searches} | {r['seconds_per_text']} |")
    print("\nTest set: the 4 texts in samples/Lumora_test_cases.md, checked against the sample report.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", help="name of this configuration, e.g. full, no_review, rules_only")
    ap.add_argument("--agent", action="store_true", help="turn on the re-retrieval agent for this run")
    ap.add_argument("--summarize", action="store_true", help="print the table comparing all saved runs")
    args = ap.parse_args()
    if args.summarize:
        summarize()
    elif args.label:
        run(args.label, args.agent)
    else:
        ap.print_help()