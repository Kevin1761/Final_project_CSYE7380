"""
End-to-end test through the running server, with known answers.

1. Start the backend:   uvicorn backend.main:app --reload
2. In another terminal: python scripts/smoke_test.py

It uploads samples/Lumora_Robotics_2025_Annual_Report.pdf (once), checks a
text with one planted error against it, and compares the verdicts with the
expected ones. Uses only the document, so no web search is needed.
"""
import os
import pathlib
import sys
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = os.getenv("VERITY_URL", "http://127.0.0.1:8000")
SAMPLE = ROOT / "samples" / "Lumora_Robotics_2025_Annual_Report.pdf"

TEXT = ("Lumora Robotics reported revenue of $1.84 billion in 2025, up 14% from the prior year. "
        "Net income rose to $252 million. "
        "The company acquired Fieldsense for $95 million in July 2025.")
# A claim mentioning the key is expected to get the verdict
EXPECTED = {"252": "contradicts", "Fieldsense": "supports", "1.84": "supports", "14%": "supports"}


def fail(msg):
    print(f"\n[FAIL] {msg}")
    sys.exit(1)


def main():
    print(f"Server: {BASE}")
    try:
        docs = requests.get(f"{BASE}/api/documents", timeout=10).json()
    except requests.RequestException:
        fail("Backend not reachable. Start it with: uvicorn backend.main:app --reload")

    doc = next((d for d in docs if d["filename"] == SAMPLE.name), None)
    if doc:
        print(f"[OK]   Sample already uploaded as document {doc['document_id']}")
    else:
        if not SAMPLE.exists():
            fail(f"{SAMPLE.relative_to(ROOT)} not found. Put the sample report in the samples folder.")
        print("...    Uploading the sample report (the first upload downloads the search models)")
        with open(SAMPLE, "rb") as f:
            r = requests.post(f"{BASE}/api/documents", files={"file": (SAMPLE.name, f, "application/pdf")}, timeout=600)
        if r.status_code != 201:
            fail(f"Upload failed ({r.status_code}): {r.text}")
        doc = r.json()
        print(f"[OK]   Uploaded as document {doc['document_id']} ({doc['n_chunks']} passages)")

    r = requests.post(f"{BASE}/api/verify", json={"original_text": TEXT, "document_id": doc["document_id"]}, timeout=30)
    if r.status_code != 202:
        fail(f"Could not start the check ({r.status_code}): {r.text}")
    task_id = r.json()["task_id"]
    print(f"...    Checking task {task_id}", end="", flush=True)

    start = time.time()
    while True:
        task = requests.get(f"{BASE}/api/verify/{task_id}", timeout=30).json()
        if task["status"] == "completed":
            break
        if task["status"] == "failed":
            fail("The task failed. The backend terminal shows the error.")
        if time.time() - start > 600:
            fail("No result after 10 minutes.")
        print(".", end="", flush=True)
        time.sleep(3)
    print(f" done in {time.time() - start:.0f}s\n")

    wrong = 0
    for c in task["claims"]:
        expected = next((v for k, v in EXPECTED.items() if k in c["claim_text"]), None)
        ok = expected is None or c["verdict"] == expected
        wrong += not ok
        tag = "[OK]  " if ok else "[FAIL]"
        exp = f" (expected {expected})" if expected and not ok else ""
        conf = f"{c['confidence_score']:.2f}" if c.get("confidence_score") is not None else "-"
        print(f"{tag} {c['verdict']:<11} conf {conf}  via {c.get('verify_method')}: {c['claim_text']}{exp}")
        if c.get("correction"):
            print(f"         correction: {c['correction']}")

    if not task["claims"]:
        fail("No claims were extracted. Check the OpenAI key and the backend log.")
    print(f"\n{'All verdicts as expected.' if not wrong else f'{wrong} verdict(s) differ from the expected ones.'}")
    print(f"See it in the browser: {BASE}/app/verity.html")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()