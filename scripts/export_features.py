"""
Export real pipeline output for hand-labelling.

Run from the repo root:
    python scripts/export_features.py --out ml/data/real_to_label.csv

Then fill in the empty `label` column for each row:
    supports     the claim is true
    contradicts  the claim is false
    neutral      the evidence can't settle it either way
Save it as ml/data/labeled_real.csv and retrain:
    python ml/train_mlp.py --extra-csv ml/data/labeled_real.csv

This labelled file doubles as the real evaluation set for the report: the
`llm_relation` column is the original LLM-only verdict, i.e. our baseline.
"""
import argparse
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from backend.service.verify_types import FEATURE_NAMES  # noqa: E402
from practice.database import SessionLocal  # noqa: E402
from practice.models import Claim, Evidence  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "ml" / "data" / "real_to_label.csv"))
    args = ap.parse_args()

    rows = []
    with SessionLocal() as session:
        claims = session.scalars(
            select(Claim).where(Claim.features.is_not(None)).order_by(Claim.claim_id)
        ).all()
        for c in claims:
            ev = session.scalars(
                select(Evidence).where(Evidence.claim_id == c.claim_id).order_by(Evidence.evidence_id)
            ).first()
            feats = c.features or {}
            rows.append({
                "claim_id": c.claim_id,
                "task_id": c.task_id,
                "claim_text": c.claim_text,
                "evidence_text": ev.evidence_text if ev else "",
                "source_url": ev.source_url if ev else "",
                "pipeline_verdict": c.verdict,
                "mlp_verdict": c.mlp_verdict,
                "confidence": c.confidence_score,
                "verify_method": c.verify_method,
                "llm_relation": ev.llm_relation if ev else "",
                **{name: feats.get(name, 0.0) for name in FEATURE_NAMES},
                "label": "",
            })

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["claim_id", "task_id", "claim_text", "evidence_text", "source_url",
              "pipeline_verdict", "mlp_verdict", "confidence", "verify_method", "llm_relation",
              *FEATURE_NAMES, "label"]
    with open(out, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: opens cleanly in Excel
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} claims to {out}. Fill in the `label` column, then retrain.")


if __name__ == "__main__":
    main()