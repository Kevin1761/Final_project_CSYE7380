"""
Build the training set for the Step 2 MLP.

Run from the repo root:
    python ml/build_training_data.py --n 6000

Source data: VitaminC (Hugging Face "tals/vitaminc"). Wikipedia claim /
evidence pairs labelled SUPPORTS, REFUTES or NOT ENOUGH INFO. Many of them
are contrastive edits of numbers and dates, which is exactly where plain NLI
struggles. Your own data also works: --data-csv with columns claim,evidence,label.

Production features also depend on things a static dataset doesn't contain:
whether the source page could be fetched, whether the LLM's quote was
faithful, and what the LLM itself judged. Those are simulated in simulate().
Every feature is then computed with the same assemble_signals() and
build_features() code that production uses, so the two cannot drift apart.

A share of claims (default 30%) simulates document mode (Step 4): evidence
is a chunk of an uploaded file, so it is the source itself and there is no
LLM verdict.

Production retrieves up to 3 sources per claim, so each example also gets
0 to 2 unrelated "distractor" sources (evidence from other examples), like the
tangential results a real search returns.

The simulation is an approximation. Fine-tune on real, hand-labelled
pipeline output afterwards (see scripts/export_features.py).
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import random
import sys
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.service.source_fetcher import SourceMatch, _similarity  # noqa: E402
from backend.service.verification_signals import (  # noqa: E402
    assemble_signals,
    build_features,
    rule_based_verdict,
)
from backend.service.verify_types import FEATURE_NAMES, LABELS, combine_relations, to_relation  # noqa: E402

Example = Tuple[str, str, str]  # (claim, evidence, label)


def normalize_label(raw, names: Optional[List[str]] = None) -> Optional[str]:
    if isinstance(raw, int):
        if names is None or not 0 <= raw < len(names):
            return None
        raw = names[raw]
    s = str(raw).strip().upper()
    if s.startswith("SUPPORT") or s == "ENTAILMENT":
        return "supports"
    if s.startswith("REFUT") or s.startswith("CONTRADICT"):
        return "contradicts"
    if s.startswith("NOT ENOUGH") or s in {"NEI", "NEUTRAL"}:
        return "neutral"
    return None


def load_examples(args) -> List[Example]:
    """Class-balanced examples from a CSV or a Hugging Face dataset."""
    per_class = args.n // len(LABELS)
    counts = {label: 0 for label in LABELS}
    rows: List[Example] = []

    def take(claim, evidence, label) -> bool:
        if label and claim and evidence and counts[label] < per_class:
            rows.append((claim.strip(), evidence.strip(), label))
            counts[label] += 1
        return all(c >= per_class for c in counts.values())

    if args.data_csv:
        with open(args.data_csv, newline="", encoding="utf-8-sig") as f:
            data = list(csv.DictReader(f))
        random.Random(args.seed).shuffle(data)
        for r in data:
            if take(r.get("claim"), r.get("evidence"), normalize_label(r.get("label", ""))):
                break
    else:
        from datasets import load_dataset

        ds = load_dataset(args.dataset, split=args.split).shuffle(seed=args.seed)
        names = getattr(ds.features.get("label"), "names", None)
        for r in ds:
            if take(r.get("claim"), r.get("evidence"), normalize_label(r.get("label"), names)):
                break

    print(f"Loaded {len(rows)} examples: {dict(counts)}")
    return rows


def simulate(claim: str, evidence: str, label: str, rng: random.Random, args,
             allow_fabricated: bool = True, doc_mode: bool = False) -> Dict:
    """Simulate the production conditions around one (claim, evidence) pair.

    doc_mode simulates Step 4: the evidence is a chunk of an uploaded document,
    so it is the source itself (quote_match 1) and there is no LLM verdict.
    """
    if doc_mode:
        src = SourceMatch(fetched=True, quote_match=1.0, best_quote_passage=evidence, candidates=[evidence])
        return {"evidence": evidence, "quote": evidence, "llm": None, "src": src, "scenario": "document"}

    has_source = rng.random() >= args.p_fetch_fail
    fabricated = allow_fabricated and rng.random() < args.p_fabricated

    # A fabricating LLM tends to "quote" evidence that just restates the claim.
    quote = claim if fabricated else evidence

    if fabricated:
        llm = "supports"  # invented evidence is invented to support
    elif rng.random() < args.llm_acc:
        llm = label
    else:
        llm = rng.choice([x for x in LABELS if x != label])

    if has_source:
        quote_match = _similarity(quote, evidence) if fabricated else 1.0 - rng.uniform(0.0, 0.15)
        src = SourceMatch(
            fetched=True,
            quote_match=round(quote_match, 4),
            best_quote_passage=evidence,
            candidates=[evidence],
        )
    else:
        src = SourceMatch(fetched=False)

    scenario = ("fabricated" if fabricated else "faithful") + ("" if has_source else "_nosource")
    return {"evidence": evidence, "quote": quote, "llm": llm, "src": src, "scenario": scenario}


def simulate_claim(claim: str, evidence: str, label: str, pool: List[str], rng: random.Random, args) -> List[Dict]:
    """The real evidence plus 0..(max_evidence-1) unrelated distractor sources.

    A share of claims (p_doc_mode) simulates document mode for all its sources.
    """
    doc_mode = rng.random() < args.p_doc_mode
    parts = [simulate(claim, evidence, label, rng, args, doc_mode=doc_mode)]
    for _ in range(rng.randint(0, max(0, args.max_evidence - 1))):
        distractor = pool[rng.randrange(len(pool))]
        if distractor != evidence:
            parts.append(simulate(claim, distractor, "neutral", rng, args, allow_fabricated=False, doc_mode=doc_mode))
    return parts


def nli_only_verdict(primaries) -> str:
    """Baseline: the single most confident NLI judgement across sources, no number checks."""
    best = max(primaries, key=lambda r: max(r.entailment, r.contradiction))
    return to_relation(best.label)


def score_all(pairs: List[Tuple[str, str]]) -> Dict[Tuple[str, str], object]:
    """Run NLI once per unique (claim, passage) pair, with progress output."""
    from backend.service.nli_verifier import NLIVerifier

    nli = NLIVerifier.get()
    unique = list(dict.fromkeys(p for p in pairs if p[0] and p[1]))
    results: Dict[Tuple[str, str], object] = {}
    chunk, start = 256, time.time()
    for i in range(0, len(unique), chunk):
        batch = unique[i:i + chunk]
        for pair, res in zip(batch, nli.verify_pairs(batch)):
            results[pair] = res
        done = min(i + chunk, len(unique))
        rate = done / max(time.time() - start, 1e-6)
        print(f"  NLI {done}/{len(unique)} pairs ({rate:.1f}/s)", flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=6000, help="number of examples (class-balanced)")
    ap.add_argument("--dataset", default="tals/vitaminc")
    ap.add_argument("--split", default="train")
    ap.add_argument("--data-csv", help="use a local CSV (claim,evidence,label) instead")
    ap.add_argument("--p-fetch-fail", type=float, default=0.15, help="share of sources that can't be fetched")
    ap.add_argument("--p-fabricated", type=float, default=0.2, help="share of LLM quotes that restate the claim")
    ap.add_argument("--llm-acc", type=float, default=0.75, help="simulated accuracy of the LLM's own verdict")
    ap.add_argument("--max-evidence", type=int, default=3, help="max sources per claim, as in production")
    ap.add_argument("--p-doc-mode", type=float, default=0.3, help="share of claims simulating document mode (Step 4)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "ml" / "data" / "mlp_train.csv"))
    args = ap.parse_args()

    examples = load_examples(args)
    rng = random.Random(args.seed)
    pool = [e for _, e, _ in examples]
    sims = [simulate_claim(c, e, y, pool, rng, args) for c, e, y in examples]

    pairs = []
    for (claim, _, _), parts in zip(examples, sims):
        for part in parts:
            pairs.append((claim, part["quote"]))
            if part["src"].fetched:
                pairs.append((claim, part["evidence"]))
    print(f"Scoring {len(pairs)} NLI pairs (duplicates are scored once)...")
    nli_results = score_all(pairs)

    out_rows = []
    for (claim, evidence, label), parts in zip(examples, sims):
        signals, primaries = [], []
        for part in parts:
            quote_nli = nli_results[(claim, part["quote"])]
            src_nli = nli_results[(claim, part["evidence"])] if part["src"].fetched else None
            signals.append(assemble_signals(claim, part["quote"], quote_nli, part["src"], src_nli, part["llm"]))
            primaries.append(src_nli or quote_nli)
        feats = build_features(signals)
        rule_verdict, _ = rule_based_verdict(feats, signals)
        out_rows.append({
            **feats,
            "label": label,
            "rule_verdict": rule_verdict,                                  # Step 1 rules baseline
            "nli_verdict": nli_only_verdict(primaries),                    # NLI-only baseline
            # simulated LLM verdict; empty in document mode (no LLM there), so the
            # llm_only baseline is only scored where an LLM verdict exists
            "llm_relation": "" if parts[0]["llm"] is None else combine_relations([p["llm"] for p in parts]),
            "scenario": parts[0]["scenario"],
            "n_sources": len(parts),
            "claim": claim,
            "evidence": evidence,
        })

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = FEATURE_NAMES + ["label", "rule_verdict", "nli_verdict", "llm_relation", "scenario", "n_sources", "claim", "evidence"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"\nWrote {len(out_rows)} rows to {out}")
    print("Labels:   ", dict(Counter(r["label"] for r in out_rows)))
    print("Scenarios:", dict(Counter(r["scenario"] for r in out_rows)))
    print("Sources per claim:", dict(sorted(Counter(r["n_sources"] for r in out_rows).items())))


if __name__ == "__main__":
    main()