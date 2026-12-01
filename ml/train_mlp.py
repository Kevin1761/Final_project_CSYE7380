"""
Train the Step 2 MLP verdict aggregator.

Run from the repo root:
    python ml/train_mlp.py
    python ml/train_mlp.py --extra-csv ml/data/labeled_real.csv   # + hand-labelled real output

Outputs:
    backend/models/verdict_mlp.pt   picked up by the backend automatically
    ml/reports/mlp_report.json      metrics, baselines, confidence/coverage table

The coverage table answers the Step 3 question: above which confidence can we
trust the MLP, and how many claims would go to the expensive LLM below it?
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import pathlib
import random
import sys
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.service.mlp_aggregator import DEFAULT_PATH, VerdictMLP  # noqa: E402
from backend.service.verify_types import FEATURE_NAMES, LABELS  # noqa: E402

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def read_rows(path: str, source: str) -> List[Dict]:
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:  # tolerate Excel BOM
        for r in csv.DictReader(f):
            label = (r.get("label") or "").strip().lower()
            if label not in LABELS:
                continue  # unlabelled or invalid
            try:
                x = [float(r[name]) for name in FEATURE_NAMES]
            except (KeyError, ValueError):
                continue
            rows.append({
                "x": x,
                "y": LABELS.index(label),
                "source": source,
                "rule": r.get("rule_verdict") or None,
                "nli": r.get("nli_verdict") or None,
                "llm": r.get("llm_relation") or None,
            })
    print(f"Read {len(rows)} labelled rows from {path}")
    return rows


def split(rows: List[Dict], seed: int):
    """70 / 15 / 15, stratified when every class has enough rows."""
    if len(rows) < 10:
        return rows, [], []
    y = [r["y"] for r in rows]
    strat = y if min(np.bincount(y, minlength=len(LABELS))) >= 4 else None
    train, rest = train_test_split(rows, test_size=0.3, random_state=seed, stratify=strat)
    strat_rest = [r["y"] for r in rest] if strat is not None else None
    val, test = train_test_split(rest, test_size=0.5, random_state=seed, stratify=strat_rest)
    return train, val, test


def tensors(rows: List[Dict]):
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    y = torch.tensor([r["y"] for r in rows], dtype=torch.long)
    return x, y


def train_model(train_rows, val_rows, args) -> VerdictMLP:
    xtr, ytr = tensors(train_rows)
    xva, yva = tensors(val_rows)

    counts = np.bincount(ytr.numpy(), minlength=len(LABELS)).astype(float)
    class_w = torch.tensor(counts.sum() / (len(LABELS) * np.maximum(counts, 1)), dtype=torch.float32)
    sample_w = class_w[ytr] * torch.tensor(
        [args.extra_weight if r["source"] == "real" else 1.0 for r in train_rows], dtype=torch.float32
    )

    model = VerdictMLP(len(FEATURE_NAMES), args.hidden, len(LABELS), args.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(reduction="none")

    best_loss, best_state, bad_epochs = float("inf"), None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = (loss_fn(model(xtr[idx]), ytr[idx]) * sample_w[idx]).sum() / sample_w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = nn.functional.cross_entropy(model(xva), yva).item()
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, bad_epochs = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
        if epoch % 20 == 0:
            print(f"  epoch {epoch:3d}  val_loss {val_loss:.4f}")
        if bad_epochs >= args.patience:
            print(f"  early stop at epoch {epoch} (best val_loss {best_loss:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def fit_temperature(model: VerdictMLP, val_rows) -> float:
    """Temperature scaling: makes the confidence an honest probability."""
    xva, yva = tensors(val_rows)
    with torch.no_grad():
        logits = model(xva)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), yva)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().item())


def scores(y_true: List[str], y_pred: List[str]) -> Dict:
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
    }


def evaluate(model: VerdictMLP, temperature: float, rows: List[Dict]) -> Optional[Dict]:
    if not rows:
        return None
    x, y = tensors(rows)
    with torch.no_grad():
        probs = torch.softmax(model(x) / temperature, dim=-1).numpy()
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = pred == y.numpy()
    true_labels = [LABELS[i] for i in y.tolist()]

    report = {"mlp": scores(true_labels, [LABELS[i] for i in pred])}
    for key, name in (("rule", "step1_rules"), ("nli", "nli_only"), ("llm", "llm_only")):
        pairs = [(t, r[key]) for t, r in zip(true_labels, rows) if r[key] in LABELS]
        if pairs:
            report[name] = scores([p[0] for p in pairs], [p[1] for p in pairs])

    report["confusion_matrix_mlp"] = {
        "labels": LABELS,
        "matrix": confusion_matrix(y.numpy(), pred, labels=range(len(LABELS))).tolist(),
    }
    report["coverage"] = [
        {
            "threshold": t,
            "decided_by_mlp": round(float((conf >= t).mean()), 4),
            "accuracy_on_decided": round(float(correct[conf >= t].mean()), 4) if (conf >= t).any() else None,
            "sent_to_llm": round(float((conf < t).mean()), 4),
        }
        for t in THRESHOLDS
    ]
    return report


def print_report(name: str, rep: Optional[Dict]):
    if not rep:
        return
    print(f"\n=== Test set: {name} ===")
    print(f"{'method':<14}{'n':>7}{'accuracy':>10}{'macro_F1':>10}")
    for method in ("mlp", "step1_rules", "nli_only", "llm_only"):
        if method in rep:
            m = rep[method]
            print(f"{method:<14}{m['n']:>7}{m['accuracy']:>10.3f}{m['macro_f1']:>10.3f}")
    print("\nconfidence threshold -> share decided by MLP / accuracy on those / share sent to LLM")
    for c in rep["coverage"]:
        acc = f"{c['accuracy_on_decided']:.3f}" if c["accuracy_on_decided"] is not None else "  -  "
        print(f"  >= {c['threshold']:.1f}:  {c['decided_by_mlp']:.1%}  /  {acc}  /  {c['sent_to_llm']:.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "ml" / "data" / "mlp_train.csv"))
    ap.add_argument("--extra-csv", help="hand-labelled real pipeline output (from scripts/export_features.py)")
    ap.add_argument("--extra-weight", type=float, default=3.0, help="loss weight of real rows vs synthetic")
    ap.add_argument("--hidden", type=int, nargs="+", default=[32, 16])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(DEFAULT_PATH))
    ap.add_argument("--report", default=str(ROOT / "ml" / "reports" / "mlp_report.json"))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    synth_tr, synth_va, synth_te = split(read_rows(args.data, "synthetic"), args.seed)
    real_tr, real_va, real_te = ([], [], [])
    if args.extra_csv:
        real_tr, real_va, real_te = split(read_rows(args.extra_csv, "real"), args.seed)

    train_rows, val_rows = synth_tr + real_tr, synth_va + real_va
    if not train_rows or not val_rows:
        sys.exit("Not enough labelled rows to train. Run ml/build_training_data.py first.")
    print(f"\nTraining on {len(train_rows)} rows, validating on {len(val_rows)}")
    model = train_model(train_rows, val_rows, args)
    temperature = fit_temperature(model, val_rows)
    print(f"Calibration temperature: {temperature:.3f}")

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": FEATURE_NAMES,
        "hidden": args.hidden,
        "temperature": round(temperature, 4),
        "n_train": len(train_rows),
        "test_synthetic": evaluate(model, temperature, synth_te),
        "test_real": evaluate(model, temperature, real_te),
    }
    print_report("synthetic (VitaminC + simulated conditions)", report["test_synthetic"])
    print_report("real pipeline output", report["test_real"])

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "feature_names": FEATURE_NAMES,
        "labels": LABELS,
        "hidden": list(args.hidden),
        "dropout": args.dropout,
        "temperature": temperature,
        "trained_at": report["trained_at"],
        "n_train": len(train_rows),
    }, out)

    rep_path = pathlib.Path(args.report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved model to {out}\nSaved report to {rep_path}")


if __name__ == "__main__":
    main()
