"""
Step 1 smoke test. Run from the repo root:

    python scripts/test_step1.py            # number checks only (instant)
    python scripts/test_step1.py --nli      # also runs the NLI model

The first --nli run downloads the model (about 1.4 GB for roberta-large-mnli).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from backend.service.numeric_check import compare_numbers  # noqa: E402

NUMBER_CASES = [
    ("该公司 2025 年营收增长 18%", "2025年营收同比增长12%，主要来自国内业务。", "conflict"),
    ("Revenue reached $3.2 billion in 2024.", "In fiscal 2024 the company reported revenue of $3,214 million.", "match"),
    ("Python was first released in 1991.", "Guido van Rossum released Python in February 1991.", "match"),
    ("Python was first released in 1989.", "Guido van Rossum released Python in February 1991.", "conflict"),
    ("GPT-4 is a large language model.", "GPT-4 was released by OpenAI.", "no_numbers"),
    ("The plant has 5 production lines.", "The report does not mention production capacity.", "not_found"),
    ("净利润为 1.5 亿元", "公司全年实现净利润15,020万元。", "match"),
    ("Margin rose by 2.5 percentage points.", "Gross margin improved 2.5pp year over year.", "match"),
]

NLI_CASES = [
    # (claim, evidence, expected verdict)
    ("Python was first released in 1991.",
     "Python was conceived in the late 1980s by Guido van Rossum. Its first release came in February 1991.",
     "supports"),
    ("Python was first released in 2001.",
     "Python was conceived in the late 1980s by Guido van Rossum. Its first release came in February 1991.",
     "contradicts"),
    ("The company's revenue grew 18% in 2025.",
     "In 2025, the company's revenue grew 12% year over year, driven by domestic sales.",
     "contradicts"),
    ("The Eiffel Tower is located in Berlin.",
     "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.",
     "contradicts"),
    ("The company plans to open a factory in Vietnam.",
     "In 2025, the company's revenue grew 12% year over year, driven by domestic sales.",
     "neutral"),
]


def test_numbers() -> int:
    failures = 0
    for claim, evidence, expected in NUMBER_CASES:
        got = compare_numbers(claim, evidence)
        ok = got.status == expected
        failures += not ok
        print(f"[{'OK ' if ok else 'FAIL'}] {got.status:<10} (expected {expected}) | {claim}")
        if not ok:
            print("        details:", got.details)
    return failures


def test_nli() -> int:
    from backend.service.verification_signals import verify_claim

    failures = 0
    for claim, evidence, expected in NLI_CASES:
        # No URL: tests the offline path (NLI on the quote + number checks)
        result = verify_claim(claim, [{"evidence_text": evidence, "source_url": None, "relation": None}])
        ok = result["verdict"] == expected
        failures += not ok
        nli = result["evidence_signals"][0]["nli_primary"]
        print(
            f"[{'OK ' if ok else 'FAIL'}] {result['verdict']:<11} conf={result['confidence']:.2f} "
            f"(E={nli['entailment']:.2f} N={nli['neutral']:.2f} C={nli['contradiction']:.2f}) | {claim}"
        )
    return failures


if __name__ == "__main__":
    print("== Number checks ==")
    total_fail = test_numbers()
    if "--nli" in sys.argv:
        print("\n== NLI + full Step 1 pipeline ==")
        total_fail += test_nli()
    print(f"\n{'All passed' if total_fail == 0 else f'{total_fail} failed'}")
    sys.exit(1 if total_fail else 0)
