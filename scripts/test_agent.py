"""
Offline tests for the re-retrieval agent (backend/service/verify_agent.py).

No API key, database or models needed: every side effect is replaced by a
stub, so these tests check the graph's decisions only.

    python scripts/test_agent.py        (or: pytest scripts/test_agent.py)
"""
import pathlib
import sys
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from backend.service.verify_agent import AgentSteps, build_graph, run_agent  # noqa: E402


def ev(n, text="Some passage."):
    return {"kind": "web", "source_title": f"Source {n}", "source_url": f"https://example.org/{n}",
            "evidence_text": text, "relation": "neutral", "chunk_id": None, "page": None}


def make_steps(searches, confidences, reflections, calls):
    """searches: list of item lists returned per search; confidences: verifier confidence
    after each verify; reflections: (decision, query) per reflect call."""
    searches, confidences, reflections = list(searches), list(confidences), list(reflections)

    def find_evidence(claim, document_id, query, seen):
        calls.append(("search", query, len(seen)))
        return searches.pop(0) if searches else []

    def signals_for(claim, items):
        calls.append(("signals", len(items)))
        return [{"relation": "neutral", "source_passage": it["evidence_text"]} for it in items]

    def verdict_from(signals):
        conf = confidences.pop(0)
        method = "no_evidence" if not signals else "mlp"
        verdict = "neutral" if not signals or conf < 0.7 else "supports"
        return {"verdict": verdict, "confidence": conf if signals else 0.0, "method": method,
                "features": {}, "evidence_signals": signals}

    def reflect(claim, document_id, checked, items, queries):
        decision, query = reflections.pop(0)
        calls.append(("reflect", decision, query))
        return SimpleNamespace(decision=decision, query=query, reason="test")

    def review(claim, verdict, confidence, method, passages, force=False):
        calls.append(("review", verdict, len(passages), force))
        return None

    return AgentSteps(find_evidence, signals_for, verdict_from, reflect, review)


def run(searches, confidences, reflections, max_searches=2):
    calls = []
    graph = build_graph(make_steps(searches, confidences, reflections, calls), max_searches=max_searches)
    return run_agent(1, "Python was first released in 1991.", None, graph=graph), calls


def steps(result):
    return [t["step"] for t in result["trace"]]


def test_confident_first_search_does_not_reflect():
    result, calls = run([[ev(1), ev(2)]], [0.93], [])
    assert steps(result) == ["search", "verify"]
    assert result["searches"] == 1
    assert not any(c[0] == "reflect" for c in calls)
    assert ("review", "supports", 2, False) in calls  # settled: review decides itself whether to call the LLM


def test_unsure_then_search_again_then_confident():
    result, calls = run([[ev(1)], [ev(2)]], [0.55, 0.91], [("search_again", "Python 0.9.0 release date alt.sources")])
    assert steps(result) == ["search", "verify", "reflect", "search", "verify"]
    assert result["searches"] == 2 and len(result["items"]) == 2
    assert calls[3] == ("search", "Python 0.9.0 release date alt.sources", 1)  # second search sees the first source
    # signals computed only for the new item in round 2
    assert [c for c in calls if c[0] == "signals"] == [("signals", 1), ("signals", 1)]
    assert result["trace"][2]["query"] == "Python 0.9.0 release date alt.sources"


def test_confident_not_enough_evidence_still_reflects():
    calls = []
    s = make_steps([[ev(1)], [ev(2)]], [], [("search_again", "a sharper query")], calls)
    verdicts = iter([("neutral", 0.96), ("contradicts", 0.9)])

    def verdict_from(signals):
        v, c = next(verdicts)
        return {"verdict": v, "confidence": c, "method": "mlp", "features": {}, "evidence_signals": signals}
    s.verdict_from = verdict_from
    result = run_agent(1, "claim", None, graph=build_graph(s, max_searches=2))
    assert steps(result) == ["search", "verify", "reflect", "search", "verify"]


def test_unsettled_after_last_search_forces_review():
    calls = []
    s = make_steps([[ev(1)], [ev(2)]], [], [("search_again", "a sharper query")], calls)
    verdicts = iter([("neutral", 0.9), ("neutral", 0.85)])

    def verdict_from(signals):
        v, c = next(verdicts)
        return {"verdict": v, "confidence": c, "method": "mlp", "features": {}, "evidence_signals": signals}
    s.verdict_from = verdict_from
    run_agent(1, "Lumora plans to enter the Japanese market next year.", None, graph=build_graph(s, max_searches=2))
    assert calls[-1] == ("review", "neutral", 2, True)


def test_reflect_can_stop():
    result, calls = run([[ev(1)]], [0.5], [("stop", "")])
    assert steps(result) == ["search", "verify", "reflect"]
    assert result["searches"] == 1
    assert calls[-1][0] == "review"


def test_search_cap_is_respected():
    result, calls = run([[ev(1)], [ev(2)]], [0.4, 0.45], [("search_again", "a sharper query")], max_searches=2)
    assert result["searches"] == 2
    assert steps(result) == ["search", "verify", "reflect", "search", "verify"]  # no second reflect
    assert calls[-1][0] == "review"


def test_no_evidence_triggers_another_search():
    result, calls = run([[], [ev(1)]], [0.0, 0.88], [("search_again", "official Python history page")])
    assert result["trace"][1]["method"] == "no_evidence"
    assert steps(result)[2] == "reflect" and result["searches"] == 2


def test_repeated_query_is_treated_as_stop():
    result, calls = run([[ev(1)]], [0.5], [("search_again", "python was first released in 1991.")])
    assert result["trace"][2]["decision"] == "stop"
    assert result["searches"] == 1


def test_failing_search_does_not_crash():
    calls = []
    s = make_steps([], [0.0], [("stop", "")], calls)

    def broken(*a):
        raise RuntimeError("search API down")
    s.find_evidence = broken
    result = run_agent(1, "claim", None, graph=build_graph(s, max_searches=2))
    assert result["searches"] == 1 and result["items"] == []
    assert result["trace"][1]["method"] == "no_evidence"


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[OK]   {name}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
