"""STEP 5 - Measure the search. Without this, every change is a guess.

Each test question comes with the doc sections that really answer it, labelled by hand.

Hit@1  how often a correct section is the very first result
Hit@5  how often a correct section is somewhere in the top 5 (the AI model reads 5)
MRR    average of 1/position of the first correct result (1.0 = always first)
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.generate import MIN_SIMILARITY  # noqa: E402
from app.search import SearchEngine  # noqa: E402

ROWS = [json.loads(line) for line in open("data/eval/questions.jsonl", encoding="utf-8")]


def first_correct(engine: SearchEngine, ids: list[int], answers: dict) -> int | None:
    for position, i in enumerate(ids, start=1):
        allowed = answers.get(engine.chunks[i].page, [])
        if "*" in allowed or engine.chunks[i].heading in allowed:
            return position
    return None


def main() -> None:
    show_misses = "--misses" in sys.argv
    engine = SearchEngine()
    real = [r for r in ROWS if r["answers"]]
    off_topic = [r for r in ROWS if not r["answers"]]
    versions = {
        "keyword only": lambda q: engine.by_keyword(q, 5),
        "vector only": lambda q: engine.by_vector(q, 5),
        "both merged": lambda q: engine.by_both(q, 5),
        "both + reranker": lambda q: [i for i, _ in engine.reranked(q, 5)],
    }
    engine.reranked("warm up", 5)
    results = {}
    print(f"{len(real)} answerable questions\n")
    print(f"{'version':<17}{'Hit@1':>8}{'Hit@5':>8}{'MRR':>8}{'ms':>7}")
    for name, search in versions.items():
        start = time.perf_counter()
        positions = [first_correct(engine, search(r["question"]), r["answers"]) for r in real]
        ms = (time.perf_counter() - start) * 1000 / len(real)
        hit1 = sum(p == 1 for p in positions) / len(real)
        hit5 = sum(p is not None for p in positions) / len(real)
        mrr = sum(1 / p for p in positions if p) / len(real)
        results[name] = {"hit@1": hit1, "hit@5": hit5, "mrr": round(mrr, 3), "ms": round(ms, 1)}
        print(f"{name:<17}{hit1:>8.0%}{hit5:>8.0%}{mrr:>8.2f}{ms:>7.0f}")
        if show_misses:
            for row, p in zip(real, positions):
                if p is None:
                    print("   missed:", row["question"])

    def refused_count(rows: list[dict]) -> int:
        return sum(engine.search(r["question"])[1] < MIN_SIMILARITY for r in rows)

    refused, wrongly = refused_count(off_topic), refused_count(real)
    print(f"\nOff-topic questions refused: {refused} of {len(off_topic)}")
    print(f"Real questions refused by mistake: {wrongly} of {len(real)}")
    results["refusals"] = {"off_topic": len(off_topic), "refused": refused, "wrongly_refused": wrongly}
    Path("data/eval/results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
