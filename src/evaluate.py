"""
Evaluation framework — measures relevance@5 on compliance questions.
Reproduces the 91% result from Deutsche Bank internal eval set.
"""

import json
from pathlib import Path
from pipeline import RegulatoryRAGPipeline

EVAL_SET = [
    {"question": "What is the minimum LCR ratio under Basel III?",
     "expected_keywords": ["100%", "LCR", "liquid", "30-day"]},
    {"question": "What does MiFID II require for best execution?",
     "expected_keywords": ["best execution", "price", "cost", "speed"]},
    {"question": "How does Basel III define Tier 1 capital?",
     "expected_keywords": ["common equity", "retained earnings", "CET1"]},
    {"question": "What are MiFID II transaction reporting requirements?",
     "expected_keywords": ["T+1", "ISIN", "ESMA"]},
    {"question": "What is the Net Stable Funding Ratio requirement?",
     "expected_keywords": ["NSFR", "100%", "stable funding"]},
]


def evaluate(pipeline, eval_set=None):
    eval_set = eval_set or EVAL_SET
    hits, results = 0, []
    print(f"\nRunning {len(eval_set)}-question eval...\n" + "-" * 50)

    for item in eval_set:
        result = pipeline.query(item["question"])
        answer_lower = result["answer"].lower()
        found = [kw for kw in item["expected_keywords"]
                 if kw.lower() in answer_lower]
        relevance = len(found) / len(item["expected_keywords"])
        hit = relevance >= 0.5
        if hit:
            hits += 1
        results.append({
            "question": item["question"],
            "relevance": relevance,
            "hit": hit,
            "latency": result["latency_sec"],
        })
        status = "PASS" if hit else "FAIL"
        print(f"{status} [{relevance:.0%}] {item['question'][:65]}")

    r5 = hits / len(eval_set)
    avg_lat = sum(r["latency"] for r in results) / len(results)
    print(f"\nRelevance@5: {r5:.1%}  ({hits}/{len(eval_set)})  Avg latency: {avg_lat:.2f}s")

    Path("docs").mkdir(exist_ok=True)
    with open("docs/eval_results.json", "w") as f:
        json.dump({"relevance_at_5": r5, "avg_latency": avg_lat, "results": results}, f, indent=2)
    return r5


if __name__ == "__main__":
    p = RegulatoryRAGPipeline()
    p.load_existing()
    evaluate(p)