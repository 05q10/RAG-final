import json
import argparse
import os
import time
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, asdict, field
import sys

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from models.groq import call_llama
from phases.phase4.run_query import run_query_pipeline
from phases.testing.generate_benchmark_questions import clean_json_output

# ---------------------------------------------------------------------------
# 1. Wire your real pipeline in here
# ---------------------------------------------------------------------------
def run_query(paper_name: str, question: str):
    # Call the actual traversal pipeline without reason printouts
    result = run_query_pipeline(paper_name, question, is_json=False, reason=False)
    final_answer = result.get("answer", "")
    log = result.get("trace", [])
    success = result.get("success", False)
    attempts = result.get("attempts", 0)
    return final_answer, log, success, attempts


# ---------------------------------------------------------------------------
# 2. Scoring
# ---------------------------------------------------------------------------
def node_overlap_score(log: list, expected_node_ids: list) -> dict:
    """Deterministic, no LLM call. Compares visited path against expected nodes."""
    visited_ids = {step["selected_id"] for step in log if step.get("selected_id")}
    expected = set(expected_node_ids)

    if not expected:
        return {"overlap": None, "visited_count": len(visited_ids), "expected_count": 0}

    hit = visited_ids & expected
    return {
        "overlap": len(hit) / len(expected),
        "visited_count": len(visited_ids),
        "expected_count": len(expected),
        "hit_ids": sorted(hit),
        "missed_ids": sorted(expected - visited_ids),
    }


JUDGE_PROMPT = """You are grading a QA system's answer against a reference answer.

Question: {question}

Reference answer: {expected_answer}

System's answer: {actual_answer}

Rate the system's answer as one of: "correct", "partial", "incorrect".
- "correct": conveys the same key facts as the reference, even if worded differently
- "partial": gets some but not all of the key facts, or is vague/incomplete
- "incorrect": wrong, contradicts the reference, or fails to answer

Respond with ONLY a JSON object, no other text:
{{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}}
"""


def llm_judge_score(question: str, expected_answer: str, actual_answer: str) -> dict:
    if not actual_answer.strip():
        return {"verdict": "incorrect", "reason": "System failed to provide an answer."}
        
    prompt = JUDGE_PROMPT.format(
        question=question, expected_answer=expected_answer, actual_answer=actual_answer
    )

    raw = call_llama(
        system_prompt="You are a JSON-only response bot.",
        user_prompt=prompt,
        model="llama-3.3-70b-versatile"
    )
    
    cleaned = clean_json_output(raw)
    try:
        return json.loads(cleaned)
    except Exception as e:
        print(f"Failed to parse LLM judge output: {e}\nRaw output: {raw}")
        return {"verdict": "incorrect", "reason": "Failed to parse judge response."}


VERDICT_WEIGHTS = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


# ---------------------------------------------------------------------------
# 3. Harness
# ---------------------------------------------------------------------------
@dataclass
class QuestionResult:
    id: str
    paper_name: str
    question: str
    category: str
    difficulty: str
    success: bool
    attempts: int
    actual_answer: str
    node_overlap: float | None
    verdict: str
    verdict_reason: str
    num_steps: int
    latency_seconds: float
    log_path: str


def load_benchmark(path: str) -> list:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_latency(log: list) -> float:
    if len(log) < 2:
        return 0.0
    t0 = datetime.fromisoformat(log[0]["timestamp"])
    t1 = datetime.fromisoformat(log[-1]["timestamp"])
    return (t1 - t0).total_seconds()


def run_benchmark(benchmark_path: str, run_id: str, out_dir: str = "benchmark_runs"):
    questions = load_benchmark(benchmark_path)
    run_dir = Path(out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    results = []
    paper_name_from_file = os.path.basename(benchmark_path).replace(".jsonl", "")
    for q in questions:
        print(f"[{q['id']}] {q['question'][:60]}...")

        p_name = q.get("paper_name") or paper_name_from_file
        q["paper_name"] = p_name  # ensure it's populated for the result obj

        start = time.time()
        try:
            actual_answer, log, success, attempts = run_query(p_name, q["question"])
        except Exception as e:
            print(f"  SKIPPED (pipeline error): {e}")
            continue
        wall_latency = time.time() - start

        # save the raw trace next to this run
        log_path = run_dir / f"{q['id']}.json"
        with open(log_path, "w") as f:
            json.dump(log, f, indent=2)

        overlap = node_overlap_score(log, q.get("expected_node_ids", []))

        try:
            judge = llm_judge_score(q["question"], q["expected_answer"], actual_answer)
        except Exception as e:
            judge = {"verdict": "unscored", "reason": str(e)}

        results.append(
            QuestionResult(
                id=q["id"],
                paper_name=q["paper_name"],
                question=q["question"],
                category=q.get("category", "uncategorized"),
                difficulty=q.get("difficulty", "unknown"),
                success=success,
                attempts=attempts,
                actual_answer=actual_answer,
                node_overlap=overlap["overlap"],
                verdict=judge.get("verdict", "incorrect"),
                verdict_reason=judge.get("reason", ""),
                num_steps=len(log),
                latency_seconds=round(compute_latency(log) or wall_latency, 2),
                log_path=str(log_path),
            )
        )

    summary = summarize(results)
    with open(run_dir / "results.json", "w") as f:
        json.dump({"results": [asdict(r) for r in results], "summary": summary}, f, indent=2)

    print_summary(summary)
    return results, summary


def summarize(results: list) -> dict:
    if not results:
        return {}

    scored = [r for r in results if r.node_overlap is not None]
    judged = [r for r in results if r.verdict in VERDICT_WEIGHTS]

    return {
        "num_questions": len(results),
        "success_rate": round(sum(1 for r in results if r.success) / len(results), 3),
        "avg_node_overlap": round(sum(r.node_overlap for r in scored) / len(scored), 3)
        if scored
        else None,
        "answer_correctness": round(
            sum(VERDICT_WEIGHTS[r.verdict] for r in judged) / len(judged), 3
        )
        if judged
        else None,
        "avg_num_steps": round(sum(r.num_steps for r in results) / len(results), 2),
        "avg_latency_seconds": round(sum(r.latency_seconds for r in results) / len(results), 2),
        "by_category": breakdown(results, "category"),
        "by_difficulty": breakdown(results, "difficulty"),
    }


def breakdown(results: list, field_name: str) -> dict:
    groups: dict = {}
    for r in results:
        key = getattr(r, field_name)
        groups.setdefault(key, []).append(r)

    out = {}
    for key, group in groups.items():
        judged = [r for r in group if r.verdict in VERDICT_WEIGHTS]
        out[key] = {
            "n": len(group),
            "success_rate": round(sum(1 for r in group if r.success) / len(group), 3),
            "answer_correctness": round(
                sum(VERDICT_WEIGHTS[r.verdict] for r in judged) / len(judged), 3
            )
            if judged
            else None,
        }
    return out


def print_summary(summary: dict):
    print("\n" + "=" * 50)
    print("BENCHMARK SUMMARY")
    print("=" * 50)
    if not summary:
        print("No results.")
        return
    print(f"Questions run:        {summary['num_questions']}")
    print(f"Success rate:         {summary['success_rate']}")
    print(f"Node retrieval acc:   {summary['avg_node_overlap']}")
    print(f"Answer correctness:   {summary['answer_correctness']}")
    print(f"Avg steps/query:      {summary['avg_num_steps']}")
    print(f"Avg latency (s):      {summary['avg_latency_seconds']}")
    print("\nBy category:")
    for cat, stats in summary["by_category"].items():
        print(f"  {cat:15s} n={stats['n']:3d}  succ={stats['success_rate']}  corr={stats['answer_correctness']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True, help="Path to benchmark .jsonl file")
    parser.add_argument("--run-id", default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--out-dir", default="benchmark_runs")
    args = parser.parse_args()

    run_benchmark(args.benchmark, args.run_id, args.out_dir)
