import json
import os
import sys
import fitz
import numpy as np
from sentence_transformers import SentenceTransformer

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.groq import call_llama
from phases.phase4.run_query import run_query_pipeline
from phases.testing.eval_harness import llm_judge_score

PAPER_NAME = "CEB_2020_6_Add.1-EN"
PDF_PATH = f"qasper/{PAPER_NAME}/{PAPER_NAME}.pdf"
BENCHMARK_PATH = f"benchmarks/{PAPER_NAME}.jsonl"

def load_queries(path, n=12):
    queries = []
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                queries.append(json.loads(line))
                if len(queries) == n:
                    break
    return queries

# 1. Closed-Book
def run_closed_book(query):
    prompt = f"Answer the following question. Do not ask for context, just do your best to answer it.\n\nQuestion: {query}"
    actual_answer = call_llama(system_prompt="You are a helpful assistant.", user_prompt=prompt, model="openai/gpt-oss-20b")
    return actual_answer

# 2. Flat RAG
model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = None
chunks_text = None

def init_flat_rag(pdf_path):
    global chunk_embeddings, chunks_text
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    words = text.split()
    chunk_size = 300
    overlap = 50
    chunks = []
    for i in range(0, max(1, len(words) - overlap), chunk_size - overlap):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    if not chunks:
        chunks = [" ".join(words)]
    chunks_text = chunks
    chunk_embeddings = model.encode(chunks)

def run_flat_rag(query, top_k=3):
    global chunk_embeddings, chunks_text
    q_emb = model.encode([query])[0]
    scores = np.dot(chunk_embeddings, q_emb) / (np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(q_emb))
    top_indices = np.argsort(scores)[-top_k:][::-1]
    retrieved_context = "\n".join([chunks_text[i] for i in top_indices])
    
    prompt = f"Given the following context, answer the question.\n\nContext:\n{retrieved_context}\n\nQuestion: {query}\n\nAnswer:"
    actual_answer = call_llama(system_prompt="You are a helpful assistant.", user_prompt=prompt, model="openai/gpt-oss-20b")
    return actual_answer

def run_batch():
    print(f"Initializing Flat RAG with {PDF_PATH}...")
    init_flat_rag(PDF_PATH)
    queries = load_queries(BENCHMARK_PATH, n=12)
    
    results = []
    for i, q in enumerate(queries):
        print(f"\n[{i+1}/12] Query: {q['question']}")
        expected_answer = q["expected_answer"]
        
        # Closed Book
        print("Running Closed Book...")
        cb_answer = run_closed_book(q["question"])
        cb_judge = llm_judge_score(q["question"], expected_answer, cb_answer)
        
        # Flat RAG
        print("Running Flat RAG...")
        fr_answer = run_flat_rag(q["question"])
        fr_judge = llm_judge_score(q["question"], expected_answer, fr_answer)
        
        # Hierarchical
        print("Running Hierarchical Pipeline...")
        try:
            h_result = run_query_pipeline(PAPER_NAME, q["question"], is_json=False, reason=False)
            h_answer = h_result.get("answer", "")
            h_confidence = h_result.get("confidence", 0)
            h_attempts = h_result.get("attempts", 0)
            h_judge = llm_judge_score(q["question"], expected_answer, h_answer)
        except Exception as e:
            print(f"Hierarchical failed: {e}")
            h_answer = ""
            h_confidence = 0
            h_attempts = 0
            h_judge = {"verdict": "incorrect", "reason": str(e)}

        res = {
            "query": q["question"],
            "document": PAPER_NAME,
            "difficulty": q.get("difficulty", "unknown"),
            "category": q.get("category", "unknown"),
            "closed_book_answer": cb_answer,
            "closed_book_verdict": cb_judge.get("verdict", "incorrect"),
            "baseline_answer": fr_answer,
            "baseline_verdict": fr_judge.get("verdict", "incorrect"),
            "hierarchical_answer": h_answer,
            "hierarchical_confidence": h_confidence,
            "hierarchical_attempts": h_attempts,
            "hierarchical_verdict": h_judge.get("verdict", "incorrect")
        }
        results.append(res)
    
    with open("batch_evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
        
    # Analysis
    cb_correct = sum(1 for r in results if r["closed_book_verdict"] == "correct")
    cb_partial = sum(1 for r in results if r["closed_book_verdict"] == "partial")
    cb_acc = (cb_correct + 0.5 * cb_partial) / len(results)
    
    fr_correct = sum(1 for r in results if r["baseline_verdict"] == "correct")
    fr_partial = sum(1 for r in results if r["baseline_verdict"] == "partial")
    fr_acc = (fr_correct + 0.5 * fr_partial) / len(results)
    
    h_correct = sum(1 for r in results if r["hierarchical_verdict"] == "correct")
    h_partial = sum(1 for r in results if r["hierarchical_verdict"] == "partial")
    h_acc = (h_correct + 0.5 * h_partial) / len(results)
    
    compromised_queries = [r["query"] for r in results if r["closed_book_verdict"] == "correct"]
    
    avg_attempts = sum(r["hierarchical_attempts"] for r in results) / len(results)
    backtrack_rate = sum(1 for r in results if r["hierarchical_attempts"] > 1) / len(results)
    
    walkthrough_content = f"""# Batch Evaluation Report

## Closed-Book Accuracy
- Accuracy (Correct=1, Partial=0.5): {cb_acc * 100:.2f}%
- {len(compromised_queries)} out of 12 queries were perfectly answered without any document context. These might be compromised queries (data leakage into the LLM's pre-training).

## Hierarchical Pipeline Performance
- Accuracy: {h_acc * 100:.2f}%
- Average Attempts per Query: {avg_attempts:.2f}
- Backtrack Rate: {backtrack_rate * 100:.2f}%

## Hierarchical vs Flat Baseline (Side-by-Side)
- Hierarchical Accuracy: {h_acc * 100:.2f}%
- Flat Baseline Accuracy: {fr_acc * 100:.2f}%

### Per-Query Breakdown
"""
    for r in results:
        walkthrough_content += f"""
#### Query: {r['query']}
- **Category:** {r['category']}
- **Closed-Book:** {r['closed_book_verdict']}
- **Flat Baseline:** {r['baseline_verdict']}
- **Hierarchical:** {r['hierarchical_verdict']} (Attempts: {r['hierarchical_attempts']})
"""

    walkthrough_path = os.path.join(os.path.expanduser("~"), ".gemini", "antigravity-ide", "brain", "d5c55b9d-48ea-48fc-9a8d-9dc3064a9c09", "walkthrough.md")
    with open(walkthrough_path, "w") as f:
        f.write(walkthrough_content)
        
    print(f"\nEvaluation complete. Results saved to batch_evaluation_results.json and walkthrough.md")

if __name__ == "__main__":
    run_batch()
