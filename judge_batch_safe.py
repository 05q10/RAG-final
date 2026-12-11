import json
import fitz
import os
import sys
import numpy as np
from sentence_transformers import SentenceTransformer
import time

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.groq import call_llama

def get_pdf_chunks(paper_name):
    path = f"qasper/{paper_name}/{paper_name}.pdf"
    if not os.path.exists(path):
        return []
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    words = text.split()
    chunk_size = 200
    overlap = 50
    chunks = []
    for i in range(0, max(1, len(words) - overlap), chunk_size - overlap):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

model = SentenceTransformer("all-MiniLM-L6-v2")

def get_relevant_context(question, chunks, top_k=5):
    if not chunks: return ""
    chunk_embeddings = model.encode(chunks)
    q_emb = model.encode([question])[0]
    scores = np.dot(chunk_embeddings, q_emb) / (np.linalg.norm(chunk_embeddings, axis=1) * np.linalg.norm(q_emb))
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return "\n".join([chunks[i] for i in top_indices])

def judge_answer(question, document_text, answer):
    if not answer or not answer.strip():
        return {"verdict": "incorrect", "reason": "No answer provided."}
    
    prompt = f"""You are an objective judge evaluating an answer against a source document.

Source Document:
{document_text}

Question: {question}

System's Answer: {answer}

Rate the system's answer as one of: "correct", "partial", "incorrect".
- "correct": conveys the factual truth based on the document.
- "partial": gets some but not all of the key facts, or is vague.
- "incorrect": wrong, contradicts the document, or fails to answer.

Respond with ONLY a JSON object, no other text:
{{"verdict": "correct" | "partial" | "incorrect", "reason": "<one sentence>"}}
"""
    try:
        raw = call_llama(system_prompt="You are a JSON-only response bot.", user_prompt=prompt, model="openai/gpt-oss-20b")
        start = raw.find('{')
        end = raw.rfind('}')
        if start != -1 and end != -1:
            return json.loads(raw[start:end+1])
    except Exception as e:
        print("Error judging:", e)
    return {"verdict": "incorrect", "reason": "Judge failed."}

def main():
    with open("batch_results.json", "r") as f:
        results = json.load(f)

    pdf_chunks = {}
    for r in results:
        paper = r["paper"]
        if paper not in pdf_chunks:
            pdf_chunks[paper] = get_pdf_chunks(paper)
    
    for i, r in enumerate(results):
        print(f"Judging {i+1}/12...")
        chunks = pdf_chunks[r["paper"]]
        q = r["query"]
        doc_text = get_relevant_context(q, chunks)
        
        cb = r.get("closed_book_answer", "")
        fb = r.get("flat_baseline_answer", "")
        ha = r.get("hierarchical_answer", "")
        
        # Adding time.sleep to respect TPM rate limit (8000 TPM)
        # Each judge call uses ~500 tokens. 3 calls = 1500 tokens.
        r["closed_book_verdict"] = judge_answer(q, doc_text, cb).get("verdict", "incorrect")
        time.sleep(2)
        r["baseline_verdict"] = judge_answer(q, doc_text, fb).get("verdict", "incorrect")
        time.sleep(2)
        r["hierarchical_verdict"] = judge_answer(q, doc_text, ha).get("verdict", "incorrect")
        time.sleep(5)

    with open("batch_results_judged.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Done judging.")

if __name__ == "__main__":
    main()
