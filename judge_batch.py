import json
import fitz
import os
import sys

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(CURRENT_DIR)

from models.groq import call_llama

def get_pdf_text(paper_name):
    path = f"qasper/{paper_name}/{paper_name}.pdf"
    if not os.path.exists(path):
        return ""
    doc = fitz.open(path)
    text = ""
    for page in doc:
        text += page.get_text("text") + "\n"
    return text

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

    pdf_texts = {}
    for r in results:
        paper = r["paper"]
        if paper not in pdf_texts:
            pdf_texts[paper] = get_pdf_text(paper)
    
    for i, r in enumerate(results):
        print(f"Judging {i+1}/12...")
        doc_text = pdf_texts[r["paper"]]
        q = r["query"]
        
        cb = r.get("closed_book_answer", "")
        fb = r.get("flat_baseline_answer", "")
        ha = r.get("hierarchical_answer", "")
        
        r["closed_book_verdict"] = judge_answer(q, doc_text, cb).get("verdict", "incorrect")
        r["baseline_verdict"] = judge_answer(q, doc_text, fb).get("verdict", "incorrect")
        r["hierarchical_verdict"] = judge_answer(q, doc_text, ha).get("verdict", "incorrect")

    with open("batch_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Done judging.")

if __name__ == "__main__":
    main()
