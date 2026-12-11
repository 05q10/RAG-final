import json
import os
import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Adjust imports according to the workspace structure
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from models.groq import call_llama_no_system
from phases.phase4.run_query import run_query_pipeline

QUERIES = [
    # RNN
    {"paper": "rnn", "type": "easy", "query": "What does RNN stand for?"},
    {"paper": "rnn", "type": "easy", "query": "What are the main applications of RNNs?"},
    {"paper": "rnn", "type": "hard", "query": "What is the relationship between forward propagation and backpropagation through time in training an RNN?"},
    {"paper": "rnn", "type": "hard", "query": "How does the one-to-many architecture differ from the many-to-many architecture in terms of inputs and outputs?"},
    
    # RAG
    {"paper": "rag", "type": "easy", "query": "What does RAG stand for?"},
    {"paper": "rag", "type": "easy", "query": "Which two pre-trained components does RAG combine?"},
    {"paper": "rag", "type": "hard", "query": "How does the RAG-Sequence model differ from the RAG-Token model in how it marginalizes over latent documents?"},
    {"paper": "rag", "type": "hard", "query": "How is the pre-trained neural retriever trained and what parametric generator does the model use?"},
    
    # PromptCAM
    {"paper": "promptcam", "type": "easy", "query": "What is PROMPT-CAM?"},
    {"paper": "promptcam", "type": "easy", "query": "What pretrained Vision Transformer is mentioned as the base model for extracting localized discriminative features?"},
    {"paper": "promptcam", "type": "hard", "query": "How does PROMPT-CAM-DEEP differ from PROMPT-CAM-SHALLOW in terms of where prompts are injected?"},
    {"paper": "promptcam", "type": "hard", "query": "How does the method identify the most discriminative traits after extracting patch embeddings?"},
]

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += (chunk_size - overlap)
    return chunks

class FlatBaseline:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.paper_chunks = {}
        self.paper_embeddings = {}

    def prepare_paper(self, paper_name):
        if paper_name in self.paper_chunks:
            return
        pdf_path = f"qasper/{paper_name}/{paper_name}.pdf"
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF {pdf_path} not found")
        
        doc = fitz.open(pdf_path)
        full_text = ""
        for page in doc:
            full_text += page.get_text("text") + "\n"
        
        chunks = chunk_text(full_text)
        embeddings = self.model.encode(chunks)
        
        self.paper_chunks[paper_name] = chunks
        self.paper_embeddings[paper_name] = embeddings

    def retrieve_and_answer(self, paper_name, query, top_k=5):
        self.prepare_paper(paper_name)
        
        query_emb = self.model.encode([query])
        sims = cosine_similarity(query_emb, self.paper_embeddings[paper_name])[0]
        top_indices = np.argsort(sims)[-top_k:][::-1]
        
        retrieved_text = "\n\n".join([self.paper_chunks[paper_name][i] for i in top_indices])
        
        prompt = f"Context:\n{retrieved_text}\n\nQuestion: {query}\n\nAnswer based purely on the provided context:"
        answer = call_llama_no_system(prompt, model="openai/gpt-oss-20b")
        return answer, retrieved_text

def run_closed_book(query):
    prompt = f"Question: {query}\n\nAnswer the question using only your internal pre-trained knowledge. If you don't know, state that."
    answer = call_llama_no_system(prompt, model="openai/gpt-oss-20b")
    return answer

def main():
    flat_baseline = FlatBaseline()
    results = []

    for idx, q_info in enumerate(QUERIES):
        paper = q_info["paper"]
        query = q_info["query"]
        q_type = q_info["type"]
        
        print(f"\n--- Running Query {idx+1}/12: [{paper}] {query} ---")
        
        # 1. Closed Book
        print("  -> Running Closed Book...")
        cb_answer = run_closed_book(query)
        
        # 2. Flat Baseline
        print("  -> Running Flat Baseline...")
        try:
            fb_answer, fb_context = flat_baseline.retrieve_and_answer(paper, query)
        except Exception as e:
            fb_answer = f"Error: {e}"
        
        # 3. Hierarchical System
        print("  -> Running Hierarchical System...")
        try:
            h_result = run_query_pipeline(paper, query, is_json=False, reason=False)
            h_answer = h_result.get("answer", "")
            h_attempts = h_result.get("attempts", 0)
            h_confidence = h_result.get("confidence", 0.0)
            h_success = h_result.get("success", False)
        except Exception as e:
            h_answer = f"Error: {e}"
            h_attempts = 0
            h_confidence = 0.0
            h_success = False

        res = {
            "paper": paper,
            "type": q_type,
            "query": query,
            "closed_book_answer": cb_answer,
            "flat_baseline_answer": fb_answer,
            "hierarchical_answer": h_answer,
            "hierarchical_attempts": h_attempts,
            "hierarchical_confidence": h_confidence,
            "hierarchical_success": h_success
        }
        results.append(res)
        
        # Save intermediate
        with open("batch_results.json", "w") as f:
            json.dump(results, f, indent=2)

    print("\nBatch evaluation complete. Results saved to batch_results.json")

if __name__ == "__main__":
    main()
