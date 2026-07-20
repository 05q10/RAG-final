import os
import json
import shutil
import fitz
from typing import List, Optional
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from jobs import job_manager
from complete_paper import run_tree_pipeline
from phases.testing.generate_benchmark_questions import generate as generate_questions
from phases.testing.eval_harness import run_benchmark

router = APIRouter()

# Models
class GenerateRequest(BaseModel):
    paper_name: str
    n: int

class SaveRequest(BaseModel):
    paper_name: str
    questions: List[dict]

class RunRequest(BaseModel):
    paper_name: str
    run_id: Optional[str] = None


@router.post("/upload")
async def upload_paper(paper_name: str, file: UploadFile = File(...)):
    # Reuse the exact logic from app.py
    folder_path = f"qasper/{paper_name}"
    os.makedirs(folder_path, exist_ok=True)
    
    file_path = f"{folder_path}/{paper_name}.pdf"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        doc = fitz.open(file_path)
        num_pages = len(doc)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read PDF: {e}")
        
    if num_pages > 30:
        doc.close()
        shutil.rmtree(folder_path, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"PDF is too large ({num_pages} pages).")
        
    for i in range(num_pages):
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=100)
        pix.save(f"{folder_path}/page-{i+1}.jpg")
    doc.close()
        
    def indexing_task():
        run_tree_pipeline(folder_path)
        return {"status": "indexed", "paper": paper_name}
        
    job_id = job_manager.submit_job(indexing_task)
    return {"job_id": job_id, "message": "Indexing started"}


@router.post("/generate-questions")
async def generate_qs(req: GenerateRequest):
    tree_path = f"trees/{req.paper_name}.json"
    if not os.path.exists(tree_path):
        raise HTTPException(status_code=404, detail="Tree not found")
        
    os.makedirs("benchmarks", exist_ok=True)
    draft_path = f"benchmarks/{req.paper_name}.draft.jsonl"
    
    try:
        generate_questions(tree_path, draft_path, req.n)
        
        drafts = []
        if os.path.exists(draft_path):
            with open(draft_path, "r") as f:
                drafts = [json.loads(line) for line in f if line.strip()]
            os.remove(draft_path)
            
        return drafts
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/save-questions")
async def save_qs(req: SaveRequest):
    os.makedirs("benchmarks", exist_ok=True)
    final_path = f"benchmarks/{req.paper_name}.jsonl"
    
    with open(final_path, "w") as f:
        for q in req.questions:
            f.write(json.dumps(q) + "\n")
            
    return {"message": "Saved successfully", "count": len(req.questions)}


@router.post("/run-benchmark")
async def run_bench(req: RunRequest):
    benchmark_path = f"benchmarks/{req.paper_name}.jsonl"
    if not os.path.exists(benchmark_path):
        raise HTTPException(status_code=404, detail="Benchmark not found")
        
    run_id = req.run_id or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    
    results, summary = run_benchmark(benchmark_path, run_id)
    return {"run_id": run_id, "summary": summary, "results": [r.__dict__ for r in results]}


@router.get("/runs/{paper_name}")
async def list_runs(paper_name: str):
    runs = []
    runs_dir = "benchmark_runs"
    if not os.path.exists(runs_dir):
        return []
        
    for run_id in os.listdir(runs_dir):
        result_path = os.path.join(runs_dir, run_id, "results.json")
        if os.path.exists(result_path):
            try:
                with open(result_path, "r") as f:
                    data = json.load(f)
                    # Check if this run is for the requested paper
                    if data.get("results") and data["results"][0].get("paper_name") == paper_name:
                        runs.append({
                            "run_id": run_id,
                            "summary": data.get("summary", {})
                        })
            except Exception:
                pass
                
    # Sort runs newest first
    runs.sort(key=lambda x: x["run_id"], reverse=True)
    return runs


@router.get("/runs/{run_id}/{question_id}")
async def get_run_log(run_id: str, question_id: str):
    log_path = os.path.join("benchmark_runs", run_id, f"{question_id}.json")
    if not os.path.exists(log_path):
        raise HTTPException(status_code=404, detail="Log not found")
        
    with open(log_path, "r") as f:
        return json.load(f)
