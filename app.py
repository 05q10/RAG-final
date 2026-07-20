from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
import json
import shutil
import fitz  # PyMuPDF

from jobs import job_manager
from complete_paper import run_tree_pipeline
from phases.phase4.run_query import run_query_pipeline
from routers.testing import router as testing_router

app = FastAPI(title="HiPath-RAG API")
app.include_router(testing_router, prefix="/testing")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs("tree_views", exist_ok=True)
app.mount("/tree_views", StaticFiles(directory="tree_views"), name="tree_views")

class QueryRequest(BaseModel):
    query: str

@app.post("/papers/{name}/upload")
async def upload_paper(name: str, file: UploadFile = File(...)):
    folder_path = f"qasper/{name}"
    os.makedirs(folder_path, exist_ok=True)
    
    file_path = f"{folder_path}/{name}.pdf"
    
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
        raise HTTPException(status_code=400, detail=f"PDF is too large ({num_pages} pages). Hard cap is 30 pages.")
        
    # Rasterize pages
    for i in range(num_pages):
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=100)
        pix.save(f"{folder_path}/page-{i+1}.jpg")
    
    doc.close()
        
    # Start indexing job
    def indexing_task():
        run_tree_pipeline(folder_path)
        return {"status": "indexed", "paper": name}
        
    job_id = job_manager.submit_job(indexing_task)
    return {"job_id": job_id, "message": "Indexing started"}

@app.get("/papers/{name}/tree")
async def get_tree(name: str):
    tree_path = f"trees/{name}.json"
    if not os.path.exists(tree_path):
        raise HTTPException(status_code=404, detail="Tree not found")
        
    with open(tree_path, "r", encoding="utf-8") as f:
        tree_data = json.load(f)
    return tree_data

@app.post("/papers/{name}/query")
async def query_paper(name: str, req: QueryRequest):
    tree_path = f"trees/{name}.json"
    if not os.path.exists(tree_path):
        raise HTTPException(status_code=404, detail="Tree not found. Please index first.")
        
    def query_task():
        return run_query_pipeline(name, req.query, is_json=False, reason=False)
        
    job_id = job_manager.submit_job(query_task)
    return {"job_id": job_id, "message": "Query started"}

@app.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.dict()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
