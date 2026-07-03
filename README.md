# HiPath-RAG Web App

This repository contains the backend and frontend for the HiPath-RAG system.

## Setup & Running Locally

### 1. Backend (FastAPI)
The backend manages PDF uploads, tree generation, and LLM traversals.

```bash
# In the root directory (where app.py is located)
# Ensure your Python environment has required packages (fastapi, uvicorn, PyPDF2, etc.)
pip install fastapi uvicorn PyPDF2 python-multipart pydantic

# Run the backend
python app.py
```
The backend runs at `http://localhost:8000`.

### 2. Frontend (Next.js)
The frontend provides the interactive Tree visualizer and traversal trace UI.

```bash
# Open a second terminal and navigate to the frontend folder
cd frontend

# Run the Next.js development server
npm run dev
```
The frontend runs at `http://localhost:3000`. Open this in your browser to use the app!

## Features Added
- **API Endpoints**: `app.py` exposes endpoints for PDF upload with 30-page caps, indexing jobs, and query jobs via an async ThreadPoolExecutor.
- **Trace Output**: The LLM tree traversal (`phase3/traversal.py`) and backtracking steps (`phase4/run_query.py`) are captured in detail and returned with Node IDs.
- **Interactive Tree Viewer**: `frontend/src/components/TreeVisualizer.tsx` uses React Flow and Dagre for clean hierarchical layout, displaying the full RAG tree structure.
- **Trace Visualization**: The query panel steps through traversal choices and backtracks. The tree updates node colors (blue for explored, amber for backtracked, green for taken/accepted path).
