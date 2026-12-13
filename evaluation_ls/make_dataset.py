
from dotenv import load_dotenv
load_dotenv()
import ast, os, sys
sys.path.insert(0, os.path.abspath("."))
import pandas as pd
from huggingface_hub import hf_hub_download
from langsmith import Client

DOCS = ["2310.07609v1.pdf"]          # ingested documents only
NAME = "mmlb-pilot-v1"

df = pd.read_parquet(hf_hub_download(
    "yubo2333/MMLongBench-Doc", "data/train-00000-of-00001.parquet", repo_type="dataset"))
rows = df[df.doc_id.isin(DOCS)]

client = Client()
if client.has_dataset(dataset_name=NAME):
    raise SystemExit(f"{NAME} already exists. Bump the version (v2) instead of overwriting.")

ds = client.create_dataset(NAME, description="MMLongBench-Doc pilot, docs <=30 pages, pre-ingested trees")

client.create_examples(
    dataset_id=ds.id,
    inputs=[{"paper": r.doc_id[:-4], "question": r.question} for r in rows.itertuples()],
    outputs=[{
        "answer": r.answer,
        "answer_format": r.answer_format,
        "evidence_pages": ast.literal_eval(r.evidence_pages),
        "evidence_sources": ast.literal_eval(r.evidence_sources),
        "answerable": r.answer != "Not answerable",
    } for r in rows.itertuples()],
    metadata=[{"doc_type": r.doc_type, "doc_id": r.doc_id} for r in rows.itertuples()],
)
print("uploaded", len(rows), "examples to", NAME)