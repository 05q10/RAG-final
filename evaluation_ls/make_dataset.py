import ast, os, sys
sys.path.insert(0, os.path.abspath("."))
from dotenv import load_dotenv
load_dotenv()
import pandas as pd
from huggingface_hub import hf_hub_download
from langsmith import Client

# Ingested documents verified to load; BRO-GL-MMONEY excluded (mixed-source parse)
DOCS = [
    "2310.07609v1.pdf",
    "2303.05039v2.pdf",
    "0e94b4197b10096b1f4c699701570fbf.pdf",
    "7c3f6204b3241f142f0f8eb8e1fefe7a.pdf",
    "936c0e2c2e6c8e0c07c51bfaf7fd0a83.pdf",
    "a5879805d70c854ea4361e43a84e3bb2.pdf",
    "05-03-18-political-release.pdf",
    "3276a5b991c49cf5f9a4af0f7d6fce67.pdf",
]
NAME = "mmlb-v1"

df = pd.read_parquet(hf_hub_download(
    "yubo2333/MMLongBench-Doc", "data/train-00000-of-00001.parquet", repo_type="dataset"))
rows = df[df.doc_id.isin(DOCS)]

client = Client()
if client.has_dataset(dataset_name=NAME):
    raise SystemExit(f"{NAME} already exists. Bump the version (v2) instead of overwriting.")

ds = client.create_dataset(
    NAME,
    description="MMLongBench-Doc subset: 8 documents <=30 pages, ingested at temperature 0, max_tokens=1000",
)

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

n_unans = int((rows.answer == "Not answerable").sum())
print(f"uploaded {len(rows)} examples to {NAME} ({n_unans} unanswerable)")
print(rows.doc_type.value_counts().to_string())