import os
import fitz  # PyMuPDF
import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "yubo2333/MMLongBench-Doc"
OUT = "evaluation_ls/mmlb"
os.makedirs(f"{OUT}/documents", exist_ok=True)

# 1. questions
qpath = hf_hub_download(REPO, "data/train-00000-of-00001.parquet", repo_type="dataset")
df = pd.read_parquet(qpath)
print("columns:", list(df.columns))
print("total questions:", len(df))
print(df.iloc[0].to_dict())

# 2. page counts for every document (downloads each PDF once)
doc_col = "doc_id" if "doc_id" in df.columns else df.columns[0]
pages = {}
for doc in sorted(df[doc_col].unique()):
    try:
        p = hf_hub_download(REPO, f"documents/{doc}", repo_type="dataset", local_dir=OUT)
        pages[doc] = len(fitz.open(p))
    except Exception as e:
        print("skip", doc, e)

small = {d: n for d, n in pages.items() if n <= 30}
print("documents:", len(pages), "| <=30 pages:", len(small))
print("questions in <=30 page docs:", int(df[df[doc_col].isin(small)].shape[0]))
for d, n in sorted(small.items(), key=lambda x: x[1])[:15]:
    print(n, d, (df[doc_col] == d).sum(), "qs")