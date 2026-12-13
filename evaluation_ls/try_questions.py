import ast, json
import os, sys
sys.path.insert(0, os.path.abspath("."))
import pandas as pd
from huggingface_hub import hf_hub_download
from hipath.graph import query_graph

DOC = "2310.07609v1.pdf"
df = pd.read_parquet(hf_hub_download(
    "yubo2333/MMLongBench-Doc", "data/train-00000-of-00001.parquet", repo_type="dataset"))
rows = df[df.doc_id == DOC]

out = []
for _, r in rows.iterrows():
    s = query_graph.invoke({"paper": DOC[:-4], "question": r.question})
    pages = sorted(set(s.get("considered_pages", [])))
    out.append({
        "question": r.question,
        "gold": r.answer,
        "gold_pages": ast.literal_eval(r.evidence_pages),
        "pred": s.get("final_answer"),
        "status": s.get("status"),
        "pages_seen": pages,
        "attempts": len(s.get("attempts", [])),
    })
    print(json.dumps(out[-1], indent=1, default=str))

json.dump(out, open("evaluation_ls/pilot_results.json", "w"), indent=2, default=str)