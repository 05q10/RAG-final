import collections
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath("."))
from dotenv import load_dotenv
load_dotenv()
from langsmith import Client

client = Client()
by_model = collections.Counter()
samples = {}

for proj in sorted(client.list_projects(name_contains="hipath-"), key=lambda p: p.name):
    if proj.name == "hipath-rag":
        continue
    for run in client.list_runs(project_name=proj.name, run_type="llm", error=True):
        meta = (run.extra or {}).get("metadata", {})
        model = meta.get("ls_model_name", "unknown")
        msg = (run.error or "").replace("\n", " ")
        kind = "per-day (TPD)" if "per day" in msg or "(TPD)" in msg else \
               "per-minute" if "per minute" in msg or "(TPM)" in msg or "(OTPM)" in msg or "(ITPM)" in msg else "other"
        by_model[(model, kind)] += 1
        samples.setdefault((model, kind), msg[:260])

print("failed calls by model and limit type:")
for (model, kind), n in by_model.most_common():
    print(f"  {n:4d}  {model:22} {kind}")
print("\nexample message for each:")
for key, msg in samples.items():
    print(f"  {key}: {msg}\n")