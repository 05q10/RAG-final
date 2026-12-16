"""Local benchmark runner (no LangSmith).

usage:
  python evaluation_ls\\local_run.py run <condition> <chunk 0|1|2|all>
  python evaluation_ls\\local_run.py report

Results are appended to results_local\\<condition>.jsonl, one line per question.
Rerunning skips finished questions and retries the ones that errored.
"""
import ast
import glob
import json
import os
import sys
import time

# Tracing off: results are stored locally, not in LangSmith.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

sys.path.insert(0, os.path.abspath("."))
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from huggingface_hub import hf_hub_download

DOCS = [
    "2310.07609v1.pdf", "2303.05039v2.pdf", "0e94b4197b10096b1f4c699701570fbf.pdf",
    "7c3f6204b3241f142f0f8eb8e1fefe7a.pdf", "936c0e2c2e6c8e0c07c51bfaf7fd0a83.pdf",
    "a5879805d70c854ea4361e43a84e3bb2.pdf", "05-03-18-political-release.pdf",
    "3276a5b991c49cf5f9a4af0f7d6fce67.pdf",
]
CHUNK_SIZE = 22
OUT_DIR = "results_local"


def load_questions():
    """The mmlb-v1 questions, in a fixed order (sorted by document, then question)."""
    df = pd.read_parquet(hf_hub_download(
        "yubo2333/MMLongBench-Doc", "data/train-00000-of-00001.parquet",
        repo_type="dataset"))
    df = df[df.doc_id.isin(DOCS)]
    rows = [{
        "paper": r.doc_id[:-4],
        "question": r.question,
        "ref": {
            "answer": r.answer,
            "answer_format": r.answer_format,
            "evidence_pages": ast.literal_eval(r.evidence_pages),
            "answerable": r.answer != "Not answerable",
        },
    } for r in df.itertuples()]
    rows.sort(key=lambda x: (x["paper"], x["question"]))
    return rows


def key_of(rec):
    return (rec["paper"], rec["question"])


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(name, which):
    from models.groq import reset_usage_log, get_usage_summary
    from evaluation_ls.run_experiment import CONDITIONS, make_target, make_oracle_target

    image_root = os.getenv("HIPATH_IMAGE_ROOT", "qasper")
    label = name + ("" if image_root == "qasper" else "-" + image_root)
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{label}.jsonl")

    rows = load_questions()
    if which != "all":
        c = int(which)
        rows = rows[c * CHUNK_SIZE:(c + 1) * CHUNK_SIZE]

    done = {key_of(r) for r in read_jsonl(out_path) if r["outputs"].get("status") != "error"}
    todo = [r for r in rows if key_of(r) not in done]
    print(f"{label}: {len(rows)} questions selected, {len(done & {key_of(r) for r in rows})} done, "
          f"{len(todo)} to run (images: {image_root})")
    if not todo:
        return

    knobs = CONDITIONS[name]
    target = make_oracle_target() if name == "oracle" else make_target(knobs)

    for i, row in enumerate(todo, 1):
        reset_usage_log()
        t0 = time.perf_counter()
        try:
            out = target({"paper": row["paper"], "question": row["question"]})
            err = None
        except Exception as e:
            out = {"answer": "", "status": "error", "pages_seen": [], "n_attempts": 0}
            err = repr(e)[:300]
        latency = time.perf_counter() - t0

        rec = {**row, "condition": label, "outputs": out, "error": err,
               "latency_s": round(latency, 2), "usage": get_usage_summary(),
               "image_root": image_root, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] {out.get('status')} | {latency:.1f}s | {row['question'][:60]}")


def report():
    from evaluation_ls import evaluators as ev

    paths = sorted(glob.glob(os.path.join(OUT_DIR, "*.jsonl")))
    if not paths:
        print("no results yet in", OUT_DIR)
        return

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else float("nan")

    print(f"{'condition':22}{'n':>4}{'err':>5}{'acc':>12}{'abst':>8}{'f-abst':>9}"
          f"{'recall':>8}{'seen':>7}{'tok/q':>8}{'vis/q':>8}{'sec/q':>7}")
    for path in paths:
        latest = {}
        for rec in read_jsonl(path):          # later rows replace earlier ones for a question
            latest[key_of(rec)] = rec
        recs = list(latest.values())
        ok = [r for r in recs if r["outputs"].get("status") != "error"]
        n_err = len(recs) - len(ok)

        ac, ar, fa, pr, seen = [], [], [], [], []
        for r in ok:
            o, ref = r["outputs"], r["ref"]
            ac.append(ev.answer_correct(o, ref)["score"] if ref["answerable"] else None)
            ar.append(ev.abstain_recall(o, ref)["score"])
            fa.append(ev.false_abstain(o, ref)["score"])
            if ref["answerable"] and ref["evidence_pages"]:
                pr.append(ev.page_recall(o, ref)["score"])
                seen.append(float(bool(set(ref["evidence_pages"]) & set(o.get("pages_seen", [])))))
        scored = [x for x in ac if x is not None]
        tok = [sum(m["total_tokens"] for m in r["usage"].values()) for r in ok]
        vis = [sum(m["total_tokens"] for k, m in r["usage"].items() if "qwen" in k) for r in ok]
        lat = [r["latency_s"] for r in ok]
        acc = f"{int(sum(scored))}/{len(scored)}" if scored else "-"
        print(f"{os.path.basename(path)[:-6]:22}{len(recs):4d}{n_err:5d}{acc:>12}{mean(ar):8.2f}"
              f"{mean(fa):9.2f}{mean(pr):8.2f}{mean(seen):7.2f}{mean(tok):8.0f}{mean(vis):8.0f}{mean(lat):7.1f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    elif len(sys.argv) > 3 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)