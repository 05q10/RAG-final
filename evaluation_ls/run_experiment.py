import ast
import os
import sys
import uuid

sys.path.insert(0, os.path.abspath("."))
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from huggingface_hub import hf_hub_download
from langsmith import evaluate

from hipath.graph import query_graph
from evaluation_ls.evaluators import (answer_correct, abstained, abstain_recall,
                                      false_abstain, page_recall, page_precision,
                                      n_attempts, pages_verified)

DATASET = "mmlb-pilot-v1"

# graph config knobs (read by hipath/config.py) + input-level flags
CONDITIONS = {
    "full":         dict(max_attempts=5, use_backtracking=True),
    "no-backtrack": dict(max_attempts=1, use_backtracking=False),
    "multi-page":   dict(max_attempts=5, use_backtracking=True, multi_page=True),
    "oracle":       dict(),   # gold pages go straight to the verifier (no retrieval)
}


def make_target(knobs):
    cfg = {k: v for k, v in knobs.items() if k != "multi_page"}
    extra = {"multi_page": knobs["multi_page"]} if "multi_page" in knobs else {}

    def target(inputs: dict) -> dict:
        s = query_graph.invoke({**inputs, **extra}, config={"configurable": cfg})
        return {
            "answer": s.get("final_answer") or "",
            "status": s.get("status"),
            "pages_seen": sorted(set(s.get("considered_pages", []))),
            "n_attempts": len(s.get("attempts", [])),
        }
    return target


# ---------------------------------------------------------------------------
# Oracle condition: skip retrieval, give the verifier the gold evidence pages.
# Separates retrieval errors from reading errors. Unanswerable questions have
# no gold pages, so they are skipped (ignore abstention for this condition).
# ---------------------------------------------------------------------------
def make_oracle_target():
    from hipath import compat  # noqa: F401  (sets up sys.path for phase code)
    from phase4.verifier import Verifier  # type: ignore  # pyright: ignore
    from phase4.image_loader import ImageLoader  # type: ignore  # pyright: ignorer

    df = pd.read_parquet(hf_hub_download(
        "yubo2333/MMLongBench-Doc", "data/train-00000-of-00001.parquet",
        repo_type="dataset"))
    gold = {(r.doc_id[:-4], r.question): ast.literal_eval(r.evidence_pages)
            for r in df.itertuples()}

    def target(inputs: dict) -> dict:
        pages = gold.get((inputs["paper"], inputs["question"]), [])
        if not pages:
            return {"answer": "", "status": "skipped", "pages_seen": [], "n_attempts": 0}

        loader = ImageLoader(paper_name=inputs["paper"])
        imgs = []
        for p in pages:
            for img in loader.load_images(p, p):
                if img not in imgs:
                    imgs.append(img)

        v = Verifier().verify_batched(inputs["question"], imgs, max_images_per_call=2)
        return {
            "answer": v.get("answer", ""),
            "status": "oracle",
            "pages_seen": sorted(pages),
            "n_attempts": 1,
        }
    return target


if __name__ == "__main__":
    names = sys.argv[1:] or ["full"]
    for name in names:
        knobs = CONDITIONS[name]
        target = make_oracle_target() if name == "oracle" else make_target(knobs)
        evaluate(
            target,
            data=DATASET,
            evaluators=[answer_correct, abstained, abstain_recall, false_abstain,
                        page_recall, page_precision, n_attempts, pages_verified],
            experiment_prefix=f"hipath-{name}",
            metadata={**knobs, "condition": name, "run_group": str(uuid.uuid4())[:8]},
            num_repetitions=3,
            max_concurrency=1,           # free-tier rate limits
        )