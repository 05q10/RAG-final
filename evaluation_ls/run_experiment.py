import ast
import os
import sys
import uuid

sys.path.insert(0, os.path.abspath("."))
from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from huggingface_hub import hf_hub_download
from langsmith import Client, evaluate

from hipath.graph import query_graph
from evaluation_ls.evaluators import (answer_correct, abstained, abstain_recall,
                                      false_abstain, page_recall, page_precision,
                                      n_attempts, pages_verified)

DATASET = "mmlb-v1"
CHUNK_SIZE = 22          # questions per run; keeps one run inside a day's vision quota
REPETITIONS = 1

# Verifier statuses that mean the model call itself failed
ERROR_STATUSES = ("api_error", "image_limit_exceeded", "input_too_large")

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


def make_oracle_target():
    from hipath import compat  # noqa: F401
    from phase4.verifier import Verifier
    from phase4.image_loader import ImageLoader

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

        # a failed model call is an error, not an empty answer
        if v.get("status") in ERROR_STATUSES:
            return {"answer": "", "status": "error",
                    "pages_seen": sorted(pages), "n_attempts": 1}

        return {"answer": v.get("answer", ""), "status": "oracle",
                "pages_seen": sorted(pages), "n_attempts": 1}
    return target


def get_chunk(chunk_idx):
    """Deterministic slice of the dataset, identical for every condition."""
    examples = sorted(Client().list_examples(dataset_name=DATASET), key=lambda e: str(e.id))
    start = chunk_idx * CHUNK_SIZE
    return examples[start:start + CHUNK_SIZE], len(examples)


if __name__ == "__main__":
    # usage: python evaluation_ls\run_experiment.py <condition> <chunk_index>
    # optional: set HIPATH_IMAGE_ROOT (e.g. qasper_150) to change the page-image folder
    name = sys.argv[1] if len(sys.argv) > 1 else "full"
    chunk_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0

    image_root = os.getenv("HIPATH_IMAGE_ROOT", "qasper")
    tag = "" if image_root == "qasper" else "-" + image_root.replace("qasper_", "dpi")

    chunk, total = get_chunk(chunk_idx)
    if not chunk:
        raise SystemExit(f"Chunk {chunk_idx} is empty (dataset has {total} examples).")
    print(f"{name}{tag}: chunk {chunk_idx} -> {len(chunk)} of {total} examples (images: {image_root})")

    knobs = CONDITIONS[name]
    target = make_oracle_target() if name == "oracle" else make_target(knobs)

    evaluate(
        target,
        data=chunk,
        evaluators=[answer_correct, abstained, abstain_recall, false_abstain,
                    page_recall, page_precision, n_attempts, pages_verified],
        experiment_prefix=f"hipath-{name}{tag}-c{chunk_idx}",
        metadata={**knobs, "condition": name, "chunk": chunk_idx,
                  "dataset": DATASET, "image_root": image_root,
                  "run_group": str(uuid.uuid4())[:8]},
        num_repetitions=REPETITIONS,
        max_concurrency=1,          # free-tier rate limits
    )