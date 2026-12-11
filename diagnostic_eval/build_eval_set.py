"""Build the fixed-seed 25-question diagnostic eval_set.json from cached documents."""

import ast
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 42
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "diagnostic_eval" / "eval_set.json"


def index_tree_pages(node, out=None):
    if out is None:
        out = {}
    out[node["id"]] = (node.get("page_start"), node.get("page_end"))
    for c in node.get("children", []):
        index_tree_pages(c, out)
    return out


def main():
    rng = random.Random(SEED)
    eval_items = []

    # 1. Existing 12 CEB_2020_6_Add.1-EN queries (matching run_batch_evaluation.py)
    tree_path = REPO_ROOT / "trees" / "CEB_2020_6_Add.1-EN.json"
    nodes = index_tree_pages(json.loads(tree_path.read_text(encoding="utf-8")))
    ceb_path = REPO_ROOT / "benchmarks" / "CEB_2020_6_Add.1-EN.jsonl"
    ceb_qs = [json.loads(line) for line in ceb_path.read_text(encoding="utf-8").splitlines() if line.strip()][:12]

    for q in ceb_qs:
        gold_pages = sorted({
            p
            for nid in q.get("expected_node_ids", [])
            if nid in nodes and nodes[nid][0] is not None and nodes[nid][1] is not None
            for p in range(nodes[nid][0], nodes[nid][1] + 1)
        })
        eval_items.append({
            "eval_id": f"CEB::{q['id']}",
            "source": "CEB_2020_6_Add.1-EN",
            "paper_name": "CEB_2020_6_Add.1-EN",
            "question": q["question"],
            "gold_answer": q["expected_answer"],
            "gold_pages": gold_pages,
            "answer_type": q.get("category", "factual"),
            "is_unanswerable": False,
            "is_cross_page": len(gold_pages) > 1,
        })

    # 2. 13 queries from 3 cached <=30-page MMLongBench-Doc documents
    mm_path = REPO_ROOT / "mmlongbench_eval" / "data" / "samples.json"
    mm_samples = json.loads(mm_path.read_text(encoding="utf-8"))
    target_docs = ["BRO-GL-MMONEY.pdf", "ISEP_student_handbook_2020.pdf", "2310.07609v1.pdf"]

    by_doc = defaultdict(list)
    for idx, s in enumerate(mm_samples):
        if s["doc_id"] in target_docs:
            sc = dict(s)
            sc["idx"] = idx
            sc["gold_pages"] = ast.literal_eval(s["evidence_pages"]) if isinstance(s["evidence_pages"], str) else s["evidence_pages"]
            by_doc[s["doc_id"]].append(sc)

    # Deterministically pick 13 queries across the 3 docs (at least 4 from each, >=3 unanswerable, >=4 cross-page)
    picked_mm = []
    for doc_id in target_docs:
        qs = by_doc[doc_id]
        unans = [q for q in qs if q["answer"] == "Not answerable"]
        cross = [q for q in qs if len(q["gold_pages"]) > 1 and q["answer"] != "Not answerable"]
        single = [q for q in qs if len(q["gold_pages"]) == 1 and q["answer"] != "Not answerable"]
        rng.shuffle(unans)
        rng.shuffle(cross)
        rng.shuffle(single)

        doc_picks = []
        if unans:
            doc_picks.append(unans[0])
        if cross:
            doc_picks.append(cross[0])
        if len(cross) > 1:
            doc_picks.append(cross[1])
        for pool in (single, cross[2:], unans[1:]):
            for q in pool:
                if len(doc_picks) >= (5 if doc_id == "BRO-GL-MMONEY.pdf" else 4):
                    break
                if q["idx"] not in {x["idx"] for x in doc_picks}:
                    doc_picks.append(q)
        picked_mm.extend(doc_picks)

    for q in picked_mm[:13]:
        paper_name = q["doc_id"][:-4]
        eval_items.append({
            "eval_id": f"MMLB::{q['doc_id']}::q{q['idx']}",
            "source": "MMLongBench-Doc",
            "paper_name": paper_name,
            "question": q["question"],
            "gold_answer": q["answer"],
            "gold_pages": q["gold_pages"],
            "answer_type": q["answer_format"],
            "is_unanswerable": q["answer"] == "Not answerable",
            "is_cross_page": len(q["gold_pages"]) > 1,
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps({"seed": SEED, "count": len(eval_items), "items": eval_items}, indent=2), encoding="utf-8")

    unans_n = sum(1 for x in eval_items if x["is_unanswerable"])
    cross_n = sum(1 for x in eval_items if x["is_cross_page"])
    print(f"Saved {len(eval_items)} items to {OUT_PATH} (unanswerable={unans_n}, cross_page={cross_n})")


if __name__ == "__main__":
    main()
