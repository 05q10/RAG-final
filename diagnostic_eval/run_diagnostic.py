"""
Diagnostic harness for HiPath-RAG (Conditions A-D + high-res Oracle test).
Does NOT modify pipeline logic, prompts, or model settings.
"""

import argparse
import inspect
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz
import numpy as np
from sentence_transformers import SentenceTransformer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MMLB_OFFICIAL = REPO_ROOT / "mmlongbench_eval" / "official"
if str(MMLB_OFFICIAL) not in sys.path:
    sys.path.insert(0, str(MMLB_OFFICIAL))

EVAL_SET_PATH = REPO_ROOT / "diagnostic_eval" / "eval_set.json"


def normalize_mmlb_pred(pred: str, answer_type: str) -> str:
    if pred is None:
        return ""
    s = str(pred).strip()
    if not s or s.lower() == "not answerable":
        return s
    if answer_type == "Int":
        m = re.search(r"-?\d[\d,]*", s)
        return m.group(0).replace(",", "") if m else s
    if answer_type == "Float":
        m = re.search(r"-?\d[\d,]*(?:\.\d+)?%?", s)
        return m.group(0).replace(",", "") if m else s
    if answer_type == "List":
        if s.startswith("[") and s.endswith("]"):
            return s
        for sep in [": ", " are ", " include "]:
            if sep in s:
                s = s.split(sep, 1)[1]
                break
        s = s.rstrip(".")
        parts = re.split(r"\n|,\s*|\s+and\s+", s)
        cleaned = []
        for p in parts:
            p = re.sub(r"^\s*(?:\d+\.|[-*•])\s*", "", p)
            p = re.sub(r"\s*\([^)]*\)", "", p)
            p = re.sub(r"^(?:and|the|a|an)\s+", "", p.strip(), flags=re.IGNORECASE)
            p = re.sub(r"^(?:the|a|an)\s+", "", p.strip(), flags=re.IGNORECASE)
            p = p.strip(" '\"")
            if p:
                cleaned.append(p)
        return str(cleaned) if cleaned else s
    return s.rstrip(".")


def estimate_tokens(items: List[Dict[str, Any]], conditions: List[str]) -> Dict[str, Any]:
    n = len(items)
    n_ans = sum(1 for x in items if not x["is_unanswerable"] and x["gold_pages"])
    est = {}
    if "A" in conditions:
        est["A_flat_rag"] = {"calls": n * 2, "text_tokens": n * 1800, "vision_tokens": 0, "total_tokens": n * 1800}
    if "A2" in conditions:
        est["A2_flat_rag_no_abstain"] = {"calls": n * 2, "text_tokens": n * 1800, "vision_tokens": 0, "total_tokens": n * 1800}
    if "B" in conditions:
        est["B_single_leaf"] = {"calls": n * 7, "text_tokens": n * 5000, "vision_tokens": int(n * 1.6 * 2800), "total_tokens": n * 5000 + int(n * 1.6 * 2800)}
    if "C" in conditions:
        est["C_multi_page"] = {"calls": n * 9, "text_tokens": n * 6500, "vision_tokens": int(n * 2.6 * 2800), "total_tokens": n * 6500 + int(n * 2.6 * 2800)}
    if "D" in conditions:
        est["D_oracle_dpi100"] = {"calls": int(n_ans * 1.5), "text_tokens": 0, "vision_tokens": int(n_ans * 1.5 * 2800), "total_tokens": int(n_ans * 1.5 * 2800)}
    if "E" in conditions:
        est["E_oracle_hires"] = {"calls": int(n_ans * 1.5), "text_tokens": 0, "vision_tokens": int(n_ans * 1.5 * 3500), "total_tokens": int(n_ans * 1.5 * 3500)}
    est["grand_total_tokens"] = sum(v["total_tokens"] for v in est.values())
    est["grand_total_vision_tokens"] = sum(v["vision_tokens"] for v in est.values() if isinstance(v, dict))
    return est


def build_flat_chunks(paper_name: str, chunk_size: int = 300, overlap: int = 50):
    pdf_path = REPO_ROOT / "qasper" / paper_name / f"{paper_name}.pdf"
    doc = fitz.open(pdf_path)
    chunks = []
    for i, page in enumerate(doc):
        words = page.get_text("text").split()
        step = max(1, chunk_size - overlap)
        for start in range(0, len(words), step):
            w = words[start:start + chunk_size]
            if w:
                chunks.append({"text": " ".join(w), "page": i + 1})
            if start + chunk_size >= len(words):
                break
    doc.close()
    return chunks


def score_answer(item: Dict[str, Any], pred_answer: str) -> Dict[str, Any]:
    if item["source"] == "MMLongBench-Doc":
        import eval_score as official_eval
        norm_pred = normalize_mmlb_pred(pred_answer, item["answer_type"])
        s = official_eval.eval_score(item["gold_answer"], norm_pred, item["answer_type"])
        return {"score": float(s), "correct": float(s) >= 0.5, "normalized_answer": norm_pred, "method": "mmlongbench_eval_score"}
    else:
        from phases.testing.eval_harness import llm_judge_score, VERDICT_WEIGHTS
        j = llm_judge_score(item["question"], item["gold_answer"], pred_answer)
        v = j.get("verdict", "incorrect")
        return {"score": VERDICT_WEIGHTS.get(v, 0.0), "correct": v == "correct", "verdict": v, "reason": j.get("reason", ""), "normalized_answer": pred_answer, "method": "llm_judge_score"}


def pages_from_paths(paths: List[str]) -> List[int]:
    out = []
    for p in paths or []:
        m = re.search(r"page-(\d+)\.jpg", str(p))
        if m:
            out.append(int(m.group(1)))
    return sorted(set(out))


def render_hires_pages(paper_name: str, pages: List[int], dpi: int = 200) -> List[str]:
    pdf_path = REPO_ROOT / "qasper" / paper_name / f"{paper_name}.pdf"
    out_dir = REPO_ROOT / "diagnostic_eval" / "hires_pages" / paper_name
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    paths = []
    for p in pages:
        if 1 <= p <= len(doc):
            out_path = out_dir / f"page-{p}.jpg"
            if not out_path.exists():
                pix = doc.load_page(p - 1).get_pixmap(dpi=dpi)
                pix.save(str(out_path))
            paths.append(str(out_path))
    doc.close()
    return paths


def attribute_failure(item: Dict[str, Any], rec_b: Dict[str, Any], rec_c: Dict[str, Any], rec_d: Dict[str, Any], rec_e: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    paper = item["paper_name"]
    gold = set(item["gold_pages"])
    p1_dir = REPO_ROOT / "output" / paper
    parsed_pages = {int(p.stem.split("-")[1]) for p in p1_dir.glob("page-*.json")} if p1_dir.exists() else set()
    missing_gold = sorted(gold - parsed_pages)

    if missing_gold:
        return {"cause": "PARSE", "quote": f"Phase 1 output/{paper} missing gold page(s) {missing_gold}; parsed={sorted(parsed_pages)}"}
    if rec_d and rec_d.get("eval_status") == "evaluated" and not rec_d.get("correct"):
        if rec_e and rec_e.get("correct"):
            return {"cause": "IMAGE", "quote": f"Oracle dpi100 failed ({rec_d.get('answer')!r}) but high-res dpi200 succeeded ({rec_e.get('answer')!r})"}
        return {"cause": "READING", "quote": f"Oracle shown gold pages {sorted(gold)} yet answered {rec_d.get('answer')!r} vs gold {item['gold_answer']!r}"}
    if not rec_b.get("gold_page_hit_any") and not rec_c.get("gold_page_hit_any"):
        return {"cause": "ROUTING", "quote": f"Traversal considered {rec_c.get('considered_pages')} and missed gold pages {sorted(gold)}"}
    return {"cause": "STOPPING", "quote": f"Reached {rec_b.get('considered_pages')} (gold={sorted(gold)}), stopped with reason={rec_b.get('stop_reason')}"}


def run_conditions(items: List[Dict[str, Any]], conditions: List[str], out_dir: Path):
    from models.groq import call_llama, reset_usage_log, get_usage_events, get_usage_summary
    from phases.phase4.run_query import run_query_pipeline
    from phases.phase4.verifier import Verifier

    out_dir.mkdir(parents=True, exist_ok=True)
    embed_model = SentenceTransformer("all-MiniLM-L6-v2") if ("A" in conditions or "A2" in conditions) else None
    flat_cache = {}
    verifier = Verifier()
    results_by_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conditions}

    for cond in conditions:
        reset_usage_log()
        quota_stopped = False
        cond_path = out_dir / f"cond_{cond}.jsonl"
        existing_done = {}
        if cond_path.exists():
            for line in cond_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    prev = json.loads(line)
                    if prev.get("eval_status") == "evaluated":
                        existing_done[prev["eval_id"]] = prev

        for item in items:
            if item["eval_id"] in existing_done:
                results_by_cond[cond].append(existing_done[item["eval_id"]])
                continue
            paper = item["paper_name"]
            gold_pages = item["gold_pages"]
            t0 = time.time()
            ev0 = len(get_usage_events())
            rec = {
                "condition": cond,
                "eval_id": item["eval_id"],
                "paper_name": paper,
                "question": item["question"],
                "gold_answer": item["gold_answer"],
                "gold_pages": gold_pages,
                "answer_type": item["answer_type"],
                "is_unanswerable": item["is_unanswerable"],
                "is_cross_page": item["is_cross_page"],
                "answer": None,
                "correct": None,
                "score": None,
                "considered_pages": [],
                "gold_page_hit_any": None,
                "gold_page_hit_all": None,
                "nodes_visited": 0,
                "backtracks": 0,
                "stop_reason": None,
                "confidence": None,
                "tokens": 0,
                "latency_s": 0.0,
                "eval_status": "unevaluated",
                "error": None,
            }

            if quota_stopped:
                rec["error"] = "Stopped cleanly after prior 429 quota error"
                results_by_cond[cond].append(rec)
                continue

            try:
                if cond in ("A", "A2"):
                    if paper not in flat_cache:
                        chunks = build_flat_chunks(paper)
                        embs = embed_model.encode([c["text"] for c in chunks])
                        flat_cache[paper] = (chunks, embs, np.linalg.norm(embs, axis=1))
                    chunks, embs, norms = flat_cache[paper]
                    q_emb = embed_model.encode([item["question"]])[0]
                    sims = np.dot(embs, q_emb) / (norms * np.linalg.norm(q_emb) + 1e-12)
                    top_idx = np.argsort(sims)[-3:][::-1]
                    pages = sorted({chunks[i]["page"] for i in top_idx})
                    ctx = "\n\n".join(chunks[i]["text"] for i in top_idx)
                    if cond == "A":
                        prompt = f"Given the following context, answer the question. If the context does not contain the answer, say 'Not answerable'.\n\nContext:\n{ctx}\n\nQuestion: {item['question']}\n\nAnswer:"
                    else:
                        prompt = f"Given the following context, answer the question.\n\nContext:\n{ctx}\n\nQuestion: {item['question']}\n\nAnswer:"
                    ans = call_llama("You are a helpful assistant.", prompt, model="openai/gpt-oss-20b")
                    rec["considered_pages"] = pages
                    rec["answer"] = ans
                    rec["eval_status"] = "evaluated"

                elif cond in ("B", "C"):
                    res = run_query_pipeline(paper, item["question"], is_json=False, reason=False, multi_page=(cond == "C"))
                    bt_errs = [b.get("verification", {}).get("limitations") for b in res.get("backtracking", []) if b.get("verification", {}).get("status") == "api_error"]
                    if bt_errs and not res.get("success"):
                        rec["error"] = bt_errs[0]
                        if "429" in str(bt_errs[0]) or "rate_limit_exceeded" in str(bt_errs[0]):
                            quota_stopped = True
                    else:
                        ans = res.get("answer", "") if res.get("success") else ("Not answerable" if item["source"] == "MMLongBench-Doc" else "")
                        rec["answer"] = ans
                        rec["confidence"] = res.get("confidence", 0.0)
                        rec["backtracks"] = max(0, res.get("attempts", 1) - 1)
                        rec["stop_reason"] = res.get("stop_reason")
                        rec["nodes_visited"] = len(res.get("trace", []))
                        rec["considered_pages"] = res.get("considered_pages", [])
                        rec["eval_status"] = "evaluated"

                elif cond in ("D", "E"):
                    if not gold_pages:
                        rec["error"] = "No gold pages (unanswerable)"
                        results_by_cond[cond].append(rec)
                        continue
                    if cond == "D":
                        img_paths = [str(REPO_ROOT / "qasper" / paper / f"page-{p}.jpg") for p in gold_pages if (REPO_ROOT / "qasper" / paper / f"page-{p}.jpg").exists()]
                    else:
                        img_paths = render_hires_pages(paper, gold_pages, dpi=200)
                    ver = verifier.verify_batched(item["question"], img_paths, max_images_per_call=2)
                    if ver.get("status") == "api_error":
                        rec["error"] = ver.get("limitations")
                        if "429" in str(rec["error"]) or "rate_limit_exceeded" in str(rec["error"]):
                            quota_stopped = True
                    else:
                        rec["answer"] = ver.get("answer", "")
                        rec["confidence"] = ver.get("confidence", 0.0)
                        rec["considered_pages"] = pages_from_paths(img_paths)
                        rec["eval_status"] = "evaluated"

                if rec["eval_status"] == "evaluated":
                    sc = score_answer(item, rec["answer"])
                    rec["score"] = sc["score"]
                    rec["correct"] = sc["correct"]
                    rec["normalized_answer"] = sc.get("normalized_answer")
                    rec["judge_verdict"] = sc.get("verdict")
                    rec["judge_reason"] = sc.get("reason")
                    if gold_pages:
                        cset, gset = set(rec["considered_pages"]), set(gold_pages)
                        rec["gold_page_hit_any"] = bool(cset & gset)
                        rec["gold_page_hit_all"] = gset.issubset(cset)

            except Exception as exc:
                rec["error"] = str(exc)
                if "429" in str(exc) or "rate_limit_exceeded" in str(exc):
                    quota_stopped = True

            evs = get_usage_events()[ev0:]
            rec["tokens"] = sum(e["total_tokens"] for e in evs)
            rec["latency_s"] = round(time.time() - t0, 2)
            results_by_cond[cond].append(rec)

        with open(out_dir / f"cond_{cond}.jsonl", "w", encoding="utf-8") as f:
            for r in results_by_cond[cond]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=["A", "B", "C", "D", "E"], choices=["A", "A2", "B", "C", "D", "E"])
    parser.add_argument("--skip-unanswerable", action="store_true", help="Drop questions with no gold pages (e.g., for D/E).")
    parser.add_argument("--only-failed-from", type=str, default=None, help="Run only eval_ids that failed (correct==False) in given cond_X.jsonl.")
    parser.add_argument("--dry-run-estimate", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    eval_obj = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    items = eval_obj["items"]
    if args.skip_unanswerable:
        items = [x for x in items if not x["is_unanswerable"] and x["gold_pages"]]
    if args.only_failed_from:
        failed_ids = set()
        for line in Path(args.only_failed_from).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("eval_status") == "evaluated" and not r.get("correct"):
                    failed_ids.add(r["eval_id"])
        items = [x for x in items if x["eval_id"] in failed_ids]

    est = estimate_tokens(items, args.conditions)
    if args.dry_run_estimate:
        print(json.dumps({"num_items": len(items), **est}, indent=2))
        return

    out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "diagnostic_eval" / "runs" / datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    run_conditions(items, args.conditions, out_dir)
    print(f"Diagnostic run saved to {out_dir}")


if __name__ == "__main__":
    main()
