"""
Resumable, quota-aware, controlled MMLongBench-Doc evaluation adapter for HiPath-RAG.
"""

import argparse
import ast
import hashlib
import inspect
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OFFICIAL_DIR = REPO_ROOT / "mmlongbench_eval" / "official"
if str(OFFICIAL_DIR) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_DIR))

DATA_PATH = REPO_ROOT / "mmlongbench_eval" / "data" / "samples.json"
DEFAULT_SPLIT_PATH = REPO_ROOT / "mmlongbench_eval" / "data" / "split_seed42.json"
HF_DOC_BASE = "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc/resolve/main/documents"
PILOT_DEBUG_DOCS = {"2310.07609v1.pdf", "BRO-GL-MMONEY.pdf", "ISEP_student_handbook_2020.pdf"}

GROUNDING_RUBRIC_PROMPT = """You are an objective evaluator checking answer relevance and grounding.
Given a Question, the Retrieved Evidence (node texts/pages from the system), and the System Answer:
1. answer_relevance (0 or 1): 1 if the answer directly addresses what the question asks (or appropriately states it is not answerable), 0 if off-topic or empty/refusal on a clear question.
2. claim_grounding (0 or 1): 1 if the factual claims in the System Answer are supported by the Retrieved Evidence (or if the answer is "Not answerable"), 0 if the answer introduces unsupported claims not present in the Retrieved Evidence.

Respond with ONLY JSON:
{"answer_relevance": 0 or 1, "claim_grounding": 0 or 1, "reason": "<one sentence>"}"""


def ensure_samples_json() -> Path:
    if DATA_PATH.exists():
        return DATA_PATH
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/mayubo2333/MMLongBench-Doc/main/data/samples.json"
    urllib.request.urlretrieve(url, DATA_PATH)
    return DATA_PATH


def doc_to_paper_name(doc_id: str) -> str:
    return doc_id[:-4] if doc_id.lower().endswith(".pdf") else doc_id


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_list_field(val: Any) -> List[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = ast.literal_eval(val)
            return parsed if isinstance(parsed, list) else []
        except Exception:
            return []
    return []


def create_or_load_split(samples: List[Dict[str, Any]], split_path: Path, seed: int = 42) -> Dict[str, Any]:
    """Project-defined reproducible document-level dev/eval split (MMLongBench-Doc has no official split)."""
    if split_path.exists():
        return json.loads(split_path.read_text(encoding="utf-8"))

    by_doc = defaultdict(list)
    for s in samples:
        by_doc[s["doc_id"]].append(s)

    eligible_docs, other_docs = [], []
    for doc_id in sorted(by_doc.keys()):
        if doc_id in PILOT_DEBUG_DOCS:
            continue
        qs = by_doc[doc_id]
        has_cross = any(len(parse_list_field(q["evidence_pages"])) > 1 and q["answer"] != "Not answerable" for q in qs)
        has_unans = any(q["answer"] == "Not answerable" for q in qs)
        max_ev_pg = max([p for q in qs for p in parse_list_field(q["evidence_pages"])], default=0)
        if has_cross and has_unans and max_ev_pg <= 25:
            eligible_docs.append(doc_id)
        else:
            other_docs.append(doc_id)

    rng = random.Random(seed)
    rng.shuffle(eligible_docs)
    rng.shuffle(other_docs)
    split_obj = {
        "seed": seed,
        "pilot_debug_docs": sorted(PILOT_DEBUG_DOCS),
        "dev_docs": eligible_docs[:10],
        "eval_docs": eligible_docs[10:25] + other_docs,
    }
    split_path.write_text(json.dumps(split_obj, indent=2), encoding="utf-8")
    return split_obj


def ensure_pdf_and_images(doc_id: str, fetch_pdfs: bool, max_pages: Optional[int] = 30) -> Dict[str, Any]:
    paper_name = doc_to_paper_name(doc_id)
    folder_path = REPO_ROOT / "qasper" / paper_name
    pdf_path = folder_path / f"{paper_name}.pdf"
    existing_pages = sorted(folder_path.glob("page-*.jpg")) if folder_path.exists() else []

    if pdf_path.exists():
        try:
            doc = fitz.open(pdf_path)
            num_pages = len(doc)
            doc.close()
        except Exception as e:
            return {"status": "pdf_read_failed", "error": str(e), "paper_name": paper_name}
        if max_pages is not None and num_pages > max_pages:
            return {"status": "exceeds_page_cap", "num_pages": num_pages, "paper_name": paper_name, "error": f"PDF has {num_pages} pages > {max_pages}-page cap"}
        if len(existing_pages) == num_pages and num_pages > 0:
            return {"status": "ready", "folder": str(folder_path), "pdf_path": pdf_path, "num_pages": num_pages, "paper_name": paper_name}

    if not pdf_path.exists():
        if not fetch_pdfs:
            return {"status": "missing_pdf", "paper_name": paper_name, "error": f"PDF not found at {pdf_path}"}
        folder_path.mkdir(parents=True, exist_ok=True)
        url = f"{HF_DOC_BASE}/{urllib.parse.quote(doc_id)}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "HiPath-RAG-MMLongBench-Eval/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(pdf_path, "wb") as out:
                out.write(resp.read())
        except Exception as e:
            return {"status": "pdf_download_failed", "paper_name": paper_name, "error": f"Download failed: {e}"}

    try:
        doc = fitz.open(pdf_path)
        num_pages = len(doc)
    except Exception as e:
        return {"status": "pdf_read_failed", "paper_name": paper_name, "error": str(e)}

    if max_pages is not None and num_pages > max_pages:
        doc.close()
        return {"status": "exceeds_page_cap", "num_pages": num_pages, "paper_name": paper_name, "error": f"PDF has {num_pages} pages > {max_pages}-page cap"}

    folder_path.mkdir(parents=True, exist_ok=True)
    for i in range(num_pages):
        img_path = folder_path / f"page-{i+1}.jpg"
        if not img_path.exists():
            page = doc.load_page(i)
            pix = page.get_pixmap(dpi=100)
            pix.save(str(img_path))
    doc.close()
    return {"status": "ready", "folder": str(folder_path), "pdf_path": pdf_path, "num_pages": num_pages, "paper_name": paper_name}


def pages_from_image_paths(paths: List[str]) -> List[int]:
    pages = []
    for p in paths or []:
        m = re.search(r"page-(\d+)\.jpg", str(p))
        if m:
            pages.append(int(m.group(1)))
    return sorted(set(pages))


def compute_page_metrics(pred_pages: List[int], gold_pages: List[int]) -> Dict[str, Any]:
    if not gold_pages:
        return {"page_hit": None, "page_recall": None, "page_precision": None, "page_f1": None}
    pset, gset = set(pred_pages), set(gold_pages)
    if not pset:
        return {"page_hit": False, "page_recall": 0.0, "page_precision": 0.0, "page_f1": 0.0}
    inter = len(pset & gset)
    prec = inter / len(pset)
    rec = inter / len(gset)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"page_hit": inter > 0, "page_recall": round(rec, 4), "page_precision": round(prec, 4), "page_f1": round(f1, 4)}


def summarize_ingestion(paper_names: List[str]) -> Dict[str, Any]:
    total_pages = 0
    parsed = 0
    repaired = 0
    failed = 0
    quota_stopped = 0
    retries = 0
    per_doc = {}
    for pn in sorted(set(paper_names)):
        mpath = REPO_ROOT / "output" / pn / "phase1_manifest.json"
        if not mpath.exists():
            # Legacy pre-manifest cached docs: count page-*.json
            pdir = REPO_ROOT / "output" / pn
            pjsons = list(pdir.glob("page-*.json")) if pdir.exists() else []
            qdir = REPO_ROOT / "qasper" / pn
            qjpgs = list(qdir.glob("page-*.jpg")) if qdir.exists() else []
            per_doc[pn] = {"total_pages": len(qjpgs), "parsed": len(pjsons), "repaired": 0, "failed": max(0, len(qjpgs) - len(pjsons)), "retries": 0, "legacy_cache": True}
            total_pages += len(qjpgs)
            parsed += len(pjsons)
            failed += max(0, len(qjpgs) - len(pjsons))
            continue

        m = json.loads(mpath.read_text(encoding="utf-8"))
        pages = m.get("pages", {})
        dp = sum(1 for v in pages.values() if v.get("status") in ("parsed", "parsed_cached"))
        dr = sum(1 for v in pages.values() if v.get("status") == "repaired")
        df = sum(1 for v in pages.values() if v.get("status") == "failed")
        dq = sum(1 for v in pages.values() if v.get("status") == "quota_stopped")
        dret = sum(max(0, (v.get("attempts", 1) - 1)) for v in pages.values() if v.get("attempts", 0) > 0)
        dtot = m.get("total_pages", len(pages))
        per_doc[pn] = {"total_pages": dtot, "parsed": dp, "repaired": dr, "failed": df, "quota_stopped": dq, "retries": dret}
        total_pages += dtot
        parsed += dp
        repaired += dr
        failed += df
        quota_stopped += dq
        retries += dret

    attempted = parsed + repaired + failed
    return {
        "total_pages": total_pages,
        "pages_attempted": attempted,
        "pages_parsed_clean": parsed,
        "pages_repaired_from_truncation": repaired,
        "pages_failed": failed,
        "pages_quota_stopped": quota_stopped,
        "page_coverage": round((parsed + repaired) / total_pages, 4) if total_pages else None,
        "json_validity_rate": round((parsed + repaired) / attempted, 4) if attempted else None,
        "page_failure_rate": round(failed / attempted, 4) if attempted else None,
        "total_retries": retries,
        "by_document": per_doc,
    }


def select_examples(samples: List[Dict[str, Any]], doc_ids: List[str], max_docs: int, max_per_doc: int) -> List[Dict[str, Any]]:
    by_doc = defaultdict(list)
    for idx, s in enumerate(samples):
        sc = dict(s)
        sc["benchmark_id"] = f"{s['doc_id']}::q{idx}"
        by_doc[s["doc_id"]].append(sc)

    selected = []
    used_docs = 0
    for doc_id in doc_ids:
        if used_docs >= max_docs:
            break
        qs = by_doc.get(doc_id, [])
        if not qs:
            continue
        cross = [q for q in qs if len(parse_list_field(q["evidence_pages"])) > 1 and q["answer"] != "Not answerable"]
        unans = [q for q in qs if q["answer"] == "Not answerable"]
        picked = []
        if cross:
            picked.append(cross[0])
        if unans and len(picked) < max_per_doc:
            picked.append(unans[0])
        for q in qs:
            if len(picked) >= max_per_doc:
                break
            if q["benchmark_id"] not in {p["benchmark_id"] for p in picked}:
                picked.append(q)
        selected.extend(picked[:max_per_doc])
        used_docs += 1
    return selected


def run_grounding_judge(question: str, system_answer: str, retrieved_nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    from models.groq import call_llama
    ev_txt = "\n".join(
        f"[Page {n.get('page_start')}-{n.get('page_end')} ({n.get('node_type')})]: {(n.get('text') or '')[:400]}"
        for n in (retrieved_nodes or [])[:6]
    ) or "(No nodes retrieved)"
    user_p = f"Question: {question}\n\nRetrieved Evidence:\n{ev_txt}\n\nSystem Answer: {system_answer}"
    try:
        raw = call_llama(GROUNDING_RUBRIC_PROMPT, user_p)
        s, e = raw.find("{"), raw.rfind("}")
        if s != -1 and e != -1:
            return json.loads(raw[s:e + 1])
    except Exception as exc:
        return {"answer_relevance": None, "claim_grounding": None, "reason": f"Judge error: {exc}"}
    return {"answer_relevance": None, "claim_grounding": None, "reason": "Judge parse error"}


def run_condition(
    mode: str,
    selected: List[Dict[str, Any]],
    fetch_pdfs: bool,
    max_pages: Optional[int],
    vision_token_budget: Optional[int],
    run_judge: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    from models.groq import call_llama, call_llama_vision, reset_usage_log, get_usage_events, get_usage_summary
    from phases.phase1.helpers import PHASE1_PROMPT_VERSION, QuotaExceededStop
    from complete_paper import run_tree_pipeline
    from phases.phase4.run_query import run_query_pipeline
    import eval_score as official_eval

    vision_model = inspect.signature(call_llama_vision).parameters["model"].default
    text_model = inspect.signature(call_llama).parameters["model"].default
    multi_page = (mode == "multi_page")

    reset_usage_log()
    doc_prep_cache: Dict[str, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []
    quota_exhausted = False

    def current_vision_tokens() -> int:
        return get_usage_summary().get(vision_model, {}).get("total_tokens", 0)

    for ex in selected:
        doc_id = ex["doc_id"]
        paper_name = doc_to_paper_name(doc_id)
        gold_pages = parse_list_field(ex["evidence_pages"])
        gold_sources = parse_list_field(ex["evidence_sources"])

        if doc_id not in doc_prep_cache:
            prep = ensure_pdf_and_images(doc_id, fetch_pdfs=fetch_pdfs, max_pages=max_pages)
            tree_path = REPO_ROOT / "trees" / f"{paper_name}.json"
            meta_path = REPO_ROOT / "trees" / f"{paper_name}.meta.json"
            if prep["status"] == "ready":
                pdf_hash = sha256_file(prep["pdf_path"]) if prep.get("pdf_path") else None
                cache_key = {"pdf_sha256": pdf_hash, "vision_model": vision_model, "prompt_version": PHASE1_PROMPT_VERSION}
                cache_hit = False
                if tree_path.exists():
                    if meta_path.exists():
                        try:
                            meta = json.loads(meta_path.read_text(encoding="utf-8"))
                            cache_hit = (meta.get("cache_key") == cache_key)
                        except Exception:
                            cache_hit = False
                    else:
                        cache_hit = True  # Reuse existing tree from prior run
                if not cache_hit:
                    rem_budget = (vision_token_budget - current_vision_tokens()) if vision_token_budget else None
                    try:
                        run_tree_pipeline(prep["folder"], cache_key=cache_key, quota_budget=rem_budget)
                    except QuotaExceededStop as qerr:
                        prep["status"] = "quota_stopped"
                        prep["error"] = str(qerr)
                        quota_exhausted = True
                    except Exception as e:
                        prep["status"] = "indexing_failed"
                        prep["error"] = str(e)
                if not tree_path.exists() and prep["status"] == "ready":
                    prep["status"] = "indexing_failed"
                    prep["error"] = f"Tree not produced at {tree_path}"
            doc_prep_cache[doc_id] = prep

        prep = doc_prep_cache[doc_id]
        t0 = time.time()
        rec: Dict[str, Any] = {
            "mode": mode,
            "benchmark_id": ex["benchmark_id"],
            "doc_id": doc_id,
            "paper_name": paper_name,
            "doc_num_pages": prep.get("num_pages"),
            "doc_type": ex["doc_type"],
            "question": ex["question"],
            "reference_answer": ex["answer"],
            "answer_format": ex["answer_format"],
            "evidence_pages": gold_pages,
            "evidence_sources": gold_sources,
            "system_answer": None,
            "retrieved_pages": [],
            "considered_pages": [],
            "used_in_final_answer": [],
            "stop_reason": None,
            "confidence": None,
            "attempts": 0,
            "latency_s": 0.0,
            "model_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "eval_status": "unevaluated",
            "answer_score": None,
            "page_hit": None,
            "page_precision": None,
            "page_recall": None,
            "page_f1": None,
            "judge_answer_relevance": None,
            "judge_claim_grounding": None,
            "judge_reason": None,
            "error": None,
        }

        if prep["status"] != "ready" or quota_exhausted:
            rec["error"] = prep.get("error", prep["status"])
            rec["latency_s"] = round(time.time() - t0, 2)
            records.append(rec)
            continue

        if vision_token_budget and (current_vision_tokens() + 3500 > vision_token_budget):
            rec["error"] = f"Stopped cleanly before vision token budget ({current_vision_tokens()}/{vision_token_budget})"
            rec["latency_s"] = round(time.time() - t0, 2)
            quota_exhausted = True
            records.append(rec)
            continue

        ev_before = len(get_usage_events())
        try:
            res = run_query_pipeline(paper_name, ex["question"], is_json=False, reason=False, multi_page=multi_page)
            rec["latency_s"] = round(time.time() - t0, 2)
            rec["confidence"] = res.get("confidence", 0.0)
            rec["attempts"] = res.get("attempts", 0)
            rec["considered_pages"] = res.get("considered_pages", [])
            rec["stop_reason"] = res.get("stop_reason")
            rec["used_in_final_answer"] = res.get("used_in_final_answer", [])

            q_events = get_usage_events()[ev_before:]
            rec["model_calls"] = len(q_events)
            rec["prompt_tokens"] = sum(e["prompt_tokens"] for e in q_events)
            rec["completion_tokens"] = sum(e["completion_tokens"] for e in q_events)
            rec["total_tokens"] = sum(e["total_tokens"] for e in q_events)

            bt_errors = [
                b.get("verification", {}).get("limitations")
                for b in res.get("backtracking", [])
                if b.get("verification", {}).get("status") == "api_error"
            ]

            if multi_page:
                rec["retrieved_pages"] = pages_from_image_paths(rec["used_in_final_answer"])
            elif res.get("page_start") is not None and res.get("page_end") is not None:
                rec["retrieved_pages"] = list(range(res["page_start"], res["page_end"] + 1))

            if bt_errors and not res.get("success"):
                rec["eval_status"] = "unevaluated"
                rec["error"] = bt_errors[0]
                if "429" in str(bt_errors[0]) or "rate_limit_exceeded" in str(bt_errors[0]):
                    quota_exhausted = True
            else:
                rec["eval_status"] = "evaluated"
                pred_ans = res.get("answer", "") if res.get("success") else "Not answerable"
                rec["system_answer"] = pred_ans
                rec["answer_score"] = official_eval.eval_score(ex["answer"], pred_ans, ex["answer_format"])
                pm = compute_page_metrics(rec["retrieved_pages"], gold_pages)
                rec["page_hit"] = pm["page_hit"]
                rec["page_precision"] = pm["page_precision"]
                rec["page_recall"] = pm["page_recall"]
                rec["page_f1"] = pm["page_f1"]

                if run_judge:
                    visited_nodes = []
                    lp = res.get("log_path")
                    if lp and os.path.exists(lp):
                        visited_nodes = json.loads(Path(lp).read_text(encoding="utf-8")).get("visited_nodes", [])
                    j = run_grounding_judge(ex["question"], pred_ans, visited_nodes)
                    rec["judge_answer_relevance"] = j.get("answer_relevance")
                    rec["judge_claim_grounding"] = j.get("claim_grounding")
                    rec["judge_reason"] = j.get("reason")
        except Exception as e:
            rec["latency_s"] = round(time.time() - t0, 2)
            rec["eval_status"] = "unevaluated"
            rec["error"] = str(e)

        records.append(rec)

    evaluated = [r for r in records if r["eval_status"] == "evaluated"]
    unevaluated = [r for r in records if r["eval_status"] != "evaluated"]
    ans_eval = [r for r in evaluated if r["reference_answer"] != "Not answerable"]
    cross_eval = [r for r in ans_eval if len(r["evidence_pages"]) > 1]
    single_eval = [r for r in ans_eval if len(r["evidence_pages"]) == 1]
    unans_eval = [r for r in evaluated if r["reference_answer"] == "Not answerable"]

    pred_unans = [r for r in evaluated if r["system_answer"] == "Not answerable"]
    tp_unans = sum(1 for r in pred_unans if r["reference_answer"] == "Not answerable")
    unans_prec = round(tp_unans / len(pred_unans), 4) if pred_unans else None
    unans_rec = round(tp_unans / len(unans_eval), 4) if unans_eval else None
    unans_f1 = round((2 * unans_prec * unans_rec / (unans_prec + unans_rec)), 4) if (unans_prec and unans_rec and (unans_prec + unans_rec) > 0) else 0.0 if (unans_prec is not None and unans_rec is not None) else None

    # Breakdown by evidence_sources
    by_source = {}
    src_buckets = defaultdict(list)
    for r in ans_eval:
        for src in (r["evidence_sources"] or ["Unspecified"]):
            src_buckets[src].append(r["answer_score"])
    for src, vals in src_buckets.items():
        by_source[src] = {"n": len(vals), "acc": round(sum(vals) / len(vals), 4)}

    def mean_or_none(vals):
        v = [x for x in vals if x is not None]
        return round(sum(v) / len(v), 4) if v else None

    # Official F1 from eval_score.py
    official_f1 = None
    if evaluated:
        mapped = [{"score": r["answer_score"], "answer": r["reference_answer"], "pred": r["system_answer"]} for r in evaluated]
        _, official_f1 = official_eval.eval_acc_and_f1(mapped)
        official_f1 = round(official_f1, 4)

    summary = {
        "mode": mode,
        "vision_model": vision_model,
        "text_model": text_model,
        "selected": len(records),
        "evaluated": len(evaluated),
        "unevaluated": len(unevaluated),
        "abstentions": len(pred_unans),
        "official_answer_metrics": {
            "overall_acc": mean_or_none([r["answer_score"] for r in evaluated]),
            "overall_f1": official_f1,
            "single_page_acc": mean_or_none([r["answer_score"] for r in single_eval]),
            "cross_page_acc": mean_or_none([r["answer_score"] for r in cross_eval]),
            "unanswerable_acc": mean_or_none([r["answer_score"] for r in unans_eval]),
            "by_evidence_source": by_source,
        },
        "abstention_and_descriptive_confidence": {
            "unanswerable_precision": unans_prec,
            "unanswerable_recall": unans_rec,
            "unanswerable_f1": unans_f1,
            "mean_conf_correct": mean_or_none([r["confidence"] for r in evaluated if r["answer_score"] == 1.0]),
            "mean_conf_incorrect": mean_or_none([r["confidence"] for r in evaluated if r["answer_score"] == 0.0]),
            "note": "Confidence is reported descriptively and is not calibrated probability.",
        },
        "evidence_retrieval": {
            "page_hit_at_k_note": "Measures >=1 gold page retrieved (not complete coverage).",
            "page_hit_at_k": mean_or_none([1.0 if r["page_hit"] else 0.0 for r in ans_eval if r["page_hit"] is not None]),
            "page_precision": mean_or_none([r["page_precision"] for r in ans_eval]),
            "page_recall": mean_or_none([r["page_recall"] for r in ans_eval]),
            "page_f1": mean_or_none([r["page_f1"] for r in ans_eval]),
        },
        "grounding_llm_judge_separate": {
            "judge_model": text_model if run_judge else None,
            "answer_relevance_mean": mean_or_none([r["judge_answer_relevance"] for r in evaluated]),
            "claim_grounding_mean": mean_or_none([r["judge_claim_grounding"] for r in evaluated]),
        },
        "efficiency_and_quota": {
            "avg_latency_s": mean_or_none([r["latency_s"] for r in evaluated]),
            "avg_attempts": mean_or_none([r["attempts"] for r in evaluated]),
            "query_model_calls": sum(r["model_calls"] for r in evaluated),
            "query_total_tokens": sum(r["total_tokens"] for r in evaluated),
            "session_usage_by_model": get_usage_summary(),
        },
        "ingestion_quality": summarize_ingestion([r["paper_name"] for r in records]),
    }

    with open(out_dir / f"{mode}_results.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser(description="Resumable, quota-aware MMLongBench-Doc evaluation.")
    parser.add_argument("--split-role", choices=["pilot", "dev", "eval"], default="dev")
    parser.add_argument("--split-file", type=str, default=str(DEFAULT_SPLIT_PATH))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-docs", type=int, default=2)
    parser.add_argument("--max-per-doc", type=int, default=2)
    parser.add_argument("--mode", choices=["single_leaf", "multi_page", "compare"], default="compare")
    parser.add_argument("--fetch-pdfs", action="store_true")
    parser.add_argument("--respect-30-page-cap", action="store_true")
    parser.add_argument("--vision-token-budget", type=int, default=180000)
    parser.add_argument("--run-grounding-judge", action="store_true")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    samples_path = ensure_samples_json()
    all_samples = json.loads(samples_path.read_text(encoding="utf-8"))
    split_obj = create_or_load_split(all_samples, Path(args.split_file), seed=args.seed)

    doc_ids = (
        split_obj["pilot_debug_docs"] if args.split_role == "pilot"
        else split_obj["dev_docs"] if args.split_role == "dev"
        else split_obj["eval_docs"]
    )
    selected = select_examples(all_samples, doc_ids, max_docs=args.max_docs, max_per_doc=args.max_per_doc)
    max_pages = 30 if args.respect_30_page_cap else None

    out_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "mmlongbench_eval" / "runs" / f"{args.split_role}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    modes = ["single_leaf", "multi_page"] if args.mode == "compare" else [args.mode]
    all_summaries = {}
    all_records = {}
    for m in modes:
        res = run_condition(
            m,
            selected,
            fetch_pdfs=args.fetch_pdfs,
            max_pages=max_pages,
            vision_token_budget=args.vision_token_budget,
            run_judge=args.run_grounding_judge,
            out_dir=out_dir,
        )
        all_summaries[m] = res["summary"]
        all_records[m] = res["records"]

    paired = []
    if "single_leaf" in all_records and "multi_page" in all_records:
        for r1, r2 in zip(all_records["single_leaf"], all_records["multi_page"]):
            paired.append({
                "benchmark_id": r1["benchmark_id"],
                "doc_id": r1["doc_id"],
                "gold_pages": r1["evidence_pages"],
                "single_leaf_score": r1["answer_score"],
                "multi_page_score": r2["answer_score"],
                "score_diff": (round(r2["answer_score"] - r1["answer_score"], 4) if (r1["answer_score"] is not None and r2["answer_score"] is not None) else None),
                "single_leaf_pages": r1["retrieved_pages"],
                "multi_page_pages": r2["retrieved_pages"],
            })

    out_obj = {"summaries": all_summaries, "paired_comparison": paired}
    (out_dir / "comparison_summary.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
